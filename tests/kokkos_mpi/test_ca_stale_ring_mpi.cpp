// Communication-avoiding (CA) momentum sweep after a MID-RUN operator change (set_dt / set_mu).
//
// The CA red-black pair exchanges the momentum stencil + mask ring once per (re)build and then
// sweeps the 1-deep ghost ring in colour 0 with the owner's ring rows; colour 1 reads those ring
// cells without an exchange. It is bit-identical to the blocking per-colour path only if the ring
// rows are the CURRENT operator's. A constant-property, explicit-advection, no-drag run rebuilds
// the stencil after set_dt / set_mu (rho/dt in the diagonal, mu in the off-diagonals) through
// rebuildStencils(); the ring must be re-exchanged after it.
// Stokes through one periodic sphere on 32^3 (even extents, so CA is on at np 1, 2, 4), cut-cell
// pressure, 3 steps, the operator change, 3 more steps; CA on (kCaBoth) and off (0):
//   control (before the change): CA on memcmp == CA off;
//   after set_dt / set_mu:       CA on memcmp == CA off (u, v, w, p);
//                                np 1 memcmp == single rank; np > 1 velocity within relative
//                                1e-12 of single rank (the MG-PCG reduction-order floor);
//   neutrality: set_dt to another dt and straight back between steps (a rebuild of the SAME
//                                operator, hence a re-exchange of unchanged ring rows) memcmp ==
//                                the uninterrupted run.
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <Kokkos_Core.hpp>
#include <string>
#include <type_traits>
#include <vector>

#include "flow_ibm.hpp"
#include "mac_cutcell_mg.hpp"
#include "peclet/core/common/types.hpp"
#include "peclet/core/decomp/block_decomposer.hpp"

using peclet::flow::CutcellMG;
using peclet::flow::IbmSolver;

static constexpr int NX = 32, NY = 32, NZ = 32, STEPS = 3;
static constexpr double DT = 5.0, MU = 0.1;
static int gRank = 0, gSize = 1, gFail = 0;

static void check(bool ok, const std::string& what) {
  int all = 0, v = ok ? 1 : 0;
  MPI_Allreduce(&v, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (gRank == 0)
    std::printf("  %-84s %s\n", what.c_str(), all ? "ok" : "FAIL");
  if (!all)
    ++gFail;
}

// This rank's inner-block values (x-fastest) against a global (single-rank) array: max|a - ref|
// and the memcmp-unequal count, both reduced over the ranks.
struct Diff {
  double maxAbs = 0.0, refMax = 0.0;
  long bits = 0;
};
static Diff compareBlock(const std::vector<double>& a, const std::vector<double>& ref, int ox,
                         int oy, int oz, int lnx, int lny, int lnz) {
  Diff d;
  for (int z = 0; z < lnz; ++z)
    for (int y = 0; y < lny; ++y)
      for (int x = 0; x < lnx; ++x) {
        const double u = a[(std::size_t)x + (std::size_t)y * lnx + (std::size_t)z * lnx * lny];
        const double r = ref[(std::size_t)(x + ox) + (std::size_t)(y + oy) * NX +
                             (std::size_t)(z + oz) * NX * NY];
        d.maxAbs = std::max(d.maxAbs, std::fabs(u - r));
        d.refMax = std::max(d.refMax, std::fabs(r));
        if (std::memcmp(&u, &r, sizeof(double)) != 0)
          ++d.bits;
      }
  MPI_Allreduce(MPI_IN_PLACE, &d.maxAbs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &d.refMax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &d.bits, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  return d;
}

static bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
  int eq = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
  MPI_Allreduce(MPI_IN_PLACE, &eq, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return eq != 0;
}

static std::string fmt(const char* f, double a, long b = 0) {
  char buf[128];
  std::snprintf(buf, sizeof buf, f, a, b);
  return buf;
}

static std::vector<double> sphereSdf() {
  std::vector<double> sdf((std::size_t)NX * NY * NZ);
  const double R = 0.3 * NZ, c[3] = {0.5 * NX, 0.5 * NY, 0.5 * NZ};
  const int n[3] = {NX, NY, NZ};
  for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
      for (int x = 0; x < NX; ++x) {
        double d2 = 0.0;
        const int p[3] = {x, y, z};
        for (int a = 0; a < 3; ++a) {
          const double d = p[a] - c[a];
          const double w = d - n[a] * std::round(d / n[a]);
          d2 += w * w;
        }
        sdf[(std::size_t)x + (std::size_t)y * NX + (std::size_t)z * NX * NY] = std::sqrt(d2) - R;
      }
  return sdf;
}

// Constant properties, no advection (so not the implicit-FOU per-Picard rebuild), no drag: the
// stencil is rebuilt only by setSolid and by the dtDirty_ path the operator change sets.
static void configure(IbmSolver& s) {
  s.setRho(1.0);
  s.setMu(MU);
  s.setDt(DT);
  s.setBodyForce(1e-3, 2e-4, 0);
  s.setAdvection(false);
  s.setVelocityIterations(40);
  s.setPressureLevels(4);
  s.setPressurePcg(true, 200, 1e-12);
}

struct Fields {
  std::vector<double> f[4];  // u, v, w, p (inner block, x-fastest)
};
static Fields fieldsOf(IbmSolver& s) {
  Fields r;
  for (int c = 0; c < 3; ++c)
    r.f[c] = s.getVelocity(c);
  r.f[3] = s.getPressure();
  return r;
}
static bool sameFields(const Fields& a, const Fields& b) {
  bool eq = true;
  for (int c = 0; c < 4; ++c)
    eq = sameBits(a.f[c], b.f[c]) && eq;
  return eq;
}

using Change = std::function<void(IbmSolver&)>;

// STEPS steps, `change`, STEPS steps; `before` receives the state at the change.
static Fields run(IbmSolver& s, const Change& change, Fields* before) {
  for (int it = 0; it < STEPS; ++it)
    s.step();
  if (before)
    *before = fieldsOf(s);
  change(s);
  for (int it = 0; it < STEPS; ++it)
    s.step();
  return fieldsOf(s);
}

struct Block {
  int ox, oy, oz, lnx, lny, lnz;
  std::vector<double> lsdf;
};

static Fields distributed(const Block& b, int caMode, const Change& change, Fields* before) {
  IbmSolver s(b.lnx, b.lny, b.lnz);
  s.setCommAvoiding(caMode);
  s.initMpi(NX, NY, NZ, MPI_COMM_WORLD);
  configure(s);
  s.setSolid(b.lsdf, /*cutcell_pressure=*/true);
  return run(s, change, before);
}

static void arm(const char* name, const Change& change, const std::vector<double>& gsdf,
                const Block& b) {
  IbmSolver ref(NX, NY, NZ);
  configure(ref);
  // The distributed solve runs the 'direct' bottom on a host backend and GraphAMG on a device,
  // where the single-rank solver would take the device 'direct' bottom; the np = 1 bit-exact
  // gate pins the reference to the engine the distributed path runs (test_ca_odd_periodic_mpi).
  ref.setPressureBottomSolver(
      std::is_same_v<peclet::flow::CCExec::memory_space, Kokkos::HostSpace> ? 0 : 2);
  ref.setSolid(gsdf, /*cutcell_pressure=*/true);
  const Fields fs = run(ref, change, nullptr);

  Fields onBefore, offBefore;
  const Fields on = distributed(b, peclet::flow::kCaBoth, change, &onBefore);
  const Fields off = distributed(b, 0, change, &offBefore);
  const std::string t = std::string("[") + name + "] ";
  check(sameFields(onBefore, offBefore), t + "control, before the change: CA on memcmp == CA off");
  check(sameFields(on, off), t + "after the change: CA on u, v, w, p memcmp == CA off");
  for (int k = 0; k < 2; ++k) {
    const Fields& fd = k == 0 ? on : off;
    const std::string tk = t + (k == 0 ? "CA on" : "CA off");
    if (gSize == 1) {
      long bits = 0;
      double mx = 0.0;
      for (int c = 0; c < 4; ++c) {
        const Diff d = compareBlock(fd.f[c], fs.f[c], b.ox, b.oy, b.oz, b.lnx, b.lny, b.lnz);
        bits += d.bits;
        mx = std::max(mx, d.maxAbs);
      }
      check(bits == 0, tk + fmt(": np 1 u, v, w, p memcmp == single rank (max|d| %.3e, %ld differ)",
                                mx, bits));
    } else {
      double rel = 0.0;
      for (int c = 0; c < 3; ++c) {
        const Diff d = compareBlock(fd.f[c], fs.f[c], b.ox, b.oy, b.oz, b.lnx, b.lny, b.lnz);
        rel = std::max(rel, d.maxAbs / (d.refMax + 1e-300));
      }
      check(rel <= 1e-12,
            tk + fmt(": velocity vs single rank, max|d|/max|ref| %.3e <= 1e-12", rel));
    }
  }
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  {
    MPI_Comm_rank(MPI_COMM_WORLD, &gRank);
    MPI_Comm_size(MPI_COMM_WORLD, &gSize);
    if (gRank == 0)
      std::printf("CA momentum ring after a mid-run operator change, %dx%dx%d periodic, np %d\n",
                  NX, NY, NZ, gSize);
    const std::vector<double> gsdf = sphereSdf();
    const peclet::core::decomp::BlockDecomposer<3> dec =
        CutcellMG::decomposition(static_cast<std::size_t>(gSize), NX, NY, NZ);
    const auto blk = dec.block(gRank);
    Block b{(int)blk.origin[0],
            (int)blk.origin[1],
            (int)blk.origin[2],
            (int)blk.size[0],
            (int)blk.size[1],
            (int)blk.size[2],
            {}};
    b.lsdf.resize((std::size_t)b.lnx * b.lny * b.lnz);
    for (int z = 0; z < b.lnz; ++z)
      for (int y = 0; y < b.lny; ++y)
        for (int x = 0; x < b.lnx; ++x)
          b.lsdf[(std::size_t)x + (std::size_t)y * b.lnx + (std::size_t)z * b.lnx * b.lny] =
              gsdf[(std::size_t)(x + b.ox) + (std::size_t)(y + b.oy) * NX +
                   (std::size_t)(z + b.oz) * NX * NY];

    arm("set_dt", [](IbmSolver& s) { s.setDt(0.4 * DT); }, gsdf, b);
    arm("set_mu", [](IbmSolver& s) { s.setMu(0.5 * MU); }, gsdf, b);

    // Neutrality: a rebuild of the SAME operator (dt away and straight back) re-exchanges ring
    // rows equal to the ones already there -- memcmp == the uninterrupted run, CA on.
    {
      const Fields plain = distributed(b, peclet::flow::kCaBoth, [](IbmSolver&) {}, nullptr);
      const Fields trip = distributed(
          b, peclet::flow::kCaBoth,
          [](IbmSolver& s) {
            s.setDt(0.4 * DT);
            s.setDt(DT);
          },
          nullptr);
      check(sameFields(trip, plain),
            "[neutral] set_dt away and back (same-operator rebuild) memcmp == uninterrupted");
    }
  }
  if (gRank == 0) {
    if (gFail == 0)
      std::printf("OK (np=%d): CA momentum ring current after set_dt / set_mu\n", gSize);
    else
      std::fprintf(stderr, "FAILED (np=%d): %d checks\n", gSize, gFail);
  }
  Kokkos::finalize();
  MPI_Finalize();
  return gFail == 0 ? 0 : 1;
}
