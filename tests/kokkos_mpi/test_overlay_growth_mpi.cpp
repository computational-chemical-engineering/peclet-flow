// flow — the cut-cell overlay of the momentum equation is reserved by COUNT and grows with it.
//
// `buildVelocityOverlays` reserves rows for the cut cells it counts (+10 %) instead of one per
// cell, so a solid that grows, or that moves into a rank's block, forces a reallocation in the
// middle of a run. Nothing may remember the old storage, and the result may not depend on when the
// storage grew. Both are tested by running every case twice:
//
//   grown     the solver starts without solid, so every growth of the count reallocates;
//   reserved  the same solver after a dense throw-away bed that reserves more rows than the case
//             ever needs, so its storage never moves (what the one-row-per-cell reservation did).
//
// u, v, w and p of the two must agree BIT FOR BIT after every geometry, on every rank.
//
//   A  a sphere that grows and shrinks, through setSolid, staggered and collocated. At np > 1 it
//      starts inside one block: the other ranks begin with zero cut cells.
//   B  (np > 1 grows; np = 1 only checks) a sphere that moves across the block boundaries through
//      the moving-body path (setInstanceTransform + rebuildGeometry), with advection.
//
// The test fails if the storage did not grow several times, or if the reserved one did move.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <vector>

#include "flow_ibm.hpp"
#include "peclet/core/common/types.hpp"
#include "peclet/core/decomp/block_decomposer.hpp"
#include "peclet/core/geom/scene_builder.hpp"

static constexpr int N = 32;
static int gRank = 0, gSize = 1, gFail = 0;

struct Block {
  int o[3], n[3];
};

// Distance to the nearest of `m`^3 periodic spheres of radius r; m = 1 puts the sphere at `c`.
static std::vector<double> spheres(const Block& b, int m, double r, double c) {
  std::vector<double> s((std::size_t)b.n[0] * b.n[1] * b.n[2]);
  const double L = (double)N / m;
  auto d = [&](int i) {
    const double x = i + 0.5 - c;
    return x - L * std::round(x / L);
  };
  std::size_t q = 0;
  for (int z = 0; z < b.n[2]; ++z)
    for (int y = 0; y < b.n[1]; ++y)
      for (int x = 0; x < b.n[0]; ++x) {
        const double dx = d(x + b.o[0]), dy = d(y + b.o[1]), dz = d(z + b.o[2]);
        s[q++] = std::sqrt(dx * dx + dy * dy + dz * dz) - r;
      }
  return s;
}

template <class S>
static void configure(S& s, const peclet::core::decomp::BlockDecomposer<3>& dec, bool advect) {
  s.initMpi(dec, MPI_COMM_WORLD);
  s.setRho(1.0);
  s.setMu(0.1);
  s.setDt(2.0);
  s.setAdvection(advect);
  s.setVelocityIterations(30);
  s.setPressureLevels(3);
  s.setPressurePcg(true, 200, 1e-9);
  s.setBodyForce(1e-3, 2e-4, 0.0);
}

// Follows the storage of the pair through one case.
struct Watch {
  std::array<int, 3> grownCap{}, reservedCap{};
  int growths = 0;
  bool fromZero = false, moved = false, zeroSeen = false;

  template <class S>
  void start(const S& reserved) {
    for (int c = 0; c < 3; ++c)
      reservedCap[c] = reserved.numReservedCutRows(c);
  }
  template <class S>
  void look(const S& grown, const S& reserved) {
    bool grew = false;
    for (int c = 0; c < 3; ++c) {
      grew = grew || grown.numReservedCutRows(c) > grownCap[c];
      grownCap[c] = grown.numReservedCutRows(c);
      moved = moved || reserved.numReservedCutRows(c) != reservedCap[c];
      if (grown.numCutRows(c) != reserved.numCutRows(c) || grown.numCutRows(c) > grownCap[c])
        moved = true;
    }
    growths += grew ? 1 : 0;
    fromZero = fromZero || (zeroSeen && grown.numCutRows(0) > 0);
    zeroSeen = zeroSeen || grown.numCutRows(0) == 0;
  }
};

template <class S>
static long differing(S& a, S& b, double& umax) {
  long bad = 0;
  auto cmp = [&](const std::vector<double>& p, const std::vector<double>& q) {
    bad += p.size() != q.size();
    for (std::size_t i = 0; i < std::min(p.size(), q.size()); ++i)
      // Not finite counts as different: two solvers that blow up alike must not pass.
      bad += !std::isfinite(p[i]) || std::memcmp(&p[i], &q[i], sizeof(double)) != 0;
  };
  for (int c = 0; c < 3; ++c) {
    const std::vector<double> u = a.getVelocity(c);
    for (double v : u)
      umax = std::max(umax, std::fabs(v));
    cmp(u, b.getVelocity(c));
  }
  cmp(a.getPressure(), b.getPressure());
  return bad;
}

static void verdict(const char* name, const Watch& w, long bad, double umax, bool mustGrow) {
  int growths = 0, fromZero = w.fromZero, moved = w.moved;
  MPI_Allreduce(&w.growths, &growths, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &fromZero, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &moved, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &umax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  const bool ok =
      bad == 0 && !moved && umax > 1e-6 && umax < 1.0 && (!mustGrow || (growths >= 3 && fromZero));
  if (gRank == 0)
    std::printf(
        "  %-22s np=%d  growths=%d  from zero=%d  reserved storage moved=%d  |u|=%.3e  "
        "differing values=%ld  %s\n",
        name, gSize, growths, fromZero, moved, umax, bad, ok ? "ok" : "FAIL");
  gFail |= !ok;
}

// A: r = 0 is "no solid".
template <class S>
static void growingSphere(const char* name, const Block& b,
                          const peclet::core::decomp::BlockDecomposer<3>& dec) {
  S grown(b.n[0], b.n[1], b.n[2]), reserved(b.n[0], b.n[1], b.n[2]);
  configure(grown, dec, false);
  configure(reserved, dec, false);
  reserved.setSolid(spheres(b, 4, 2.6, 4.3), true);
  Watch w;
  w.start(reserved);
  long bad = 0;
  double umax = 0;
  for (double r : {0.0, 2.7, 4.6, 7.4, 11.2, 4.6, 0.0, 9.1}) {
    const std::vector<double> sdf =
        r > 0 ? spheres(b, 1, r, 8.3) : std::vector<double>(spheres(b, 1, 0.0, 8.3).size(), 9.0);
    for (S* s : {&grown, &reserved}) {
      s->setSolid(sdf, true);
      for (int k = 0; k < 2; ++k)
        s->step();
    }
    w.look(grown, reserved);
    bad += differing(grown, reserved, umax);
  }
  verdict(name, w, bad, umax, true);
}

// B: one analytic sphere, towed diagonally from one block into the next ones.
static void movingSphere(const Block& b, const peclet::core::decomp::BlockDecomposer<3>& dec) {
  namespace g = peclet::core::geom;
  using S = peclet::flow::IbmSolver;
  S grown(b.n[0], b.n[1], b.n[2]), reserved(b.n[0], b.n[1], b.n[2]);
  configure(grown, dec, true);
  configure(reserved, dec, true);
  reserved.setSolid(spheres(b, 4, 2.6, 4.3), true);
  const double x0 = 6.3, speed = 0.1;
  std::vector<int> ni(g::kNodeIntStride, 0), ii(g::kInstanceIntStride, 0);
  std::vector<double> nr(g::kNodeRealStride, 0.0), ir(g::kInstanceRealStride, 0.0);
  ni[0] = g::kSphere;
  ni[1] = ni[2] = -1;
  nr[0] = 5.0;            // radius
  nr[14] = nr[15] = 1.0;  // rotation w, scale
  ii[1] = -1;
  ir[0] = ir[1] = ir[2] = x0;
  ir[6] = ir[7] = 1.0;
  for (S* s : {&grown, &reserved}) {
    s->setScene(ni, nr, ii, ir, /*periodic=*/true);
    s->setSolidFromScene(true);
  }
  Watch w;
  w.start(reserved);
  long bad = 0;
  double umax = 0;
  for (int it = 0; it < 50; ++it) {
    const double x = x0 + speed * 2.0 * it;  // dt = 2: 0.2 cells per step
    for (S* s : {&grown, &reserved}) {
      s->setInstanceTransform(0, {x, x, x}, {0.0, 0.0, 0.0, 1.0});
      s->setInstanceMotion(0, {speed, speed, speed}, {0.0, 0.0, 0.0}, nullptr);
      s->rebuildGeometry();
      s->step();
    }
    w.look(grown, reserved);
    bad += differing(grown, reserved, umax);
  }
  verdict("moving sphere", w, bad, umax, gSize > 1);
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  {
    MPI_Comm_rank(MPI_COMM_WORLD, &gRank);
    MPI_Comm_size(MPI_COMM_WORLD, &gSize);
    const auto dec = peclet::flow::CutcellMG::decomposition((std::size_t)gSize, N, N, N, 1);
    const auto blk = dec.block(gRank);
    Block b;
    for (int a = 0; a < 3; ++a) {
      b.o[a] = (int)blk.origin[a];
      b.n[a] = (int)blk.size[a];
    }
    growingSphere<peclet::flow::IbmSolver>("growing, staggered", b, dec);
    growingSphere<peclet::flow::Solver<peclet::flow::Colocated>>("growing, collocated", b, dec);
    movingSphere(b, dec);
    if (gRank == 0)
      std::printf("OVERLAY GROWTH MPI (np=%d): %s\n", gSize, gFail ? "FAIL" : "PASS");
  }
  Kokkos::finalize();
  MPI_Finalize();
  return gFail;
}
