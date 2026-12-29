// cfd-gpu — the PRODUCTION VelocityMG (staircase velocity multigrid), multi-rank.
//
// Folds the distributed halo into the real velocity-MG (gated behind PECLET_FLOW_MPI). VelocityMG
// has NO global reductions (the backward-Euler velocity operator is non-singular -> no mean
// removal, and the V-cycle is a fixed iteration, not a Krylov method), so the fold is purely
// fill()->per-level halo exchange + the block- origin red-black parity -- and the distributed
// V-cycle is therefore BIT-tight to the single-rank one (no Allreduce reordering at all). Solves an
// all-fluid periodic backward-Euler diffusion (fine stencil = idiag*I - beta*Lap; staircase coarse
// op with theta=1, no pin, full clean-fluid mask) distributed (initMpi) vs single-rank (init() on
// the full grid). Build with -DCFD_MPI.
//
// With a solid (doc/velocity_mg_sw_design.md, WO-3), the two forms of set_velocity_mg_coarse,
// cut-cell rows and staircase, both with recombined cycles (which do sum over the ranks):
//   levels    the table keeps 2 points per axis in every block; the same number of levels
//   everywhere distance  the coarse signed distance, ghosts included, bitwise the single-rank one
//   solve     IbmSolver at mu dt/(rho h^2) = 1e4 against one rank: same levels, velocity within
//             1e-11. Three solids: a sphere across the block edges, a sphere inside one block (the
//             other blocks hold no wall), and a solid that fills one block completely. Each with a
//             residual tolerance (cycles equal or one apart: a residual can end on the tolerance
//             itself, and then the rounding of the sums decides), with a tolerance below round-off
//             (ends by the stagnation stop), and with a fixed number of cycles (equal).
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <Kokkos_Core.hpp>
#include <vector>

#include "flow_ibm.hpp"
#include "mac_velocity_mg.hpp"
#include "peclet/core/common/types.hpp"
#include "peclet/core/decomp/block_decomposer.hpp"
#include "peclet/core/halo/grid_halo_topology.hpp"

using peclet::core::IVec;
using peclet::core::decomp::BlockDecomposer;
using peclet::flow::C3;
using peclet::flow::CCConst;
using peclet::flow::CCField;
using peclet::flow::FPC;
using peclet::flow::FPV;
using peclet::flow::IbmSolver;
using peclet::flow::VelocityMG;

static constexpr int G = 2, NLEV = 4, NVCYC = 6;
static constexpr double IDIAG = 1.0, BETA = 0.2;
static double source(int gx, int gy, int gz, IVec<3> gs) {
  return std::sin(2.0 * M_PI * gx / gs[0]) +
         std::cos(4.0 * M_PI * gy / gs[1]) * std::sin(2.0 * M_PI * gz / gs[2]);
}

static void fillSource(CCField b, C3 ext, C3 og, IVec<3> gs) {
  auto hb = Kokkos::create_mirror_view(b);
  for (std::size_t c = 0; c < b.extent(0); ++c)
    hb(c) = 0.0;
  for (int z = G; z < ext.z - G; ++z)
    for (int y = G; y < ext.y - G; ++y)
      for (int x = G; x < ext.x - G; ++x)
        hb((long)x + (long)y * ext.x + (long)z * (long)ext.x * ext.y) =
            source(x - G + og.x, y - G + og.y, z - G + og.z, gs);
  Kokkos::deep_copy(b, hb);
}

// ---- with a solid
// -----------------------------------------------------------------------------------
static constexpr int N = 32;
using Sdf =
    std::function<double(double, double, double)>;  // at a point in cells; positive in fluid

static double periodic(double d) {
  return d - N * std::round(d / N);
}

static Sdf sphere(double cx, double cy, double cz, double radius) {
  return [=](double x, double y, double z) {
    return std::hypot(periodic(x - cx), periodic(y - cy), periodic(z - cz)) - radius;
  };
}

static int globalMax(int v) {
  int g = 0;
  MPI_Allreduce(&v, &g, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return g;
}
static double globalMax(double v) {
  double g = 0;
  MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return g;
}
static bool sameOnAllRanks(int v) {
  return globalMax(v) == -globalMax(-v);
}

static int check(bool ok, const char* what, int rank) {  // collective; counts on every rank
  const bool all = globalMax(ok ? 0 : 1) == 0;
  if (!all && rank == 0)
    std::fprintf(stderr, "FAILED: %s\n", what);
  return all ? 0 : 1;
}

static int testLevelTable(int rank, int size) {
  // x is cut into `size` blocks; y and z stop at 4 points, x goes on to 4 points or to 2 per block
  const BlockDecomposer<3> dec(static_cast<std::size_t>(size), IVec<3>{32, 8, 8});
  int levels[2];
  for (int minBlock : {1, 2}) {
    VelocityMG mg;
    mg.initMpi(dec, 32, MPI_COMM_WORLD, /*inPlace=*/true, {4, minBlock});
    levels[minBlock - 1] = mg.nLevels();
  }
  if (rank == 0)
    std::printf("  levels of 32 x 8 x 8: %d, with 2 points per block %d\n", levels[0], levels[1]);
  return check(sameOnAllRanks(levels[0]) && sameOnAllRanks(levels[1]) && levels[0] == 4 &&
                   levels[1] == (size == 4 ? 3 : 4),
               "level table", rank);
}

static int testCoarseDistance(const BlockDecomposer<3>& dec, const Sdf& sdf, int rank) {
  VelocityMG mg, ref;
  mg.initMpi(dec, 32, MPI_COMM_WORLD, true, {4, 2});
  ref.init(N, N, N, 32, {4, 1});
  for (VelocityMG* m : {&mg, &ref}) {
    VelocityMG::Level& l = m->level(0);
    CCField s("sdf", l.n);
    auto h = Kokkos::create_mirror_view(s);
    for (int z = 0; z < l.ext.z; ++z)
      for (int y = 0; y < l.ext.y; ++y)
        for (int x = 0; x < l.ext.x; ++x)
          h(x + (long)y * l.ext.x + (long)z * l.ext.x * l.ext.y) =
              sdf(x - G + l.og.x + 0.5, y - G + l.og.y + 0.5, z - G + l.og.z + 0.5);
    Kokkos::deep_copy(s, h);
    m->fill(l, s);  // ghosts = the values of their owner, to the last digit
    for (int c = 0; c < 3; ++c)
      m->setCoarseDistance(
          c, CCConst(s),
          peclet::flow::Off3{c == 0 ? -0.5f : 0.f, c == 1 ? -0.5f : 0.f, c == 2 ? -0.5f : 0.f});
  }
  long differ = 0;
  for (int L = 1; L < std::min(mg.nLevels(), ref.nLevels()); ++L)
    for (int c = 0; c < 3; ++c) {
      const VelocityMG::Level &a = mg.level(L), &b = ref.level(L);
      auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.sd[c]);
      auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b.sd[c]);
      auto wrap = [](int i, int n) { return (i % n + n) % n + G; };
      for (int z = 0; z < a.ext.z; ++z)
        for (int y = 0; y < a.ext.y; ++y)
          for (int x = 0; x < a.ext.x; ++x)
            differ += ha(x + (long)y * a.ext.x + (long)z * a.ext.x * a.ext.y) !=
                      hb(wrap(x - G + a.og.x, b.inner.x) +
                         (long)wrap(y - G + a.og.y, b.inner.y) * b.ext.x +
                         (long)wrap(z - G + a.og.z, b.inner.z) * b.ext.x * b.ext.y);
    }
  if (rank == 0)
    std::printf("  coarse distance on %d levels: %ld values differ on rank 0\n", mg.nLevels() - 1,
                differ);
  return check(mg.nLevels() == ref.nLevels() && mg.nLevels() == 4 && differ == 0, "coarse distance",
               rank);
}

struct Solved {
  int cycles, levels;
  double residual;
  std::array<std::vector<double>, 3> u;
};

// One step = the momentum solve of the three components, nothing else.
static Solved solveMomentum(IbmSolver& s, const std::vector<double>& sdf, bool cutCell,
                            double resTol, int cycles) {
  s.setRho(1.0);
  s.setMu(1.0);
  s.setDt(1e4);
  s.setBodyForce(1.0, 0.3, 0.1);
  s.setAdvection(false);
  s.setVelocityMultigrid(true, 3, cycles);
  s.setVelocityMgCoarse(cutCell, 0, true, true);
  s.setVelocityResidualTolerance(resTol);
  s.setSolid(sdf, /*cutcell_pressure=*/false);
  s.step();
  return {(int)s.lastMomentumSweeps(),
          s.velocityMgLevelsUsed()[0],
          s.lastMomentumResidual(),
          {s.getVelocity(0), s.getVelocity(1), s.getVelocity(2)}};
}

static int testSolve(const BlockDecomposer<3>& dec, const char* name, const Sdf& sdf, bool cutCell,
                     double resTol, int cap, int rank, int size) {
  const auto blk = dec.block(static_cast<std::size_t>(rank));
  auto sample = [&](const IVec<3>& o, const IVec<3>& n) {
    std::vector<double> v;
    for (int z = 0; z < (int)n[2]; ++z)
      for (int y = 0; y < (int)n[1]; ++y)
        for (int x = 0; x < (int)n[0]; ++x)
          v.push_back(sdf((int)o[0] + x + 0.5, (int)o[1] + y + 0.5, (int)o[2] + z + 0.5));
    return v;
  };
  IbmSolver ref(N, N, N), dist((int)blk.size[0], (int)blk.size[1], (int)blk.size[2]);
  dist.initMpi(N, N, N, MPI_COMM_WORLD);
  const Solved a = solveMomentum(ref, sample({0, 0, 0}, {N, N, N}), cutCell, resTol, cap);
  const Solved b = solveMomentum(dist, sample(blk.origin, blk.size), cutCell, resTol, cap);
  double umax = 0, diff = 0;
  for (int c = 0; c < 3; ++c) {
    for (double v : a.u[c])
      umax = std::max(umax, std::fabs(v));
    std::size_t i = 0;
    for (int z = 0; z < (int)blk.size[2]; ++z)
      for (int y = 0; y < (int)blk.size[1]; ++y)
        for (int x = 0; x < (int)blk.size[0]; ++x, ++i)
          diff = std::max(
              diff, std::fabs(b.u[c][i] -
                              a.u[c][(int)blk.origin[0] + x +
                                     N * ((int)blk.origin[1] + y + N * ((int)blk.origin[2] + z))]));
  }
  diff = globalMax(diff) / umax;
  if (rank == 0)
    std::printf(
        "  %-22s %-9s resTol %.0e: levels %d / %d, cycles %d / %d, residual %.1e / %.1e, "
        "velocity %.1e\n",
        name, cutCell ? "cut-cell" : "staircase", resTol, a.levels, b.levels, a.cycles, b.cycles,
        a.residual, b.residual, diff);
  // at the round-off floor the rounding of the sums decides the cycle in which a solve ends
  const bool floor = resTol > 0 && resTol < 1e-14;
  const int apart = std::abs(b.cycles - a.cycles);
  const bool ends = floor           ? b.cycles < 3 * cap && b.residual < 1e-11
                    : resTol == 0.0 ? apart == 0
                                    : apart <= 1 && b.residual <= resTol;
  return check(sameOnAllRanks(b.cycles) && ends && a.levels == 4 && b.levels == 4 &&
                   diff <= (floor ? 1e-10 : 1e-11) && umax > 0,
               size == 1 ? "solve with a solid, one rank" : "solve with a solid", rank);
}

static int testSolid(int rank, int size) {
  const auto dec = peclet::flow::CutcellMG::decomposition(static_cast<std::size_t>(size), N, N, N);
  // the block that is filled, or holds the small sphere: the first of at least two
  const auto one =
      peclet::flow::CutcellMG::decomposition(static_cast<std::size_t>(std::max(size, 2)), N, N, N)
          .block(0);
  std::array<double, 3> mid{}, half{};
  for (int a = 0; a < 3; ++a) {
    half[a] = 0.5 * (double)one.size[a];
    mid[a] = (double)one.origin[a] + half[a];
  }
  // block 0 plus 1.3 cells on every side that has a neighbour
  const Sdf filled = [=](double x, double y, double z) {
    const double p[3] = {x, y, z};
    double s = -1e30;
    for (int a = 0; a < 3; ++a)
      if (2 * half[a] < N)
        s = std::max(s, std::fabs(periodic(p[a] - mid[a])) - half[a] - 1.3);
    return s;
  };
  const Sdf across = sphere(13.2, 17.9, 14.6, 9.3);
  int fail = testLevelTable(rank, size) + testCoarseDistance(dec, across, rank);
  const std::pair<const char*, Sdf> solids[] = {
      {"sphere across blocks", across},
      {"sphere in one block", sphere(mid[0] + 0.4, mid[1] - 0.3, mid[2] + 0.2, 5.1)},
      {"block 0 filled", filled}};
  for (const auto& [name, sdf] : solids)
    for (bool cutCell : {true, false}) {
      fail += testSolve(dec, name, sdf, cutCell, 1e-12, 60, rank, size);
      fail += testSolve(dec, name, sdf, cutCell, 1e-30, 200, rank, size);
      fail += testSolve(dec, name, sdf, cutCell, 0.0, 12, rank, size);
    }
  return fail;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int fail = 0, size = 1, rank = 0;
  {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    IVec<3> gs{32, 32, 32};

    auto setupAndSolve = [&](VelocityMG& vmg, C3 ext, C3 og) {
      const std::size_t n = (std::size_t)ext.x * ext.y * ext.z;
      // fine stencil = backward-Euler diffusion (idiag+6beta diagonal, -beta off-diagonals)
      FPV AC("AC", n), AW("AW", n), AE("AE", n), AS("AS", n), AN("AN", n), AB("AB", n), AT("AT", n);
      Kokkos::deep_copy(AC, (float)(IDIAG + 6.0 * BETA));
      for (FPV* p : {&AW, &AE, &AS, &AN, &AB, &AT})
        Kokkos::deep_copy(*p, (float)(-BETA));
      vmg.setFineStencil(FPC(AC), FPC(AW), FPC(AE), FPC(AS), FPC(AN), FPC(AB), FPC(AT));
      // all-fluid geometry: theta=1, no solid pin, full clean-fluid mask
      CCField th("th", n), solid("solid", n), clean("clean", n);
      Kokkos::deep_copy(th, 1.0);
      Kokkos::deep_copy(solid, 0.0);
      Kokkos::deep_copy(clean, 1.0);
      vmg.setStaircase(CCConst(th), CCConst(solid), CCConst(clean), BETA, IDIAG, 0.5);
      CCField b("b", n), x("x", n);
      fillSource(b, ext, og, gs);
      Kokkos::deep_copy(x, 0.0);
      vmg.solve(CCConst(b), x, NVCYC, 2, 2, 8);
      auto hx = Kokkos::create_mirror_view(x);
      Kokkos::deep_copy(hx, x);
      return hx;
    };

    VelocityMG vmg;
    vmg.initMpi(gs[0], gs[1], gs[2], NLEV, MPI_COMM_WORLD);
    VelocityMG::Level& l0 = vmg.level(0);
    auto hx = setupAndSolve(vmg, l0.ext, l0.og);

    VelocityMG ref;
    ref.init(gs[0], gs[1], gs[2], NLEV);
    const C3 re{(int)gs[0] + 2 * G, (int)gs[1] + 2 * G, (int)gs[2] + 2 * G}, ro{0, 0, 0};
    auto hr = setupAndSolve(ref, re, ro);

    double maxdiff = 0.0;
    for (int z = G; z < l0.ext.z - G; ++z)
      for (int y = G; y < l0.ext.y - G; ++y)
        for (int x = G; x < l0.ext.x - G; ++x) {
          const int gx = x - G + l0.og.x, gy = y - G + l0.og.y, gz = z - G + l0.og.z;
          const double a = hx((long)x + (long)y * l0.ext.x + (long)z * (long)l0.ext.x * l0.ext.y);
          const double rr =
              hr((long)(gx + G) + (long)(gy + G) * re.x + (long)(gz + G) * (long)re.x * re.y);
          const double d = std::fabs(a - rr);
          if (d > maxdiff)
            maxdiff = d;
        }
    if (maxdiff > 1e-11) {
      ++fail;
      std::fprintf(stderr, "[rank %d] max|distributed - single-rank VelocityMG| = %.3e\n", rank,
                   maxdiff);
    } else if (rank == 0)
      std::printf("  max|distributed - single-rank| = %.3e (np=%d)\n", maxdiff, size);
    fail += testSolid(rank, size);
  }
  int totalFail = 0;
  MPI_Allreduce(&fail, &totalFail, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) {
    if (totalFail == 0)
      std::printf("OK (np=%d): production VelocityMG V-cycle distributed == single-rank\n", size);
    else
      std::fprintf(stderr, "FAILED (np=%d): %d checks, summed over the ranks\n", size, totalFail);
  }
  Kokkos::finalize();
  MPI_Finalize();
  return totalFail == 0 ? 0 : 1;
}
