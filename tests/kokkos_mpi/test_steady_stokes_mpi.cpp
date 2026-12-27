// flow — the distributed steady region solve SteadyStokes.
//
// Case, cell units: a periodic 32^3 box, 8 spheres of radius 3.5 cells (cut-cell pressure), Stokes
// (rho 1, mu 0.05, nu dt / h^2 = 6), a solenoidal cell force f_x = F sin(2 pi y / N) (not a
// gradient: it drives a flow inside the closed region); region = the fluid cells within 10 cells of
// the box centre; held data = a smooth pressure and zero velocity (the continuity data is zero, so
// every component is consistent). Solved distributed over np ranks (each rank its ORB block) and
// single-rank on rank 0 (the serial path), rtol 1e-12. Gates:
//   * max|z_np - z_1| / max|z_1| <= 1e-9 per block (velocity, pressure);
//   * the components identical: count and gauge cells (global flat indices);
//   * iterations within +-3 of the single-rank solve;
//   * a second distributed solve bitwise equal to the first, same iteration count;
//   * after redistribute onto a weighted partition: solve is refused by name on every rank, and
//     set_region + solve on the new blocks equals the first solution to 1e-9;
//   * after steps with implicit advection, switched off again, set_region + solve is bitwise the
//     solve of a solver that never advected;
//   * steadyResidual between steps leaves them bitwise unchanged (it rebuilds the stencil, and
//     the communication-avoiding sweeps read the stencil's ghost ring).
// Optional arguments: k, the Schur inverse's FCG iterations (set_schur_cycles); theta,
// its pocket deflation (set_schur_deflation); the region's radius in cells (centre (8, 8, 8)
// when given, so radius 6 is inside one rank's block at np 2 and 4 and the others have no unknown).
// Registered at the defaults, at "8 0.2" (2397 pockets, cut by the rank boundaries) and at
// "8 0.1 6".
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <memory>
#include <stdexcept>
#include <vector>

#include "flow_ibm.hpp"
#include "peclet/core/decomp/block_decomposer.hpp"
#include "steady_stokes.hpp"

using peclet::flow::IbmSolver;
using peclet::flow::Staggered;
using peclet::flow::SteadyStokes;
using peclet::flow::SteadyStokesParams;
using peclet::flow::SteadyStokesResult;

static constexpr int N = 32;

static std::size_t flat(int x, int y, int z) {
  return (std::size_t)x + (std::size_t)y * N + (std::size_t)z * N * N;
}

static std::vector<double> spheresSdf() {
  const double c[8][3] = {{5.5, 6.0, 7.0},    {21.0, 5.0, 9.5},  {9.0, 22.5, 4.0},
                          {26.0, 24.0, 6.5},  {6.5, 9.0, 24.0},  {23.5, 8.5, 25.0},
                          {10.5, 25.5, 21.0}, {25.0, 27.0, 26.5}};
  std::vector<double> sdf((std::size_t)N * N * N, 1e30);
  for (int z = 0; z < N; ++z)
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        const double p[3] = {x + 0.5, y + 0.5, z + 0.5};
        for (const auto& s : c) {
          double d2 = 0.0;
          for (int a = 0; a < 3; ++a) {
            const double d = std::fabs(p[a] - s[a]);
            d2 += std::min(d, N - d) * std::min(d, N - d);
          }
          sdf[flat(x, y, z)] = std::min(sdf[flat(x, y, z)], std::sqrt(d2) - 3.5);
        }
      }
  return sdf;
}

struct Ball {
  double centre = 16.0, radius = 10.0;
};

static std::vector<std::uint8_t> regionCells(const std::vector<double>& sdf, const Ball& b) {
  std::vector<std::uint8_t> r(sdf.size(), 0);
  for (int z = 0; z < N; ++z)
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        const double dx = x + 0.5 - b.centre, dy = y + 0.5 - b.centre, dz = z + 0.5 - b.centre;
        r[flat(x, y, z)] =
            (dx * dx + dy * dy + dz * dz <= b.radius * b.radius && sdf[flat(x, y, z)] > 0.0);
      }
  return r;
}

static SteadyStokes<Staggered>::Fields heldData() {
  SteadyStokes<Staggered>::Fields f;
  for (auto& v : f)
    v.assign((std::size_t)N * N * N, 0.0);
  const double t = 2.0 * M_PI / N;
  for (int z = 0; z < N; ++z)
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x)
        f[3][flat(x, y, z)] = 1e-3 * std::cos(t * (x + 0.5)) * std::cos(t * (y + 0.5)) +
                              4e-4 * std::sin(t * (z + 0.5));
  return f;
}

static void configure(IbmSolver& s) {
  s.setRho(1.0);
  s.setMu(0.05);
  s.setDt(120.0);  // nu dt / h^2 = 6
  s.setAdvection(false);
  s.setPressurePcg(true, 400, 1e-12);
}

// The cell force f_x = 1e-4 sin(2 pi (y + 1/2) / N) on this rank's block (after the geometry).
static void cellForce(IbmSolver& s, const int org[3], const int ln[3]) {
  s.enableCellForce();
  std::vector<double> f((std::size_t)ln[0] * ln[1] * ln[2]);
  for (int z = 0; z < ln[2]; ++z)
    for (int y = 0; y < ln[1]; ++y)
      for (int x = 0; x < ln[0]; ++x)
        f[(std::size_t)x + (std::size_t)y * ln[0] + (std::size_t)z * ln[0] * ln[1]] =
            1e-4 * std::sin(2.0 * M_PI * (y + org[1] + 0.5) / N);
  s.setField("force_x", f);
  s.exchangeField("force_x");
}

struct Block {
  int org[3], ln[3];
  template <class T>
  std::vector<T> local(const std::vector<T>& g) const {
    std::vector<T> l((std::size_t)ln[0] * ln[1] * ln[2]);
    for (int z = 0; z < ln[2]; ++z)
      for (int y = 0; y < ln[1]; ++y)
        for (int x = 0; x < ln[0]; ++x)
          l[(std::size_t)x + (std::size_t)y * ln[0] + (std::size_t)z * ln[0] * ln[1]] =
              g[flat(x + org[0], y + org[1], z + org[2])];
    return l;
  }
};

// The distributed field onto rank 0 (global x-fastest).
static std::vector<double> gather(const Block& b, const std::vector<double>& loc, int size) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int mine[6] = {b.org[0], b.org[1], b.org[2], b.ln[0], b.ln[1], b.ln[2]};
  std::vector<int> meta(6 * (std::size_t)size), counts((std::size_t)size),
      displs((std::size_t)size);
  MPI_Gather(mine, 6, MPI_INT, meta.data(), 6, MPI_INT, 0, MPI_COMM_WORLD);
  int nloc = (int)loc.size();
  MPI_Gather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  std::vector<double> all, g;
  if (rank == 0) {
    int off = 0;
    for (int r = 0; r < size; ++r) {
      displs[(std::size_t)r] = off;
      off += counts[(std::size_t)r];
    }
    all.resize((std::size_t)off);
  }
  MPI_Gatherv(loc.data(), nloc, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0,
              MPI_COMM_WORLD);
  if (rank == 0) {
    g.assign((std::size_t)N * N * N, 0.0);
    for (int r = 0; r < size; ++r) {
      const int* m = &meta[6 * (std::size_t)r];
      for (int z = 0; z < m[5]; ++z)
        for (int y = 0; y < m[4]; ++y)
          for (int x = 0; x < m[3]; ++x)
            g[flat(x + m[0], y + m[1], z + m[2])] =
                all[(std::size_t)displs[(std::size_t)r] + (std::size_t)x + (std::size_t)y * m[3] +
                    (std::size_t)z * m[3] * m[4]];
    }
  }
  return g;
}

static double blockError(const std::array<std::vector<double>, 4>& a,
                         const SteadyStokes<Staggered>::Fields& ref, int lo, int hi) {
  double d = 0.0, m = 0.0;
  for (int t = lo; t < hi; ++t)
    for (std::size_t i = 0; i < ref[t].size(); ++i) {
      d = std::max(d, std::fabs(a[t][i] - ref[t][i]));
      m = std::max(m, std::fabs(ref[t][i]));
    }
  return m > 0.0 ? d / m : HUGE_VAL;  // a reference of zeros compares nothing
}

// The optional positional k (argv[1]); SteadyStokes' default when absent.
static int schurCycles(int argc, char** argv) {
  return argc > 1 ? std::atoi(argv[1]) : peclet::flow::steady::SchurOptions{}.cycles;
}

// The optional positional theta (argv[2]); SteadyStokes' default when absent.
static double schurDeflation(int argc, char** argv) {
  return argc > 2 ? std::atof(argv[2]) : peclet::flow::steady::SchurOptions{}.deflation;
}

// The optional positional region radius (argv[3], centre (8, 8, 8)); the centred ball when absent.
static Ball regionBall(int argc, char** argv) {
  return argc > 3 ? Ball{8.0, std::atof(argv[3])} : Ball{};
}

static Block blockOf(const peclet::core::decomp::BlockDecomposer<3>& dec, int rank) {
  const auto b = dec.block(rank);
  return {{(int)b.origin[0], (int)b.origin[1], (int)b.origin[2]},
          {(int)b.size[0], (int)b.size[1], (int)b.size[2]}};
}

// 1 when solve is refused because the partition changed.
static int refusesStale(SteadyStokes<Staggered>& st, SteadyStokes<Staggered>::Fields f,
                        const SteadyStokesParams& prm) {
  try {
    st.solve(f, prm);
  } catch (const std::runtime_error& e) {
    return std::strstr(e.what(), "changed since the region was set") != nullptr;
  }
  return 0;
}

// redistribute under a live region: refused on every rank, then set_region and solve on the new
// blocks. `first`: the gathered solution before the move (rank 0). Returns 1 on a failure.
static int redistributed(IbmSolver& s, SteadyStokes<Staggered>& st, const SteadyStokesParams& prm,
                         const std::array<std::vector<double>, 4>& first,
                         const std::vector<std::uint8_t>& greg,
                         const SteadyStokes<Staggered>::Fields& gz) {
  int size = 1, rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::vector<peclet::core::Real> w((std::size_t)N * N * N, 1.0);
  for (int z = 0; z < N; ++z)
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N / 2; ++x)
        w[flat(x, y, z)] = 3.0;
  const peclet::core::decomp::BlockDecomposer<3> dec((std::size_t)size,
                                                     peclet::core::IVec<3>{N, N, N}, w);
  s.redistribute(dec);
  const Block b = blockOf(dec, rank);
  SteadyStokes<Staggered>::Fields f;
  for (int t = 0; t < 4; ++t)
    f[t] = b.local(gz[t]);
  int refused = refusesStale(st, f, prm);
  MPI_Allreduce(MPI_IN_PLACE, &refused, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  st.setRegion(b.local(greg));
  const SteadyStokesResult r = st.solve(f, prm);
  std::array<std::vector<double>, 4> g;
  for (int t = 0; t < 4; ++t)
    g[t] = gather(b, f[t], size);
  if (rank != 0)
    return 0;
  const double eu = blockError(g, first, 0, 3), ep = blockError(g, first, 3, 4);
  std::printf("  redistributed: stale region %s, new region %s, velocity %.3e, pressure %.3e\n",
              refused ? "refused" : "NOT REFUSED", r.reason.c_str(), eu, ep);
  return refused && r.converged && eu <= 1e-9 && ep <= 1e-9 ? 0 : 1;
}

// FNV-1a over the bits of the four fields: equal prints mean a bitwise equal state (for comparing
// builds; not a gate).
static unsigned long long fingerprint(const std::array<std::vector<double>, 4>& f) {
  std::uint64_t h = 14695981039346656037ull;
  for (const std::vector<double>& v : f)
    for (const double x : v) {
      std::uint64_t b = 0;
      std::memcpy(&b, &x, sizeof b);
      for (int s = 0; s < 64; s += 8)
        h = (h ^ ((b >> s) & 0xffu)) * 1099511628211ull;
    }
  return h;
}

// The case on this rank's block.
static std::unique_ptr<IbmSolver> distributedCase(const Block& b, const std::vector<double>& gsdf) {
  auto s = std::make_unique<IbmSolver>(b.ln[0], b.ln[1], b.ln[2]);
  s->initMpi(N, N, N, MPI_COMM_WORLD);
  configure(*s);
  s->setSolid(b.local(gsdf), true);
  cellForce(*s, b.org, b.ln);
  return s;
}

// 1 on every rank when `differs` on any.
static int anyRank(bool differs) {
  int d = differs;
  MPI_Allreduce(MPI_IN_PLACE, &d, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return d;
}

// set_region after steps with implicit advection, switched off again: the solution must be `first`
// (this rank's fields of a solver that never advected), bitwise. Returns 1 on a failure.
static int afterImplicitAdvection(const Block& b, const std::vector<double>& gsdf,
                                  const std::vector<std::uint8_t>& greg,
                                  SteadyStokes<Staggered>::Fields f, const SteadyStokesParams& prm,
                                  int k, double theta,
                                  const SteadyStokes<Staggered>::Fields& first) {
  const auto s = distributedCase(b, gsdf);
  s->setAdvection(true);
  s->setImplicitAdvection(true);
  for (int n = 0; n < 5; ++n)
    s->step();
  s->setAdvection(false);
  SteadyStokes<Staggered> st(*s);
  st.setSchurCycles(k);
  st.setSchurDeflation(theta);
  st.setRegion(b.local(greg));
  st.solve(f, prm);
  return anyRank(f != first);
}

// steadyResidual between steps against the same steps alone, bitwise. Returns 1 on a failure.
static int residualBetweenSteps(const Block& b, const std::vector<double>& gsdf,
                                const SteadyStokes<Staggered>::Fields& f) {
  const auto a = distributedCase(b, gsdf), c = distributedCase(b, gsdf);
  for (IbmSolver* s : {a.get(), c.get()})
    s->setVelocityMultigrid(false, 1, 1);  // the red-black sweeps, not the automatic multigrid
  double moved = 0.0;
  for (int n = 0; n < 4; ++n) {
    a->step();
    c->step();
    c->steadyResidual(f[0], f[1], f[2], f[3]);
  }
  bool differs = false;
  for (int q = 0; q < 3; ++q) {
    const std::vector<double> ua = a->getVelocity(q);
    differs |= ua != c->getVelocity(q);
    for (const double x : ua)
      moved = std::max(moved, std::fabs(x));
  }
  MPI_Allreduce(MPI_IN_PLACE, &moved, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return anyRank(differs || !(moved > 1e-5));  // 1e-4 force, 4 steps of 120: a flow, not round-off
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  const int k = schurCycles(argc, argv);
  const double theta = schurDeflation(argc, argv);
  Kokkos::initialize(argc, argv);
  int fail = 0, size = 1, rank = 0;
  {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const std::vector<double> gsdf = spheresSdf();
    const std::vector<std::uint8_t> greg = regionCells(gsdf, regionBall(argc, argv));
    const SteadyStokes<Staggered>::Fields gz = heldData();
    SteadyStokesParams prm;
    prm.rtol = 1e-12;

    // --- distributed ---
    auto dec =
        peclet::flow::CutcellMG::decomposition(static_cast<std::size_t>(size), N, N, N, 0, 1.05);
    const Block b = blockOf(dec, rank);
    const auto solver = distributedCase(b, gsdf);
    IbmSolver& sd = *solver;
    SteadyStokes<Staggered> st(sd);
    st.setSchurCycles(k);
    st.setSchurDeflation(theta);
    st.setRegion(b.local(greg));
    SteadyStokes<Staggered>::Fields fd, fd2;
    for (int t = 0; t < 4; ++t)
      fd[t] = b.local(gz[t]);
    fd2 = fd;
    const SteadyStokesResult rd = st.solve(fd, prm);
    const SteadyStokesResult rd2 = st.solve(fd2, prm);
    int differ = 0;
    for (int t = 0; t < 4; ++t)
      differ |= std::memcmp(fd[t].data(), fd2[t].data(), sizeof(double) * fd[t].size()) != 0;
    differ |= rd.iterations != rd2.iterations;
    int anyDiffer = 0;
    MPI_Allreduce(&differ, &anyDiffer, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    std::array<std::vector<double>, 4> zg;
    for (int t = 0; t < 4; ++t)
      zg[t] = gather(b, fd[t], size);
    const int ncd = st.region().numComponents();
    const std::vector<double> gd = st.region().gaugeCells();
    const int pockets = st.preconditioner().deflationInfo().pockets;
    long owned[2] = {st.region().size(), -st.region().size()};  // max and -min over the ranks
    MPI_Allreduce(MPI_IN_PLACE, owned, 2, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    fail += redistributed(sd, st, prm, zg, greg, gz);
    SteadyStokes<Staggered>::Fields held;
    for (int t = 0; t < 4; ++t)
      held[t] = b.local(gz[t]);
    const int leftOver = afterImplicitAdvection(b, gsdf, greg, held, prm, k, theta, fd);
    const int notInert = residualBetweenSteps(b, gsdf, held);
    if (rank == 0)
      std::printf(
          "  after implicit advection on and off: %s; steps with steadyResidual between: %s\n",
          leftOver ? "DIFFERS" : "bitwise", notInert ? "DIFFER" : "bitwise");
    fail += leftOver + notInert;

    // --- single-rank reference on rank 0 ---
    if (rank == 0) {
      IbmSolver ref(N, N, N);
      configure(ref);
      ref.setSolid(gsdf, true);
      const int o0[3] = {0, 0, 0}, nn[3] = {N, N, N};
      cellForce(ref, o0, nn);
      SteadyStokes<Staggered> sr(ref);
      sr.setSchurCycles(k);
      sr.setSchurDeflation(theta);
      sr.setRegion(greg);
      SteadyStokes<Staggered>::Fields fr = gz;
      const SteadyStokesResult rr = sr.solve(fr, prm);
      const double eu = blockError(zg, fr, 0, 3), ep = blockError(zg, fr, 3, 4);
      const bool sameComp = ncd == sr.region().numComponents() && gd == sr.region().gaugeCells();
      std::printf(
          "  np %d, k %d, theta %g (pockets %d, serial %d): components %d (serial %d, "
          "gauges %s), iterations %d (serial %d), reason %s/%s, residual %.2e\n",
          size, k, theta, pockets, sr.preconditioner().deflationInfo().pockets, ncd,
          sr.region().numComponents(), sameComp ? "identical" : "DIFFER", rd.iterations,
          rr.iterations, rd.reason.c_str(), rr.reason.c_str(), rd.residual);
      std::printf("  unknowns per rank: %ld to %ld; largest pocket group %d\n", -owned[1], owned[0],
                  sr.preconditioner().deflationInfo().groupMax);
      double umax = 0.0;
      for (int t = 0; t < 3; ++t)
        for (const double x : fr[t])
          umax = std::max(umax, std::fabs(x));
      std::printf(
          "  max rel diff vs serial: velocity %.3e, pressure %.3e (max|u| %.3e); rerun %s\n", eu,
          ep, umax, anyDiffer ? "DIFFERS" : "bitwise");
      std::printf("  state: distributed %016llx, serial %016llx\n", fingerprint(zg),
                  fingerprint(fr));
      if (!(rd.converged && rr.converged && eu <= 1e-9 && ep <= 1e-9 && sameComp &&
            std::abs(rd.iterations - rr.iterations) <= 3 && !anyDiffer))
        fail = 1;
    }
  }
  int totalFail = 0;
  MPI_Allreduce(&fail, &totalFail, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) {
    if (totalFail == 0)
      std::printf("OK (np=%d): distributed SteadyStokes == single-rank, components identical\n",
                  size);
    else
      std::fprintf(stderr, "FAILED (np=%d)\n", size);
  }
  Kokkos::finalize();
  MPI_Finalize();
  return totalFail == 0 ? 0 : 1;
}
