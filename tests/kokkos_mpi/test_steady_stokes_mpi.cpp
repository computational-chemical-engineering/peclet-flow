// flow — the distributed steady region solve SteadyStokes (study A7, Amendment T.3; WO T-3 gate
// G-T3.3, and G-T3.4 at fixed np).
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
//   * a second distributed solve bitwise equal to the first, same iteration count.
// Optional arguments: k, the Schur inverse's FCG iterations (set_schur_cycles, T.3a.3 (d)), and
// theta, its pocket deflation (set_schur_deflation, T.3b); absent, SteadyStokes' defaults (the
// registered ctests; study A7 WOs T-3g.2 and T-3h.2 ran the same gates at other k and theta).
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <Kokkos_Core.hpp>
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
  const double c[8][3] = {{5.5, 6.0, 7.0},   {21.0, 5.0, 9.5},   {9.0, 22.5, 4.0},
                          {26.0, 24.0, 6.5}, {6.5, 9.0, 24.0},   {23.5, 8.5, 25.0},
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

static std::vector<std::uint8_t> regionCells(const std::vector<double>& sdf) {
  std::vector<std::uint8_t> r(sdf.size(), 0);
  for (int z = 0; z < N; ++z)
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        const double dx = x + 0.5 - 16.0, dy = y + 0.5 - 16.0, dz = z + 0.5 - 16.0;
        r[flat(x, y, z)] = (dx * dx + dy * dy + dz * dz <= 100.0 && sdf[flat(x, y, z)] > 0.0);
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
  std::vector<int> meta(6 * (std::size_t)size), counts((std::size_t)size), displs((std::size_t)size);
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
  MPI_Gatherv(loc.data(), nloc, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE,
              0, MPI_COMM_WORLD);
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
  return m > 0.0 ? d / m : d;
}

// The optional positional k (argv[1]); SteadyStokes' default when absent.
static int schurCycles(int argc, char** argv) {
  return argc > 1 ? std::atoi(argv[1]) : peclet::flow::steady::SchurOptions{}.cycles;
}

// The optional positional theta (argv[2]); SteadyStokes' default when absent.
static double schurDeflation(int argc, char** argv) {
  return argc > 2 ? std::atof(argv[2]) : peclet::flow::steady::SchurOptions{}.deflation;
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
    const std::vector<std::uint8_t> greg = regionCells(gsdf);
    const SteadyStokes<Staggered>::Fields gz = heldData();
    SteadyStokesParams prm;
    prm.rtol = 1e-12;

    // --- distributed ---
    auto dec =
        peclet::flow::CutcellMG::decomposition(static_cast<std::size_t>(size), N, N, N, 0, 1.05);
    const auto blk = dec.block(rank);
    const Block b{{(int)blk.origin[0], (int)blk.origin[1], (int)blk.origin[2]},
                  {(int)blk.size[0], (int)blk.size[1], (int)blk.size[2]}};
    IbmSolver sd(b.ln[0], b.ln[1], b.ln[2]);
    sd.initMpi(N, N, N, MPI_COMM_WORLD);
    configure(sd);
    sd.setSolid(b.local(gsdf), true);
    cellForce(sd, b.org, b.ln);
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
      double umax = 0.0;
      for (int t = 0; t < 3; ++t)
        for (const double x : fr[t])
          umax = std::max(umax, std::fabs(x));
      std::printf("  max rel diff vs serial: velocity %.3e, pressure %.3e (max|u| %.3e); rerun %s\n",
                  eu, ep, umax, anyDiffer ? "DIFFERS" : "bitwise");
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
