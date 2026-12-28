// VoF rung V1 (WO-E) — gate battery for Weymouth-Yue split geometric advection
// (src/vof/advect_wy.hpp) on prescribed velocity fields. Standalone: no Solver, no MPI.
//
//   A  slab translation      : an axis-normal planar interface under uniform diagonal flow is
//                              transported to round-off; volume drift over 2048 steps
//   B  sphere translation    : L1 shape error 2nd order under refinement (16/32/64);
//                              volume drift < 1e-13 over 1024 steps
//   C  Zalesak slotted disk  : one revolution, L1 error recorded and compared in order of
//                              magnitude with published geometric-VoF values
//   D  LeVeque deformation   : 3D deformation field with time reversal (T = 3) at 32^3 and 64^3
//                              (128^3 opt-in, PECLET_VOF_LEVEQUE_128=1); volume drift vs the
//                              measured discrete face divergence
//   E  CFL guard             : a step above the face cap aborts with a clear error
//   F  worklist neutrality   : compaction on/off is bitwise identical
//   G  the dilation trap     : recomputing H(C-1/2) between sweeps, measured (diagnostic only)
//   H  the axis-sum limit    : S <= 1/2 keeps C in [0,1] after every sweep; a step above it is
//                              refused although every face obeys the cap 0.25
//
// The velocity fields are built so that the DISCRETE face divergence, not merely the analytic one,
// vanishes: uniform and solid-body rotation are exactly zero bitwise, and the LeVeque field is
// sampled as the discrete curl of an edge vector potential (see vof_advect_scenes.hpp).
// Weymouth-Yue conserves volume to exactly the accuracy of that divergence, so this is a
// precondition for the conservation gates, not a nicety.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "vof/advect_wy.hpp"
#include "vof_advect_scenes.hpp"

namespace {
using peclet::flow::I3;
using peclet::flow::SField;
using peclet::flow::vof::WyAdvector;
using vofscene::Block;

int failures = 0;
#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "CHECK failed: %s\n  at %s:%d\n", #cond, __FILE__, __LINE__); \
      ++failures;                                                                        \
    }                                                                                    \
  } while (0)

/// A single-block periodic / walled case: the advector plus the ghost-fill hook it needs.
struct Case {
  WyAdvector adv;
  Block blk;
  std::array<bool, 3> per{true, true, true};

  void setup(int nx, int ny, int nz, double h, bool px = true, bool py = true, bool pz = true) {
    adv.init(nx, ny, nz, h, 3);
    blk = vofscene::blockOf(adv, I3{0, 0, 0});
    per = {px, py, pz};
    const I3 e = adv.extent();
    const int g = adv.ghost();
    const std::array<bool, 3> p = per;
    const Block bb = blk;
    const I3 gs{nx, ny, nz};
    adv.exchange = [e, g, p, bb, gs](SField f) {
      vofscene::periodicFill(f, e, g, p[0], p[1], p[2]);
      vofscene::clampFill(f, bb, gs, p[0], p[1], p[2]);
    };
  }
  SField c() const { return adv.colour(); }
  I3 e() const { return adv.extent(); }
  I3 n() const { return adv.inner(); }
  int g() const { return adv.ghost(); }
};

double order(double coarse, double fine) {
  return (fine > 0.0 && coarse > 0.0) ? std::log2(coarse / fine) : 0.0;
}

// =============================================================================== gate A: slab
void gateSlab() {
  std::printf("\n=== A  slab translation (planar interface, uniform diagonal flow)\n");
  const int nx = 32;
  const double h = 1.0 / nx;
  Case cs;
  cs.setup(nx, nx, nx, h);
  vofscene::initSlab(cs.c(), cs.blk, h, 0, 0.2, 0.7);
  cs.adv.syncGhosts();
  SField c0 = vofscene::copyOf(cs.c(), "slab0");
  const auto d0 = cs.adv.diagnostics();

  // CFL 0.125 with |u| = 1 in each direction (0.375 summed over the axes; the limit is 1/2);
  // 256 steps is one full lap, run 8 laps.
  const double dt = 0.125 * h;
  vofscene::fillUniform(cs.adv, cs.blk, 1.0, 1.0, 1.0);
  for (long s = 0; s < 2048; ++s)
    cs.adv.advect(dt, s);
  const auto d1 = cs.adv.diagnostics();

  const double linf = vofscene::lInfDiff(cs.c(), c0, cs.e(), cs.n(), cs.g());
  const double l1 = vofscene::l1Diff(cs.c(), c0, cs.e(), cs.n(), cs.g());
  const double drift = std::fabs(d1.sumC - d0.sumC) / d0.sumC;
  std::printf("  2048 steps (8 laps), CFL 0.125:  Linf %.3e   L1 %.3e   volume drift %.3e\n", linf,
              l1, drift);
  std::printf("  C range [%.17g, %.17g]   wisps %ld\n", d1.minC, d1.maxC, d1.wisps);
  CHECK(drift < 1e-13);
  CHECK(linf < 1e-11);  // a plane under uniform flow is transported exactly up to accumulated eps
  CHECK(d1.minC >= -1e-14 && d1.maxC <= 1.0 + 1e-14);
}

// ============================================================================= gate B: sphere
void gateSphere() {
  std::printf("\n=== B  sphere translation (uniform diagonal flow, periodic box)\n");
  const int res[3] = {16, 32, 64};
  double err[3] = {0, 0, 0};
  for (int k = 0; k < 3; ++k) {
    const int nx = res[k];
    const double h = 1.0 / nx;
    Case cs;
    cs.setup(nx, nx, nx, h);
    vofscene::initSphere(cs.c(), cs.blk, h, 0.5, 0.5, 0.5, 0.25);
    cs.adv.syncGhosts();
    SField c0 = vofscene::copyOf(cs.c(), "sph0");
    const auto d0 = cs.adv.diagnostics();

    const double dt = 0.125 * h;  // CFL 0.125 on each component, 0.375 summed over the axes
    const long steps = 8L * nx;   // one full diagonal lap: steps*dt*1 = 1.0 exactly
    vofscene::fillUniform(cs.adv, cs.blk, 1.0, 1.0, 1.0);
    for (long s = 0; s < steps; ++s)
      cs.adv.advect(dt, s);
    const auto d1 = cs.adv.diagnostics();

    const double l1 = vofscene::l1Diff(cs.c(), c0, cs.e(), cs.n(), cs.g());
    err[k] = l1 * h * h * h;  // volume-weighted L1 shape error
    const double drift = std::fabs(d1.sumC - d0.sumC) / d0.sumC;
    std::printf(
        "  %3d^3  %4ld steps  L1(vol) %.4e  L1/V %.4e  drift %.2e  C[%.3e,%.5f] wisps %ld\n", nx,
        steps, err[k], l1 / d0.sumC, drift, d1.minC, d1.maxC, d1.wisps);
    CHECK(drift < 1e-13);
  }
  const double o1 = order(err[0], err[1]), o2 = order(err[1], err[2]);
  std::printf("  L1 shape-error order: 16->32 %.2f   32->64 %.2f\n", o1, o2);
  CHECK(o2 > 1.7);
  CHECK(o1 > 1.5);

  // long run: the conservation gate proper (>= 1000 steps)
  std::printf("  -- long run, 32^3, 2048 steps (8 laps)\n");
  const int nx = 32;
  const double h = 1.0 / nx;
  Case cs;
  cs.setup(nx, nx, nx, h);
  vofscene::initSphere(cs.c(), cs.blk, h, 0.5, 0.5, 0.5, 0.25);
  cs.adv.syncGhosts();
  SField c0 = vofscene::copyOf(cs.c(), "sphL0");
  const auto d0 = cs.adv.diagnostics();
  vofscene::fillUniform(cs.adv, cs.blk, 1.0, 1.0, 1.0);
  const double dt = 0.125 * h;
  double worstDrift = 0.0;
  for (long s = 0; s < 2048; ++s) {
    cs.adv.advect(dt, s);
    if ((s + 1) % 256 == 0) {
      const auto d = cs.adv.diagnostics();
      worstDrift = std::fmax(worstDrift, std::fabs(d.sumC - d0.sumC) / d0.sumC);
    }
  }
  const auto d1 = cs.adv.diagnostics();
  const double l1 = vofscene::l1Diff(cs.c(), c0, cs.e(), cs.n(), cs.g());
  std::printf("  drift(worst over 8 checkpoints) %.3e   final %.3e   L1(vol) %.4e   wisps %ld\n",
              worstDrift, std::fabs(d1.sumC - d0.sumC) / d0.sumC, l1 * h * h * h, d1.wisps);
  CHECK(worstDrift < 1e-13);
  CHECK(d1.minC > -1e-14 && d1.maxC < 1.0 + 1e-14);
}

// ============================================================================ gate C: Zalesak
void gateZalesak() {
  std::printf("\n=== C  Zalesak slotted disk, one revolution (100^2 in-plane)\n");
  const int nx = 100, nz = 4;
  const double h = 1.0 / nx;
  Case cs;
  cs.setup(nx, nx, nz, h);
  vofscene::initZalesak(cs.c(), cs.blk, h, 0.5, 0.75, 0.15, 0.025, 0.85);
  cs.adv.syncGhosts();
  SField c0 = vofscene::copyOf(cs.c(), "zal0");
  const auto d0 = cs.adv.diagnostics();

  // The CFL guard is global, while the disk sits at r = 0.25 and the fastest faces are at the
  // domain corner (r ~ 0.5): the step count is set by the corner, not by the interface, so this
  // run takes ~3x the steps a solver limiting dt at the interface would. PECLET_VOF_ZALESAK_STEPS
  // exposes that (the minimum admissible count here is 629).
  // At the published 1000-step setup the GLOBAL max CFL is 0.314 (corner), above the default face
  // cap of 0.25, while the cells the interface visits stay below it. Only cells at the interface
  // can leave [0,1], so the run is admissible and the global guard is merely a conservative
  // proxy (the limit on the axis sum is measured at the interface only); raise the cap here
  // deliberately rather than shrinking dt, which would break comparability with the published L1
  // values. (Follow-up noted in VOF_PLAN.md: at V2 the solver's dt limiter should measure the CFL
  // over interface-adjacent cells, not the whole domain, or quiescent far-field corners will
  // throttle the step for nothing.)
  cs.adv.cflLimit = 0.5;
  // The axis sum is measured over the interface band; without the wisp tolerance the round-off wake
  // of the disk widens that band until the sum exceeds 1/2 (gate C2).
  cs.adv.wispEps = 1e-8;
  long steps = 1000;
  if (const char* v = std::getenv("PECLET_VOF_ZALESAK_STEPS"); v && std::atol(v) > 0)
    steps = std::atol(v);
  const double T = 1.0, omega = 2.0 * M_PI / T, dt = T / steps;
  vofscene::fillRotation(cs.adv, cs.blk, h, 0.5, 0.5, omega);
  std::printf("  discrete |div| dt/h max = %.3e  (exactly zero expected)\n",
              cs.adv.maxDiscreteDivergence(dt / h));
  for (long s = 0; s < steps; ++s)
    cs.adv.advect(dt, s);
  const auto d1 = cs.adv.diagnostics();

  const double l1 = vofscene::l1Diff(cs.c(), c0, cs.e(), cs.n(), cs.g());
  const double rel = l1 / d0.sumC;
  // `rel` is the metric of THINC-scaling (Xie & Xiao 2021, eq. 27) and of most VoF papers:
  // sum|C - C_ex| / sum|C_ex|. Their published N=100 values: THINC-scaling 1.55e-2,
  // MTHINC 1.61e-2, UMTHINC 2.61e-2, THINC/QQ 3.22e-2.  `perLayer` is the per-2D-cell mean
  // absolute error E1 of Cassinelli et al. (arXiv:1903.11949, eq. 15).
  std::printf("  %ld steps  CFL %.3f   L1(abs) %.4e   L1/V %.4e   E1(per 2D cell) %.4e\n", steps,
              cs.adv.lastCfl(), l1, rel, l1 * h * h / nz);
  std::printf("  drift %.3e   C[%.3e,%.6f]   mixed %ld   wisps %ld\n",
              std::fabs(d1.sumC - d0.sumC) / d0.sumC, d1.minC, d1.maxC, d1.mixed, d1.wisps);
  CHECK(std::fabs(d1.sumC - d0.sumC) / d0.sumC < 1e-12);  // the wisp clip leaks 1.6e-13 (gate C2)
  // published geometric-VoF relative shape errors for this case are ~0.01-0.02; a 10x miss is a bug
  CHECK(rel > 0.002 && rel < 0.2);
}

// ====================================================== gate C2: the interface Courant BAND
// (WO-R2)
//
// The band `maxCourantInterface` limits on is "this cell's colour differs from a neighbour's".
// Written with an exact `!=` it has no wisp tolerance, so the Weymouth-Yue round-off residue the
// interface leaves behind (min C ~ -3.8e-17 on this scene) keeps the whole WAKE inside the band and
// the interface-local limiter creeps back towards the global max — which is the thing it exists to
// avoid. Measured here on the published Zalesak setup, one revolution, `interfaceLocalCfl = true`
// (the setting `IbmSolver` uses; `lastCfl()` is what `vof_last_courant()` reports).
void gateZalesakBand() {
  std::printf("\n=== C2 interface Courant band on Zalesak: the wisp tolerance (WO-R2 item 4b)\n");
  const int nx = 100, nz = 4;
  const double h = 1.0 / nx;
  const long steps = 1300;  // the widened band of wispEps = 0 then stays at S < 1/2
  const double T = 1.0, omega = 2.0 * M_PI / T, dt = T / steps;
  double first[2] = {0, 0}, last[2] = {0, 0}, worst[2] = {0, 0}, drift[2] = {0, 0};
  for (int k = 0; k < 2; ++k) {
    Case cs;
    cs.setup(nx, nx, nz, h);
    vofscene::initZalesak(cs.c(), cs.blk, h, 0.5, 0.75, 0.15, 0.025, 0.85);
    cs.adv.syncGhosts();
    const auto d0 = cs.adv.diagnostics();
    cs.adv.cflLimit = 0.5;            // as in gate C: the corner faces run above the face cap
    cs.adv.interfaceLocalCfl = true;  // the solver's setting
    cs.adv.wispEps = (k == 0) ? 0.0 : 1e-8;
    vofscene::fillRotation(cs.adv, cs.blk, h, 0.5, 0.5, omega);
    for (long t = 0; t < steps; ++t) {
      cs.adv.advect(dt, t);
      const double c = cs.adv.lastCfl();
      if (t == 0)
        first[k] = c;
      last[k] = c;
      worst[k] = std::fmax(worst[k], c);
    }
    const auto d1 = cs.adv.diagnostics();
    drift[k] = std::fabs(d1.sumC - d0.sumC) / d0.sumC;
    std::printf(
        "  wispEps %-6g : band Courant after step 1 %.4f, after %ld %.4f, worst %.4f, "
        "volume drift %.3e\n",
        cs.adv.wispEps, first[k], steps, last[k], worst[k], drift[k]);
  }
  // The a-priori bound on a band that is "mixed cells and their face neighbours": the disk's
  // farthest point sits at r = 0.25 + 0.15 = 0.40 from the rotation centre, the band reaches one
  // cell beyond it and the reduction takes the faces of those cells, i.e. r_max + 1.5 h. That is
  // the number the guarded run must not exceed — and it is what it measures, to the printed digit.
  const double bandBound = omega * (0.40 + 1.5 * h) * dt / h;
  const double diskBound = omega * 0.40 * dt / h;
  std::printf(
      "  a-priori: the disk's own faces reach %.4f (r = 0.40) and the band's outermost "
      "faces %.4f (r = 0.40 + 1.5h)\n",
      diskBound, bandBound);
  std::printf(
      "  the global max (what a whole-domain limiter would report) is %.4f (corner "
      "r = 0.7071)\n",
      omega * 0.5 * M_SQRT2 * dt / h);
  CHECK(worst[1] <= 1.002 * bandBound);  // with the guard the band stays ON the interface
  CHECK(worst[0] > 1.15 * bandBound);    // without it the round-off wake widens the band
  // Neither touches conservation beyond round-off: with the guard off the split advection is exact
  // to the summation floor (3.9e-16 here at every OpenMP thread count); with wispEps = 1e-8 the
  // clipped sub-wisp cells are the only leak, and WHICH cells fall under 1e-8 is decided by
  // round-off, i.e. by the reduction order: measured 2.6e-14 (3 threads) ... 2.0e-13 (1 thread),
  // 1.1e-13 on the 2-thread CI runner. 1e-12 is ~ 300 wisps of 1e-8 over the disk's ~2800 cells
  // and 1000 steps -- still four orders under the wisp size itself.
  CHECK(drift[0] < 1e-13);
  CHECK(drift[1] < 1e-12);
}

// ============================================================================ gate D: LeVeque
struct LeVequeResult {
  double l1vol = 0, rel = 0, drift = 0, divmax = 0, minC = 0, maxC = 0;
  long wisps = 0;
};

LeVequeResult runLeVeque(int nx, long steps, double T) {
  const double h = 1.0 / nx;
  Case cs;
  cs.setup(nx, nx, nx, h);
  vofscene::initSphere(cs.c(), cs.blk, h, 0.35, 0.35, 0.35, 0.15);
  cs.adv.syncGhosts();
  SField c0 = vofscene::copyOf(cs.c(), "lv0");
  const auto d0 = cs.adv.diagnostics();

  const double dt = T / steps;
  LeVequeResult r;
  double worst = 0.0, divmax = 0.0;
  for (long s = 0; s < steps; ++s) {
    const double t = (s + 0.5) * dt;  // midpoint sampling => the reversal is time-symmetric
    vofscene::fillLeVeque(cs.adv, cs.blk, h, std::cos(M_PI * t / T));
    if (s % 25 == 0)
      divmax = std::fmax(divmax, cs.adv.maxDiscreteDivergence(dt / h));
    cs.adv.advect(dt, s);
    if ((s + 1) % (steps / 8) == 0) {
      const auto d = cs.adv.diagnostics();
      worst = std::fmax(worst, std::fabs(d.sumC - d0.sumC) / d0.sumC);
    }
  }
  const auto d1 = cs.adv.diagnostics();
  const double l1 = vofscene::l1Diff(cs.c(), c0, cs.e(), cs.n(), cs.g());
  r.l1vol = l1 * h * h * h;
  r.rel = l1 / d0.sumC;
  r.drift = std::fmax(worst, std::fabs(d1.sumC - d0.sumC) / d0.sumC);
  r.divmax = divmax;
  r.minC = d1.minC;
  r.maxC = d1.maxC;
  r.wisps = d1.wisps;
  return r;
}

void gateLeVeque() {
  std::printf("\n=== D  LeVeque 3D deformation with time reversal (T = 3)\n");
  const double T = 3.0;
  // Step count from a target CFL (max|u| = 2 for this field), so the resolutions are compared at
  // the SAME Courant number. Default 0.24 stays below the default face cap 0.25;
  // PECLET_VOF_LEVEQUE_CFL changes it (above 0.25 the cap refuses the step).
  double cfl = 0.24;
  if (const char* v = std::getenv("PECLET_VOF_LEVEQUE_CFL"); v && std::atof(v) > 0.0)
    cfl = std::atof(v);
  const int res[2] = {32, 64};
  const long nst[2] = {std::lround(T * 2 * res[0] / cfl), std::lround(T * 2 * res[1] / cfl)};
  double err[2];
  for (int k = 0; k < 2; ++k) {
    const LeVequeResult r = runLeVeque(res[k], nst[k], T);
    err[k] = r.l1vol;
    std::printf(
        "  %3d^3  %4ld steps  L1(vol) %.4e  L1/V %.4e  drift %.3e  |div|dt/h %.2e"
        "  C[%.2e,%.6f]  wisps %ld\n",
        res[k], nst[k], r.l1vol, r.rel, r.drift, r.divmax, r.minC, r.maxC, r.wisps);
    CHECK(r.drift < 1e-13);
  }
  std::printf("  L1 shape-error order 32->64: %.2f\n", order(err[0], err[1]));

  if (const char* v = std::getenv("PECLET_VOF_LEVEQUE_128"); v && std::atoi(v) != 0) {
    const LeVequeResult r = runLeVeque(128, std::lround(T * 2 * 128 / cfl), T);
    std::printf(
        "  128^3  3200 steps  L1(vol) %.4e  L1/V %.4e  drift %.3e  |div|dt/h %.2e"
        "  C[%.2e,%.6f]  wisps %ld\n",
        r.l1vol, r.rel, r.drift, r.divmax, r.minC, r.maxC, r.wisps);
    std::printf("  L1 shape-error order 64->128: %.2f\n", order(err[1], r.l1vol));
    CHECK(r.drift < 1e-13);
  } else {
    std::printf("  (128^3 rung skipped; set PECLET_VOF_LEVEQUE_128=1 to run it)\n");
  }
}

// =========================================================================== gate E: CFL guard
void gateCfl() {
  std::printf("\n=== E  CFL guard\n");
  Case cs;
  cs.setup(16, 16, 16, 1.0 / 16);
  vofscene::initSphere(cs.c(), cs.blk, 1.0 / 16, 0.5, 0.5, 0.5, 0.25);
  cs.adv.syncGhosts();
  vofscene::fillUniform(cs.adv, cs.blk, 1.0, 0.0, 0.0);

  // The DEFAULT face cap, pinned here so a future edit cannot silently widen it. The flow is along
  // one axis, so the axis sum equals the face value and its limit 1/2 is not reached (gate H).
  CHECK(cs.adv.cflLimit == 0.25);

  bool threw = false;
  std::string what;
  try {
    cs.adv.advect(0.26 * (1.0 / 16), 0);  // past the default cap -> must abort
  } catch (const std::runtime_error& ex) {
    threw = true;
    what = ex.what();
  }
  std::printf("  CFL = 0.26 (> default limit): %s\n", threw ? what.c_str() : "NO THROW");
  CHECK(threw);
  CHECK(what.find("CFL") != std::string::npos);

  // The cap is inclusive, so exactly 0.25 must RUN — this is the CFL every physics
  // gate above is deliberately run at.
  threw = false;
  try {
    cs.adv.advect(0.25 * (1.0 / 16), 0);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  std::printf("  CFL = 0.25 (at the bound): %s\n", threw ? "THREW (wrong)" : "ran");
  CHECK(!threw);

  // The cap is deliberately raisable: the guard must track it.
  cs.adv.cflLimit = 0.5;
  threw = false;
  try {
    cs.adv.advect(0.49 * (1.0 / 16), 0);  // under the raised cap -> must run
  } catch (const std::runtime_error&) {
    threw = true;
  }
  std::printf("  CFL = 0.49 @ cflLimit 0.5: %s\n", threw ? "THREW (wrong)" : "ran");
  CHECK(!threw);
}

// ========================================================================== gate F: worklist
void gateWorklist() {
  std::printf("\n=== F  worklist compaction is bitwise neutral\n");
  const int nx = 32;
  const double h = 1.0 / nx, T = 3.0, dt = 3.75e-3;
  std::vector<double> out[2];
  long mixed = 0;
  for (int mode = 0; mode < 2; ++mode) {
    Case cs;
    cs.setup(nx, nx, nx, h);
    cs.adv.useWorklist = (mode == 0);
    vofscene::initSphere(cs.c(), cs.blk, h, 0.35, 0.35, 0.35, 0.15);
    cs.adv.syncGhosts();
    for (long s = 0; s < 40; ++s) {
      vofscene::fillLeVeque(cs.adv, cs.blk, h, std::cos(M_PI * (s + 0.5) * dt / T));
      cs.adv.advect(dt, s);
    }
    if (mode == 0)
      mixed = cs.adv.lastMixedCount();
    auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cs.c());
    out[mode].assign(hc.data(), hc.data() + hc.extent(0));
  }
  long diff = 0;
  for (std::size_t i = 0; i < out[0].size(); ++i)
    if (std::memcmp(&out[0][i], &out[1][i], sizeof(double)) != 0)
      ++diff;
  std::printf("  40 LeVeque steps, %ld mixed cells in the last sweep: %ld / %zu cells differ\n",
              mixed, diff, out[0].size());
  CHECK(diff == 0);
}

// ==================================================================== gate G: the dilation trap
void gateDilationTrap() {
  std::printf("\n=== G  the dilation-flag trap (diagnostic: what recomputing it costs)\n");
  const int nx = 32;
  const double h = 1.0 / nx, T = 3.0, dt = 3.75e-3;
  double drift[2];
  for (int mode = 0; mode < 2; ++mode) {
    Case cs;
    cs.setup(nx, nx, nx, h);
    cs.adv.debugRecomputeDilation = (mode == 1);
    vofscene::initSphere(cs.c(), cs.blk, h, 0.35, 0.35, 0.35, 0.15);
    cs.adv.syncGhosts();
    const double v0 = cs.adv.diagnostics().sumC;
    for (long s = 0; s < 200; ++s) {
      vofscene::fillLeVeque(cs.adv, cs.blk, h, std::cos(M_PI * (s + 0.5) * dt / T));
      cs.adv.advect(dt, s);
    }
    drift[mode] = std::fabs(cs.adv.diagnostics().sumC - v0) / v0;
  }
  std::printf(
      "  200 LeVeque steps, 32^3:  frozen flag  %.3e     recomputed per sweep  %.3e"
      "  (%.0fx worse)\n",
      drift[0], drift[1], drift[1] / std::fmax(drift[0], 1e-300));
  CHECK(drift[0] < 1e-13);
  CHECK(drift[1] > 1e3 * drift[0]);  // the trap must be loud here, so it stays documented
}

// ===================================================================== gate H: the axis-sum limit
//
// S(cell) = sum over the axes of max(|a_lo|, |a_hi|). S <= 1/2 in every cell keeps C in [0,1] after
// EVERY sweep (proof: vof/advect_wy.hpp); per face that is 1/4 in 2-D and 1/6 in 3-D. The fields
// below live on a periodic 4^3 block with h = dt = 1, so the face velocities ARE the Courant
// numbers.
constexpr int kHN = 4;

struct TinyField {
  double c[kHN * kHN * kHN];     ///< colour
  double a[3][kHN * kHN * kHN];  ///< Courant number of the + face of each cell
};

int tinyIndex(int x, int y, int z) {
  const auto w = [](int i) { return ((i % kHN) + kHN) % kHN; };
  return w(x) + kHN * (w(y) + kHN * w(z));
}

/// The largest S over all cells.
double tinySum(const TinyField& f) {
  double s = 0.0;
  for (int z = 0; z < kHN; ++z)
    for (int y = 0; y < kHN; ++y)
      for (int x = 0; x < kHN; ++x) {
        const int i = tinyIndex(x, y, z);
        s = std::fmax(
            s, std::fmax(std::fabs(f.a[0][i]), std::fabs(f.a[0][tinyIndex(x - 1, y, z)])) +
                   std::fmax(std::fabs(f.a[1][i]), std::fabs(f.a[1][tinyIndex(x, y - 1, z)])) +
                   std::fmax(std::fabs(f.a[2][i]), std::fabs(f.a[2][tinyIndex(x, y, z - 1)])));
      }
  return s;
}

/// The directed worst case: |a| = A on every face, half-full cell P on top of a full layer. In P
/// the y sweep carries gas out and liquid in, the x sweep brings liquid in through BOTH faces, and
/// only the z sweep takes liquid out; with the order y, x, z (step 5) C = 1/2 + 3 A after the
/// second sweep. `gas` swaps the phases, so that C = 1/2 - 3 A.
TinyField directedField(double A, bool gas) {
  TinyField f;
  for (int z = 0; z < kHN; ++z)
    for (int y = 0; y < kHN; ++y)
      for (int x = 0; x < kHN; ++x) {
        const int i = tinyIndex(x, y, z);
        const double s = ((x + z) % 2 == 0) ? -1.0 : 1.0;
        f.a[0][i] = A * s;
        f.a[1][i] = A;
        f.a[2][i] = -A * s;
        f.c[i] = (y <= 1) != gas ? 1.0 : 0.0;
      }
  // P has inflow on both x faces; its flag must be 0 (liquid case) or 1 (gas case)
  f.c[tinyIndex(1, 1, 1)] = gas ? 0.5 + 1e-12 : 0.5;
  return f;
}

/// Add a random discrete curl (exactly divergence-free) of size `amp` and a random colour change of
/// size `amp`, then scale the velocities to max S = `sum`.
void perturbField(TinyField& f, double amp, double sum, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> un(-1.0, 1.0);
  double psi[3][kHN * kHN * kHN];
  for (auto& p : psi)
    for (double& v : p)
      v = amp * un(rng);
  const double mean[3] = {amp * un(rng), amp * un(rng), amp * un(rng)};
  for (int z = 0; z < kHN; ++z)
    for (int y = 0; y < kHN; ++y)
      for (int x = 0; x < kHN; ++x) {
        const int i = tinyIndex(x, y, z);
        const int xm = tinyIndex(x - 1, y, z), ym = tinyIndex(x, y - 1, z),
                  zm = tinyIndex(x, y, z - 1);
        f.a[0][i] += (psi[2][i] - psi[2][ym]) - (psi[1][i] - psi[1][zm]) + mean[0];
        f.a[1][i] += (psi[0][i] - psi[0][zm]) - (psi[2][i] - psi[2][xm]) + mean[1];
        f.a[2][i] += (psi[1][i] - psi[1][xm]) - (psi[0][i] - psi[0][ym]) + mean[2];
        f.c[i] = std::fmin(1.0, std::fmax(0.0, f.c[i] + amp * un(rng)));
      }
  const double scale = sum / tinySum(f);
  for (auto& a : f.a)
    for (double& v : a)
      v *= scale;
}

/// Put `f` on the block of `cs`, ghosts included.
void loadField(Case& cs, const TinyField& f) {
  const SField dst[4] = {cs.adv.colour(), cs.adv.faceU(), cs.adv.faceV(), cs.adv.faceW()};
  const double* src[4] = {f.c, f.a[0], f.a[1], f.a[2]};
  const I3 e = cs.e();
  const int g = cs.g();
  for (int q = 0; q < 4; ++q) {
    auto h = Kokkos::create_mirror_view(dst[q]);
    for (int z = 0; z < e.z; ++z)
      for (int y = 0; y < e.y; ++y)
        for (int x = 0; x < e.x; ++x)
          h(peclet::flow::L3(x, y, z, e)) = src[q][tinyIndex(x - g, y - g, z - g)];
    Kokkos::deep_copy(dst[q], h);
  }
}

/// The largest excursion of C out of [0,1] after ANY of the three sweeps. Drives the sweeps the way
/// `advect()` does, without its Courant check, so that a field above the limit can be measured.
double sweepExcursion(Case& cs, long step) {
  WyAdvector& w = cs.adv;
  double worst = 0.0;
  w.freezeDilationFlag();
  for (int s = 0; s < 3; ++s) {
    const int d = peclet::flow::vof::kWySweepPerm[step % 6][s];
    w.reconstruct();
    w.computeFluxes(d, 1.0);
    w.applySweep(d, 1.0);
    w.exchange(w.colour());
    const auto dg = w.diagnostics();
    worst = std::fmax(worst, std::fmax(dg.maxC - 1.0, -dg.minC));
  }
  return worst;
}

/// The message `advect(1, step)` throws, or an empty string when the step runs.
std::string refusal(Case& cs, long step) {
  try {
    cs.adv.advect(1.0, step);
  } catch (const std::runtime_error& ex) {
    return ex.what();
  }
  return {};
}

/// Worst excursion after any sweep over `n` perturbed directed fields at max S = `sum`, each in a
/// random sweep order; the perturbation runs from 1e-5 (near the worst case) to 3 (random).
double searchExcursion(Case& cs, double sum, int n, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> un(0.0, 1.0);
  double worst = 0.0;
  for (int k = 0; k < n; ++k) {
    TinyField f = directedField(1.0 / 6.0, un(rng) < 0.5);
    perturbField(f, std::pow(10.0, -5.0 + 5.5 * un(rng)), sum, rng);
    loadField(cs, f);
    worst = std::fmax(worst, sweepExcursion(cs, un(rng) < 0.5 ? 5 : static_cast<long>(rng() % 6)));
  }
  return worst;
}

void gateAxisSum() {
  std::printf("\n=== H  the axis-sum limit S <= 1/2\n");
  constexpr double kRound = 1e-12;  // round-off of the plane volumes: 4e-13 was measured
  Case cs;
  cs.setup(kHN, kHN, kHN, 1.0);
  for (int mode = 0; mode < 2; ++mode) {  // both ways of measuring the face Courant number
    cs.adv.interfaceLocalCfl = (mode == 1);
    // every face at the default cap 0.25, S = 0.75: refused, before anything moves
    loadField(cs, directedField(0.25, false));
    SField before = vofscene::copyOf(cs.c(), "h_before");
    const std::string msg = refusal(cs, 5);
    std::printf("  |a| = 0.25 on every face, band-local %d: %s\n", mode,
                msg.empty() ? "NO THROW" : msg.c_str());
    CHECK(msg.find("Weymouth-Yue boundedness cap") != std::string::npos);
    CHECK(msg.find("axis sum") != std::string::npos);
    CHECK(msg.find("= 0.75 ") != std::string::npos);
    CHECK(msg.find("at most 0.666667") != std::string::npos);  // dt = 1 -> 0.5 / 0.75
    CHECK(vofscene::lInfDiff(cs.c(), before, cs.e(), cs.n(), cs.g()) == 0.0);
    cs.adv.cflLimit = 0.45;  // raising the face cap does not lift the limit on the sum
    CHECK(!refusal(cs, 5).empty());
    cs.adv.cflLimit = 0.25;
    // just below 1/2 the same field runs, in every sweep order
    for (long step = 0; step < 6; ++step)
      for (const bool gas : {false, true}) {
        loadField(cs, directedField((0.5 - 1e-12) / 3.0, gas));
        CHECK(refusal(cs, step).empty());
        const auto d = cs.adv.diagnostics();
        CHECK(d.minC >= -kRound && d.maxC <= 1.0 + kRound);
      }
    // no interface, no limit: a uniform colour runs at any axis sum the face cap admits
    TinyField full = directedField(0.25, false);
    for (double& c : full.c)
      c = 1.0;
    loadField(cs, full);
    CHECK(refusal(cs, 0).empty());
  }

  // What the limit prevents: the refused field reaches C = 1/2 + 3 A = 1.25 (-0.25 mirrored).
  double above[2], at[2];
  for (int gas = 0; gas < 2; ++gas) {
    loadField(cs, directedField(0.25, gas != 0));
    above[gas] = sweepExcursion(cs, 5);
    loadField(cs, directedField(1.0 / 6.0, gas != 0));
    at[gas] = sweepExcursion(cs, 5);
  }
  std::printf(
      "  directed field, C out of [0,1] after a sweep: S = 0.75 %.6f / %.6f, S = 0.5 %.1e / %.1e\n",
      above[0], above[1], at[0], at[1]);
  CHECK(std::fabs(above[0] - 0.25) < 1e-9 && std::fabs(above[1] - 0.25) < 1e-9);
  CHECK(at[0] < kRound && at[1] < kRound);

  // The search around it. The run at S = 0.52 shows that the search can find a violation.
  const double in = searchExcursion(cs, 0.5, 1500, 7u), out = searchExcursion(cs, 0.52, 300, 7u);
  std::printf("  search, worst excursion: S = 0.5 %.2e (1500 fields), S = 0.52 %.2e (300 fields)\n",
              in, out);
  CHECK(in < kRound);
  CHECK(out > 1e-2);
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    std::printf("VoF rung V1 (WO-E) - Weymouth-Yue split advection, backend: %s\n",
                peclet::flow::SExec::name());
    gateSlab();
    gateSphere();
    gateZalesak();
    gateZalesakBand();
    gateLeVeque();
    gateCfl();
    gateWorklist();
    gateDilationTrap();
    gateAxisSum();
    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
                failures == 1 ? "" : "s");
  }
  Kokkos::finalize();
  return failures ? 1 : 0;
}
