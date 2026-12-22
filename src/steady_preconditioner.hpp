/// @file
/// @brief flow — the lower block-triangular preconditioner of a steady region solve (study A7,
/// route C, Amendments T.3 and T.3a): M = [Â 0; B -Ŝ], applied to a compact vector v of K's rows,
///   1. z_u = Â^-1 v_u: one V-cycle per velocity component of its own VelocityMG on the
///      Solver's cut-cell stencil, diagonal shifted to kappa_pc ~ 2e6, the region pinned;
///   2. q = v_p - B z_u (divergOpen on the unknown pressure rows);
///   3. z_p = q / D_s + Lambda_k(q): D_s = diag(-B diag(A)^-1 Bt), Lambda_k the CutcellMG on the
///      network weights ("darcy": probed, T.3a; "simple": tau = 1, the probe skipped): k = 1 one
///      symmetric V-cycle, k >= 2 exactly k FCG iterations from 0 (set_schur_cycles, T.3a.3 (d));
///      with pocket deflation (set_schur_deflation(theta > 0), Amendment T.3b) Lambda_k is the
///      deflated FCG of steady_deflation.hpp around the same V-cycle (theta = 0: as above);
///   4. the gauge projection z_p[i] -= z_p[gauge(component(i))].
///
/// Velocity block. K's viscous rows carry no rho/dt; the preconditioner keeps its own diagonal
/// AC_pc = AC + (delta_pc - rho/dt) rscale on unpinned faces, delta_pc = 2e-6 mu sum_a w_a, and
/// ALIASES the off-diagonals AW...AT (VelocityMG::bindFineStencil). Coarse levels: the staircase
/// on theta * u_R with pin = solver pin OR not unknown, the clean-fluid exclude, (mu, delta_pc),
/// as flow_ibm_core.hpp's momentum solve builds it. Depth L_v = clamp(1 + ceil(log2(2 max_R
/// sdf / 8h)), 3, 5): the coarsest pore spans <= 8 cells, smoothed by the 8 bottom sweeps.
///
/// Schur block (T.3a.2-3; A_ff = AC_f - (rho/dt) s_f is K's diagonal, s_f = rscale_f). Probe:
/// t_a = A_pc,a^-1 s_a by the velocity block's own VelocityMG (<= 30 V-cycles to 1e-3, once per
/// region and component). CutcellMG face weights (times the metric w_a):
///   omega_f = uk_f open_f max(t_f, s_f / A_ff)   ("darcy"),   uk_f open_f s_f / A_ff   ("simple");
/// D_s,c = sum_a w_a sum_{f in {lo_a(c), hi_a(c)}} uk_f open_f s_f / A_ff. FP64 V-cycles, flow's
/// derived depth, the default bottom.
///
/// Built once per region (collective; an arm change rebuilds the weights); apply() allocates
/// nothing. The views it aliases are the Solver's: rebuild after any change of geometry,
/// properties, dt or partition.
#ifndef PECLET_FLOW_STEADY_PRECONDITIONER_HPP
#define PECLET_FLOW_STEADY_PRECONDITIONER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <Kokkos_Core.hpp>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "flow_ibm.hpp"
#include "steady_deflation.hpp"
#include "steady_region.hpp"

namespace peclet::flow::steady {

// The Schur complement approximation (set_schur_approximation, T.3a.6): "darcy" = D_s^-1 + the
// V-cycle on the probed weights; "simple" = the same with tau = 1 (the probe skipped, the ablation).
enum class SchurApproximation { darcy, simple };

// The Schur inverse's FCG iterations k (set_schur_cycles): 1 = one V-cycle, at most 16 (T.3a.6).
constexpr int kSchurCyclesMax = 16;

// The arm, k and the pocket-deflation threshold theta (0 = off, T.3b) of the Schur block. The
// defaults are SteadyStokes' (study A7 T.3b.7: theta = 0.1, k* = 8, the only admissible k of the
// ladder); kSchurPlain is k = 1 without deflation (the test views' starting point).
struct SchurOptions {
  SchurApproximation arm = SchurApproximation::darcy;
  int cycles = 8;
  double deflation = 0.1;
};
inline constexpr SchurOptions kSchurPlain{SchurApproximation::darcy, 1, 0.0};

// The probe solve (T.3a.3 (a)): VelocityMG V-cycles and the max|r|/max|b| stop.
constexpr int kProbeCycles = 30;
constexpr double kProbeTolerance = 1e-3;

// kappa_pc = delta_pc / (mu sum_a w_a) of the velocity block's diagonal shift (T.3).
constexpr double kVelocityShift = 2e-6;

using IndexConst = Kokkos::View<const long*, CCMem>;

namespace detail {

// f = 0, then f(idx(k)) = v(k) for k in [lo, hi) (one compact segment into a padded field).
inline void scatterSegment(CCConst v, const IndexConst& idx, long lo, long hi, CCField f) {
  Kokkos::deep_copy(f, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_scatter", Kokkos::RangePolicy<CCExec>(lo, hi),
      KOKKOS_LAMBDA(long k) { f(idx(k)) = v(k); });
}

// z(k) = f(idx(k)) for k in [lo, hi).
inline void gatherSegment(CCConst f, const IndexConst& idx, long lo, long hi, CCField z) {
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_gather", Kokkos::RangePolicy<CCExec>(lo, hi),
      KOKKOS_LAMBDA(long k) { z(k) = f(idx(k)); });
}

struct VelocityInput {
  FPC AC;
  CCConst rscale, mask, uk;
  double shift = 0.0;  // delta_pc - rho/dt
};

// ac = AC + (delta_pc - rho/dt) rscale on the unpinned faces, AC elsewhere; pin = solver pin OR
// not an unknown face (every padded entry; uk and mask carry valid ghosts).
inline void velocityDiagonal(FPV ac, CCField pin, const VelocityInput& in) {
  const FPC AC = in.AC;
  const CCConst rs = in.rscale, mask = in.mask, uk = in.uk;
  const double shift = in.shift;
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_diagonal", Kokkos::RangePolicy<CCExec>(0, (long)ac.extent(0)),
      KOKKOS_LAMBDA(long i) {
        const bool pinned = mask(i) > 0.5;
        ac(i) = pinned ? AC(i) : (MReal)((double)AC(i) + shift * rs(i));
        pin(i) = (pinned || !(uk(i) > 0.5)) ? 1.0 : 0.0;
      });
}

// theta *= uk (held faces classify as solid on the coarse levels).
inline void maskTheta(CCField theta, CCConst uk) {
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_theta", Kokkos::RangePolicy<CCExec>(0, (long)theta.extent(0)),
      KOKKOS_LAMBDA(long i) { theta(i) *= uk(i); });
}

// rhs = uk rscale on every padded entry (0 on held and pinned faces): the probe's s_a.
inline void probeRhs(CCField rhs, CCConst uk, CCConst rscale) {
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_probe_rhs", Kokkos::RangePolicy<CCExec>(0, (long)rhs.extent(0)),
      KOKKOS_LAMBDA(long i) { rhs(i) = uk(i) > 0.5 ? rscale(i) : 0.0; });
}

struct SchurFaceInput {
  CCConst open, uk, rscale;  // axis a's openness, unknown faces, row scale s_f
  FPC AC;                    // axis a's momentum diagonal (A_ff = AC - (rho/dt) s_f)
  CCConst t;                 // the probe t_a; empty: tau = 1 (D_s's terms, arm "simple")
  double rhoDt = 0.0;        // rho/dt, internal
};

// The Schur face weights of axis a on the inner cells (T.3a.3 (b)), 0 elsewhere:
// uk open max(t, s/A_ff) with the probe, uk open s/A_ff without it.
inline void schurFaceWeights(const BlockIndex& b, const SchurFaceInput& in, CCField wf) {
  const CCConst open = in.open, uk = in.uk, rs = in.rscale, t = in.t;
  const FPC AC = in.AC;
  const double rhoDt = in.rhoDt;
  const bool probed = t.extent(0) != 0;
  Kokkos::deep_copy(wf, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_schur_weights", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n) {
        const long i = b.padded(n);
        if (!(uk(i) > 0.5))
          return;
        const double simple = rs(i) / ((double)AC(i) - rhoDt * rs(i));
        wf(i) = open(i) * (probed && t(i) > simple ? t(i) : simple);
      });
}

// dl(k) += w (ws(i) + ws(i + stride)), i = pidx(k) (the p segment of the region index): the two
// a-faces of compact p entry k.
inline void addFacePair(CCConst ws, const IndexConst& pidx, long stride, double w, CCField dl) {
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_ds", Kokkos::RangePolicy<CCExec>(0, (long)dl.extent(0)),
      KOKKOS_LAMBDA(long k) {
        const long i = pidx(k);
        dl(k) += w * (ws(i) + ws(i + stride));
      });
}

// max sdf over the inner cells with pm > 0.5 (0 when there is none); this rank only.
inline double maxSdf(const BlockIndex& b, CCConst sdf, CCConst pm) {
  double smax = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::steady_pc_sdfmax", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n, double& m) {
        const long i = b.padded(n);
        if (pm(i) > 0.5 && sdf(i) > m)
          m = sdf(i);
      },
      Kokkos::Max<double>(smax));
  return smax;
}

}  // namespace detail

// The Schur block's set-up record and test view (T.3a.6, _SteadyRegion.schur_weights).
struct ProbeInfo {
  std::array<int, 3> cycles{0, 0, 0};          // V-cycles of each component's probe solve
  std::array<double, 3> residual{0.0, 0.0, 0.0};  // its max|r|/max|b| at exit (-1: skipped)
};

struct SchurWeights {
  std::array<CCField, 3> t, omega;  // padded: the probe t_a (empty for "simple"), omega_a (inner)
  CCField ds;                       // compact p entry -> D_s
};

template <class Grid>
class SteadyPreconditioner {
 public:
  // aliasStencils = false copies the fine stencil (setFineStencil) instead of aliasing it: the
  // G-T3.8 reference; results are bitwise equal.
  SteadyPreconditioner(Solver<Grid>& solver, const SteadyRegion<Grid>& region,
                       bool aliasStencils = true, SchurOptions schur = {});

  // A changed arm rebuilds the Schur weights (collective).
  void setSchur(SchurApproximation a);
  SchurApproximation schur() const { return schur_; }
  // k FCG iterations of the Schur inverse (1 <= k <= 16; k >= 2 allocates its scratch once).
  void setCycles(int k);
  int cycles() const { return cycles_; }
  // Pocket deflation at threshold theta (T.3b; 0 = off; a change rebuilds it, collective). When
  // the build throws (a pocket group above the cap) the previous theta and deflation stay in use.
  void setDeflation(double theta);
  double deflation() const { return theta_; }
  // The deflation's set-up record and breakdowns (zeros when off).
  DeflationInfo deflationInfo() const { return defl_ ? defl_->info() : DeflationInfo{}; }
  // The deflation itself (test views); null when off.
  const PocketDeflation* pocketDeflation() const { return defl_.get(); }
  // FCG iterations the Schur inverse ran since the build (k >= 2 only).
  long schurInnerIterations() const { return innerIts_; }
  int velocityLevels() const { return levels_; }
  double velocityShift() const { return shift_; }
  const ProbeInfo& probeInfo() const { return probe_; }
  // The current arm's t_a and omega_a recomputed exactly as the build computes them, and D_s.
  SchurWeights schurWeights();

  // z = M^-1 v on compact vectors (K's row space in, unknowns out; internal units, unscaled).
  void apply(CCConst v, CCField z);
  // z = Â_a^-1 v on component a's entries (one V-cycle; other entries of z untouched).
  void velocityVcycle(int a, CCConst v, CCField z);

  // (public for nvcc extended lambdas) the set-up and the two pressure steps.
  void buildVelocity(int a, bool alias);
  void buildSchur();
  void setupSchurMg();
  void buildDiagonal();
  void buildSchurWeights();
  void probe(int a);
  void faceWeights(int a, CCField wf);
  void buildGauges();
  void schurBlock(CCConst v, CCField z);
  void schurInverse(CCField px, CCField pr);
  void buildDeflation(double theta);
  void allocateScratch();
  void deflatedInverse(CCField px, CCField pr);
  void compactVcycle(CCConst r, CCField v);
  void gaugeProjection(CCField z);

 private:

  Solver<Grid>& s_;
  const SteadyRegion<Grid>& r_;
  SchurApproximation schur_ = SchurApproximation::darcy;
  int levels_ = 3;
  double shift_ = 0.0;  // delta_pc
  std::array<VelocityMG, 3> vmg_;
  std::array<FPV, 3> acpc_;
  CCField rhs_, x_;              // padded velocity work fields (shared by the components)
  std::array<CCField, 3> zu_;    // padded z_u for B z_u
  CCField div_;                  // padded B z_u
  CutcellMG pmg_;
  std::array<CCField, 3> wf_;    // padded omega_a (ghost filled): the CutcellMG's weights / w_a
  CCField prhs_, px_;            // the Schur inverse's g = 1 fields
  int cycles_ = 1;
  std::array<CCField, 5> fcg_;   // k >= 2: solveFCG's r, p, z, zp, Ap (g = 1)
  long innerIts_ = 0;
  double theta_ = 0.0;  // pocket deflation (T.3b); 0 = off
  std::unique_ptr<PocketDeflation> defl_;
  CCField qc_, xc_;              // theta > 0: compact p input and output of Lambda_k
  IndexView p1_;                 // compact p entry -> g = 1 index
  CCField ds_;                   // compact p entry -> D_s
  ProbeInfo probe_;
  IndexView gaugeSlot_;          // component -> its gauge's compact entry here, -1 elsewhere
  CCField gauge_;                // component -> its gauge's z_p (global)
  std::vector<double> gaugeHost_;
};

template <class Grid>
SteadyPreconditioner<Grid>::SteadyPreconditioner(Solver<Grid>& solver,
                                                 const SteadyRegion<Grid>& region,
                                                 bool aliasStencils, SchurOptions schur)
    : s_(solver), r_(region), schur_(schur.arm) {
  checkDeflation(schur.deflation);
  const auto& acc = r_.access();
  const auto& u = acc.units;
  shift_ = kVelocityShift * acc.mu * (u.w[0] + u.w[1] + u.w[2]);
  // L_v from the largest SDF over the region's unknown pressure cells (global).
  double smax = detail::maxSdf(r_.block(), acc.sdf, r_.unknownCells());
#ifdef PECLET_FLOW_MPI
  if (acc.comm != MPI_COMM_NULL)
    MPI_Allreduce(MPI_IN_PLACE, &smax, 1, MPI_DOUBLE, MPI_MAX, acc.comm);
#endif
  const double q = 2.0 * smax / 8.0;
  const int lv = q > 1.0 ? 1 + (int)std::ceil(std::log2(q)) : 1;
  levels_ = std::clamp(lv, 3, 5);
  const long n = (long)acc.e.x * acc.e.y * acc.e.z;
  rhs_ = CCField("steady_pc_rhs", n);
  x_ = CCField("steady_pc_x", n);
  for (int a = 0; a < 3; ++a) {
    zu_[a] = CCField("steady_pc_zu", n);
    buildVelocity(a, aliasStencils);
  }
  div_ = CCField("steady_pc_div", n);
  buildSchur();
  if (schur.deflation > 0.0)
    buildDeflation(schur.deflation);
  setCycles(schur.cycles);
  buildGauges();
}

template <class Grid>
void SteadyPreconditioner<Grid>::buildVelocity(int a, bool alias) {
  const auto& acc = r_.access();
  const auto& u = acc.units;
  const auto& m = acc.mom[a];
  const long n = (long)acc.e.x * acc.e.y * acc.e.z;
  VelocityMG& mg = vmg_[a];
  mg.setMetric(u.w, u.hp);
#ifdef PECLET_FLOW_MPI
  if (acc.decomposition)
    mg.initMpi(*acc.decomposition, levels_, acc.comm);
  else
#endif
    mg.init(acc.cells[0], acc.cells[1], acc.cells[2], levels_);
  acpc_[a] = FPV(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_pc_ac"), n);
  CCField pin("steady_pc_pin", n), theta("steady_pc_theta", n), clean("steady_pc_clean", n);
  detail::velocityDiagonal(acpc_[a], pin,
                           detail::VelocityInput{m.AC, m.rscale, m.mask, r_.unknownFaces(a),
                                                 shift_ - acc.rho / acc.dt});
  if (alias)
    mg.bindFineStencil({FPC(acpc_[a]), m.AW, m.AE, m.AS, m.AN, m.AB, m.AT});
  else
    mg.setFineStencil(FPC(acpc_[a]), m.AW, m.AE, m.AS, m.AN, m.AB, m.AT);
  const Off3 off = Grid::offset(a);
  ibmVolfrac(theta, acc.sdf, acc.e, off, u.aniso, u.hp[0], u.hp[1], u.hp[2], u.w[0], u.w[1],
             u.w[2]);
  detail::maskTheta(theta, r_.unknownFaces(a));
  ibmCleanFluidMask(clean, acc.sdf, acc.e, off);
  mg.setStaircase(CCConst(theta), CCConst(pin), CCConst(clean), acc.mu, shift_, 0.5);
}

template <class Grid>
void SteadyPreconditioner<Grid>::buildSchur() {
  setupSchurMg();
  buildDiagonal();
  buildSchurWeights();
}

template <class Grid>
void SteadyPreconditioner<Grid>::setSchur(SchurApproximation a) {
  if (a == schur_)
    return;
  schur_ = a;
  buildSchurWeights();
  if (theta_ > 0.0)
    buildDeflation(theta_);  // A_c and L_P follow omega
}

template <class Grid>
void SteadyPreconditioner<Grid>::setCycles(int k) {
  if (k < 1 || k > kSchurCyclesMax)
    throw std::invalid_argument("SteadyStokes.set_schur_cycles: k must be in [1, 16]");
  cycles_ = k;
  allocateScratch();
}

// T-3g's g = 1 FCG scratch, allocated once for k >= 2 without deflation.
template <class Grid>
void SteadyPreconditioner<Grid>::allocateScratch() {
  if (cycles_ < 2 || theta_ > 0.0 || fcg_[0].extent(0) != 0)
    return;
  for (CCField& f : fcg_)
    f = CCField("steady_pc_fcg", (long)prhs_.extent(0));
}

template <class Grid>
void SteadyPreconditioner<Grid>::setDeflation(double theta) {
  checkDeflation(theta);
  if (theta == theta_)
    return;
  if (theta > 0.0) {
    buildDeflation(theta);
  } else {
    defl_.reset();
    theta_ = 0.0;
  }
  allocateScratch();
}

// The pockets of T.3b.3 (a): w^S per axis (buildDiagonal's kernel), ghost filled, with D_s and
// the kept omega fields. theta_ and defl_ change only once the new deflation stands.
template <class Grid>
void SteadyPreconditioner<Grid>::buildDeflation(double theta) {
  const auto& acc = r_.access();
  const auto& off = r_.offsets();
  const long n = (long)acc.e.x * acc.e.y * acc.e.z;
  const std::array<CCConst, 3> open{acc.ox, acc.oy, acc.oz};
  DeflationInput in;
  in.blk = r_.block();
  in.pm = r_.unknownCells();
  in.open = open;
  std::array<CCField, 3> ws;
  for (int a = 0; a < 3; ++a) {
    const auto& m = acc.mom[a];
    ws[a] = CCField("steady_pc_defl_ws", n);
    detail::schurFaceWeights(
        r_.block(), {open[a], r_.unknownFaces(a), m.rscale, m.AC, CCConst(), acc.rho / acc.dt},
        ws[a]);
    s_.fillGhosts(ws[a]);
    in.uk[a] = r_.unknownFaces(a);
    in.ws[a] = ws[a];
    in.wf[a] = wf_[a];
    in.w[a] = acc.units.w[a];
  }
  in.ds = ds_;
  in.sdf = acc.sdf;
  in.pidx = Kokkos::subview(r_.index(), std::make_pair(off[3], off[4]));
  in.theta = theta;
#ifdef PECLET_FLOW_MPI
  in.comm = acc.comm;
#endif
  auto built = std::make_unique<PocketDeflation>(in, [this](CCField f) { s_.fillGhosts(f); });
  if (qc_.extent(0) == 0) {
    qc_ = CCField("steady_pc_defl_q", off[4] - off[3]);
    xc_ = CCField("steady_pc_defl_x", off[4] - off[3]);
  }
  defl_ = std::move(built);
  theta_ = theta;
}

// The CutcellMG (metric, derived depth, FP64 V-cycles), its g = 1 fields and the compact p
// entries' g = 1 index.
template <class Grid>
void SteadyPreconditioner<Grid>::setupSchurMg() {
  const auto& acc = r_.access();
  pmg_.setMetric(acc.units.hp);
#ifdef PECLET_FLOW_MPI
  if (acc.decomposition)
    pmg_.initMpi(acc.globalCells[0], acc.globalCells[1], acc.globalCells[2], 0, acc.comm,
                 acc.decomposition.get());
  else
#endif
    pmg_.init(acc.cells[0], acc.cells[1], acc.cells[2], 0);
  pmg_.setVcyclePrecision(CutcellMG::kVcycleFp64);
  const C3 e1{acc.cells[0] + 2, acc.cells[1] + 2, acc.cells[2] + 2};
  const long n1 = (long)e1.x * e1.y * e1.z;
  prhs_ = CCField("steady_pc_prhs", n1);
  px_ = CCField("steady_pc_px", n1);
  const auto& off = r_.offsets();
  const long o3 = off[3], np = off[4] - off[3];
  p1_ = IndexView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_pc_p1"), np);
  const IndexConst idx = r_.index();
  const IndexView p1 = p1_;
  const C3 e = acc.e;
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_pentries", Kokkos::RangePolicy<CCExec>(0, np),
      KOKKOS_LAMBDA(long k) {
        const long i = idx(o3 + k);
        const long x = i % e.x, y = (i / e.x) % e.y, z = i / ((long)e.x * e.y);
        p1(k) = (x - 1) + (y - 1) * e1.x + (z - 1) * (long)e1.x * e1.y;
      });
}

// D_s = diag(-S_simple) on the compact p entries (T.3a.3 (c)): the tau = 1 face weights, ghost
// filled, summed over each entry's two faces per axis with the metric w_a.
template <class Grid>
void SteadyPreconditioner<Grid>::buildDiagonal() {
  const auto& acc = r_.access();
  const auto& off = r_.offsets();
  const long np = off[4] - off[3];
  const long st[3] = {1, (long)acc.e.x, (long)acc.e.x * acc.e.y};
  const IndexConst pidx = Kokkos::subview(r_.index(), std::make_pair(off[3], off[4]));
  ds_ = CCField("steady_pc_ds", np);
  CCField ws("steady_pc_ws", (long)acc.e.x * acc.e.y * acc.e.z);
  const std::array<CCConst, 3> open{acc.ox, acc.oy, acc.oz};
  for (int a = 0; a < 3; ++a) {
    const auto& m = acc.mom[a];
    detail::schurFaceWeights(
        r_.block(), {open[a], r_.unknownFaces(a), m.rscale, m.AC, CCConst(), acc.rho / acc.dt}, ws);
    s_.fillGhosts(ws);
    detail::addFacePair(CCConst(ws), pidx, st[a], acc.units.w[a], ds_);
  }
}

// t_a = A_pc,a^-1 s_a in x_ (T.3a.3 (a)): the velocity block's own instance, from x = 0.
template <class Grid>
void SteadyPreconditioner<Grid>::probe(int a) {
  const auto& acc = r_.access();
  detail::probeRhs(rhs_, r_.unknownFaces(a), acc.mom[a].rscale);
  Kokkos::deep_copy(x_, 0.0);
#ifdef PECLET_FLOW_MPI
  const VelocityMG::Comm comm = acc.comm;
#else
  const VelocityMG::Comm comm = VelocityMG::nullComm();
#endif
  probe_.cycles[a] =
      vmg_[a].solve(CCConst(rhs_), x_, kProbeCycles, 2, 2, 8, 0.0, comm, kProbeTolerance);
  probe_.residual[a] = vmg_[a].lastResidualRatio();
}

// Axis a's CutcellMG face weights of the current arm into wf (inner cells; the probe first).
template <class Grid>
void SteadyPreconditioner<Grid>::faceWeights(int a, CCField wf) {
  const auto& acc = r_.access();
  const auto& m = acc.mom[a];
  const bool darcy = schur_ == SchurApproximation::darcy;
  if (darcy)
    probe(a);
  const std::array<CCConst, 3> open{acc.ox, acc.oy, acc.oz};
  detail::schurFaceWeights(r_.block(),
                           {open[a], r_.unknownFaces(a), m.rscale, m.AC,
                            darcy ? CCConst(x_) : CCConst(), acc.rho / acc.dt},
                           wf);
}

// The weights of every axis, ghost filled and shifted to g = 1, handed to the CutcellMG.
template <class Grid>
void SteadyPreconditioner<Grid>::buildSchurWeights() {
  const auto& acc = r_.access();
  const auto& u = acc.units;
  const long n = (long)acc.e.x * acc.e.y * acc.e.z;
  const C3 e1{acc.cells[0] + 2, acc.cells[1] + 2, acc.cells[2] + 2};
  const long n1 = (long)e1.x * e1.y * e1.z;
  std::array<CCField, 3> w1;
  if (schur_ != SchurApproximation::darcy)
    probe_ = ProbeInfo{{0, 0, 0}, {-1.0, -1.0, -1.0}};  // the probe skipped
  for (int a = 0; a < 3; ++a) {
    if (wf_[a].extent(0) == 0)
      wf_[a] = CCField("steady_pc_wf", n);
    faceWeights(a, wf_[a]);
    s_.fillGhosts(wf_[a]);
    w1[a] = CCField("steady_pc_w1", n1);
    s_.copyBlockShifted(w1[a], e1, CCConst(wf_[a]), acc.e, acc.ghost - 1);
  }
  pmg_.setOpenness(CCConst(w1[0]), CCConst(w1[1]), CCConst(w1[2]), u.w[0], u.w[1], u.w[2]);
}

template <class Grid>
SchurWeights SteadyPreconditioner<Grid>::schurWeights() {
  const auto& acc = r_.access();
  const long n = (long)acc.e.x * acc.e.y * acc.e.z;
  SchurWeights out;
  for (int a = 0; a < 3; ++a) {
    out.omega[a] = CCField("steady_pc_omega", n);
    faceWeights(a, out.omega[a]);
    if (schur_ == SchurApproximation::darcy) {
      out.t[a] = CCField("steady_pc_t", n);
      Kokkos::deep_copy(out.t[a], x_);
    }
  }
  out.ds = CCField("steady_pc_ds_copy", (long)ds_.extent(0));
  Kokkos::deep_copy(out.ds, ds_);
  return out;
}

template <class Grid>
void SteadyPreconditioner<Grid>::buildGauges() {
  const int nc = r_.numComponents();
  gaugeSlot_ = IndexView("steady_pc_gauge_slot", nc);
  gauge_ = CCField("steady_pc_gauge", nc);
  gaugeHost_.assign((std::size_t)nc, 0.0);
  Kokkos::deep_copy(gaugeSlot_, -1L);
  const auto& off = r_.offsets();
  const IndexConst idx = r_.index();
  const IndexView slot = gaugeSlot_;
  const CCConst pm = r_.unknownCells();
  const Kokkos::View<const int*, CCMem> seg = r_.segments();
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_gauges", Kokkos::RangePolicy<CCExec>(off[3], off[4]),
      KOKKOS_LAMBDA(long k) {
        if (pm(idx(k)) > 1.5)
          slot(seg(k)) = k;  // one gauge per component
      });
}

template <class Grid>
void SteadyPreconditioner<Grid>::velocityVcycle(int a, CCConst v, CCField z) {
  const auto& off = r_.offsets();
  const IndexConst idx = r_.index();
  detail::scatterSegment(v, idx, off[a], off[a + 1], rhs_);
  Kokkos::deep_copy(x_, 0.0);
#ifdef PECLET_FLOW_MPI
  const VelocityMG::Comm comm = r_.access().comm;
#else
  const VelocityMG::Comm comm = VelocityMG::nullComm();
#endif
  vmg_[a].solve(CCConst(rhs_), x_, 1, 2, 2, 8, 0.0, comm, 0.0);
  detail::gatherSegment(CCConst(x_), idx, off[a], off[a + 1], z);
}

template <class Grid>
void SteadyPreconditioner<Grid>::schurBlock(CCConst v, CCField z) {
  const auto& acc = r_.access();
  const auto& off = r_.offsets();
  const IndexConst idx = r_.index();
  // B z_u on the unknown faces' values (0 on the held ones), the step's own ghost fill.
  for (int a = 0; a < 3; ++a) {
    detail::scatterSegment(CCConst(z), idx, off[a], off[a + 1], zu_[a]);
    s_.fillVelGhostsTo(zu_[a], a, 0);
  }
  divergOpen(CCConst(zu_[0]), CCConst(zu_[1]), CCConst(zu_[2]), acc.ox, acc.oy, acc.oz, div_,
             acc.e, acc.ghost);
  const long o3 = off[3], np = off[4] - off[3];
  const CCField d = div_, px = px_, pr = prhs_;
  const CCConst dl = ds_;
  const IndexView p1 = p1_;
  // z_p = q / D_s (q = v_p - B z_u, staged in the g = 1 rhs for the V-cycle).
  Kokkos::deep_copy(pr, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_q", Kokkos::RangePolicy<CCExec>(0, np), KOKKOS_LAMBDA(long k) {
        const double q = v(o3 + k) - d(idx(o3 + k));
        pr(p1(k)) = q;
        z(o3 + k) = q / dl(k);
      });
  schurInverse(px, pr);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_vk", Kokkos::RangePolicy<CCExec>(0, np),
      KOKKOS_LAMBDA(long k) { z(o3 + k) += px(p1(k)); });
}

// px = Lambda_k(pr) from px = 0 (T.3a.3 (d)): one V-cycle, or exactly k FCG iterations with the
// V-cycle defaults (rtol 1e-30: no stop decision, so the map is fixed). pr is scratch.
template <class Grid>
void SteadyPreconditioner<Grid>::schurInverse(CCField px, CCField pr) {
  if (defl_) {
    deflatedInverse(px, pr);
    return;
  }
  if (cycles_ == 1) {
    pmg_.precondVcycle(px, pr);
    return;
  }
  Kokkos::deep_copy(px, 0.0);
  innerIts_ += pmg_.solveFCG(pr, px, fcg_[0], fcg_[1], fcg_[2], fcg_[3], fcg_[4], cycles_, 1e-30,
                             2, 2, 4);
  if (pmg_.lastSolveFailed())
    throw std::runtime_error(
        "SteadyStokes: the Schur inner solve (CutcellMG FCG, set_schur_cycles) failed: a "
        "non-finite recurrence scalar");
}

// px = Lambda_k(pr) with pocket deflation (T.3b.2 items 5-6) on the compact p entries of the
// g = 1 fields; pr is scratch.
template <class Grid>
void SteadyPreconditioner<Grid>::deflatedInverse(CCField px, CCField pr) {
  const IndexView p1 = p1_;
  const CCField q = qc_, x = xc_;
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_defl_in", Kokkos::RangePolicy<CCExec>(0, (long)q.extent(0)),
      KOKKOS_LAMBDA(long k) { q(k) = pr(p1(k)); });
  const int its =
      defl_->solve(qc_, xc_, cycles_, [this](CCConst r, CCField v) { compactVcycle(r, v); });
  if (cycles_ >= 2)
    innerIts_ += its;
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_defl_out", Kokkos::RangePolicy<CCExec>(0, (long)x.extent(0)),
      KOKKOS_LAMBDA(long k) { px(p1(k)) = x(k); });
}

// v = V r on compact p vectors: r staged in the g = 1 rhs (0 elsewhere), one V-cycle.
template <class Grid>
void SteadyPreconditioner<Grid>::compactVcycle(CCConst r, CCField v) {
  const IndexView p1 = p1_;
  const CCField pr = prhs_, px = px_;
  Kokkos::deep_copy(pr, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_defl_stage", Kokkos::RangePolicy<CCExec>(0, (long)r.extent(0)),
      KOKKOS_LAMBDA(long k) { pr(p1(k)) = r(k); });
  pmg_.precondVcycle(px_, prhs_);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_defl_read", Kokkos::RangePolicy<CCExec>(0, (long)v.extent(0)),
      KOKKOS_LAMBDA(long k) { v(k) = px(p1(k)); });
}

template <class Grid>
void SteadyPreconditioner<Grid>::gaugeProjection(CCField z) {
  const int nc = r_.numComponents();
  if (nc == 0)
    return;
  const IndexView slot = gaugeSlot_;
  const CCField g = gauge_;
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_gauge_read", Kokkos::RangePolicy<CCExec>(0, nc),
      KOKKOS_LAMBDA(long c) { g(c) = slot(c) >= 0 ? z(slot(c)) : 0.0; });
  Kokkos::deep_copy(Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                        gaugeHost_.data(), gaugeHost_.size()),
                    g);
#ifdef PECLET_FLOW_MPI
  if (r_.access().comm != MPI_COMM_NULL)
    MPI_Allreduce(MPI_IN_PLACE, gaugeHost_.data(), nc, MPI_DOUBLE, MPI_SUM, r_.access().comm);
#endif
  Kokkos::deep_copy(g, Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                           gaugeHost_.data(), gaugeHost_.size()));
  const auto& off = r_.offsets();
  const Kokkos::View<const int*, CCMem> seg = r_.segments();
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_gauge_project", Kokkos::RangePolicy<CCExec>(off[3], off[4]),
      KOKKOS_LAMBDA(long k) { z(k) -= g(seg(k)); });
}

template <class Grid>
void SteadyPreconditioner<Grid>::apply(CCConst v, CCField z) {
  for (int a = 0; a < 3; ++a)
    velocityVcycle(a, v, z);
  schurBlock(v, z);
  gaugeProjection(z);
}

}  // namespace peclet::flow::steady

#endif  // PECLET_FLOW_STEADY_PRECONDITIONER_HPP
