/// @file
/// @brief flow — the lower block-triangular preconditioner of a steady region solve (study A7,
/// route C, Amendment T.3): M = [Â 0; B -Ŝ], applied to a compact vector v of K's rows,
///   1. z_u = Â^-1 v_u: one V-cycle per velocity component of its own VelocityMG on the
///      Solver's cut-cell stencil, diagonal shifted to kappa_pc ~ 2e6, the region pinned;
///   2. q = v_p - B z_u (divergOpen on the unknown pressure rows);
///   3. z_p = q / D_loc + V_k(q) ("darcy"), or q / D_loc alone ("mass", the ablation arm);
///   4. the gauge projection z_p[i] -= z_p[gauge(component(i))].
///
/// Velocity block. K's viscous rows carry no rho/dt; the preconditioner keeps its own diagonal
/// AC_pc = AC + (delta_pc - rho/dt) rscale on unpinned faces, delta_pc = 2e-6 mu sum_a w_a, and
/// ALIASES the off-diagonals AW...AT (VelocityMG::bindFineStencil). Coarse levels: the staircase
/// on theta * u_R with pin = solver pin OR not unknown, the clean-fluid exclude, (mu, delta_pc),
/// as flow_ibm_core.hpp's momentum solve builds it. Depth L_v = clamp(1 + ceil(log2(2 max_R
/// sdf / 8h)), 3, 5): the coarsest pore spans <= 8 cells, smoothed by the 8 bottom sweeps.
///
/// Schur block. D_loc,c = sum_{unknown f of c} open_f w_a(f) / (2 mu sum_a w_a) (= 1/mu in clean
/// fluid). V_k = one symmetric V-cycle (precondVcycle) of a CutcellMG fed the Darcy face weights
/// open_f max(d_f, h)^2 / mu (d_f the mean SDF of the face's two cells, internal units, h = 1) on
/// the unknown faces and 0 elsewhere, flow's derived depth, FP64 V-cycles, the default bottom.
///
/// Built once per region (collective); apply() allocates nothing. The views it aliases are the
/// Solver's: rebuild after any change of geometry, properties, dt or partition.
#ifndef PECLET_FLOW_STEADY_PRECONDITIONER_HPP
#define PECLET_FLOW_STEADY_PRECONDITIONER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <Kokkos_Core.hpp>
#include <memory>
#include <vector>

#include "flow_ibm.hpp"
#include "steady_region.hpp"

namespace peclet::flow::steady {

// The Schur complement approximation (set_schur_approximation): "darcy" = D_loc^-1 + V_k (T.3),
// "mass" = D_loc^-1 alone (the ablation arm).
enum class SchurApproximation { darcy, mass };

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

struct DarcyInput {
  CCConst open, uk, sdf;  // axis a's openness and unknown faces; the cell SDF
  long stride = 1;        // e_a in the padded block
  double mu = 1.0;        // internal
};

// The Darcy face weights of axis a on the inner cells: open max(d, 1)^2 / mu on unknown faces.
inline void darcyWeights(const BlockIndex& b, const DarcyInput& in, CCField wf) {
  const CCConst open = in.open, uk = in.uk, sdf = in.sdf;
  const long s = in.stride;
  const double mu = in.mu;
  Kokkos::deep_copy(wf, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_darcy", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n) {
        const long i = b.padded(n);
        const double d = 0.5 * (sdf(i - s) + sdf(i)), dd = d > 1.0 ? d : 1.0;
        wf(i) = uk(i) > 0.5 ? open(i) * dd * dd / mu : 0.0;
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

template <class Grid>
class SteadyPreconditioner {
 public:
  // aliasStencils = false copies the fine stencil (setFineStencil) instead of aliasing it: the
  // G-T3.8 reference; results are bitwise equal.
  SteadyPreconditioner(Solver<Grid>& solver, const SteadyRegion<Grid>& region,
                       bool aliasStencils = true);

  void setSchur(SchurApproximation a) { schur_ = a; }
  SchurApproximation schur() const { return schur_; }
  int velocityLevels() const { return levels_; }
  double velocityShift() const { return shift_; }

  // z = M^-1 v on compact vectors (K's row space in, unknowns out; internal units, unscaled).
  void apply(CCConst v, CCField z);
  // z = Â_a^-1 v on component a's entries (one V-cycle; other entries of z untouched).
  void velocityVcycle(int a, CCConst v, CCField z);

  // (public for nvcc extended lambdas) the setup and the two pressure steps.
  void buildVelocity(int a, bool alias);
  void buildSchur();
  void buildGauges();
  void schurBlock(CCConst v, CCField z);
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
  CCField prhs_, px_;            // the Darcy V-cycle's g = 1 fields
  IndexView p1_;                 // compact p entry -> g = 1 index
  CCField dloc_;                 // compact p entry -> D_loc
  IndexView gaugeSlot_;          // component -> its gauge's compact entry here, -1 elsewhere
  CCField gauge_;                // component -> its gauge's z_p (global)
  std::vector<double> gaugeHost_;
};

template <class Grid>
SteadyPreconditioner<Grid>::SteadyPreconditioner(Solver<Grid>& solver,
                                                 const SteadyRegion<Grid>& region,
                                                 bool aliasStencils)
    : s_(solver), r_(region) {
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
  const auto& acc = r_.access();
  const auto& u = acc.units;
  const BlockIndex b = r_.block();
  const long n = (long)acc.e.x * acc.e.y * acc.e.z;
  const C3 e1{acc.cells[0] + 2, acc.cells[1] + 2, acc.cells[2] + 2};
  const long n1 = (long)e1.x * e1.y * e1.z;
  const std::array<CCConst, 3> open{acc.ox, acc.oy, acc.oz};
  const long st[3] = {1, (long)acc.e.x, (long)acc.e.x * acc.e.y};
  std::array<CCField, 3> w1;
  CCField wf("steady_pc_wf", n);
  for (int a = 0; a < 3; ++a) {
    detail::darcyWeights(b, {open[a], r_.unknownFaces(a), acc.sdf, st[a], acc.mu}, wf);
    s_.fillGhosts(wf);
    w1[a] = CCField("steady_pc_w1", n1);
    s_.copyBlockShifted(w1[a], e1, CCConst(wf), acc.e, acc.ghost - 1);
  }
  pmg_.setMetric(u.hp);
#ifdef PECLET_FLOW_MPI
  if (acc.decomposition)
    pmg_.initMpi(acc.globalCells[0], acc.globalCells[1], acc.globalCells[2], 0, acc.comm,
                 acc.decomposition.get());
  else
#endif
    pmg_.init(acc.cells[0], acc.cells[1], acc.cells[2], 0);
  pmg_.setVcyclePrecision(CutcellMG::kVcycleFp64);
  pmg_.setOpenness(CCConst(w1[0]), CCConst(w1[1]), CCConst(w1[2]), u.w[0], u.w[1], u.w[2]);
  prhs_ = CCField("steady_pc_prhs", n1);
  px_ = CCField("steady_pc_px", n1);

  // The compact p entries: their g = 1 index and D_loc.
  const auto& off = r_.offsets();
  const long o3 = off[3], np = off[4] - off[3];
  p1_ = IndexView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_pc_p1"), np);
  dloc_ = CCField(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_pc_dloc"), np);
  const IndexConst idx = r_.index();
  const IndexView p1 = p1_;
  const CCField dl = dloc_;
  const CCConst u0 = r_.unknownFaces(0), u1 = r_.unknownFaces(1), u2 = r_.unknownFaces(2);
  const CCConst o0 = open[0], oo1 = open[1], o2 = open[2];
  const C3 e = acc.e;
  const double wx = u.w[0], wy = u.w[1], wz = u.w[2];
  const double scale = 1.0 / (2.0 * acc.mu * (wx + wy + wz));
  const long sy = st[1], sz = st[2];
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_pentries", Kokkos::RangePolicy<CCExec>(0, np),
      KOKKOS_LAMBDA(long k) {
        const long i = idx(o3 + k);
        const long x = i % e.x, y = (i / e.x) % e.y, z = i / ((long)e.x * e.y);
        p1(k) = (x - 1) + (y - 1) * e1.x + (z - 1) * (long)e1.x * e1.y;
        const double sum = wx * (u0(i) * o0(i) + u0(i + 1) * o0(i + 1)) +
                           wy * (u1(i) * oo1(i) + u1(i + sy) * oo1(i + sy)) +
                           wz * (u2(i) * o2(i) + u2(i + sz) * o2(i + sz));
        dl(k) = sum * scale;
      });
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
  const CCConst dl = dloc_;
  const IndexView p1 = p1_;
  const bool darcy = schur_ == SchurApproximation::darcy;
  // z_p = q / D_loc (q = v_p - B z_u, staged in the g = 1 rhs for V_k).
  Kokkos::deep_copy(pr, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_q", Kokkos::RangePolicy<CCExec>(0, np), KOKKOS_LAMBDA(long k) {
        const double q = v(o3 + k) - d(idx(o3 + k));
        pr(p1(k)) = q;
        z(o3 + k) = q / dl(k);
      });
  if (!darcy)
    return;
  pmg_.precondVcycle(px, pr);
  Kokkos::parallel_for(
      "peclet::flow::steady_pc_vk", Kokkos::RangePolicy<CCExec>(0, np),
      KOKKOS_LAMBDA(long k) { z(o3 + k) += px(p1(k)); });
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
