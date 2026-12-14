/// @file
/// @brief flow — the steady operator K on the compact vectors of a region (study A7, route C,
/// Amendment T.1): `K x = r(x̄) - r(0)` on the active rows, and the right-hand side
/// `b = -r(z_H)` of held data, both through the Solver's own steady residual
/// (`steadyResidualLive`, the step's kernels on the live fields).
///
/// x̄ is x on the region's unknowns and 0 on every held DoF (the gauge pressures included; their
/// continuity rows are active and part of the output). r(0) = -b(f) is
/// cached by refresh(): zero without forcing, the body and cell force otherwise; call it once per
/// solve, after the force is set. Every call overwrites the Solver's live velocity, pressure, uⁿ
/// and predictor right-hand side (the caller owns that state; nothing is restored).
#ifndef PECLET_FLOW_STEADY_OPERATOR_HPP
#define PECLET_FLOW_STEADY_OPERATOR_HPP

#include <Kokkos_Core.hpp>

#include "flow_ibm.hpp"
#include "steady_region.hpp"

namespace peclet::flow::steady {

template <class Grid>
class SteadyOperator {
 public:
  using Residual = typename Solver<Grid>::SteadyResidualOut;

  // Allocates four residual fields and the compact r(0); refresh() must run before apply().
  SteadyOperator(Solver<Grid>& solver, const SteadyRegion<Grid>& region);

  // r0 = r(0) on the rows (the live fields are zeroed first).
  void refresh();
  // y = K x̄ on the rows. x, y: compact (region.size()).
  void apply(CCConst x, CCField y);
  // b = -r(z_H) on the rows, where the live fields hold the input z_bc and z_H is z_bc with the
  // unknowns set to 0 (their input values are ignored, gauges kept).
  void rhs(CCField b);

 private:
  void residualRows(CCField y);  // the live fields' residual, gathered on the rows

  Solver<Grid>& s_;
  const SteadyRegion<Grid>& region_;
  Fields4 live_;
  Residual out_;
  CCField r0_;
  bool fresh_ = false;
};

template <class Grid>
SteadyOperator<Grid>::SteadyOperator(Solver<Grid>& solver, const SteadyRegion<Grid>& region)
    : s_(solver), region_(region) {
  const char* names[4] = {"u", "v", "w", "p"};
  for (int t = 0; t < 4; ++t)
    live_[t] = s_.fieldView(names[t]);
  const long n = (long)live_[0].extent(0);
  const auto alloc = [n] {
    return CCField(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_residual"), n);
  };
  out_.mom[0] = alloc();
  out_.mom[1] = alloc();
  out_.mom[2] = alloc();
  out_.con = alloc();
  r0_ = CCField("steady_r0", region_.size());
}

template <class Grid>
void SteadyOperator<Grid>::residualRows(CCField y) {
  s_.steadyResidualLive(out_);
  region_.gather({out_.mom[0], out_.mom[1], out_.mom[2], out_.con}, y);
}

template <class Grid>
void SteadyOperator<Grid>::refresh() {
  for (const CCField& f : live_)
    Kokkos::deep_copy(f, 0.0);
  residualRows(r0_);
  fresh_ = true;
}

template <class Grid>
void SteadyOperator<Grid>::apply(CCConst x, CCField y) {
  if (!fresh_)
    throw std::runtime_error("SteadyOperator::apply: call refresh() first (r(0) is not cached)");
  region_.scatter(x, live_);
  residualRows(y);
  const CCConst r0 = r0_;
  Kokkos::parallel_for(
      "peclet::flow::steady_minus_r0", Kokkos::RangePolicy<CCExec>(0, region_.size()),
      KOKKOS_LAMBDA(long k) { y(k) -= r0(k); });
}

template <class Grid>
void SteadyOperator<Grid>::rhs(CCField b) {
  region_.zeroUnknowns(live_);
  residualRows(b);
  Kokkos::parallel_for(
      "peclet::flow::steady_negate_rows", Kokkos::RangePolicy<CCExec>(0, region_.size()),
      KOKKOS_LAMBDA(long k) { b(k) = 0.0 - b(k); });
}

}  // namespace peclet::flow::steady

#endif  // PECLET_FLOW_STEADY_OPERATOR_HPP
