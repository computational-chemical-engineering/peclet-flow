/// @file
/// @brief flow — the stop test of a velocity-multigrid solve (VelocityMG::solve,
/// mac_velocity_mg.hpp): host numbers only. The caller computes the norms, reduced over the ranks,
/// so every rank takes the same decision.
#ifndef PECLET_FLOW_MAC_VELOCITY_MG_STOP_HPP
#define PECLET_FLOW_MAC_VELOCITY_MG_STOP_HPP

#include <limits>

namespace peclet::flow {

class VelocityMgStop {
 public:
  // The two criteria of VelocityMG::solve; resTol takes precedence, both 0 = a fixed count.
  VelocityMgStop() = default;
  VelocityMgStop(double tol, double resTol)
      : useResidual(resTol > 0.0)
      , useUpdate(!useResidual && tol > 0.0)
      , tol_(tol)
      , resTol_(resTol) {}
  bool useResidual = false, useUpdate = false;

  // Residual criterion, before the first cycle: max|r| of the start, and the scale of the stop.
  void setScale(double r0, double scale) {
    scale_ = scale;
    bound_ = resTol_ * scale;
    ratio_ = residualRatio(r0, scale);
  }

  // max|r| after a cycle. True: the solve ends, on the tolerance or on the guard.
  bool residualEnds(double r, bool recombined) {
    ratio_ = residualRatio(r, scale_);
    if (!std::isfinite(ratio_)) {  // no further cycle can mend it
      stall_ = ratio_;
      return true;
    }
    // round-off floor / stagnation guard (see IbmSolver::velSweepLoop). Recombined cycles lower the
    // correction, not max|r|, which may rise for a cycle in a good solve: their guard is givesUp.
    const bool floor = r <= 1e-14 * scale_ || (!recombined && r_ >= 0.0 && r >= r_);
    r_ = r;
    ++sinceMin_;
    if (r < rMin_) {
      rMin_ = r;
      sinceMin_ = 0;
      restarted_ = false;
    }
    if (!(r <= bound_ || floor))
      return false;
    noteStall();
    return true;
  }

  // Largest change of x over a cycle. True: it is below tol times that of the first cycle.
  bool updateEnds(double du) {
    if (du0_ < 0.0)
      du0_ = du;
    return du <= tol_ * du0_;
  }

  // Recombined cycles (doc/velocity_mg_sw_design.md §3.5): no new minimum of max|r| for so long
  // that the combination has to be restarted. Never without the residual criterion.
  bool stagnates() const { return sinceMin_ >= kCyclesWithoutMinimum; }
  // Before a restart. True: the last one brought no new minimum either, so the solve ends, not
  // converged; without the residual criterion it goes on.
  bool givesUp() {
    if (useResidual && restarted_) {
      noteStall();
      return true;
    }
    restarted_ = true;
    sinceMin_ = 0;
    return false;
  }

  double ratio() const { return ratio_; }  // last max|r| / scale; -1 without the criterion
  // max|r| if a guard ended the solve above the tolerance, infinite if it met a value that is not
  // finite, else -1.
  double stall() const { return stall_; }
  // After the last cycle: neither the tolerance nor a guard ended the solve.
  bool capped() const { return useResidual && stall_ < 0.0 && !(r_ <= bound_); }

 private:
  static constexpr int kCyclesWithoutMinimum = 4;  // longest run in a converging model solve: 2

  void noteStall() { stall_ = r_ <= bound_ ? -1.0 : r_; }

  double tol_ = 0.0, resTol_ = 0.0;
  double scale_ = 0.0, bound_ = 0.0;  // converged: max|r| <= bound = resTol * scale
  double du0_ = -1.0;                 // change of x over the first cycle
  double r_ = -1.0, rMin_ = std::numeric_limits<double>::infinity();
  int sinceMin_ = 0;        // cycles since rMin
  bool restarted_ = false;  // since rMin
  double ratio_ = -1.0, stall_ = -1.0;
};

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MAC_VELOCITY_MG_STOP_HPP
