/// @file
/// @brief flow — the max norm of a residual that may hold a value that is not a number.
///
/// NaN loses every comparison, so `if (v > acc) acc = v` gives the maximum over the OTHER cells,
/// and a field that is NaN everywhere has the norm 0: it reads as converged. MPI_MAX does the same.
/// A residual norm is therefore formed with raiseMax, which turns a NaN into an infinity.
#ifndef PECLET_FLOW_MAX_NORM_HPP
#define PECLET_FLOW_MAX_NORM_HPP

#include <cmath>
#include <Kokkos_Core.hpp>
#include <limits>

namespace peclet::flow {

/// acc = max(acc, v), infinite if v is not a number. For other v bitwise `if (v > acc) acc = v`.
KOKKOS_INLINE_FUNCTION void raiseMax(double& acc, double v) {
  if (!(v <= acc)) [[unlikely]]  // a rise is rare; as the hot path it costs the host 2/3 of a pass
    acc = v == v ? v : Kokkos::Experimental::infinity_v<double>;
}

/// max|r| over the scale of a solve, 0 without a scale; infinite if one of the two is not finite.
inline double residualRatio(double r, double scale) {
  if (!std::isfinite(r) || !std::isfinite(scale))
    return std::numeric_limits<double>::infinity();
  return scale > 0.0 ? r / scale : 0.0;
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MAX_NORM_HPP
