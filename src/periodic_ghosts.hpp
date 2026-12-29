/// @file
/// @brief flow — the periodic ghost cells of one grid line, for a block of any length.
#ifndef PECLET_FLOW_PERIODIC_GHOSTS_HPP
#define PECLET_FLOW_PERIODIC_GHOSTS_HPP

#include <Kokkos_Core.hpp>

namespace peclet::flow {

/// Fill the `g` ghosts at both ends of a periodic line: cell j is f(base + j * stride), the inner
/// cells are j = g .. g + n - 1. Both ends go from the inside outwards. With n < g an outer ghost
/// is the image of a nearer ghost, not of an inner cell, and reads it after it was written.
template <class Field>
KOKKOS_INLINE_FUNCTION void wrapGhostLine(const Field& f, long base, long stride, int n, int g) {
  for (int l = 0; l < g; ++l) {
    const long low = base + (long)(g - 1 - l) * stride, high = base + (long)(g + l) * stride;
    f(low) = f(low + (long)n * stride);
    f(high + (long)n * stride) = f(high);
  }
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_PERIODIC_GHOSTS_HPP
