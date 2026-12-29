/// @file
/// @brief flow — the wall-area vector of the immersed bodies in a cut cell, from the face openness.
///
/// The divergence theorem over the fluid part of a cell gives the area vector of its wall patch
/// from the open face fractions: A_a = -(o_high - o_low) (index units, pointing out of the fluid).
/// On a closed DOMAIN face (wall, free slip, tangential inflow) the pressure system sets the
/// openness to 0. That face is wall of the domain, not of a body: its area stays out of A only
/// when the fraction the GEOMETRY gives the face is used, saved here before the face is closed.
///
/// Limit: a closed wall that CUTS a body. Sliding along the wall is balanced to round-off. Moving
/// into it changes the fluid volume of a closed box, which no incompressible flow can follow: the
/// projection leaves that as a uniform divergence. The cut area on the wall is too large then
/// (measured 1.8 times, a sphere of radius 4.2 cells with its centre 3.6 cells from the wall).
#ifndef PECLET_FLOW_BODY_WALL_AREA_HPP
#define PECLET_FLOW_BODY_WALL_AREA_HPP

#include "mac_cutcell_mg.hpp"

namespace peclet::flow {

/// Device view of the openness, with the geometric values on the closed domain faces.
struct BodyWallArea {
  CCConst open[3];    ///< the openness the pressure system uses (0 on a closed domain face)
  CCConst closed[6];  ///< per domain face the geometric openness, one plane; empty if not closed
  C3 ext;
  int g;

  /// Component a of the area vector of the bodies' wall in the inner cell p.
  KOKKOS_INLINE_FUNCTION double operator()(int a, const int (&p)[3]) const {
    const int dims[3] = {ext.x, ext.y, ext.z};
    const long st[3] = {1, ext.x, (long)ext.x * ext.y};
    const long i = p[0] + p[1] * st[1] + p[2] * st[2];
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    const long t = p[b] + (long)p[c] * dims[b];
    const bool low = p[a] == g && closed[2 * a].data();
    const bool high = p[a] == dims[a] - g - 1 && closed[2 * a + 1].data();
    const double oLow = low ? closed[2 * a](t) : open[a](i);
    const double oHigh = high ? closed[2 * a + 1](t) : open[a](i + st[a]);
    return -(oHigh - oLow);
  }
};

}  // namespace peclet::flow

#endif  // PECLET_FLOW_BODY_WALL_AREA_HPP
