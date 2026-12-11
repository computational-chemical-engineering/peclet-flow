/// @file
/// @brief flow — the small container-free VoF cell primitives several `vof/` drivers share: the
/// interfacial-cell predicate (`vofIsInterface`), the unit-cell PLIC polygon area (`plicArea`) and
/// plane centre distance (`pcCentreDistance`), and the minmod limiter (`vofMinmod`). Each lived in
/// the driver that first needed it (curvature_field, phase_change, momentum_advect) and made the
/// other drivers include that driver; they live here so every user includes only this.
#ifndef PECLET_FLOW_VOF_PRIMITIVES_HPP
#define PECLET_FLOW_VOF_PRIMITIVES_HPP

#include <Kokkos_Core.hpp>

namespace peclet::flow::vof {

/// `wyIsMixed` with a wisp threshold: the cell carries an interface only while `eps < C < 1 - eps`.
/// `eps = 0` is `wyIsMixed` exactly (`C > 0 && C < 1`). See `VofCurvature::interfaceEps` for the
/// measurement that put it there.
KOKKOS_INLINE_FUNCTION bool vofIsInterface(double c, double eps) {
  return c > eps && c < 1.0 - eps;
}

/// Area of the PLIC polygon `{x in [0,1]^3 : m.x = alpha}`, as a multiple of h^2.
///
/// The plane<->volume relation gives it for free: the volume between the planes at `alpha` and
/// `alpha + d(alpha)` is a slab of thickness `d(alpha)/|m|_2` on the polygon, so
///
///     A = |m|_2 * dV/d(alpha) .
///
/// `V(alpha)` is the Scardovelli–Zaleski piecewise cubic, so `dV/d(alpha)` is a piecewise
/// quadratic and this is ANALYTIC, not a finite difference. With the components mirrored into the
/// positive octant (an isometry: the area is unchanged), L1-normalized (`n1+n2+n3 = 1`) and sorted
/// ascending, and with `w = min(a, 1-a)` (the point reflection `x -> 1-x` gives `V(a)+V(1-a) = 1`,
/// hence `V'(a) = V'(1-a)`):
///
///     6 n1 n2 n3 V(w) = w^3 - sum_i <w-n_i>^3 + sum_i <w-(1-n_i)>^3        (<y> = max(y,0))
///     2 n1 n2 n3 V'(w) = w^2 - sum_i <w-n_i>^2 + sum_i <w-(1-n_i)>^2 .
///
/// Two rearrangements make it cancellation-free as `n1 -> 0` (a nearly axis-aligned plane, which
/// is EXACTLY the planar configuration rungs P0/P1 run on):
///   * `w^2 - <w-n1>^2` is evaluated as `n1(2w-n1)` where `w > n1` — a product, not a difference
///     of two O(1) numbers;
///   * the terms `<w-(1-n_2)>^2 = <w-n1-n3>^2` and `<w-n3>^2` are PAIRED (they differ by O(n1))
///     and their difference is evaluated in closed form. Likewise for the n2 pair.
///   * `<w-(1-n1)>^2 = <w-n2-n3>^2` is identically zero: `n1 <= 1/3` (it is the minimum of three
///     numbers summing to 1) so `n2+n3 >= 2/3 > 1/2 >= w`.
/// The degenerate branches (`n1 = 0`: the polygon is a rectangle; `n2 = 0`: an axis-aligned face)
/// are taken exactly, so a grid-aligned interface returns `A = 1` to the last bit.
KOKKOS_INLINE_FUNCTION double plicArea(double mx, double my, double mz, double alpha) {
  const double ax = Kokkos::fabs(mx), ay = Kokkos::fabs(my), az = Kokkos::fabs(mz);
  const double s = ax + ay + az;
  if (!(s > 0.0))
    return 0.0;  // degenerate normal: no polygon

  double beta = alpha;  // mirror into the positive octant (plic.hpp `plicVolume` convention)
  if (mx < 0.0)
    beta += ax;
  if (my < 0.0)
    beta += ay;
  if (mz < 0.0)
    beta += az;
  const double a1 = beta / s;
  if (!(a1 > 0.0) || !(a1 < 1.0))
    return 0.0;  // the plane misses the cell

  const double n1 = Kokkos::fmin(Kokkos::fmin(ax, ay), az) / s;
  const double n3 = Kokkos::fmax(Kokkos::fmax(ax, ay), az) / s;
  const double n2 = Kokkos::fmax(1.0 - n1 - n3, 0.0);
  const double nrm = Kokkos::sqrt(n1 * n1 + n2 * n2 + n3 * n3);  // |m|_2 in the normalized frame
  const double w = Kokkos::fmin(a1, 1.0 - a1);

  if (!(n2 > 0.0))
    return nrm;  // axis-aligned plane (n3 = 1): the polygon is a whole cell face, V'(w) = 1

  if (!(n1 > 0.0)) {  // 2-D: a rectangle. V'(w) = (w > n2 ? n2 : w)/(n2 n3); <w-n3> == 0 for w<=1/2
    return nrm * ((w > n2) ? n2 : w) / (n2 * n3);
  }

  // full 3-D, cancellation-free (see the note above)
  const double A1 = (w > n1) ? n1 * (2.0 * w - n1) : w * w;
  const double u2 = w - n2, u3 = w - n3;
  const double A2 = (u2 > n1) ? n1 * (n1 - 2.0 * u2) : ((u2 > 0.0) ? -u2 * u2 : 0.0);
  const double A3 = (u3 > n1) ? n1 * (n1 - 2.0 * u3) : ((u3 > 0.0) ? -u3 * u3 : 0.0);
  return nrm * (A1 + A2 + A3) / (2.0 * n1 * n2 * n3);
}

/// Signed distance (in cells) from the CELL CENTRE to the PLIC plane, measured along `n` and
/// POSITIVE ON THE GAS SIDE: `phi(x) = (m.x - alpha)/|m|_2`, evaluated at x = (1/2,1/2,1/2).
/// A cell that is mostly liquid has `phi_c < 0`.
KOKKOS_INLINE_FUNCTION double pcCentreDistance(double mx, double my, double mz, double alpha) {
  const double q = Kokkos::sqrt(mx * mx + my * my + mz * mz);
  if (!(q > 0.0))
    return 0.0;
  return (0.5 * (mx + my + mz) - alpha) / q;
}

KOKKOS_INLINE_FUNCTION double vofMinmod(double a, double b) {
  if (!(a * b > 0.0))
    return 0.0;
  return Kokkos::fabs(a) < Kokkos::fabs(b) ? a : b;
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_PRIMITIVES_HPP
