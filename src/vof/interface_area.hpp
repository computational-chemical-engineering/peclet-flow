/// @file
/// @brief flow — WO-P3c: the interfacial AREA taken from the CURVATURE cascade's geometry.
///
/// **Container-free by contract**, exactly like `plic.hpp` and `phase_change.hpp`: scalars and
/// small local arrays only. The view-level driver (the block walk, the height columns, the PV
/// fit) is `vof/interface_area_field.hpp`, the same split `curvature.hpp` / `curvature_field.hpp`
/// already uses.
///
/// ## Why this file exists (the measurement, WO-P3b)
///
/// Rung P0/P1 takes the interfacial area of a cell from the PLIC polygon of the **MYC** normal,
/// `A = |m|_2 dV/dalpha` (`vof::plicArea`). On a PLANE that is exact to the last bit — which is
/// every gate P0a/P0b/P1/P2 runs on. On a SPHERE it is **5.5-9.3 % LOW at R = 4...28 and does not
/// converge** (a-priori probe on exact fractions; marching cubes on the same colour field returns
/// 4 pi R^2 to 0.4 %). `plicArea` is *linear* in the normal, and rung V0 measured MYC's normal
/// error as non-convergent (order 0.83, ~28 % of mixed cells taking the Youngs branch), so a
/// non-convergent normal gives a non-convergent area. That deficit is exactly the P3 Scriven
/// growth-rate miss: the flux PER UNIT AREA is within +-0.5 % of Scriven's exact `mdot` while the
/// bubble grows as `int mdot dA`, and `beta_eff` sits 2.5 % low at every mesh.
///
/// The cure is to take `A_Gamma` from the SAME geometry the curvature comes from — the height
/// function on tiers 1/2 and the PLIC-volumetric paraboloid on tier 3 (`core/vof/curvature.hpp`).
/// Both are built from column sums / polygon volumes and never differentiate a normal, which is
/// precisely why the V3 cascade converges where MYC does not. It is also the *consistent* choice:
/// `kappa` and `A_Gamma` then describe one surface.
///
/// ## The two constructions, and what each one assumes
///
/// Write the interface locally as the graph `x_d = f(x_d1, x_d2)` over the column direction `d`.
/// The area of the piece inside one cell is `int_R sqrt(1 + f_x^2 + f_y^2)` over that piece's
/// FOOTPRINT `R` in the transverse plane, and the footprints of the cells of one column tile the
/// unit square exactly. So an area needs two things: a metric (a slope) and a footprint.
///
/// * **`kAreaMetric` (variant A, the default).** Keep the PLIC polygon's own FOOTPRINT — the
///   projection of the reconstructed polygon on the transverse plane, `A_PLIC |n_d|`, which is
///   what makes the cells of a column tile — and replace only the SLOPE:
///
///       A = A_PLIC(m_MYC, alpha) * |n_MYC . e_d| * sqrt(1 + h_x^2 + h_y^2) .
///
///   The metric is second order on a sphere (it is the height function's own, the same central
///   differences `hfPatchKappa` differentiates once more), and the footprint carries the exact
///   cell volume through `alpha`. Equivalently: `A = A_PLIC * |n_MYC.e_d| / |n*.e_d|`, i.e. the
///   MYC area with its slope factor divided out and the accurate one put back.
/// * **`kAreaNormal` (variant B).** Rebuild the whole plane with the accurate normal and the
///   cell's own colour: `A = plicArea(n*, plicAlpha(n*, C))`. No footprint bookkeeping at all —
///   the plane shift does it — but the polygon is the one a plane with THAT normal cuts, which on
///   a curved interface is not the one the transport actually carries.
///
/// Both are exact on a plane (there `h_x, h_y` are exact and `n* = n_MYC`), which is what keeps
/// rungs P0-P2 where they were.
#ifndef PECLET_FLOW_VOF_INTERFACE_AREA_HPP
#define PECLET_FLOW_VOF_INTERFACE_AREA_HPP

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include "vof/curvature.hpp"     // core: hfColumnHeight, curvFrame, PvFit, paraboloidKappa, ...
#include "vof/phase_change.hpp"  // plicAreaMetric
#include "vof/plic.hpp"
#include "vof/primitives.hpp"  // plicArea

namespace peclet::flow::vof {

/// Which construction turns the cascade's normal into an area. Exposed because the choice is a
/// MEASUREMENT (see the sphere probe in the WO-P3c findings), not a taste.
enum InterfaceAreaMode : int {
  kAreaPlic = 0,       ///< rung P0/P1: `plicArea` on the MYC normal. The old numbers.
  kAreaMetric = 1,     ///< variant A: the PLIC footprint x the cascade's slope. DEFAULT.
  kAreaNormal = 2,     ///< variant B: `plicArea` rebuilt on the cascade's normal.
  kAreaFootprint = 3,  ///< variant C: the height function's OWN footprint x its own metric.
  // ---- WO-P3d: a JOINED surface (marching tetrahedra on the cell-centre lattice). No per-cell
  // construction converges (see `vof/marching_cubes.hpp`); these four do not build a per-cell
  // piece at all, they cut ONE watertight sheet and book each triangle to a cell.
  kAreaMcColour = 4,       ///< the C = 1/2 level set, whole triangles to the centroid's cell
  kAreaMcColourSplit = 5,  ///< the same sheet, triangles CLIPPED to each cell's cube
  kAreaMcPlic = 6,         ///< the PLIC signed-distance level set, centroid deposit
  kAreaMcPlicSplit = 7,    ///< the PLIC signed-distance level set, clipped deposit
};

/// The height function's area element `sqrt(1 + h_x^2 + h_y^2)`, with **the same central
/// differences `hfPatchKappa` uses** — so the metric and the curvature are two derivatives of one
/// interpolant, not two independent estimates.
///
/// `h` is the 3x3 patch of heights indexed `p + 3 q` exactly as `hfPatchKappa` takes it (`p` along
/// the first transverse axis `d1 = (d+1)%3`, `q` along `d2 = (d+2)%3`). The heights are SIGNED
/// (they grow with liquid whichever end the liquid is at) so the interface position is
/// `orient * h`; the area element is even in that sign and needs no orientation.
KOKKOS_INLINE_FUNCTION double hfAreaElement(const double h[9]) {
  const double hx = 0.5 * (h[2 + 3 * 1] - h[0 + 3 * 1]);
  const double hy = 0.5 * (h[1 + 3 * 2] - h[1 + 3 * 0]);
  return Kokkos::sqrt(1.0 + hx * hx + hy * hy);
}

/// The same on an ANISOTROPIC cell: the graph is the PHYSICAL `f = h_d * h_idx` over the physical
/// transverse coordinates, so the two slopes carry the ratios of `hfPatchKappa(h, g, d)` (V2.3).
/// Unit metric == the expression above, bit for bit.
KOKKOS_INLINE_FUNCTION double hfAreaElement(const double h[9], const VofMetric& g, int d) {
  const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
  const double hx = 0.5 * (h[2 + 3 * 1] - h[0 + 3 * 1]) * (g.h[d] / g.h[d1]);
  const double hy = 0.5 * (h[1 + 3 * 2] - h[1 + 3 * 0]) * (g.h[d] / g.h[d2]);
  return Kokkos::sqrt(1.0 + hx * hx + hy * hy);
}

/// **Variant C — the height function's own footprint times its own metric** (`kAreaFootprint`).
///
/// This is the one construction whose cell pieces TILE, and the measurement says that is the whole
/// question. Write the interface as the graph `x_d = f(x_d1, x_d2)` linearized on the patch,
/// `f = h_0 + h_x x + h_y y` in cell-centred coordinates. The piece of it that belongs to THIS cell
/// projects on the transverse square to `R = {(x,y) in [-1/2,1/2]^2 : |f| <= 1/2}`, and the pieces
/// of the cells of one column partition that square EXACTLY — which is what makes the column sums
/// telescope and the total converge:
///
///     A = |R| sqrt(1 + h_x^2 + h_y^2) ,   |R| = F(+1/2) - F(-1/2) ,
///     F(t) = fraction of the square with f <= t = plicVolume(h_x, h_y, 0, t - h_0 + (h_x+h_y)/2)
///
/// (the 2-D PLIC volume fraction, which `plicVolume` returns for a zero third component).
///
/// **Why the other two variants cannot converge, measured.** They both take the FOOTPRINT from the
/// cell's own PLIC polygon, and on a CURVED interface the neighbouring cells' planes are different
/// planes, so their projections overlap or leave a gap and the column's footprints do not sum to
/// one. The resulting deficit is FIRST order in `h/R` and it is not a normal error: an exact-
/// fraction circle, with the EXACT radial normal and an analytic chord, sums to **-2.86 / -1.47 /
/// -1.42 / -0.84 %** of `2 pi R` at R = 8/12/20/28 (the code's cylinder probe reads -1.42 % at
/// R = 20 on the same footing). Replacing the slope changes that by 0.02 pp; replacing the
/// FOOTPRINT is what removes it.
///
/// On a plane it is exact, and for an axis-aligned plane it is exact BITWISE: `h_x = h_y = 0` makes
/// `plicVolume` take its degenerate-normal branch (1 and 0), so `|R| = 1` and the metric is 1.
KOKKOS_INLINE_FUNCTION double hfFootprintArea(const double h[9]) {
  const double hx = 0.5 * (h[2 + 3 * 1] - h[0 + 3 * 1]);
  const double hy = 0.5 * (h[1 + 3 * 2] - h[1 + 3 * 0]);
  const double h0 = h[1 + 3 * 1];
  const double off = 0.5 * (hx + hy) - h0;
  const double f = plicVolume(hx, hy, 0.0, 0.5 + off) - plicVolume(hx, hy, 0.0, -0.5 + off);
  return f * Kokkos::sqrt(1.0 + hx * hx + hy * hy);
}

/// The same on an ANISOTROPIC cell. The FOOTPRINT FRACTION `f` — which part of the transverse
/// unit square this cell's piece of the graph covers — is cell-crossing bookkeeping in INDEX
/// units and is unchanged; the PHYSICAL area is that fraction times the physical footprint
/// `h_d1 h_d2` times the physical slope factor. Unit metric: `f * 1.0 * sqrt(1+hx^2+hy^2)`.
KOKKOS_INLINE_FUNCTION double hfFootprintArea(const double h[9], const VofMetric& g, int d) {
  const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
  const double hx = 0.5 * (h[2 + 3 * 1] - h[0 + 3 * 1]);
  const double hy = 0.5 * (h[1 + 3 * 2] - h[1 + 3 * 0]);
  const double h0 = h[1 + 3 * 1];
  const double off = 0.5 * (hx + hy) - h0;
  const double f = plicVolume(hx, hy, 0.0, 0.5 + off) - plicVolume(hx, hy, 0.0, -0.5 + off);
  return f * (g.h[d1] * g.h[d2]) * hfAreaElement(h, g, d);
}

/// The unit surface normal implied by the SAME 3x3 patch of heights, in world components.
/// `x_d = orient h(x_d1, x_d2)` has normal `(-h_x, -h_y, 1)` in the frame `(d1, d2, d)`, up to a
/// global sign that no consumer here cares about (`plicArea` is invariant under `m -> -m` with
/// `alpha` re-solved from the same colour: the two planes are point reflections of each other
/// through the cell centre, an isometry of the cube — the identity `V(a) + V(1-a) = 1` of
/// `plicArea`'s derivation).
KOKKOS_INLINE_FUNCTION void hfSurfaceNormal(const double h[9], int d, double m[3]) {
  const double hx = 0.5 * (h[2 + 3 * 1] - h[0 + 3 * 1]);
  const double hy = 0.5 * (h[1 + 3 * 2] - h[1 + 3 * 0]);
  const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
  const double inv = 1.0 / Kokkos::sqrt(1.0 + hx * hx + hy * hy);
  m[d1] = -hx * inv;
  m[d2] = -hy * inv;
  m[d] = inv;
}

/// The same on an ANISOTROPIC cell — the PHYSICAL unit normal of the graph, i.e. the same
/// expression with the physical slopes. Unit metric == the overload above, bit for bit.
KOKKOS_INLINE_FUNCTION void hfSurfaceNormal(const double h[9], int d, const VofMetric& g,
                                            double m[3]) {
  const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
  const double hx = 0.5 * (h[2 + 3 * 1] - h[0 + 3 * 1]) * (g.h[d] / g.h[d1]);
  const double hy = 0.5 * (h[1 + 3 * 2] - h[1 + 3 * 0]) * (g.h[d] / g.h[d2]);
  const double inv = 1.0 / Kokkos::sqrt(1.0 + hx * hx + hy * hy);
  m[d1] = -hx * inv;
  m[d2] = -hy * inv;
  m[d] = inv;
}

/// The unit normal of the fitted paraboloid `z = a0 + a1 x + a2 y + ...` AT THE ORIGIN of its own
/// frame (the target cell's PLIC centroid), in world components: `(-a1, -a2, 1)` rotated by
/// `(t1, t2, nn)` and normalized. This is the tier-3 twin of `hfSurfaceNormal` and it is the same
/// derivative of the same fit `paraboloidKappa` differentiates twice.
KOKKOS_INLINE_FUNCTION void pvSurfaceNormal(const double a[6], const double t1[3],
                                            const double t2[3], const double nn[3], double m[3]) {
  const double inv = 1.0 / Kokkos::sqrt(1.0 + a[1] * a[1] + a[2] * a[2]);
  for (int i = 0; i < 3; ++i)
    m[i] = (-a[1] * t1[i] - a[2] * t2[i] + nn[i]) * inv;
}

/// The projection axis of `kAreaMetric` is the one `ns` is most aligned with — the column
/// direction on tiers 1/2 by construction, and the same choice on tier 3 — because the footprint
/// factor `|n.e_d|` is the one that stays farthest from zero there. `kAreaPlic` returns
/// `plicArea(m, alpha)` unchanged (times the metric), so the old behaviour is one branch and not a
/// special case.
///
/// Turn an accurate PHYSICAL unit normal `ns` into the cell's PHYSICAL interfacial area (in
/// `hRef^2`), given the cell's MYC plane (`m`, `alpha`) in INDEX space and its colour `c`.
/// `mode` selects the construction (see the file header).
///
/// **Phase 3 (`flow/doc/anisotropic_vof.md` §7, V5.1).** A unit-cube polygon area `A_xi` is the
/// physical area `A_xi * det(H) * s(m)` (`plicAreaMetric`); `ns` is a physical direction, so the
/// footprint ratio of `kAreaMetric` is taken between the two PHYSICAL normals. Unit metric:
/// `det = 1`, `s = q/q = 1`, and the physical normal of `m` is `m/|m|` — today's arithmetic.
KOKKOS_INLINE_FUNCTION double interfaceAreaFromNormal(int mode, double mx, double my, double mz,
                                                      double alpha, double c, const double ns[3],
                                                      const VofMetric& g) {
  const double m[3] = {mx, my, mz};
  const double aPlic = plicAreaMetric(mx, my, mz, alpha, g);
  if (mode == kAreaPlic)
    return aPlic;
  if (mode == kAreaNormal) {
    double mi[3];
    vofIndexNormal(ns, g, mi);  // the accurate PHYSICAL normal, pushed to index space
    const double al = plicAlpha(mi[0], mi[1], mi[2], c);
    return plicAreaMetric(mi[0], mi[1], mi[2], al, g);
  }
  // kAreaMetric: keep the PLIC footprint, replace the slope.
  int d = 0;
  double best = Kokkos::fabs(ns[0]);
  if (Kokkos::fabs(ns[1]) > best) {
    best = Kokkos::fabs(ns[1]);
    d = 1;
  }
  if (Kokkos::fabs(ns[2]) > best) {
    best = Kokkos::fabs(ns[2]);
    d = 2;
  }
  if (!(best > 0.0))
    return aPlic;
  double np[3];
  if (!(vofPhysNormal(m, g, np) > 0.0))
    return aPlic;
  return aPlic * Kokkos::fabs(np[d]) / best;
}

/// Unit-metric overload (isotropic cells) — the pre-Phase-3 signature, unchanged arithmetic.
KOKKOS_INLINE_FUNCTION double interfaceAreaFromNormal(int mode, double mx, double my, double mz,
                                                      double alpha, double c, const double ns[3]) {
  return interfaceAreaFromNormal(mode, mx, my, mz, alpha, c, ns, VofMetric{});
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_INTERFACE_AREA_HPP
