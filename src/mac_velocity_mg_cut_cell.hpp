/// @file
/// @brief flow — kernels of the cut-cell coarse operator of the velocity multigrid (VelocityMG,
/// mac_velocity_mg.hpp): the signed distance at the coarse velocity points and the rows closed at
/// the walls. Design: doc/velocity_mg_sw_design.md §3.1 to §3.4.
#ifndef PECLET_FLOW_MAC_VELOCITY_MG_CUT_CELL_HPP
#define PECLET_FLOW_MAC_VELOCITY_MG_CUT_CELL_HPP

#include <Kokkos_Core.hpp>

#include "mac_cutcell_mg.hpp"  // FPV
#include "mac_ibm.hpp"         // ccSampleExt, Off3
#include "policy.hpp"

namespace peclet::flow {

// A coarse level seen from level 0: the extents of both blocks (ghost width g) and the cells of
// level 0 per coarse cell.
struct CoarseLattice {
  C3 ext, ext0, cfac;
  int g;
};

// Signed distance at the velocity points of a coarse level (doc/velocity_mg_sw_design.md §3.1),
// inner points only: one trilinear sample of the level-0 cell-centred field `sdf0`.
// The coarse point is the MEAN POSITION of its cfac_a children per axis, because the transfers
// average and copy children; on the staggered axis that is not the face of the coarse cell. `off`
// = the component's offset (staggered: -1/2 on its own axis).
inline void sampleCoarseDistance(CCField s, CCConst sdf0, CoarseLattice level, Off3 off) {
  const C3 ext = level.ext, ext0 = level.ext0, cfac = level.cfac;
  const int g = level.g;
  CCExec space;
  using MD = MDRange3<CCExec>;
  const double cx = g + 0.5 * (cfac.x - 1) + off.x, cy = g + 0.5 * (cfac.y - 1) + off.y,
               cz = g + 0.5 * (cfac.z - 1) + off.z;
  Kokkos::parallel_for(
      "peclet::flow::vmg_coarse_distance", MD(space, {g, g, g}, {ext.x - g, ext.y - g, ext.z - g}),
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long i = (long)lx + (long)ly * ext.x + (long)lz * (long)ext.x * ext.y;
        s(i) = ccSampleExt(sdf0, ext0, cx + (double)cfac.x * (lx - g),
                           cy + (double)cfac.y * (ly - g), cz + (double)cfac.z * (lz - g));
      });
}

// First ghost plane of domain face `face` (-x, +x, -y, +y, -z, +z) = `factor` times the inner plane
// next to it.
inline void scaleIntoGhost(CCField x, C3 e, int g, int face, double factor) {
  const int a = face / 2, side = face % 2;
  CCExec space;
  const int dims[3] = {e.x, e.y, e.z};
  const long st[3] = {1, e.x, (long)e.x * e.y};
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  const long sb = st[b], sc = st[c];
  const long in = (side == 0 ? g : dims[a] - g - 1) * st[a];
  const long ghost = (side == 0 ? g - 1 : dims[a] - g) * st[a];
  Kokkos::parallel_for(
      "peclet::flow::vmg_scale_ghost", MDRange2<CCExec>(space, {0, 0}, {dims[b], dims[c]}),
      KOKKOS_LAMBDA(int p0, int p1) {
        const long base = (long)p0 * sb + (long)p1 * sc;
        x(base + ghost) = factor * x(base + in);
      });
}

// Shortley-Weller closure of ONE axis of a row in the fluid (s > 0), divided by the row factor D
// of level 0 (doc/velocity_mg_sw_design.md §3.2; equal to ibmFillEntry<0> + ibmModifyStencil over
// D). sm/sp = the distance at the minus/plus neighbour; `off` = the off-diagonals of the row
// without a wall, which need not be equal or symmetric; ac = its diagonal. A neighbour exactly on
// the wall (0) is no crossing, as on level 0.
struct AxisOffDiagonals {
  double minus, plus;
};
KOKKOS_INLINE_FUNCTION void cutCellAxisClosure(double s, double sm, double sp, double& ac,
                                               AxisOffDiagonals& off) {
  double &om = off.minus, &op = off.plus;
  auto wall = [s](double sn) {  // crossing fraction, clamped as in ibmFillEntry
    const double th = s / (s - sn);
    return th < 1e-4 ? 1e-4 : (th > 1.0 ? 1.0 : th);
  };
  const bool cutM = sm < 0.0, cutP = sp < 0.0;
  if (cutM && cutP) {
    const double tm = wall(sm), tp = wall(sp);
    ac += (op * (tm + 1.0) * (tp - 1.0) + om * (tp + 1.0) * (tm - 1.0)) / (tm * tp);
    om = op = 0.0;
  } else if (cutP) {
    const double t = wall(sp);
    ac -= op * 2.0 * (1.0 - t) / t;
    om += op * (1.0 - t) / (1.0 + t);
    op = 0.0;
  } else if (cutM) {
    const double t = wall(sm);
    ac -= om * 2.0 * (1.0 - t) / t;
    op += om * (1.0 - t) / (1.0 + t);
    om = 0.0;
  }
}

// The arrays of a coarse operator, and the constant row without a wall: diagonal
// idiag + 2 (bx + by + bz), off-diagonals -bx, -by, -bz.
struct CutCellRows {
  FPV AC, AW, AE, AS, AN, AB, AT;
  CCField pin;
};
struct HelmholtzRow {
  double bx, by, bz, idiag;
};

// CUT-CELL coarse operator: `pin` = 1 and an identity row where the distance s <= 0, else the
// const-coeff Helmholtz row closed per axis at the walls. No row factor: the rows approximate the
// unscaled equation. `s` needs one valid ghost layer.
inline void buildCutCellRows(const CutCellRows& rows, CCConst s, C3 e, int g, HelmholtzRow open) {
  CCExec space;
  using MD = MDRange3<CCExec>;
  const CutCellRows a = rows;
  Kokkos::parallel_for(
      "peclet::flow::vmg_cut_cell_rows", MD(space, {g, g, g}, {e.x - g, e.y - g, e.z - g}),
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        const double sc = s(i);
        if (sc <= 0.0) {
          a.pin(i) = 1.0;
          a.AC(i) = (MReal)1.0;
          a.AW(i) = a.AE(i) = a.AS(i) = a.AN(i) = a.AB(i) = a.AT(i) = (MReal)0.0;
          return;
        }
        double ac = open.idiag + 2.0 * (open.bx + open.by + open.bz);
        AxisOffDiagonals x{-open.bx, -open.bx}, y{-open.by, -open.by}, z{-open.bz, -open.bz};
        cutCellAxisClosure(sc, s(i - sx), s(i + sx), ac, x);
        cutCellAxisClosure(sc, s(i - sy), s(i + sy), ac, y);
        cutCellAxisClosure(sc, s(i - sz), s(i + sz), ac, z);
        a.pin(i) = 0.0;
        a.AC(i) = (MReal)ac;
        a.AW(i) = (MReal)x.minus;
        a.AE(i) = (MReal)x.plus;
        a.AS(i) = (MReal)y.minus;
        a.AN(i) = (MReal)y.plus;
        a.AB(i) = (MReal)z.minus;
        a.AT(i) = (MReal)z.plus;
      });
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MAC_VELOCITY_MG_CUT_CELL_HPP
