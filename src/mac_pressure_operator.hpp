/// @file
/// @brief flow — portable (Kokkos) cut-cell pressure operator: build, smooth, apply.
///
/// Kokkos port of the variable-coefficient pressure operator (mg_build_op_k / mg_smooth_var_k from
/// mac_multigrid.cuh): the open-face-weighted Poisson operator A = -div(open grad) built from the
/// staggered face openness, in its seven-band and its face (A2) storage, its red-black Gauss-Seidel
/// smoother (solid cells AC~0 decoupled), the matvec, and the exact flux-form level-0 matvec, each
/// in its full and its box (distributed-overlap) launch. gf = 1/h^2 per axis (1 in grid units).
/// These are the multigrid's kernels (CutcellMG, the scalar MG, the line relaxation); the
/// projection that solves with the operator is in mac_pressure.hpp. Runs on any Kokkos backend.
#ifndef PECLET_FLOW_MAC_PRESSURE_OPERATOR_HPP
#define PECLET_FLOW_MAC_PRESSURE_OPERATOR_HPP

#include <Kokkos_Core.hpp>
#include <type_traits>

#include "mac_cutcell.hpp"
#include "policy.hpp"

namespace peclet::flow {

// --- A0: the per-cell bodies (doc/vof_step_performance_design.md §4.5 rule H, §5.2) -------------
// Every launch form of these kernels -- the device MDRange, the host pencil, and the single-team
// kernels to come -- calls the SAME inline body, so the per-cell arithmetic cannot drift between
// them. Each expression is a verbatim copy of the kernel it came from, in the same order: a
// rewritten expression can contract into a different FMA chain on the device (design note R1).
// The neighbour INDICES of the field being smoothed or applied are arguments (xp = i + sx,
// xm = i - sx, ...), so a caller can hand a periodically wrapped index instead of a ghost one; the
// coefficients are always read at their own (unwrapped) indices.

// A = -div(open grad): AC = sum of the 6 face terms (openness*gf), off-diagonal across each face =
// -term. ox[i] is the -x face openness of cell i (== +x face of cell i-1). (mg_build_op_k port.)
template <class OpV, class OV>
KOKKOS_INLINE_FUNCTION void cutcellBuildOpCell(const OpV& AC, const OpV& AW, const OpV& AE,
                                               const OpV& AS, const OpV& AN, const OpV& AB,
                                               const OpV& AT, const OV& ox, const OV& oy,
                                               const OV& oz, long i, long sx, long sy, long sz,
                                               double gfx, double gfy, double gfz) {
  const double tw = ox(i) * gfx, te = ox(i + sx) * gfx;
  const double ts = oy(i) * gfy, tn = oy(i + sy) * gfy;
  const double tb = oz(i) * gfz, tt = oz(i + sz) * gfz;
  AW(i) = -tw;
  AE(i) = -te;
  AS(i) = -ts;
  AN(i) = -tn;
  AB(i) = -tb;
  AT(i) = -tt;
  AC(i) = te + tw + tn + ts + tt + tb;
}
// One red/black Gauss-Seidel update of cell i: phi = (b - offdiag)/AC; AC~0 (fully solid) cells are
// decoupled and keep phi.
template <class PV, class BV, class OpV>
KOKKOS_INLINE_FUNCTION void cutcellSmoothCell(const PV& phi, const BV& b, const OpV& AC,
                                              const OpV& AW, const OpV& AE, const OpV& AS,
                                              const OpV& AN, const OpV& AB, const OpV& AT, long i,
                                              long xp, long xm, long yp, long ym, long zp,
                                              long zm) {
  const double ac = AC(i);
  if (ac < 1e-30)
    return;  // fully closed (solid) cell: decoupled, phi stays 0
  const double s = AE(i) * phi(xp) + AW(i) * phi(xm) + AN(i) * phi(yp) + AS(i) * phi(ym) +
                   AT(i) * phi(zp) + AB(i) * phi(zm);
  phi(i) = (b(i) - s) / ac;
}
// (A x)_i from the bands (applyCutcellOp).
template <class XV, class OpV>
KOKKOS_INLINE_FUNCTION double cutcellApplyCell(const XV& x, const OpV& AC, const OpV& AW,
                                               const OpV& AE, const OpV& AS, const OpV& AN,
                                               const OpV& AB, const OpV& AT, long i, long xp,
                                               long xm, long yp, long ym, long zp, long zm) {
  return AC(i) * x(i) + AE(i) * x(xp) + AW(i) * x(xm) + AN(i) * x(yp) + AS(i) * x(ym) +
         AT(i) * x(zp) + AB(i) * x(zm);
}
// (A x)_i in the exact flux form from the double face openness (applyCutcellOpExact).
template <class XV, class OV>
KOKKOS_INLINE_FUNCTION double cutcellApplyExactCell(const XV& x, const OV& ox, const OV& oy,
                                                    const OV& oz, long i, long sx, long sy, long sz,
                                                    long xp, long xm, long yp, long ym, long zp,
                                                    long zm, double gfx, double gfy, double gfz) {
  const double xi = x(i);
  return ox(i) * gfx * (xi - x(xm)) + ox(i + sx) * gfx * (xi - x(xp)) + oy(i) * gfy * (xi - x(ym)) +
         oy(i + sy) * gfy * (xi - x(yp)) + oz(i) * gfz * (xi - x(zm)) +
         oz(i + sz) * gfz * (xi - x(zp));
}

template <class OpV>
inline void buildCutcellOp(OpV AC, OpV AW, OpV AE, OpV AS, OpV AN, OpV AB, OpV AT, CCConst ox,
                           CCConst oy, CCConst oz, C3 e, int g, double gfx, double gfy,
                           double gfz) {
  ccFor3(
      "peclet::flow::cc_build_op", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        cutcellBuildOpCell(AC, AW, AE, AS, AN, AB, AT, ox, oy, oz, i, sx, sy, sz, gfx, gfy, gfz);
      });
}

// --- The launch of a stencil pass (ccBoxPass, ccInnerPass) -----------------------------------
// Every smoother below and the box matvecs launch through it: cutcellSmoothColor,
// cutcellSmoothColorFace, cutcellSmoothColorBoxFace, applyCutcellOpBoxFace, applyCutcellOpExactBox.
// The full-level matvecs applyCutcellOp, applyCutcellOpFace and applyCutcellOpExact do NOT: they
// still launch ccFor3 with the neighbour indices i +- s written inline.
// A pass visits the box [rlo, rhi) minus the skip box [slo, shi) (slo == shi skips nothing), either
// every cell (`BothColors`: a matvec) or one colour of the global red-black ordering (`OneColor`:
// a Gauss-Seidel sweep; og = the level's global origin). The distributed overlap splits a pass
// into an INTERIOR launch (cells whose 7-point stencil reads no ghost cell, run while the halo
// exchange is in flight) and a boundary-SHELL launch (after it lands). `cell(i, xp, xm, yp, ym, zp,
// zm)` is the per-cell body, handed the neighbour indices of the field operand: i +- s, or with
// `wrapMask` != 0 (K3, doc/vof_distributed_host_comm_design.md §5.2) the index across the level's
// rank-local periodic axes, read in-kernel (ccMaskNbrs; g = the level's ghost width); the
// coefficients are read at their own indices either way. Host: the H-7 row runs of ccBoxShellRuns
// (§14.3: shell-only shell launch, skip-test-free interior launch, serial below the cutoff), each
// x-run from the colour's parity, `omp simd`; device: one MDRange over the box, skip and colour
// tested per cell. The cells of a pass are independent (elementwise, or one colour: a colour never
// reads its own colour), so every launch form and visiting order gives the same bits, and a cell
// visited twice recomputes the identical value.
struct BothColors {
  static constexpr int step = 1;
  KOKKOS_INLINE_FUNCTION int first(int x0, int, int) const { return x0; }
  KOKKOS_INLINE_FUNCTION bool has(int, int, int) const { return true; }
};
struct OneColor {
  static constexpr int step = 2;
  C3 og;
  int color;
  // The first x >= x0 of row (ly, lz) that has this colour.
  KOKKOS_INLINE_FUNCTION int first(int x0, int ly, int lz) const {
    const int P = (color + og.x + og.y + ly + og.z + lz) & 1;
    return x0 + ((P ^ (x0 & 1)) & 1);
  }
  KOKKOS_INLINE_FUNCTION bool has(int lx, int ly, int lz) const {
    return ((og.x + lx + og.y + ly + og.z + lz) & 1) == color;
  }
};
template <class Colors, class Cell>
inline void ccBoxPass(const char* name, C3 e, C3 rlo, C3 rhi, C3 slo, C3 shi, int wrapMask, int g,
                      Colors colors, Cell cell) {
  if (rhi.x <= rlo.x || rhi.y <= rlo.y || rhi.z <= rlo.z)
    return;
  const C3 n{e.x - 2 * g, e.y - 2 * g, e.z - 2 * g};
  if constexpr (std::is_same_v<typename CCExec::memory_space, Kokkos::HostSpace>) {
    auto run = [=](int ly, int lz, int x0, int x1) {
      ccMaskRow(ly, lz, colors.first(x0, ly, lz), x1, Colors::step, e, n, g, wrapMask, cell);
    };
    ccBoxShellRuns(name, rlo, rhi, slo, shi, run);
  } else {
    const bool skip = slo.x < shi.x && slo.y < shi.y && slo.z < shi.z;
    using MD = MDRange3<CCExec>;
    Kokkos::parallel_for(
        name, MD(CCExec(), {rlo.x, rlo.y, rlo.z}, {rhi.x, rhi.y, rhi.z}),
        KOKKOS_LAMBDA(int lx, int ly, int lz) {
          if (skip && lx >= slo.x && lx < shi.x && ly >= slo.y && ly < shi.y && lz >= slo.z &&
              lz < shi.z)
            return;  // inside the skip box (swept by the interior launch)
          if (!colors.has(lx, ly, lz))
            return;
          const long sy = e.x, sz = (long)e.x * e.y;
          const long i = (long)lx + (long)ly * sy + (long)lz * sz;
          const CcNbrs w = ccMaskNbrs(lx, ly, lz, n, g, i, sy, sz, wrapMask);
          cell(i, w.xp, w.xm, w.yp, w.ym, w.zp, w.zm);
        });
  }
}
// The pass over the inner cells [g, e-g) of a level: no skip box, no wrap.
template <class Colors, class Cell>
inline void ccInnerPass(const char* name, C3 e, int g, Colors colors, Cell cell) {
  const C3 lo{g, g, g};
  ccBoxPass(name, e, lo, C3{e.x - g, e.y - g, e.z - g}, lo, lo, 0, g, colors, cell);
}

// --- A2: the FACE form of the pressure operator (doc/vof_step_performance_design.md §4.2, §5.3) --
// The pressure hierarchy stores the diagonal AC and ONE band coefficient per face instead of seven
// bands: AFX(i) is the off-diagonal coefficient of cell i's LOW x face, -open_x(i) * gfx (MReal) --
// exactly the old AW(i) -- and the same face is cell i-1's high face, so
//   AW(i) = AFX(i)   AE(i) = AFX(i+sx)   AS(i) = AFY(i)   AN(i) = AFY(i+sy)
//   AB(i) = AFZ(i)   AT(i) = AFZ(i+sz).
// Bit-identical to the bands: AFX holds the same MReal-rounded value AW held, and every consumer
// reads it into the identical band expression -- the order AE, AW, AN, AS, AT, AB, each term a
// (coefficient) * (neighbour) product. Storing the band SIGN matters on the device: the first form
// of this change stored +open*gf and read (-TX(i+1))*phi + ..., and nvcc then contracted a
// different product into each FMA than for the band expression -- the bubble column drifted by
// 8.8e-15 (u, relative) in 50 steps; host builds do not contract and were bitwise either way
// (doc/vof_step_performance_design.md §4.2 note, WO-3). AC is built by the identical expression.
// 32 instead of 56 bytes of operator per cell (double), and three arrays per level instead of six.
// The seven-band kernels (buildCutcellOp above, cutcellSmoothColor and applyCutcellOp below) stay
// for the scalar transport (smoother and matvec) and the standalone kernel tests.
//
// AFX/AFY/AFZ are written over the FULL extent [0, ext) -- every index a band consumer ever reads,
// including the i+sx of the last ring cell of a communication-avoiding (g=2) level -- from the
// ghost-filled, boundary-re-imposed openness; AC over the build box [gb, ext-gb) as before.
template <class OpV, class OV>
KOKKOS_INLINE_FUNCTION void cutcellBuildFaceOpCell(const OpV& AC, const OpV& AFX, const OpV& AFY,
                                                   const OpV& AFZ, const OV& ox, const OV& oy,
                                                   const OV& oz, long i, long sx, long sy, long sz,
                                                   double gfx, double gfy, double gfz, bool diag) {
  const double tw = ox(i) * gfx;
  const double ts = oy(i) * gfy;
  const double tb = oz(i) * gfz;
  AFX(i) = -tw;
  AFY(i) = -ts;
  AFZ(i) = -tb;
  if (diag) {
    const double te = ox(i + sx) * gfx;
    const double tn = oy(i + sy) * gfy;
    const double tt = oz(i + sz) * gfz;
    AC(i) = te + tw + tn + ts + tt + tb;
  }
}
template <class PV, class BV, class OpV>
KOKKOS_INLINE_FUNCTION void cutcellSmoothFaceCell(const PV& phi, const BV& b, const OpV& AC,
                                                  const OpV& AFX, const OpV& AFY, const OpV& AFZ,
                                                  long i, long sx, long sy, long sz, long xp,
                                                  long xm, long yp, long ym, long zp, long zm) {
  const double ac = AC(i);
  if (ac < 1e-30)
    return;  // fully closed (solid) cell: decoupled, phi stays 0
  const double s = AFX(i + sx) * phi(xp) + AFX(i) * phi(xm) + AFY(i + sy) * phi(yp) +
                   AFY(i) * phi(ym) + AFZ(i + sz) * phi(zp) + AFZ(i) * phi(zm);
  phi(i) = (b(i) - s) / ac;
}
template <class XV, class OpV>
KOKKOS_INLINE_FUNCTION double cutcellApplyFaceCell(const XV& x, const OpV& AC, const OpV& AFX,
                                                   const OpV& AFY, const OpV& AFZ, long i, long sx,
                                                   long sy, long sz, long xp, long xm, long yp,
                                                   long ym, long zp, long zm) {
  return AC(i) * x(i) + AFX(i + sx) * x(xp) + AFX(i) * x(xm) + AFY(i + sy) * x(yp) +
         AFY(i) * x(ym) + AFZ(i + sz) * x(zp) + AFZ(i) * x(zm);
}
template <class RV, class XV, class BV, class OpV>
KOKKOS_INLINE_FUNCTION void cutcellResidualFaceCell(const RV& r, const XV& x, const BV& b,
                                                    const OpV& AC, const OpV& AFX, const OpV& AFY,
                                                    const OpV& AFZ, long i, long sx, long sy,
                                                    long sz, long xp, long xm, long yp, long ym,
                                                    long zp, long zm) {
  const double Ax = (double)AC(i) * x(i) + (double)AFX(i + sx) * x(xp) + (double)AFX(i) * x(xm) +
                    (double)AFY(i + sy) * x(yp) + (double)AFY(i) * x(ym) +
                    (double)AFZ(i + sz) * x(zp) + (double)AFZ(i) * x(zm);
  r(i) = b(i) - Ax;
}

// Face-form build: AFX/AFY/AFZ over [0, ext), AC over the box [gb, ext-gb) (gb = the level's build
// width, as buildCutcellOp's g).
template <class OpV>
inline void buildCutcellOpFace(OpV AC, OpV AFX, OpV AFY, OpV AFZ, CCConst ox, CCConst oy,
                               CCConst oz, C3 e, int gb, double gfx, double gfy, double gfz) {
  ccFor3(
      "peclet::flow::cc_build_op", C3{0, 0, 0}, C3{e.x, e.y, e.z},
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        const bool diag =
            lx >= gb && lx < e.x - gb && ly >= gb && ly < e.y - gb && lz >= gb && lz < e.z - gb;
        cutcellBuildFaceOpCell(AC, AFX, AFY, AFZ, ox, oy, oz, i, sx, sy, sz, gfx, gfy, gfz, diag);
      });
}
// Face-form sibling of cutcellSmoothColor (same launch form).
template <class OpV>
inline void cutcellSmoothColorFace(CCField phi, CCConst b, OpV AC, OpV AFX, OpV AFY, OpV AFZ, C3 e,
                                   C3 og, int g, int color) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccInnerPass(
      "peclet::flow::cc_smooth", e, g, OneColor{og, color},
      KOKKOS_LAMBDA(long i, long xp, long xm, long yp, long ym, long zp, long zm) {
        cutcellSmoothFaceCell(phi, b, AC, AFX, AFY, AFZ, i, sx, sy, sz, xp, xm, yp, ym, zp, zm);
      });
}
// Box-restricted red/black sweep for the distributed overlap smoother: one colour over [rlo,rhi)
// skipping [slo,shi), the field read across the rank-local periodic axes of `wrapMask` (ccBoxPass).
// WARNING: g defaults to 1; with wrapMask != 0 on a g=2 level the caller must pass g = 2.
template <class OpV>
inline void cutcellSmoothColorBoxFace(CCField phi, CCConst b, OpV AC, OpV AFX, OpV AFY, OpV AFZ,
                                      C3 e, C3 og, int color, C3 rlo, C3 rhi, C3 slo, C3 shi,
                                      int wrapMask = 0, int g = 1) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccBoxPass(
      "peclet::flow::cc_smooth_box", e, rlo, rhi, slo, shi, wrapMask, g, OneColor{og, color},
      KOKKOS_LAMBDA(long i, long xp, long xm, long yp, long ym, long zp, long zm) {
        cutcellSmoothFaceCell(phi, b, AC, AFX, AFY, AFZ, i, sx, sy, sz, xp, xm, yp, ym, zp, zm);
      });
}
// Face-form sibling of applyCutcellOp.
template <class OpV>
inline void applyCutcellOpFace(CCField y, CCConst x, OpV AC, OpV AFX, OpV AFY, OpV AFZ, C3 e,
                               int g) {
  ccFor3(
      "peclet::flow::cc_apply", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        y(i) = cutcellApplyFaceCell(x, AC, AFX, AFY, AFZ, i, sx, sy, sz, i + sx, i - sx, i + sy,
                                    i - sy, i + sz, i - sz);
      });
}
// Box-restricted matvec for the distributed overlap: rows in [rlo,rhi) skipping [slo,shi), x read
// across the rank-local periodic axes of `wrapMask` (ccBoxPass). Reads x, writes y (no aliasing).
// WARNING: g defaults to 1; with wrapMask != 0 on a g=2 level the caller must pass g = 2.
template <class OpV>
inline void applyCutcellOpBoxFace(CCField y, CCConst x, OpV AC, OpV AFX, OpV AFY, OpV AFZ, C3 e,
                                  C3 rlo, C3 rhi, C3 slo, C3 shi, int wrapMask = 0, int g = 1) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccBoxPass(
      "peclet::flow::cc_apply_box", e, rlo, rhi, slo, shi, wrapMask, g, BothColors{},
      KOKKOS_LAMBDA(long i, long xp, long xm, long yp, long ym, long zp, long zm) {
        y(i) = cutcellApplyFaceCell(x, AC, AFX, AFY, AFZ, i, sx, sy, sz, xp, xm, yp, ym, zp, zm);
      });
}

// One red/black sweep of the variable operator: phi=(b - offdiag)/AC; AC~0 (fully solid) cells
// decoupled. b carries the negated divergence so the system is A phi = -div(u*) (matches the
// validated const-coeff sign).
template <class OpV>
inline void cutcellSmoothColor(CCField phi, CCConst b, OpV AC, OpV AW, OpV AE, OpV AS, OpV AN,
                               OpV AB, OpV AT, C3 e, C3 og, int g, int color) {
  ccInnerPass(
      "peclet::flow::cc_smooth", e, g, OneColor{og, color},
      KOKKOS_LAMBDA(long i, long xp, long xm, long yp, long ym, long zp, long zm) {
        cutcellSmoothCell(phi, b, AC, AW, AE, AS, AN, AB, AT, i, xp, xm, yp, ym, zp, zm);
      });
}

// y = A x for the cut-cell operator over inner cells (matvec for PCG; mg_apply_var_k port).
template <class OpV>
inline void applyCutcellOp(CCField y, CCConst x, OpV AC, OpV AW, OpV AE, OpV AS, OpV AN, OpV AB,
                           OpV AT, C3 e, int g) {
  ccFor3(
      "peclet::flow::cc_apply", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        y(i) = cutcellApplyCell(x, AC, AW, AE, AS, AN, AB, AT, i, i + sx, i - sx, i + sy, i - sy,
                                i + sz, i - sz);
      });
}

// --- Exact (matrix-free, double) level-0 apply — the defect-correction residual/matvec ---------
//
// P1 of the suite-wide defect-correction campaign (docs/DEFECT_CORRECTION_PLAN.md). The band form
// above reads the STORED coefficients, which are float by default (MReal), so the operator the
// Krylov method actually inverts is the fp32-rounded one and its singular row-sum identity
// A*1 = 0 holds only to eps_f32 (WO-M measured the consequence: a resolution-independent residual
// floor at ~5e-9 followed by a 1e4-1e5 rebound). These two kernels apply the SAME operator
// matrix-free from the double face openness that buildCutcellOp assembles the bands from
// (Level::ox/oy/oz, CCField = View<double*>, ghost-filled and boundary-re-imposed by
// setOpenness) — so they need no new storage, and they read 24 B/cell of coefficient instead of
// 28.
//
// Written in FLUX (difference) form, y_i = sum_f t_f (x_i - x_nbr) with t_f = open_f * gf:
//   * the diagonal is never formed, so it can never disagree with the faces;
//   * a constant vector is annihilated BITWISE whatever the precision of t_f, because every
//     difference vanishes identically. A stored double diagonal only gets A*1 = 0 to eps_f64.
//   * a fully-closed (solid) cell has every t_f = 0, so y_i = 0 exactly, as with the bands
//     (AC = 0 there). Where the openness is tiny-but-nonzero the two DISAGREE, and that is the
//     point: the band AC is the float-rounded sum of the six faces, this is the exact one.
// Sign convention matches buildCutcellOp exactly: AC = sum(t_f), A<face> = -t_f, hence
// AC*x_i + sum(-t_f*x_nbr) == sum_f t_f (x_i - x_nbr).
//
// The hierarchy below level 0 is untouched — it is the preconditioner and may stay float.
inline void applyCutcellOpExact(CCField y, CCConst x, CCConst ox, CCConst oy, CCConst oz, C3 e,
                                int g, double gfx, double gfy, double gfz) {
  ccFor3(
      "peclet::flow::cc_apply_exact", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        y(i) = cutcellApplyExactCell(x, ox, oy, oz, i, sx, sy, sz, i + sx, i - sx, i + sy, i - sy,
                                     i + sz, i - sz, gfx, gfy, gfz);
      });
}

// Box-restricted sibling of applyCutcellOpExact, for the distributed overlap matvec: the launch of
// applyCutcellOpBoxFace (ccBoxPass); it reads x and the openness, writes y, no aliasing.
// WARNING: g defaults to 1; with wrapMask != 0 on a g=2 level the caller must pass g = 2.
inline void applyCutcellOpExactBox(CCField y, CCConst x, CCConst ox, CCConst oy, CCConst oz, C3 e,
                                   C3 rlo, C3 rhi, C3 slo, C3 shi, double gfx, double gfy,
                                   double gfz, int wrapMask = 0, int g = 1) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccBoxPass(
      "peclet::flow::cc_apply_exact_box", e, rlo, rhi, slo, shi, wrapMask, g, BothColors{},
      KOKKOS_LAMBDA(long i, long xp, long xm, long yp, long ym, long zp, long zm) {
        y(i) = cutcellApplyExactCell(x, ox, oy, oz, i, sx, sy, sz, xp, xm, yp, ym, zp, zm, gfx, gfy,
                                     gfz);
      });
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MAC_PRESSURE_OPERATOR_HPP
