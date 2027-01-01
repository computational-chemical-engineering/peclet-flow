/// @file
/// @brief flow — the level kernels of the cut-cell pressure multigrid (CutcellMG).
///
/// What the hierarchy stores and the kernels it launches level by level, outside the solver
/// class: the operator storage precision (MReal, VReal); the coarsening of the face openness and
/// of the outflow-face coefficient planes; the residual r = b - A x (seven-band, face, box,
/// wrapped); the A3 single-rank periodic-wrap passes; average restriction and trilinear /
/// constant prolongation; the FP32 face-operator build. The operator itself (build, smoother,
/// matvec) is in mac_pressure_operator.hpp. Runs on any Kokkos backend.
#ifndef PECLET_FLOW_MG_LEVEL_KERNELS_HPP
#define PECLET_FLOW_MG_LEVEL_KERNELS_HPP

#include <Kokkos_Core.hpp>

#include "mac_cutcell.hpp"
#include "mac_pressure_operator.hpp"
#include "policy.hpp"

namespace peclet::flow {

// Operator/level storage precision. Float (the CUDA-era default) breaks the singular row-sum
// identity A*1=0 at ~eps_f relative per row; under high face-coefficient contrast (order-2
// apertures span 3 decades) the defect on mixed large+tiny rows is amplified to ~eps_f*contrast,
// which perturbs the near-null vector the mean-removal deflation assumes and floors/rebounds the
// CG-family drivers near r/r0 ~ 1e-6 (see doc/collocated_paper_plan.md row 55). The bottom AMG
// already re-sums its diagonal in double for exactly this reason. -DPECLET_FLOW_OPERATOR_DOUBLE
// switches the whole hierarchy to double (A/B instrument; ~2x operator memory).
//
// EVERY store into an FPV/FV must go through MReal, or the switch is silently partial. WO-M found
// three families of hard `(float)` casts that survived the templating and clamped their operator to
// float even in a double build: `IbmSolver::buildAdvStencil` / `buildAdvStencilVar` (the implicit-
// FOU momentum stencil), `IbmSolver::addDragDiagonal` (the CFD-DEM face drag — its symptom was a
// porous steady drag balance stuck at 4.8e-8 in BOTH builds), and five sites in
// `mac_velocity_mg.hpp` (the velocity-MG staircase / upwind-coarse / const-aniso operators and the
// no-slip fold). They now cast to MReal, which is byte-identical when MReal is float.
#ifdef PECLET_FLOW_OPERATOR_DOUBLE
using MReal = double;
#else
using MReal = float;  // operator storage = CUDA mreal
#endif
using FPV = Kokkos::View<MReal*, CCMem>;
using FPC = Kokkos::View<const MReal*, CCMem>;
// The FP32 V-cycle's storage and arithmetic type (doc/vof_projection_cost_design.md §4.4.2).
using VReal = float;  // PRECISION-EXEMPT: FP32 V-cycle preconditioner below the exact FP64 Krylov
                      // (doc/vof_projection_cost_design.md §4)

// coarsen staggered face openness: each coarse face = average of the ratio_b*ratio_c fine sub-faces
// it spans (mg_coarsen_open_avg_k port). gc/gf: coarse/fine block ghost widths (they can differ —
// CA-eligible coarse levels carry g=2). The cell body is the A0 form (§5.2).
template <class CV, class FV>
KOKKOS_INLINE_FUNCTION void coarsenOpenAvgCell(const CV& oxc, const CV& oyc, const CV& ozc,
                                               const FV& oxf, const FV& oyf, const FV& ozf, C3 cext,
                                               C3 fext, int gc, int gf, C3 ratio, int icx, int icy,
                                               int icz) {
  const int rx = ratio.x, ry = ratio.y, rz = ratio.z;
  const int fx0 = rx * icx + gf, fy0 = ry * icy + gf, fz0 = rz * icz + gf;
  const long fsy = fext.x, fsz = (long)fext.x * fext.y;
  auto F = [&](const FV& T, int x, int y, int z) {
    return T((long)x + (long)y * fsy + (long)z * fsz);
  };
  double sx = 0, sy = 0, sz = 0;
  for (int a = 0; a < ry; ++a)
    for (int b = 0; b < rz; ++b)
      sx += F(oxf, fx0, fy0 + a, fz0 + b);
  for (int a = 0; a < rx; ++a)
    for (int b = 0; b < rz; ++b)
      sy += F(oyf, fx0 + a, fy0, fz0 + b);
  for (int a = 0; a < rx; ++a)
    for (int b = 0; b < ry; ++b)
      sz += F(ozf, fx0 + a, fy0 + b, fz0);
  const long ci =
      (long)(icx + gc) + (long)(icy + gc) * cext.x + (long)(icz + gc) * (long)cext.x * cext.y;
  oxc(ci) = sx / (double)(ry * rz);
  oyc(ci) = sy / (double)(rx * rz);
  ozc(ci) = sz / (double)(rx * ry);
}
inline void coarsenOpenAvg(CCField oxc, CCField oyc, CCField ozc, CCConst oxf, CCConst oyf,
                           CCConst ozf, C3 cext, C3 fext, int gc, int gf, C3 cinner, C3 ratio) {
  ccFor3(
      "peclet::flow::coarsen_open", C3{0, 0, 0}, C3{cinner.x, cinner.y, cinner.z},
      KOKKOS_LAMBDA(int icx, int icy, int icz) {
        coarsenOpenAvgCell(oxc, oyc, ozc, oxf, oyf, ozf, cext, fext, gc, gf, ratio, icx, icy, icz);
      });
}

// --- WO-R2 item 1: the OUTFLOW face coefficient on a variable-density operator ----------------
//
// `applyBoundaryOpenness` used to re-impose the literal 1.0 at a Dirichlet (outflow) domain face on
// EVERY level, which under `varRho` overwrote `buildRhoCoeff`'s `open_f * rho0/rho_f` with 1 and
// made the operator row disagree with the projection correction by the full density ratio (WO-R's
// headline defect: the Nusselt film's low-side outlet, `max|w|` 1.455 against a film `u_max` of
// 0.312). The face index convention makes the two sides ASYMMETRIC:
//   * the LOW  domain face of an axis is the INNER index `g`      -> `buildRhoCoeff` (and, on a
//     coarse level, `coarsenOpenAvg`) already wrote the right value there; the fix is simply not
//     to overwrite it.
//   * the HIGH domain face is the GHOST index `dims-g`            -> no kernel writes it, and the
//     periodic/halo ghost fill wraps the opposite boundary's value into it. It must be saved
//     before the fill and restored after (level 0, from the caller's field), and coarsened from
//     the fine level's own restored plane (coarse levels).
// These three helpers do the save / restore / coarsen of ONE domain-face plane. They are only
// reached when the caller sets `setOutflowCoefficient(true)` (the varRho pressure build); with it
// off the literal-1.0 path is untouched and byte-identical.
inline void mgSaveFacePlane(CCField dst, CCConst src, C3 e, int g, int a, int s) {
  CCExec space;
  int dims[3] = {e.x, e.y, e.z};
  long st[3] = {1, (long)e.x, (long)e.x * e.y};
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  const long sa = st[a], sb = st[b], sc = st[c];
  const int bf = (s == 0) ? g : (dims[a] - g);
  const int db = dims[b];
  using MD = MDRange2<CCExec>;
  Kokkos::parallel_for(
      "peclet::flow::mg_save_face_plane", MD(space, {0, 0}, {dims[b], dims[c]}),
      KOKKOS_LAMBDA(int p0, int p1) {
        dst((long)p0 + (long)p1 * db) = src((long)p0 * sb + (long)p1 * sc + (long)bf * sa);
      });
}
inline void mgRestoreFacePlane(CCField dst, CCConst src, C3 e, int g, int a, int s) {
  CCExec space;
  int dims[3] = {e.x, e.y, e.z};
  long st[3] = {1, (long)e.x, (long)e.x * e.y};
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  const long sa = st[a], sb = st[b], sc = st[c];
  const int bf = (s == 0) ? g : (dims[a] - g);
  const int db = dims[b];
  using MD = MDRange2<CCExec>;
  Kokkos::parallel_for(
      "peclet::flow::mg_restore_face_plane", MD(space, {0, 0}, {dims[b], dims[c]}),
      KOKKOS_LAMBDA(int p0, int p1) {
        dst((long)p0 * sb + (long)p1 * sc + (long)bf * sa) = src((long)p0 + (long)p1 * db);
      });
}
// Coarse domain-face plane = the area average of the ratio_b*ratio_c fine sub-faces it spans —
// the same rule `coarsenOpenAvg` applies to every interior face, restricted to the one plane the
// coarsening loop cannot reach (the high side lives on a ghost index). The coarse plane's own
// TRANSVERSE ghost ring is filled by clamping the fine transverse index into range: it is read
// only by the redundant ring rows of a distributed CA (g=2) level's smoother, and it is exact
// whenever the coefficient is constant along the outlet (every constant-density case, and every
// ratio-1 case, so the byte-identity and MPI gates are unaffected).
inline void mgCoarsenFacePlane(CCField oc, CCConst of, C3 cext, C3 fext, int gc, int gf, C3 cinner,
                               C3 ratio, int a, int s) {
  CCExec space;
  int cd[3] = {cext.x, cext.y, cext.z}, fd[3] = {fext.x, fext.y, fext.z};
  int ci[3] = {cinner.x, cinner.y, cinner.z}, rt[3] = {ratio.x, ratio.y, ratio.z};
  long cst[3] = {1, (long)cext.x, (long)cext.x * cext.y};
  long fst[3] = {1, (long)fext.x, (long)fext.x * fext.y};
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  const long csa = cst[a], csb = cst[b], csc = cst[c];
  const long fsa = fst[a], fsb = fst[b], fsc = fst[c];
  const int cbf = (s == 0) ? gc : (cd[a] - gc);
  const int fbf = (s == 0) ? gf : (fd[a] - gf);
  const int rb = rt[b], rc = rt[c];
  const int fdb = fd[b], fdc = fd[c];
  const double inv = 1.0 / (double)(rb * rc);
  using MD = MDRange2<CCExec>;
  Kokkos::parallel_for(
      "peclet::flow::mg_coarsen_face_plane", MD(space, {0, 0}, {cd[b], cd[c]}),
      KOKKOS_LAMBDA(int p0, int p1) {
        const int ib = p0 - gc, ic = p1 - gc;  // coarse INNER indices (negative in the ghost ring)
        double sum = 0.0;
        for (int q0 = 0; q0 < rb; ++q0)
          for (int q1 = 0; q1 < rc; ++q1) {
            int fb = rb * ib + gf + q0, fc = rc * ic + gf + q1;
            fb = fb < 0 ? 0 : (fb >= fdb ? fdb - 1 : fb);
            fc = fc < 0 ? 0 : (fc >= fdc ? fdc - 1 : fc);
            sum += of((long)fb * fsb + (long)fc * fsc + (long)fbf * fsa);
          }
        oc((long)p0 * csb + (long)p1 * csc + (long)cbf * csa) = sum * inv;
      });
  (void)ci;
}

// residual r = b - A x for the float operator (mg_residual_var_k port). A0 cell body (§5.2).
template <class RV, class XV, class BV, class OpV>
KOKKOS_INLINE_FUNCTION void cutcellResidualCell(const RV& r, const XV& x, const BV& b,
                                                const OpV& AC, const OpV& AW, const OpV& AE,
                                                const OpV& AS, const OpV& AN, const OpV& AB,
                                                const OpV& AT, long i, long xp, long xm, long yp,
                                                long ym, long zp, long zm) {
  const double Ax = (double)AC(i) * x(i) + (double)AE(i) * x(xp) + (double)AW(i) * x(xm) +
                    (double)AN(i) * x(yp) + (double)AS(i) * x(ym) + (double)AT(i) * x(zp) +
                    (double)AB(i) * x(zm);
  r(i) = b(i) - Ax;
}
inline void residualCutcell(CCField r, CCConst x, CCConst b, FPC AC, FPC AW, FPC AE, FPC AS, FPC AN,
                            FPC AB, FPC AT, C3 e, int g) {
  ccInnerPass(
      "peclet::flow::cc_residual", e, g, BothColors{}, KOKKOS_LAMBDA(long i, const CcNbrs& w) {
        cutcellResidualCell(r, x, b, AC, AW, AE, AS, AN, AB, AT, i, w.xp, w.xm, w.yp, w.ym, w.zp,
                            w.zm);
      });
}

// Face-form siblings of residualCutcell (A2, see mac_pressure_operator.hpp).
inline void residualCutcellFace(CCField r, CCConst x, CCConst b, FPC AC, FPC AFX, FPC AFY, FPC AFZ,
                                C3 e, int g) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccInnerPass(
      "peclet::flow::cc_residual", e, g, BothColors{}, KOKKOS_LAMBDA(long i, const CcNbrs& w) {
        cutcellResidualFaceCell(r, x, b, AC, AFX, AFY, AFZ, i, sx, sy, sz, w.xp, w.xm, w.yp, w.ym,
                                w.zp, w.zm);
      });
}
// Box form for the distributed overlap (ccBoxPass): rows in [rlo,rhi) skipping [slo,shi), x read
// across the rank-local periodic axes of `wrapMask`. Reads x and b, writes r (no aliasing).
// WARNING: g defaults to 1; with wrapMask != 0 on a g=2 level the caller must pass g = 2.
inline void residualCutcellBoxFace(CCField r, CCConst x, CCConst b, FPC AC, FPC AFX, FPC AFY,
                                   FPC AFZ, C3 e, C3 rlo, C3 rhi, C3 slo, C3 shi, int wrapMask = 0,
                                   int g = 1) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccBoxPass(
      "peclet::flow::cc_residual_box", e, rlo, rhi, slo, shi, wrapMask, g, BothColors{},
      KOKKOS_LAMBDA(long i, const CcNbrs& w) {
        cutcellResidualFaceCell(r, x, b, AC, AFX, AFY, AFZ, i, sx, sy, sz, w.xp, w.xm, w.yp, w.ym,
                                w.zp, w.zm);
      });
}

// --- A3: fused periodic wrap (doc/vof_step_performance_design.md §4.3, §5.4) -------------------
// On a single-rank level whose ghosts a periodic fill would only COPY from the inner cells (no
// outflow face, no overlay on the solve), the smoother, the residual and the Krylov matvec read a
// boundary cell's periodic neighbour directly through the wrapped index instead of from a ghost
// filled by a launch before each pass: per axis a, for inner coordinate k in [g, g+n_a),
//   minus neighbour = (k == g)         ? i + (n_a-1) s_a : i - s_a
//   plus  neighbour = (k == g+n_a-1)   ? i - (n_a-1) s_a : i + s_a.
// That is the very cell the fill copies into the ghost, so a read-only pass (residual, matvec)
// reads the identical value. A red-black colour pass does too exactly when every inner dimension is
// EVEN: the wrapped neighbour then has the other colour, which this pass does not update, so it
// still holds the value the fill copied before the pass (the caller checks the parity). Only the
// field being smoothed or applied is wrapped; the coefficients are static over a solve and are read
// at their ghost indices as before (AFX(i+sx) at the high ghost holds the periodic face, and a wall
// face's coefficient is 0 there, multiplying the wrapped value exactly as it multiplied the ghost).
// (CcNbrs lives in mac_cutcell.hpp, beside K3's per-axis ccMaskNbrs.)
KOKKOS_INLINE_FUNCTION CcNbrs ccWrapNbrs(int lx, int ly, int lz, C3 n, int g, long i, long sy,
                                         long sz) {
  CcNbrs w;
  w.xm = (lx == g) ? i + (long)(n.x - 1) : i - 1;
  w.xp = (lx == g + n.x - 1) ? i - (long)(n.x - 1) : i + 1;
  w.ym = (ly == g) ? i + (long)(n.y - 1) * sy : i - sy;
  w.yp = (ly == g + n.y - 1) ? i - (long)(n.y - 1) * sy : i + sy;
  w.zm = (lz == g) ? i + (long)(n.z - 1) * sz : i - sz;
  w.zp = (lz == g + n.z - 1) ? i - (long)(n.z - 1) * sz : i + sz;
  return w;
}
// S (doc/vof_projection_cost_design.md §9, WO-S): the host row of an A3 wrap kernel with the row
// ends PEELED. Per row the y/z neighbour offsets once (ccWrapNbrs' selects, loop-invariant in a
// row); the first and last cell of the row take ccWrapNbrs (today's body); the interior reads
// i +- 1, so the x-neighbour loads are affine instead of gathers. Same cells, same body, same
// operands: bitwise to the ccWrapNbrs form. `cell(i, xp, xm, yp, ym, zp, zm)` is called for the
// cells lx = lx0, lx0 + step, ... <= g + n.x - 1 of the row (step 2: one colour of the smoother).
template <class Cell>
KOKKOS_INLINE_FUNCTION void ccWrapRowPeeled(int ly, int lz, C3 e, C3 n, int g, int lx0, int step,
                                            const Cell& cell) {
  const long sy = e.x, sz = (long)e.x * e.y;
  const long base = (long)ly * sy + (long)lz * sz;
  const long dym = (ly == g) ? (long)(n.y - 1) * sy : -sy;
  const long dyp = (ly == g + n.y - 1) ? -(long)(n.y - 1) * sy : sy;
  const long dzm = (lz == g) ? (long)(n.z - 1) * sz : -sz;
  const long dzp = (lz == g + n.z - 1) ? -(long)(n.z - 1) * sz : sz;
  const int lxLast = g + n.x - 1;
  if (lx0 > lxLast)
    return;
  const int last = lx0 + ((lxLast - lx0) / step) * step;  // the row's last cell of the pass
  auto scalar = [&](int lx) {
    const long i = (long)lx + base;
    const CcNbrs w = ccWrapNbrs(lx, ly, lz, n, g, i, sy, sz);
    cell(i, w.xp, w.xm, w.yp, w.ym, w.zp, w.zm);
  };
  int lo = lx0, hi = last;  // inclusive
  if (lo == g) {
    scalar(lo);
    lo += step;
  }
  const bool peelLast = hi == lxLast && hi >= lo;
  if (peelLast)
    hi -= step;
  PECLET_FLOW_OMP_SIMD  // same as the unpeeled loop: independent cells
      for (int lx = lo; lx <= hi; lx += step) {
    const long i = (long)lx + base;
    cell(i, i + 1, i - 1, i + dyp, i + dym, i + dzp, i + dzm);
  }
  if (peelLast)
    scalar(lxLast);
}
// Every inner cell of a wrap kernel on a host backend, row-peeled (ccFor3's host structure: the
// (y, z) row partition, the serial cutoff). ccWrapRowPeeled and this launch remain for the FP32
// passes of mg_fp32_vcycle.hpp; the FP64 passes below launch through ccInnerPass.
template <class Cell>
inline void ccWrapForPeeled(const char* name, C3 e, C3 n, int g, const Cell& cell) {
  CCExec space;
  const int nyi = e.y - 2 * g, nzi = e.z - 2 * g;
  const long rows = (long)nyi * nzi;
  auto row = [=](long t) {
    ccWrapRowPeeled(g + (int)(t % nyi), g + (int)(t / nyi), e, n, g, g, 1, cell);
  };
  if (hostRunSerial(rows * (e.x - 2 * g))) {
    const HostSerialRegion serialRegion(name, "@serial");  // WO-T
    for (long t = 0; t < rows; ++t)
      row(t);
    return;
  }
  Kokkos::parallel_for(name, Kokkos::RangePolicy<CCExec>(space, 0, rows), row);
}
// The A3 passes (ccInnerWrapPass). n = the level's inner dims, e - 2g (the pass derives them from e
// and g); for the smoother every one of them even.
inline void cutcellSmoothColorFaceWrap(CCField phi, CCConst b, FPC AC, FPC AFX, FPC AFY, FPC AFZ,
                                       C3 e, [[maybe_unused]] C3 n, C3 og, int g, int color) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccInnerWrapPass(
      "peclet::flow::cc_smooth", e, g, OneColor{og, color}, KOKKOS_LAMBDA(long i, const CcNbrs& w) {
        cutcellSmoothFaceCell(phi, b, AC, AFX, AFY, AFZ, i, sx, sy, sz, w.xp, w.xm, w.yp, w.ym,
                              w.zp, w.zm);
      });
}
inline void residualCutcellFaceWrap(CCField r, CCConst x, CCConst b, FPC AC, FPC AFX, FPC AFY,
                                    FPC AFZ, C3 e, [[maybe_unused]] C3 n, int g) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccInnerWrapPass(
      "peclet::flow::cc_residual", e, g, BothColors{}, KOKKOS_LAMBDA(long i, const CcNbrs& w) {
        cutcellResidualFaceCell(r, x, b, AC, AFX, AFY, AFZ, i, sx, sy, sz, w.xp, w.xm, w.yp, w.ym,
                                w.zp, w.zm);
      });
}
inline void applyCutcellOpFaceWrap(CCField y, CCConst x, FPC AC, FPC AFX, FPC AFY, FPC AFZ, C3 e,
                                   [[maybe_unused]] C3 n, int g) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccInnerWrapPass(
      "peclet::flow::cc_apply", e, g, BothColors{}, KOKKOS_LAMBDA(long i, const CcNbrs& w) {
        y(i) = cutcellApplyFaceCell(x, AC, AFX, AFY, AFZ, i, sx, sy, sz, w.xp, w.xm, w.yp, w.ym,
                                    w.zp, w.zm);
      });
}
inline void applyCutcellOpExactWrap(CCField y, CCConst x, CCConst ox, CCConst oy, CCConst oz, C3 e,
                                    [[maybe_unused]] C3 n, int g, double gfx, double gfy,
                                    double gfz) {
  const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
  ccInnerWrapPass(
      "peclet::flow::cc_apply_exact", e, g, BothColors{}, KOKKOS_LAMBDA(long i, const CcNbrs& w) {
        y(i) = cutcellApplyExactCell(x, ox, oy, oz, i, sx, sy, sz, w.xp, w.xm, w.yp, w.ym, w.zp,
                                     w.zm, gfx, gfy, gfz);
      });
}

// average restriction (coarse = mean of ratio^3 fine children; mg_restrict_k) + trilinear
// prolongation (added to fine; mg_prolong_k). Both over inner cells. gc/gf: coarse/fine block
// ghost widths (CA-eligible coarse levels carry g=2, so they can differ across one transfer).
// A0 cell bodies (§5.2).
template <class CV, class FV>
KOKKOS_INLINE_FUNCTION void restrictAvgCell(const CV& coarse, const FV& fine, C3 cext, C3 fext,
                                            int gc, int gf, C3 ratio, int icx, int icy, int icz) {
  const long fsy = fext.x, fsz = (long)fext.x * fext.y;
  double s = 0;
  for (int dz = 0; dz < ratio.z; ++dz)
    for (int dy = 0; dy < ratio.y; ++dy)
      for (int dx = 0; dx < ratio.x; ++dx) {
        const int fx = ratio.x * icx + dx + gf, fy = ratio.y * icy + dy + gf,
                  fz = ratio.z * icz + dz + gf;
        s += fine((long)fx + (long)fy * fsy + (long)fz * fsz);
      }
  const long ci =
      (long)(icx + gc) + (long)(icy + gc) * cext.x + (long)(icz + gc) * (long)cext.x * cext.y;
  coarse(ci) = s / (double)(ratio.x * ratio.y * ratio.z);
}
template <class FV, class CV>
KOKKOS_INLINE_FUNCTION void prolongAddCell(const FV& fine, const CV& coarse, C3 fext, C3 cext,
                                           int gf, int gc, C3 ratio, int ifx, int ify, int ifz) {
  // The coarse sample coordinate is 0.5*ifine - 0.25 + gc on a coarsened axis (ratio 2) and
  // ifine + gc on a kept one (ratio 1); its floor is the lower coarse index and its fraction the
  // weight. §14 H-2: both in integer arithmetic. The coordinate is exact in double, so its floor
  // and fraction are exactly
  //   ratio 2: x0 = (i >> 1) + gc - 1 + (i & 1),  w = 0.25 (i odd) or 0.75 (i even);
  //   ratio 1: x0 = i + gc,                        w = 0,
  // and the interpolation below (textually unchanged) sees the same operands -- bit-identical,
  // without three floors and six FP <-> int conversions per fine cell.
  const int x0 = (ratio.x == 2) ? (ifx >> 1) + gc - 1 + (ifx & 1) : ifx + gc;
  const int y0 = (ratio.y == 2) ? (ify >> 1) + gc - 1 + (ify & 1) : ify + gc;
  const int z0 = (ratio.z == 2) ? (ifz >> 1) + gc - 1 + (ifz & 1) : ifz + gc;
  const double wx = (ratio.x == 2) ? ((ifx & 1) ? 0.25 : 0.75) : 0.0;
  const double wy = (ratio.y == 2) ? ((ify & 1) ? 0.25 : 0.75) : 0.0;
  const double wz = (ratio.z == 2) ? ((ifz & 1) ? 0.25 : 0.75) : 0.0;
  const long sy = cext.x, sz = (long)cext.x * cext.y;
  auto C = [&](int xx, int yy, int zz) { return coarse((long)xx + (long)yy * sy + (long)zz * sz); };
  const double c00 = C(x0, y0, z0) * (1 - wx) + C(x0 + 1, y0, z0) * wx;
  const double c10 = C(x0, y0 + 1, z0) * (1 - wx) + C(x0 + 1, y0 + 1, z0) * wx;
  const double c01 = C(x0, y0, z0 + 1) * (1 - wx) + C(x0 + 1, y0, z0 + 1) * wx;
  const double c11 = C(x0, y0 + 1, z0 + 1) * (1 - wx) + C(x0 + 1, y0 + 1, z0 + 1) * wx;
  const double c0 = c00 * (1 - wy) + c10 * wy, c1 = c01 * (1 - wy) + c11 * wy;
  const long fi =
      (long)(ifx + gf) + (long)(ify + gf) * fext.x + (long)(ifz + gf) * (long)fext.x * fext.y;
  fine(fi) += c0 * (1 - wz) + c1 * wz;
}
// doc/mg_depth_policy.md A3.3 item 1: the piecewise-constant prolongation P = (prod ratio) R^T of
// the average restriction (added to fine) -- every fine inner cell adds its coarse parent's value,
// parent index i >> 1 on a ratio-2 axis, i on a kept one. Reads no coarse ghost.
template <class FV, class CV>
KOKKOS_INLINE_FUNCTION void prolongConstAddCell(const FV& fine, const CV& coarse, C3 fext, C3 cext,
                                                int gf, int gc, C3 ratio, int ifx, int ify,
                                                int ifz) {
  const int cx = ((ratio.x == 2) ? (ifx >> 1) : ifx) + gc;
  const int cy = ((ratio.y == 2) ? (ify >> 1) : ify) + gc;
  const int cz = ((ratio.z == 2) ? (ifz >> 1) : ifz) + gc;
  const long ci = (long)cx + (long)cy * cext.x + (long)cz * (long)cext.x * cext.y;
  const long fi =
      (long)(ifx + gf) + (long)(ify + gf) * fext.x + (long)(ifz + gf) * (long)fext.x * fext.y;
  fine(fi) += coarse(ci);
}
// The subtract half of CutcellMG::removeMean (A0 cell body).
template <class FV, class AV>
KOKKOS_INLINE_FUNCTION void meanSubtractCell(const FV& f, const AV& ac, long i, double mean) {
  if (ac(i) > 1e-30f)
    f(i) -= mean;
}
inline void restrictAvg(CCField coarse, CCConst fine, C3 cext, C3 fext, int gc, int gf, C3 cinner,
                        C3 ratio) {
  ccFor3(
      "peclet::flow::restrict", C3{0, 0, 0}, C3{cinner.x, cinner.y, cinner.z},
      KOKKOS_LAMBDA(int icx, int icy, int icz) {
        restrictAvgCell(coarse, fine, cext, fext, gc, gf, ratio, icx, icy, icz);
      });
}
// A5 (doc/vof_step_performance_design.md §5.5): restrictAvg that also zeroes the coarse ITERATE on
// the same inner cells in the same kernel, replacing the full-array zero fill of `cs.x` the V-cycle
// launched after the restriction. The coarse ghosts are no longer zeroed; every consumer fills,
// wrap-reads or overwrites them first (the smoother and the residual fill or wrap before reading,
// GraphAMG writes the whole array). VelocityMG keeps the plain restrictAvg.
inline void restrictAvgZeroX(CCField coarse, CCField coarseX, CCConst fine, C3 cext, C3 fext,
                             int gc, int gf, C3 cinner, C3 ratio) {
  ccFor3(
      "peclet::flow::restrict", C3{0, 0, 0}, C3{cinner.x, cinner.y, cinner.z},
      KOKKOS_LAMBDA(int icx, int icy, int icz) {
        restrictAvgCell(coarse, fine, cext, fext, gc, gf, ratio, icx, icy, icz);
        coarseX((long)(icx + gc) + (long)(icy + gc) * cext.x +
                (long)(icz + gc) * (long)cext.x * cext.y) = 0.0;
      });
}
// D (doc/vof_projection_cost_design.md §4.4.2): the FP32 V-cycle's face weights
// WX = fl32(t_x), t_x = ox * gfx (POSITIVE; likewise y, z) over [0, ext), from the operands of
// cutcellBuildFaceOpCell. `fp64` selects what the same kernel also writes of the FP64 operator:
// kOpFp64Full = the face form with that cell body, unchanged (setOpenness's build);
// kOpFp64Diag = AC alone, by cutcellBuildFaceOpCell's identical expression over the same box (the
// level-0 build while the FP64 V-cycle data are deferred, §4.4.7: AC stays the fluid predicate);
// kOpFp64None = only the weights (the precision setter's rebuild; a deferred coarse level).
// A face weight t of the box that violates t == 0 || 1e-30 <= t <= 1e30 (the face-range check,
// §4.4.1 (5)) sets the device flag *bad to 1 (the caller zeroed it); no host reduction, so the
// build does not block (CutcellMG reads the flags once, at the next solve's eligibility check).
enum : int { kOpFp64None = 0, kOpFp64Diag = 1, kOpFp64Full = 2 };
template <class OpV, class WV>
inline void buildCutcellOpFaceFp32(OpV AC, OpV AFX, OpV AFY, OpV AFZ, WV WX, WV WY, WV WZ,
                                   CCConst ox, CCConst oy, CCConst oz, C3 e, int gb, double gfx,
                                   double gfy, double gfz, int fp64, int* bad) {
  ccForRows3(
      "peclet::flow::cc_build_op", C3{0, 0, 0}, C3{e.x, e.y, e.z},
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        if (fp64 != kOpFp64None) {
          const bool diag =
              lx >= gb && lx < e.x - gb && ly >= gb && ly < e.y - gb && lz >= gb && lz < e.z - gb;
          if (fp64 == kOpFp64Full)
            cutcellBuildFaceOpCell(AC, AFX, AFY, AFZ, ox, oy, oz, i, sx, sy, sz, gfx, gfy, gfz,
                                   diag);
          else if (diag) {  // cutcellBuildFaceOpCell's AC, the identical expression
            const double tw = ox(i) * gfx, ts = oy(i) * gfy, tb = oz(i) * gfz;
            const double te = ox(i + sx) * gfx;
            const double tn = oy(i + sy) * gfy;
            const double tt = oz(i + sz) * gfz;
            AC(i) = te + tw + tn + ts + tt + tb;
          }
        }
        const double tw = ox(i) * gfx;
        const double ts = oy(i) * gfy;
        const double tb = oz(i) * gfz;
        WX(i) = (VReal)tw;
        WY(i) = (VReal)ts;
        WZ(i) = (VReal)tb;
        const bool okw = tw == 0.0 || (tw >= 1e-30 && tw <= 1e30);
        const bool oks = ts == 0.0 || (ts >= 1e-30 && ts <= 1e30);
        const bool okb = tb == 0.0 || (tb >= 1e-30 && tb <= 1e30);
        if (!(okw && oks && okb))
          Kokkos::atomic_max(bad, 1);
      });
}
inline void prolongAdd(CCField fine, CCConst coarse, C3 fext, C3 cext, int gf, int gc, C3 finner,
                       C3 ratio) {
  ccFor3(
      "peclet::flow::prolong", C3{0, 0, 0}, C3{finner.x, finner.y, finner.z},
      KOKKOS_LAMBDA(int ifx, int ify, int ifz) {
        prolongAddCell(fine, coarse, fext, cext, gf, gc, ratio, ifx, ify, ifz);
      });
}
// A3.3 item 1: prolongAdd's piecewise-constant form (the symmetric pressure V-cycle).
inline void prolongConstAdd(CCField fine, CCConst coarse, C3 fext, C3 cext, int gf, int gc,
                            C3 finner, C3 ratio) {
  ccFor3(
      "peclet::flow::prolong_const", C3{0, 0, 0}, C3{finner.x, finner.y, finner.z},
      KOKKOS_LAMBDA(int ifx, int ify, int ifz) {
        prolongConstAddCell(fine, coarse, fext, cext, gf, gc, ratio, ifx, ify, ifz);
      });
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MG_LEVEL_KERNELS_HPP
