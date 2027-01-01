/// @file
/// @brief flow — portable (Kokkos) cut-cell pressure-operator face openness from an SDF.
///
/// Kokkos port of mac_cutcell.cuh: the gradient-normalised masked fluid fraction (cc_fraction_core)
/// + trilinear SDF sampling, producing the staggered face openness ox/oy/oz (ox[i] = openness of
/// the -x face of cell i) over the extended (inner+ghost) block. Faithful copy of the fraction
/// math. KOKKOS_INLINE_FUNCTION so it is shared with the host reference. Runs on any Kokkos
/// backend.
#ifndef PECLET_FLOW_MAC_CUTCELL_HPP
#define PECLET_FLOW_MAC_CUTCELL_HPP

#include <cstdlib>
#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "policy.hpp"

namespace peclet::flow {

using CCExec = Kokkos::DefaultExecutionSpace;
using CCMem = CCExec::memory_space;
using CCField = Kokkos::View<double*, CCMem>;
using CCConst = Kokkos::View<const double*, CCMem>;

// The EXACT level-0 operator apply — P1 of the defect-correction campaign
// (docs/DEFECT_CORRECTION_PLAN.md). PER SOLVER (`set_pressure_exact_residual`): off at
// construction, byte-identical when off, and turned ON by `enable_vof`.
//
// The rule: the residual and the Krylov matvec use the EXACT operator in double, in flux form;
// everything below that line is a preconditioner and may stay float. With the gate on, the
// level-0 matvec (matvecOverlap, the choke point for solvePCG and the flexible PCG) applies
// applyCutcellOpExact -- matrix-free from the double face openness Level::ox/oy/oz that
// buildCutcellOp assembles the float bands from -- so the Krylov fixed point becomes A_exact by
// construction and the float hierarchy is demoted to a pure preconditioner, whose errors change
// the convergence RATE and never the fixed point.
//
// Nothing inside vcycle() changes: residualCutcell, the smoother, restriction, the CA ring and
// the AMG bottom all keep the float bands on purpose.
//
// `IbmSolver::enableVof` turns it ON (measured: on Hysing case 2 it removes 7.5 orders of the
// projected flux divergence, 1.85e-03 -> 5.15e-11, and moves the iteration count, the step count,
// the dt-limit census and both published functionals by nothing at all — the float `A*1 != 0`
// defect is exactly what a moving interface's coefficient contrast amplifies).
// `set_pressure_exact_residual(False)` after `enable_vof` is the ablation.

// P2 shares this gate: the star overlay's additive delta (star_elimination.hpp) is part of the
// same level-0 operator, so "the matvec is exact" has to mean the overlay too or the composed
// operator is still the float one.

struct C3 {
  int x, y, z;
};

// Masked fluid fraction of a face from its SDF samples (centre + 6 axis neighbours). type 1/2/3 =
// x/y/z face. (sd<=0 => closed.) Verbatim from cc_fraction_core.
KOKKOS_INLINE_FUNCTION double ccFractionCore(double sd, double sxp, double sxm, double syp,
                                             double sym, double szp, double szm, int type,
                                             double dx, double dy, double dz) {
  if (sd <= 0.0)
    return 0.0;
  const double gx = (sxp - sxm) / (2.0 * dx), gy = (syp - sym) / (2.0 * dy),
               gz = (szp - szm) / (2.0 * dz);
  double gmag = Kokkos::sqrt(gx * gx + gy * gy + gz * gz);
  if (gmag < 1e-6)
    gmag = 1e-6;
  const double nx = gx / gmag, ny = gy / gmag, nz = gz / gmag;
  double denom = (type == 1)   ? (Kokkos::fabs(ny) * dy + Kokkos::fabs(nz) * dz)
                 : (type == 2) ? (Kokkos::fabs(nx) * dx + Kokkos::fabs(nz) * dz)
                               : (Kokkos::fabs(nx) * dx + Kokkos::fabs(ny) * dy);
  if (denom < 1e-9)
    denom = 1e-9;
  double frac = 0.5 + sd / denom;
  if (frac < 0.0)
    frac = 0.0;
  if (frac > 1.0)
    frac = 1.0;
  return frac;
}

KOKKOS_INLINE_FUNCTION double ccSampleExt(CCConst sdf, C3 ext, double x, double y, double z) {
  const double fx = Kokkos::floor(x), fy = Kokkos::floor(y), fz = Kokkos::floor(z);
  const double wx = x - fx, wy = y - fy, wz = z - fz;
  int x0 = (int)fx, y0 = (int)fy, z0 = (int)fz;
  auto cl = [](int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); };
  const int x1 = cl(x0 + 1, ext.x), y1 = cl(y0 + 1, ext.y), z1 = cl(z0 + 1, ext.z);
  x0 = cl(x0, ext.x);
  y0 = cl(y0, ext.y);
  z0 = cl(z0, ext.z);
  const long sy = ext.x, sz = static_cast<long>(ext.x) * ext.y;
  auto F = [&](int xx, int yy, int zz) {
    return sdf(static_cast<long>(xx) + static_cast<long>(yy) * sy + static_cast<long>(zz) * sz);
  };
  const double c00 = F(x0, y0, z0) * (1 - wx) + F(x1, y0, z0) * wx;
  const double c10 = F(x0, y1, z0) * (1 - wx) + F(x1, y1, z0) * wx;
  const double c01 = F(x0, y0, z1) * (1 - wx) + F(x1, y0, z1) * wx;
  const double c11 = F(x0, y1, z1) * (1 - wx) + F(x1, y1, z1) * wx;
  const double c0 = c00 * (1 - wy) + c10 * wy, c1 = c01 * (1 - wy) + c11 * wy;
  return c0 * (1 - wz) + c1 * wz;
}

KOKKOS_INLINE_FUNCTION double ccFaceOpen(CCConst sdf, C3 ext, double fx, double fy, double fz,
                                         int type, double dx, double dy, double dz) {
  const double sd = ccSampleExt(sdf, ext, fx, fy, fz);
  if (sd <= 0.0)
    return 0.0;
  const double e = 1.0;
  return ccFractionCore(
      sd, ccSampleExt(sdf, ext, fx + e, fy, fz), ccSampleExt(sdf, ext, fx - e, fy, fz),
      ccSampleExt(sdf, ext, fx, fy + e, fz), ccSampleExt(sdf, ext, fx, fy - e, fz),
      ccSampleExt(sdf, ext, fx, fy, fz + e), ccSampleExt(sdf, ext, fx, fy, fz - e), type, dx, dy,
      dz);
}

// Fluid fraction (sd >= 0 = fluid) of a triangle with linear vertex values (a, b, c): the exact
// linear-simplex level-set area fraction. Denominators (x-y)(x-z) are strictly positive whenever
// the signs are mixed (x is the odd one out), guarded against exact-zero degeneracies.
KOKKOS_INLINE_FUNCTION double ccTriFrac(double a, double b, double c) {
  const bool pa = a >= 0.0, pb = b >= 0.0, pc = c >= 0.0;
  const int np = (pa ? 1 : 0) + (pb ? 1 : 0) + (pc ? 1 : 0);
  if (np == 3)
    return 1.0;
  if (np == 0)
    return 0.0;
  double x, y, z;
  if (np == 1) {  // rotate the positive vertex into x
    if (pa) {
      x = a;
      y = b;
      z = c;
    } else if (pb) {
      x = b;
      y = c;
      z = a;
    } else {
      x = c;
      y = a;
      z = b;
    }
    const double den = (x - y) * (x - z);
    return den > 1e-300 ? (x * x) / den : 1.0;
  }
  // np == 2: rotate the negative vertex into x
  if (!pa) {
    x = a;
    y = b;
    z = c;
  } else if (!pb) {
    x = b;
    y = c;
    z = a;
  } else {
    x = c;
    y = a;
    z = b;
  }
  const double den = (x - y) * (x - z);
  return 1.0 - (den > 1e-300 ? (x * x) / den : 1.0);
}

// MARCHING-SQUARES face openness (setApertureOrder(2), 2026-08-26): the O(h^2) upgrade of
// ccFaceOpen motivated by the measured convexity bias of the one-sample linear model (the
// tangent-plane estimate over-closes apertures on convex solids by +0.59%/+0.27% in bed
// permeability at R=8/12, decaying ~h^2 -- flow doc/collocated_paper_plan.md row 51). Five
// trilinear samples per face (4 corners + center), triangle-fan decomposition (4 triangles of
// area 1/4 around the center sample -- no marching-squares saddle ambiguity), exact linear
// fraction per triangle. Sub-resolution floor 1e-6 (measured lesson: alpha ~ 1e-12 rows from
// exact geometry destroy the operator conditioning; the crude model's clip was an accidental
// regularizer -- the floor makes the regularization explicit). Floor VALUE 1e-3 (2026-08-26):
// 1e-6 measured insufficient -- alpha in [1e-6, 1e-2] rows drag plain RB-GS (levels=1) to a
// ~1e-4 divergence floor within test budgets (redistribute_mpi_np4); a face open by <0.1% of
// its area carries no resolved flux, so snapping it closed costs nothing measurable.
KOKKOS_INLINE_FUNCTION double ccFaceOpenMS(CCConst sdf, C3 ext, double fx, double fy, double fz,
                                           int type) {
  const double e = 0.5;
  double t1x = 0, t1y = 0, t1z = 0, t2x = 0, t2y = 0, t2z = 0;  // tangent half-offsets
  if (type == 1) {
    t1y = e;
    t2z = e;
  } else if (type == 2) {
    t1x = e;
    t2z = e;
  } else {
    t1x = e;
    t2y = e;
  }
  const double ccg = ccSampleExt(sdf, ext, fx, fy, fz);
  if (ccg <= 0.0)
    return 0.0;  // CENTER GATE (DOF-support consistency, kept from order 1): a face whose
                 // staggered velocity point is solid has a MASKED u DOF -- an alpha > 0 aperture
                 // there is a constraint the projection cannot act on (measured: dropping this
                 // gate leaves an uncorrectable ~1.6e-4 divergence floor under plain RB-GS,
                 // redistribute_mpi_np4). The marching-squares fraction below only refines the
                 // AREA of center-fluid faces -- which is where the convexity bias lived.
  const double c00 = ccSampleExt(sdf, ext, fx - t1x - t2x, fy - t1y - t2y, fz - t1z - t2z);
  const double c10 = ccSampleExt(sdf, ext, fx + t1x - t2x, fy + t1y - t2y, fz + t1z - t2z);
  const double c11 = ccSampleExt(sdf, ext, fx + t1x + t2x, fy + t1y + t2y, fz + t1z + t2z);
  const double c01 = ccSampleExt(sdf, ext, fx - t1x + t2x, fy - t1y + t2y, fz - t1z + t2z);
  const double cc = ccg;
  const double frac = 0.25 * (ccTriFrac(c00, c10, cc) + ccTriFrac(c10, c11, cc) +
                              ccTriFrac(c11, c01, cc) + ccTriFrac(c01, c00, cc));
  if (frac < 1e-3)
    return 0.0;
  if (frac > 1.0 - 1e-12)
    return 1.0;
  return frac;
}

// Fill staggered face openness over the whole extended block (ox[i] = -x face of cell i, etc.).
// order 1 = the shipped one-sample linear model (byte-identical default); order 2 =
// marching-squares (ccFaceOpenMS).
inline void buildOpenness(CCField ox, CCField oy, CCField oz, CCConst sdf, C3 ext, double dx,
                          double dy, double dz, int order = 1) {
  CCExec space;
  using MD = MDRange3<CCExec>;
  if (order >= 2) {
    Kokkos::parallel_for(
        "peclet::flow::cc_open_ms", MD(space, {0, 0, 0}, {ext.x, ext.y, ext.z}),
        KOKKOS_LAMBDA(int lx, int ly, int lz) {
          const long i = static_cast<long>(lx) + static_cast<long>(ly) * ext.x +
                         static_cast<long>(lz) * static_cast<long>(ext.x) * ext.y;
          ox(i) = ccFaceOpenMS(sdf, ext, lx - 0.5, ly, lz, 1);
          oy(i) = ccFaceOpenMS(sdf, ext, lx, ly - 0.5, lz, 2);
          oz(i) = ccFaceOpenMS(sdf, ext, lx, ly, lz - 0.5, 3);
        });
    return;
  }
  Kokkos::parallel_for(
      "peclet::flow::cc_open", MD(space, {0, 0, 0}, {ext.x, ext.y, ext.z}),
      KOKKOS_LAMBDA(int lx, int ly, int lz) {
        const long i = static_cast<long>(lx) + static_cast<long>(ly) * ext.x +
                       static_cast<long>(lz) * static_cast<long>(ext.x) * ext.y;
        ox(i) = ccFaceOpen(sdf, ext, lx - 0.5, ly, lz, 1, dx, dy, dz);
        oy(i) = ccFaceOpen(sdf, ext, lx, ly - 0.5, lz, 2, dx, dy, dz);
        oz(i) = ccFaceOpen(sdf, ext, lx, ly, lz - 0.5, 3, dx, dy, dz);
      });
}

// Re-derive ONE staggered face-openness plane: component `a` at the HIGH domain-face index
// (ext.a - g) along axis a. SCALING_ISSUES #3: that index is a GHOST index, so the distributed
// openness halo exchange overwrites it with the periodic wrap of the opposite boundary -- which at
// a non-periodic domain face is another boundary's aperture, not this one's. It is the face the
// divergence weights the outgoing flux by AND (since the Dirichlet row carries the aperture) the
// one the operator reads, so it has to be the geometry's own value. `buildOpenness` had it right
// before the exchange; this re-derives it from the same (already exchanged, already
// domain-extended) SDF rather than keeping a save buffer alive across a per-step set_solid.
inline void buildOpennessHighFace(CCField oa, CCConst sdf, C3 ext, int g, int a, double dx,
                                  double dy, double dz, int order = 1) {
  CCExec space;
  const int dims[3] = {ext.x, ext.y, ext.z};
  const long st[3] = {1, (long)ext.x, (long)ext.x * ext.y};
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  const long sa = st[a], sb = st[b], sc = st[c];
  const int bf = dims[a] - g;
  const int type = a + 1;
  using MD = MDRange2<CCExec>;
  Kokkos::parallel_for(
      "peclet::flow::cc_open_high_face", MD(space, {0, 0}, {dims[b], dims[c]}),
      KOKKOS_LAMBDA(int p0, int p1) {
        double q[3];
        q[a] = (double)bf - 0.5;
        q[b] = (double)p0;
        q[c] = (double)p1;
        const long i = (long)p0 * sb + (long)p1 * sc + (long)bf * sa;
        oa(i) = (order >= 2) ? ccFaceOpenMS(sdf, ext, q[0], q[1], q[2], type)
                             : ccFaceOpen(sdf, ext, q[0], q[1], q[2], type, dx, dy, dz);
      });
}

// HOST-only serial cutoff: below this many cells an OpenMP launch costs more than the work it does
// (fork/join is ~20-30 us at 24 threads), so run the loop sequentially instead. That is
// BIT-IDENTICAL for elementwise kernels and for colored sweeps (same-color cells are independent,
// so the order within a sweep is irrelevant); reductions are deliberately NOT cut over — that would
// change the FP summation order with the block size, and the multi-rank bit-exactness contract is
// worth more than the microseconds. The device path never sees this (hostRunSerial is false there).
//
// MEASURED (5965WX, 24 threads, per-level V-cycle timer): the win lives almost entirely in the MG's
// BOTTOM level, which fires ~24 trivial launches per V-cycle — 64^3/rank L4(4^3): 0.018 -> 0.007 s
// per 50 V-cycles, ~8% of the whole V-cycle; 128^3/rank ~1.5%; 256^3/rank (the fat-rank target
// size) ~0.2%, i.e. below run-to-run noise. A LARGER cutoff back-fires (131072 serializes levels
// with real work: 64^3 projection 16.6 -> 20.6 ms/step), so keep it small.
inline constexpr long kHostSerialCellCutoff = 8192L;
// A one-cell x-run costs about 8 streamed cells (5965WX: serial pass 54 us = 7936 cells x 1.5 ns
// + 3840 runs x 11 ns); ccBoxShellRuns' shell branch adds this per x-run to its serial test
// (doc/vof_distributed_partition_design.md §13.4(1), WO-A).
inline constexpr long kShellRunCells = 8L;
// True when a host launch of `cells` cells should run sequentially instead (always false on
// device).
inline bool hostRunSerial(long cells) {
  if constexpr (std::is_same_v<typename CCExec::memory_space, Kokkos::HostSpace>)
    return cells > 0 && cells < kHostSerialCellCutoff;
  else
    return false;
}

// WO-T (doc/vof_distributed_partition_design.md §13.6): names a host serial run in the profile.
// A hostRunSerial(...) true branch runs its loop outside any Kokkos launch, so a tool sees no
// kernel there; this guard brackets the loop in the region "<launch name>@serial" when a profiling
// library is loaded, and does nothing otherwise (one bool test, no allocation). It touches no data:
// the loop's bits are unchanged.
class HostSerialRegion {
 public:
  // `region` is the full region name, a string literal ("peclet::flow::<launch>@serial").
  explicit HostSerialRegion(const char* region) : on_(Kokkos::Tools::profileLibraryLoaded()) {
    if (on_)
      Kokkos::Profiling::pushRegion(region);
  }
  // A helper whose launch name is its caller's: the region is launch + "@serial", built only
  // when a tool is loaded.
  HostSerialRegion(const char* launch, const char* suffix)
      : on_(Kokkos::Tools::profileLibraryLoaded()) {
    if (on_)
      Kokkos::Profiling::pushRegion(std::string(launch) + suffix);
  }
  ~HostSerialRegion() {
    if (on_)
      Kokkos::Profiling::popRegion();
  }
  HostSerialRegion(const HostSerialRegion&) = delete;
  HostSerialRegion& operator=(const HostSerialRegion&) = delete;

 private:
  bool on_;
};

// The host launch rule (doc/vof_step_performance_design.md §4.5, "rule H"): a 3-D elementwise
// kernel is ONE cell body `f(x, y, z)`, launched
//   * on a device backend as MDRange3 with the default tiling (unchanged), and
//   * on a host backend as a RangePolicy over the (y, z) ROWS of the box, with the x loop inside
//     (a "pencil"), serially below kHostSerialCellCutoff cells.
// The host MDRange it replaces (even with the {nx,2,2} row tiles this helper used to pass) cost
// 2.4x a flat x loop in the MDRange tile machinery. The rows are statically partitioned over the
// threads, identically for every kernel of the same box, so a thread keeps touching the same rows.
// Elementwise kernels are order-independent, so every launch form is byte-identical.
//
// ccFor3 marks the x loop `omp simd`. CONTRACT (§4.5 item 4): an iteration writes only its own
// cell(s) and reads no cell that another iteration of the same row writes (red-black colour passes
// qualify: same-colour cells are independent). A body that breaks it -- a ghost copy whose source
// and destination rows overlap -- uses ccForRows3, the same launch without the simd mark. With
// -ffp-contract=off (the host flags, A1) vectorizing a non-reduction loop is bit-identical to the
// scalar code.
#if defined(_OPENMP)
#define PECLET_FLOW_OMP_SIMD _Pragma("omp simd")
#else
#define PECLET_FLOW_OMP_SIMD
#endif
namespace ccdetail {
template <bool Simd, class F>
inline void ccRows3(const char* name, C3 lo, C3 hi, F f) {
  CCExec space;
  using MD = MDRange3<CCExec>;
  if constexpr (std::is_same_v<typename CCExec::memory_space, Kokkos::HostSpace>) {
    const int ny = hi.y - lo.y, nz = hi.z - lo.z;
    if (ny <= 0 || nz <= 0 || hi.x <= lo.x)
      return;
    const long rows = (long)ny * nz;
    auto row = [=](long r) {
      const int y = lo.y + (int)(r % ny), z = lo.z + (int)(r / ny);
      if constexpr (Simd) {
        PECLET_FLOW_OMP_SIMD
        for (int x = lo.x; x < hi.x; ++x)
          f(x, y, z);
      } else {
        for (int x = lo.x; x < hi.x; ++x)
          f(x, y, z);
      }
    };
    if (hostRunSerial(rows * (hi.x - lo.x))) {
      const HostSerialRegion serialRegion(name, "@serial");  // WO-T
      for (long r = 0; r < rows; ++r)  // too small to be worth a fork/join (bit-identical)
        row(r);
      return;
    }
    Kokkos::parallel_for(name, Kokkos::RangePolicy<CCExec>(space, 0, rows), row);
  } else {
    Kokkos::parallel_for(name, MD(space, {lo.x, lo.y, lo.z}, {hi.x, hi.y, hi.z}), f);
  }
}
}  // namespace ccdetail

template <class F>
inline void ccFor3(const char* name, C3 lo, C3 hi, F f) {
  ccdetail::ccRows3<true>(name, lo, hi, f);
}
// ccFor3 without the `omp simd` mark on the host x loop (see the contract above).
template <class F>
inline void ccForRows3(const char* name, C3 lo, C3 hi, F f) {
  ccdetail::ccRows3<false>(name, lo, hi, f);
}

// One launch over the plane of a block (extent e) normal to `axis`, both tangential axes in full,
// ghosts included: body(base, sa) gets the flat index of the plane's cell at index 0 along the
// axis and the stride along it. For the plane kernels that address their cells from that base
// alone (the velocity multigrid's boundary fold, ghost, zeroed and wrap planes; the pressure's
// outflow-face coefficient).
template <class Body>
inline void ccPlaneFor(const char* name, C3 e, int axis, Body body) {
  const int dims[3] = {e.x, e.y, e.z};
  const long st[3] = {1, e.x, (long)e.x * e.y};
  const int b = (axis + 1) % 3, c = (axis + 2) % 3;
  const long sa = st[axis], sb = st[b], sc = st[c];
  Kokkos::parallel_for(
      name, MDRange2<CCExec>(CCExec(), {0, 0}, {dims[b], dims[c]}),
      KOKKOS_LAMBDA(int p0, int p1) { body((long)p0 * sb + (long)p1 * sc, sa); });
}

// The cells of a box [lo, hi) a row kernel runs over (its `cells` argument): the kernel passes its
// box and its cell body f(x, y, z) to `run`. All of them (`AllCells`, the default) is ccFor3
// itself. `UnflaggedCells` and `ListedCells` split one box between two launches, for a kernel whose
// body is cheap on most cells and expensive on a few: the cells i with (flag(i) & bit) == 0, and
// the `n` cells (linear indices) of a list that holds exactly the others.
struct AllCells {
  template <class F>
  void run(const char* name, C3 lo, C3 hi, F f) const {
    ccFor3(name, lo, hi, f);
  }
};

template <class F>
struct UnflaggedBody {
  F f;
  Kokkos::View<const std::uint8_t*, CCMem> flag;
  int bit;
  long sy, sz;
  KOKKOS_INLINE_FUNCTION void operator()(int x, int y, int z) const {
    if (!(flag((long)x + (long)y * sy + (long)z * sz) & bit))
      f(x, y, z);
  }
};
struct UnflaggedCells {
  Kokkos::View<const std::uint8_t*, CCMem> flag;
  int bit;
  long sy, sz;  // the strides of `flag`
  template <class F>
  void run(const char* name, C3 lo, C3 hi, F f) const {
    ccFor3(name, lo, hi, UnflaggedBody<F>{f, flag, bit, sy, sz});
  }
};

template <class F>
struct ListedBody {
  F f;
  Kokkos::View<const long*, CCMem> list;
  C3 lo, hi;
  long sy, sz;
  KOKKOS_INLINE_FUNCTION void operator()(long r) const {
    const long i = list(r), z = i / sz, rr = i - z * sz, y = rr / sy, x = rr - y * sy;
    if (x >= lo.x && x < hi.x && y >= lo.y && y < hi.y && z >= lo.z && z < hi.z)
      f((int)x, (int)y, (int)z);
  }
};
struct ListedCells {
  Kokkos::View<const long*, CCMem> list;
  long n;
  long sy, sz;  // the strides of the listed indices
  template <class F>
  void run(const char* name, C3 lo, C3 hi, F f) const {
    if (n > 0)
      Kokkos::parallel_for(name, Kokkos::RangePolicy<CCExec>(CCExec(), 0, n),
                           ListedBody<F>{f, list, lo, hi, sy, sz});
  }
};

// H-7 (doc/vof_step_performance_design.md §14.3): the HOST launch of a distributed box pass, the
// box [rlo, rhi) minus the skip box [slo, shi). `run(ly, lz, x0, x1)` processes the cells
// x0 <= lx < x1 of row (ly, lz). The skip box is clipped to the box (the per-cell test it replaces
// selects exactly the clipped cells). With an empty skip box (the interior launch) every row of the
// box is one run [rlo.x, rhi.x), with no skip test. Otherwise only the shell is visited: the two
// z-slabs (every row), then the two y-slabs inside them, then the two x-runs of the remaining rows
// -- the same cells as the per-cell skip test over every row of the box. One launch either way,
// serial below kHostSerialCellCutoff cells VISITED, the shell counting each of its x-runs as
// kShellRunCells more (WO-A: 3840 one-cell runs made a 7936-cell shell cost a parallel launch's
// worth, serially). A body that ccFor3's contract admits (cells
// independent within the launch: elementwise, or one colour of a red-black pass) gives the same
// bits in any visiting order. Host backends only; on a device backend this is a no-op (the callers
// keep their MDRange device branch).
template <class Run>
inline void ccBoxShellRuns(const char* name, C3 rlo, C3 rhi, C3 slo, C3 shi, Run run) {
  if constexpr (std::is_same_v<typename CCExec::memory_space, Kokkos::HostSpace>) {
    if (rhi.x <= rlo.x || rhi.y <= rlo.y || rhi.z <= rlo.z)
      return;
    auto clip = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };
    const C3 sl{clip(slo.x, rlo.x, rhi.x), clip(slo.y, rlo.y, rhi.y), clip(slo.z, rlo.z, rhi.z)};
    const C3 sh{clip(shi.x, rlo.x, rhi.x), clip(shi.y, rlo.y, rhi.y), clip(shi.z, rlo.z, rhi.z)};
    const bool skip = sl.x < sh.x && sl.y < sh.y && sl.z < sh.z;
    const int nx = rhi.x - rlo.x, ny = rhi.y - rlo.y, nz = rhi.z - rlo.z;
    CCExec space;
    if (!skip) {  // the interior launch: whole rows, no skip test
      const long rows = (long)ny * nz;
      auto row = [=](long t) { run(rlo.y + (int)(t % ny), rlo.z + (int)(t / ny), rlo.x, rhi.x); };
      if (hostRunSerial(rows * nx)) {
        const HostSerialRegion serialRegion(name, "@serial");  // WO-T
        for (long t = 0; t < rows; ++t)
          row(t);
        return;
      }
      Kokkos::parallel_for(name, Kokkos::RangePolicy<CCExec>(space, 0, rows), row);
      return;
    }
    const int nzLo = sl.z - rlo.z, nzHi = rhi.z - sh.z, nzS = sh.z - sl.z;
    const int nyLo = sl.y - rlo.y, nyHi = rhi.y - sh.y, nyS = sh.y - sl.y;
    const int nxLo = sl.x - rlo.x, nxHi = rhi.x - sh.x;
    const long nA = (long)(nzLo + nzHi) * ny;                 // z-slab rows (whole)
    const long nB = (long)nzS * (nyLo + nyHi);                // y-slab rows (whole)
    const long nC = (nxLo + nxHi > 0) ? (long)nzS * nyS : 0;  // rows with two x-runs
    const long tasks = nA + nB + nC;
    const long cells = (nA + nB) * nx + nC * (nxLo + nxHi);
    const long runs = nC * ((nxLo > 0) + (nxHi > 0));  // the shell's x-runs (WO-A)
    if (tasks == 0)
      return;
    auto task = [=](long t) {
      if (t < nA) {
        const int zz = (int)(t / ny);
        run(rlo.y + (int)(t % ny), zz < nzLo ? rlo.z + zz : sh.z + (zz - nzLo), rlo.x, rhi.x);
        return;
      }
      t -= nA;
      if (t < nB) {
        const int nyb = nyLo + nyHi, yy = (int)(t % nyb);
        run(yy < nyLo ? rlo.y + yy : sh.y + (yy - nyLo), sl.z + (int)(t / nyb), rlo.x, rhi.x);
        return;
      }
      t -= nB;
      const int ly = sl.y + (int)(t % nyS), lz = sl.z + (int)(t / nyS);
      if (nxLo > 0)
        run(ly, lz, rlo.x, sl.x);
      if (nxHi > 0)
        run(ly, lz, sh.x, rhi.x);
    };
    if (hostRunSerial(cells + kShellRunCells * runs)) {
      const HostSerialRegion serialRegion(name, "@serial");  // WO-T
      for (long t = 0; t < tasks; ++t)
        task(t);
      return;
    }
    Kokkos::parallel_for(name, Kokkos::RangePolicy<CCExec>(space, 0, tasks), task);
  } else {
    (void)name, (void)rlo, (void)rhi, (void)slo, (void)shi, (void)run;
  }
}

// K3 (doc/vof_distributed_host_comm_design.md §5.2): the stencil halo's rank-local periodic axes.
// On an axis whose bit is set in the wrap mask `m` (1 = x, 2 = y, 4 = z) the level's block is the
// whole global axis, so the neighbour of a boundary cell across the block face is the inner cell at
// the opposite face -- the very cell the full (periodic) exchange copies into that ghost (A3's
// ccWrapNbrs, per axis): for inner coordinate k in [g, g + n_a), minus = (k == g) ? i + (n_a-1) s_a
// : i - s_a, plus = (k == g + n_a - 1) ? i - (n_a-1) s_a : i + s_a. On every other axis the plain
// i +- s_a (the ghost). n = the level's inner dims (even on a masked axis: a red-black pass then
// reads only the other colour across the wrap), g = its ghost width. m = 0: i +- s everywhere.
struct CcNbrs {
  long xp, xm, yp, ym, zp, zm;
};
KOKKOS_INLINE_FUNCTION CcNbrs ccMaskNbrs(int lx, int ly, int lz, C3 n, int g, long i, long sy,
                                         long sz, int m) {
  CcNbrs w;
  w.xm = ((m & 1) && lx == g) ? i + (long)(n.x - 1) : i - 1;
  w.xp = ((m & 1) && lx == g + n.x - 1) ? i - (long)(n.x - 1) : i + 1;
  w.ym = ((m & 2) && ly == g) ? i + (long)(n.y - 1) * sy : i - sy;
  w.yp = ((m & 2) && ly == g + n.y - 1) ? i - (long)(n.y - 1) * sy : i + sy;
  w.zm = ((m & 4) && lz == g) ? i + (long)(n.z - 1) * sz : i - sz;
  w.zp = ((m & 4) && lz == g + n.z - 1) ? i - (long)(n.z - 1) * sz : i + sz;
  return w;
}
// The host row of a masked box pass (ccBoxShellRuns' `run` body): the cells lx = lx0, lx0 + step,
// ... < x1 of row (ly, lz). The y/z neighbour offsets once per row; with x masked, the row's
// x-face cells peeled (ccMaskNbrs), the rest at i +- 1 (ccWrapRowPeeled's structure). Same cells,
// same body, same operands as ccMaskNbrs per cell. `cell(i, w)`, w = the neighbour indices.
template <class Cell>
KOKKOS_INLINE_FUNCTION void ccMaskRow(int ly, int lz, int lx0, int x1, int step, C3 e, C3 n, int g,
                                      int m, const Cell& cell) {
  if (lx0 >= x1)
    return;
  const long sy = e.x, sz = (long)e.x * e.y;
  const long base = (long)ly * sy + (long)lz * sz;
  const long dym = ((m & 2) && ly == g) ? (long)(n.y - 1) * sy : -sy;
  const long dyp = ((m & 2) && ly == g + n.y - 1) ? -(long)(n.y - 1) * sy : sy;
  const long dzm = ((m & 4) && lz == g) ? (long)(n.z - 1) * sz : -sz;
  const long dzp = ((m & 4) && lz == g + n.z - 1) ? -(long)(n.z - 1) * sz : sz;
  auto scalar = [&](int lx) {
    const long i = (long)lx + base;
    cell(i, ccMaskNbrs(lx, ly, lz, n, g, i, sy, sz, m));
  };
  const int lxLast = g + n.x - 1;
  int lo = lx0, hi = lx0 + ((x1 - 1 - lx0) / step) * step;  // inclusive
  if ((m & 1) && lo == g) {
    scalar(lo);
    lo += step;
  }
  const bool peelLast = (m & 1) && hi == lxLast && hi >= lo;
  if (peelLast)
    hi -= step;
  PECLET_FLOW_OMP_SIMD  // independent cells (ccFor3's contract)
      for (int lx = lo; lx <= hi; lx += step) {
    const long i = (long)lx + base;
    const CcNbrs w{
        .xp = i + 1, .xm = i - 1, .yp = i + dyp, .ym = i + dym, .zp = i + dzp, .zm = i + dzm};
    cell(i, w);
  }
  if (peelLast)
    scalar(lxLast);
}

// --- The launch of a stencil pass (ccBoxPass, ccInnerPass, ccInnerWrapPass) ------------------
// One copy for every smoother and matvec of mac_pressure_operator.hpp and for the residuals (the
// box residual among them) and the A3 wrap passes of mg_level_kernels.hpp.
// A pass visits the box [rlo, rhi) minus the skip box [slo, shi) (slo == shi skips nothing), either
// every cell (`BothColors`: a matvec) or one colour of the global red-black ordering (`OneColor`:
// a Gauss-Seidel sweep; og = the level's global origin). The distributed overlap splits a pass
// into an INTERIOR launch (cells whose 7-point stencil reads no ghost cell, run while the halo
// exchange is in flight) and a boundary-SHELL launch (after it lands). `cell(i, w)` is the per-cell
// body, handed w, the neighbour indices of the field operand (CcNbrs): i +- s, or with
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
          cell(i, ccMaskNbrs(lx, ly, lz, n, g, i, sy, sz, wrapMask));
        });
  }
}
// The pass over the inner cells [g, e-g) of a level: no skip box, no wrap.
template <class Colors, class Cell>
inline void ccInnerPass(const char* name, C3 e, int g, Colors colors, Cell cell) {
  const C3 lo{g, g, g};
  ccBoxPass(name, e, lo, C3{e.x - g, e.y - g, e.z - g}, lo, lo, 0, g, colors, cell);
}
// The same pass reading every axis across the single-rank periodic wrap (wrap mask 7; A3 of
// mac_cutcell_mg.hpp): ccMaskNbrs gives ccWrapNbrs' neighbours, ccMaskRow peels the row ends.
template <class Colors, class Cell>
inline void ccInnerWrapPass(const char* name, C3 e, int g, Colors colors, Cell cell) {
  const C3 lo{g, g, g};
  ccBoxPass(name, e, lo, C3{e.x - g, e.y - g, e.z - g}, lo, lo, 7, g, colors, cell);
}

// Reduction sibling of ccFor3. On a host backend it is the PENCIL reduction of B2
// (doc/vof_step_performance_design.md §5.8, a recorded order): a RangePolicy over the (y, z) rows
// of the box -- the same static row partition as ccFor3 -- each thread reducing its rows in (y, z)
// order with x ascending inside a row, scalar (no `omp simd` reduction), and the per-thread
// partials combined by Kokkos in thread order. Sum results therefore depend on the thread count
// only, as before; max/min reductions are order-free and unchanged. Unlike ccFor3 a reduction is
// never cut over to a serial loop below kHostSerialCellCutoff (that would make the summation
// order a function of the block size). The device branch is the MDRange reduction, unchanged.
namespace ccdetail {
template <class R, bool = Kokkos::is_reducer_v<std::decay_t<R>>>
struct ReduceValue {
  using type = typename std::decay_t<R>::value_type;
};
template <class R>
struct ReduceValue<R, false> {  // a scalar result, or a View holding it
  using D = std::decay_t<R>;
  template <class T, bool = Kokkos::is_view_v<T>>
  struct Pick {
    using type = T;
  };
  template <class T>
  struct Pick<T, true> {
    using type = typename T::non_const_value_type;
  };
  using type = typename Pick<D>::type;
};
}  // namespace ccdetail
template <class F, class... R>
inline void ccReduce3(const char* name, C3 lo, C3 hi, F f, R&&... reducers) {
  CCExec space;
  using MD = MDRange3<CCExec>;
  if constexpr (std::is_same_v<typename CCExec::memory_space, Kokkos::HostSpace>) {
    const int ny = hi.y - lo.y > 0 ? hi.y - lo.y : 0, nz = hi.z - lo.z > 0 ? hi.z - lo.z : 0;
    const long rows = hi.x > lo.x ? (long)ny * nz : 0;
    Kokkos::parallel_reduce(
        name, Kokkos::RangePolicy<CCExec>(space, 0, rows),
        [=](long r, typename ccdetail::ReduceValue<R>::type&... acc) {
          const int y = lo.y + (int)(r % ny), z = lo.z + (int)(r / ny);
          for (int x = lo.x; x < hi.x; ++x)
            f(x, y, z, acc...);
        },
        std::forward<R>(reducers)...);
  } else {
    Kokkos::parallel_reduce(name, MD(space, {lo.x, lo.y, lo.z}, {hi.x, hi.y, hi.z}), f,
                            std::forward<R>(reducers)...);
  }
}

// The 4-LANE pencil order (doc/vof_projection_cost_design.md §6 amendment 1, WO-C0, a recorded
// order) for the Krylov SUM reductions of CutcellMG and the kernels fused with them. Host: the
// same row partition as ccReduce3; within a row, lane l = (x - lo.x) & 3 accumulates its cells in
// ascending x from 0, the row value is (s0 + s1) + (s2 + s3), the thread accumulator adds the row
// values in row order and Kokkos combines the thread partials in thread order (as B2). A cell the
// functor masks out adds nothing to its lane (no +0.0). Four independent add chains instead of
// one: the reduction is no longer bound by the loop-carried scalar add. Sums only (a value, a
// View, or Kokkos::Sum); max/min reductions keep ccReduce3. The device branch IS ccReduce3's
// (same policy, same functor: device bits unchanged, §2 device caveat).
namespace ccdetail {
template <class R, bool = Kokkos::is_reducer_v<R>>
struct IsLaneSum : std::true_type {};  // a scalar result, or a View holding it
template <class R>
struct IsLaneSum<R, true> : std::false_type {};
template <class T, class S>
struct IsLaneSum<Kokkos::Sum<T, S>, true> : std::true_type {};
template <class T>
struct Lanes4 {
  T v[4] = {T(0), T(0), T(0), T(0)};
  T row() const { return (v[0] + v[1]) + (v[2] + v[3]); }
};
template <class F, class... T>
inline void laneRow(const F& f, int x0, int x1, int y, int z, T&... acc) {
  std::tuple<Lanes4<T>...> lanes;
  std::apply(
      [&](Lanes4<T>&... l) {
        int x = x0;
        for (; x + 3 < x1; x += 4) {
          f(x, y, z, l.v[0]...);
          f(x + 1, y, z, l.v[1]...);
          f(x + 2, y, z, l.v[2]...);
          f(x + 3, y, z, l.v[3]...);
        }
        for (int k = 0; x < x1; ++x, ++k)
          f(x, y, z, l.v[k]...);
        ((acc += l.row()), ...);
      },
      lanes);
}
}  // namespace ccdetail
template <class F, class... R>
inline void ccReduce3Lanes(const char* name, C3 lo, C3 hi, F f, R&&... reducers) {
  static_assert((ccdetail::IsLaneSum<std::decay_t<R>>::value && ...),
                "ccReduce3Lanes: sum reductions only (max/min keep ccReduce3)");
  if constexpr (std::is_same_v<typename CCExec::memory_space, Kokkos::HostSpace>) {
    CCExec space;
    const int ny = hi.y - lo.y > 0 ? hi.y - lo.y : 0, nz = hi.z - lo.z > 0 ? hi.z - lo.z : 0;
    const long rows = hi.x > lo.x ? (long)ny * nz : 0;
    Kokkos::parallel_reduce(
        name, Kokkos::RangePolicy<CCExec>(space, 0, rows),
        [=](long r, typename ccdetail::ReduceValue<R>::type&... acc) {
          const int y = lo.y + (int)(r % ny), z = lo.z + (int)(r / ny);
          ccdetail::laneRow(f, lo.x, hi.x, y, z, acc...);
        },
        std::forward<R>(reducers)...);
  } else {
    ccReduce3(name, lo, hi, f, std::forward<R>(reducers)...);
  }
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MAC_CUTCELL_HPP
