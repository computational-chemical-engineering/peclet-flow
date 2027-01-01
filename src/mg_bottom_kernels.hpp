/// @file
/// @brief flow — the direct bottom solve of the cut-cell pressure multigrid (CutcellMG): its fixed
/// constants, the bottom level's fluid-component labelling (BottomLabelKernel) and the one-team
/// flexible-CG solve kernel (BottomKernel) that applies the direct factor of mg_bottom_direct.hpp
/// as its preconditioner. The class decides eligibility and launches these; the factor itself stays
/// container-free in mg_bottom_direct.hpp (it reads no flow operator body), this file is the part
/// that applies flow's face operator. Runs on any Kokkos backend.
#ifndef PECLET_FLOW_MG_BOTTOM_KERNELS_HPP
#define PECLET_FLOW_MG_BOTTOM_KERNELS_HPP

#include <Kokkos_Core.hpp>
#include <type_traits>

#include "mac_cutcell.hpp"
#include "mac_pressure_operator.hpp"  // cutcellApplyFaceCell
#include "mg_bottom_direct.hpp"
#include "mg_level_kernels.hpp"  // FPC, ccWrapNbrs

namespace peclet::flow {

// --- The direct bottom solve (doc/vof_step_performance_design.md §5.7, §5.14, §13, §14 H-1) -----
// On every backend (host backends since §14 H-1) an ELIGIBLE agglomerated bottom (single rank,
// singular operator, <= 8192 inner cells, 1-64 fluid components (BottomLabelKernel), an axis whose
// planes hold <= 192 cells; CutcellMG::directBottomIneligible) is solved in ONE launch instead of
// the host GraphAMG round trip: a single team runs flexible CG (Polak-Ribiere) in FP64 on the
// bottom level's own operator, preconditioned by the block-tridiagonal FP32 direct factor of
// mg_bottom_direct.hpp (§13; factored by its own launch once per operator change), to a relative
// infinity-norm residual of tau = 1e-5 (E3), capped at 100 iterations. The constants are fixed, not
// setters. Ghost width 1 (single rank). B1's V-cycle preconditioner over a geometric sub-hierarchy
// (§5.7) was retired by §13 D-4; its code is in the history (the WO-6 / WO-11 commits).
inline constexpr long kBottomMaxCells = 8192;
// tau: 1e-5 since E3 (§7 WO-6, Q2): 1e-8, 1e-6 and 1e-5 give the SAME outer iteration count on
// every one of the 50 bubble-column steps (653 total).
inline constexpr double kBottomTau = 1e-5;
inline constexpr int kBottomMaxComponents = 64;  // B1b (§5.14): more -> GraphAMG
inline constexpr int kBottomCap = 100;
// §14 H-1: the team size of the solve launch on a HOST backend, min(this, team_size_max) (the
// factor launch: kBottomHostFactorTeam). The factor and M are bitwise independent of T by
// construction (§13.2), and on a host backend the FCG's reductions are single-lane
// (BottomKernel::teamSum / teamMax), so the host bottom's bits do not depend on T or
// OMP_NUM_THREADS; T affects speed only. ONE thread since B1 (doc/vof_distributed_partition_design
// .md §5.3): M runs the rows as SIMD lanes (BottomDirect::laneSubstitute), ~5-8 us per M on the
// 16x12x8 walls-y bottom, less than the 23 per-plane team barriers a larger team would add (was 8:
// one Zen CCX; genoa 24x1, 1 thread: 0.70 ms per solve with the team schedule).
inline constexpr int kBottomHostTeam = 1;
// §14 H-1, A(b): the FACTOR launch's host team size. The host schedule (mg_bottom_direct.hpp) has
// ~2.5 barriers per tile and one-thread diagonal tiles, so it scales little past two threads:
// bench_bottom_factor (16x12x8 walls-y, P = 12, b = 128) on a loaded 24-core Zen 3, ms per factor,
// T = 1 / 2 / 3 / 4 / 8: 1.44 / 1.09 / 0.93-1.79 / 0.86-1.70 / 1.43-1.88 -- two is the fastest
// size that is also stable under load. Bitwise free, like kBottomHostTeam. Genoa (Snellius job
// 27783375, 1 task x 24 cores, 30 reps, median, walls-y P12 b128): T = 1 / 2 / 4 / 6 / 8 / 24:
// 2.10 / 1.51 / 1.24 / 1.08 / 1.20 / 2.46 ms -- six is the best there (Q-H3), hence 6.
inline constexpr int kBottomHostFactorTeam = 6;

struct BottomLevel {
  C3 ext{0, 0, 0}, inner{0, 0, 0};
  FPC AC, AFX, AFY, AFZ;
};

// B1b (§5.14): the fluid components of the bottom level. Deterministic min-label propagation over
// the faces whose coefficient is > 0 (the face form stores the band sign: AF < 0) between two fluid
// cells (AC > 1e-30, removeMean's predicate), iterated to its fixed point inside one team kernel:
// every fluid cell ends with the smallest flat index of its component, whatever the update order
// (Jacobi sweeps between two buffers here). Then, in flat (label) order, one thread numbers the
// components 0, 1, ... and counts their cells. Solid cells get -1. Out: comp (ids), cnt (cells per
// component, the first kBottomMaxComponents), nc(0) = the number of components. Geometry time only.
struct BottomLabelKernel {
  using Member = Kokkos::TeamPolicy<CCExec>::member_type;
  C3 ext{0, 0, 0}, inner{0, 0, 0};
  FPC AC, AFX, AFY, AFZ;
  Kokkos::View<int*, CCMem> comp, tmp;
  Kokkos::View<long*, CCMem> cnt;
  Kokkos::View<int*, CCMem> nc;
  // §13.4.2: with a slow axis (slow >= 0), each component's last plane kc(c) (the largest
  // coordinate along `slow` among its cells) and aug(c) = 1/m_c, m_c = its cells in that plane.
  int slow = -1;
  Kokkos::View<int*, CCMem> kc;
  Kokkos::View<double*, CCMem> aug;
  KOKKOS_INLINE_FUNCTION long cell(int q, int& lx, int& ly, int& lz) const {
    const int t = q / inner.x;
    lx = 1 + (q - t * inner.x);
    lz = t / inner.y;
    ly = 1 + (t - lz * inner.y);
    lz += 1;
    return (long)lx + (long)ly * ext.x + (long)lz * (long)ext.x * ext.y;
  }
  // one Jacobi sweep src -> dst; returns the number of labels that moved
  KOKKOS_INLINE_FUNCTION int sweep(const Member& t, const Kokkos::View<int*, CCMem>& src,
                                   const Kokkos::View<int*, CCMem>& dst) const {
    const int ninner = inner.x * inner.y * inner.z;
    const long sy = ext.x, sz = (long)ext.x * ext.y;
    int moved = 0;
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(t, ninner),
        [&](int q, int& acc) {
          int lx, ly, lz;
          const long i = cell(q, lx, ly, lz);
          int m = src(i);
          if (m >= 0) {
            const CcNbrs w = ccWrapNbrs(lx, ly, lz, inner, 1, i, sy, sz);
            const long nb[6] = {w.xp, w.xm, w.yp, w.ym, w.zp, w.zm};
            const double cf[6] = {(double)AFX(i + 1), (double)AFX(i),      (double)AFY(i + sy),
                                  (double)AFY(i),     (double)AFZ(i + sz), (double)AFZ(i)};
            for (int f = 0; f < 6; ++f) {
              const int lj = src(nb[f]);
              if (cf[f] < 0.0 && lj >= 0 && lj < m)
                m = lj;
            }
            if (m < src(i))
              acc += 1;
          }
          dst(i) = m;
        },
        moved);  // a sum (the identity of Max<int> is INT_MIN, not 0)
    return moved;
  }
  KOKKOS_INLINE_FUNCTION void operator()(const Member& t) const {
    const int ninner = inner.x * inner.y * inner.z;
    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, ninner), [&](int q) {
      int lx, ly, lz;
      const long i = cell(q, lx, ly, lz);
      comp(i) = (AC(i) > 1e-30f) ? (int)i : -1;
    });
    t.team_barrier();
    for (;;) {  // two sweeps per round, so the labels end in `comp`
      sweep(t, comp, tmp);
      t.team_barrier();
      const int moved = sweep(t, tmp, comp);
      t.team_barrier();
      if (!moved)
        break;
    }
    Kokkos::single(Kokkos::PerTeam(t), [&]() {
      int n = 0;
      for (int q = 0; q < ninner; ++q) {  // number the roots in label (flat-index) order
        int lx, ly, lz;
        const long i = cell(q, lx, ly, lz);
        if (comp(i) == (int)i)
          tmp(i) = n++;
      }
      for (int c = 0; c < kBottomMaxComponents; ++c)
        cnt(c) = 0;
      for (int q = 0; q < ninner; ++q) {
        int lx, ly, lz;
        const long i = cell(q, lx, ly, lz);
        if (comp(i) >= 0) {
          const int id = tmp(comp(i));
          comp(i) = id;
          if (id < kBottomMaxComponents)
            cnt(id) += 1;
        }
      }
      nc(0) = n;
      if (slow >= 0) {
        long m[kBottomMaxComponents];
        for (int c = 0; c < kBottomMaxComponents; ++c) {
          kc(c) = -1;
          m[c] = 0;
        }
        for (int pass = 0; pass < 2; ++pass)
          for (int q = 0; q < ninner; ++q) {
            int lx, ly, lz;
            const long i = cell(q, lx, ly, lz);
            const int c = comp(i);
            if (c < 0 || c >= kBottomMaxComponents)
              continue;
            const int k = (slow == 0 ? lx : (slow == 1 ? ly : lz)) - 1;
            if (pass == 0 && k > kc(c))
              kc(c) = k;
            else if (pass == 1 && k == kc(c))
              m[c] += 1;
          }
        for (int c = 0; c < kBottomMaxComponents; ++c)
          aug(c) = m[c] > 0 ? 1.0 / (double)m[c] : 0.0;
      }
    });
  }
};

// The bottom solve kernel: one TeamPolicy(1, T) launch per bottom solve. FCG in FP64 on the stored
// operator (A0 cell bodies); M = the direct factor `dir` (FacReal = float in production), whose
// dir.stat(0) = 0 (a factor that failed even with the largest shift) takes the failure path.
template <class FacReal = float>  // PRECISION-EXEMPT: the FP32 direct factor under an FP64 FCG
struct BottomKernel {
  using Member = Kokkos::TeamPolicy<CCExec>::member_type;
  BottomDirect<FacReal> dir;
  BottomLevel lv;
  CCField x, b, r, p, z, zp, ap;  // the bottom's solution and rhs (its x, rhs), FCG vectors
  int precondOnly = 0;            // test hook: z = M(b) and nothing else
  int noMeanForTest = 0;          // test hook: M without the component means' removal
  int teamAlgorithm = 0;          // test hook (U9): M by the team schedule even on a host backend
  // B1b (§5.14): the bottom's fluid components -- comp(i) in [0, nc) on fluid cells, -1 on cells
  // with AC <= 1e-30 (which keep x = 0) -- their cell counts, and a scratch for their means.
  int nc = 1;
  Kokkos::View<const int*, CCMem> comp;
  Kokkos::View<const long*, CCMem> ccnt;
  Kokkos::View<double*, CCMem> cmean;
  Kokkos::View<double*, CCMem> ks;  // the Krylov slots; ks(flagSlot) = 1 on a non-finite scalar
  int flagSlot = 0;
  Kokkos::View<int*, CCMem> info;  // info(0) = inner iterations of the last solve

  // Every phase is one TeamThreadRange pass over the level followed by a barrier; the matvec reads
  // periodic neighbours through wrapped indices (the A3 rule, §4.3), with 32-bit index arithmetic.
  KOKKOS_INLINE_FUNCTION static int nInner(const BottomLevel& l) {
    return l.inner.x * l.inner.y * l.inner.z;
  }
  KOKKOS_INLINE_FUNCTION static int nExt(const BottomLevel& l) {
    return l.ext.x * l.ext.y * l.ext.z;
  }
  // inner cell q (x fastest) -> local coordinates (ghost width 1) and the flat index
  KOKKOS_INLINE_FUNCTION static long cell(const BottomLevel& l, int q, int& lx, int& ly, int& lz) {
    const int nx = l.inner.x, ny = l.inner.y;
    const int t = q / nx;
    lx = 1 + (q - t * nx);
    lz = t / ny;
    ly = 1 + (t - lz * ny);
    lz += 1;
    return (long)lx + (long)ly * l.ext.x + (long)lz * (long)l.ext.x * l.ext.y;
  }
  // §14 H-1: on a HOST backend every reduction of the FCG skeleton (the dots, the max-norms, the
  // per-component sums of the mean projections) is computed by ONE lane, in ascending inner index
  // (= ascending ext index) over the same cell set, and broadcast to the team: its bits are then
  // independent of the team size and of OMP_NUM_THREADS (about 8 x 1536 FMA per FCG iteration).
  // A device backend keeps the team reductions.
  static constexpr bool kHostLane = std::is_same_v<CCMem, Kokkos::HostSpace>;
  // sum over q in [0, n) of f(q, acc) (f adds its term to acc)
  template <class F>
  KOKKOS_INLINE_FUNCTION static double teamSum(const Member& t, int n, const F& f) {
    double s = 0.0;
    if constexpr (kHostLane) {
      Kokkos::single(
          Kokkos::PerTeam(t),
          [&](double& v) {
            double acc = 0.0;
            for (int q = 0; q < n; ++q)
              f(q, acc);
            v = acc;
          },
          s);
    } else {
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, n), f, s);
    }
    return s;
  }
  // max over q in [0, n) of f(q, acc) (f raises acc to its term), from 0
  template <class F>
  KOKKOS_INLINE_FUNCTION static double teamMax(const Member& t, int n, const F& f) {
    double s = 0.0;
    if constexpr (kHostLane) {
      Kokkos::single(
          Kokkos::PerTeam(t),
          [&](double& v) {
            double acc = 0.0;
            for (int q = 0; q < n; ++q)
              f(q, acc);
            v = acc;
          },
          s);
    } else {
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, n), f, Kokkos::Max<double>(s));
    }
    return s;
  }
  KOKKOS_INLINE_FUNCTION double dot(const Member& t, const BottomLevel& l, const CCField& a,
                                    const CCField& c) const {
    return teamSum(t, nInner(l), [&](int q, double& acc) {
      int lx, ly, lz;
      const long i = cell(l, q, lx, ly, lz);
      if (l.AC(i) > 1e-30f)
        acc += a(i) * c(i);
    });
  }
  // The bottom's mean removal, per fluid component (§5.14): one team reduction per label, in label
  // order, then one subtraction pass.
  KOKKOS_INLINE_FUNCTION void removeMeanBottom(const Member& t, const CCField& f) const {
    const BottomLevel& l = lv;
    for (int c = 0; c < nc; ++c) {
      const double s = teamSum(t, nInner(l), [&](int q, double& acc) {
        int lx, ly, lz;
        const long i = cell(l, q, lx, ly, lz);
        if (comp(i) == c)
          acc += f(i);
      });
      Kokkos::single(Kokkos::PerTeam(t), [&]() { cmean(c) = s / (double)ccnt(c); });
    }
    t.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nInner(l)), [&](int q) {
      int lx, ly, lz;
      const long i = cell(l, q, lx, ly, lz);
      const int c = comp(i);
      if (c >= 0)
        f(i) -= cmean(c);
    });
    t.team_barrier();
  }
  // z = M r (§13.4.4): the direct factor's M, then the component means' removal (step 5). With
  // `keep`, z's previous values go there first.
  KOKKOS_INLINE_FUNCTION void applyM(const Member& t, const CCField& R, const CCField& Z,
                                     const CCField* keep) const {
    dir.apply(t, R, Z, comp, keep, teamAlgorithm != 0);
    if (!noMeanForTest)
      removeMeanBottom(t, Z);
  }
  KOKKOS_INLINE_FUNCTION void operator()(const Member& t) const {
    const BottomLevel& B0 = lv;
    if (precondOnly) {
      applyM(t, b, z, nullptr);
      return;
    }
    const long sy = B0.ext.x, sz = (long)B0.ext.x * B0.ext.y;
    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nExt(B0)), [&](int i) { x(i) = 0.0; });
    // r = b on the fluid cells and 0 on the solid ones (GraphAMG's identity rows with a zero rhs)
    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nInner(B0)), [&](int q) {
      int lx, ly, lz;
      const long i = cell(B0, q, lx, ly, lz);
      r(i) = (comp(i) >= 0) ? b(i) : 0.0;
    });
    t.team_barrier();
    removeMeanBottom(t, r);  // b -= mean_fluid(b), per component
    // max|r| over the fluid cells
    auto rmax = [&](int q, double& acc) {
      int lx, ly, lz;
      const long i = cell(B0, q, lx, ly, lz);
      if (B0.AC(i) > 1e-30f) {
        const double v = Kokkos::fabs(r(i));
        if (v > acc)
          acc = v;
      }
    };
    const double r0 = teamMax(t, nInner(B0), rmax);
    int it = 0;
    // a direct factor that failed even with the largest shift (non-finite input): the failure path
    bool fail = dir.stat(0) == 0;
    if (r0 != 0.0 && !fail) {
      applyM(t, r, z, nullptr);
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nExt(B0)), [&](int i) { p(i) = z(i); });
      t.team_barrier();
      double rz = dot(t, B0, r, z);
      while (it < kBottomCap) {
        ++it;
        // Ap = A_b p: the band apply reading p's periodic neighbours through the wrap
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nInner(B0)), [&](int q) {
          int lx, ly, lz;
          const long i = cell(B0, q, lx, ly, lz);
          const CcNbrs w = ccWrapNbrs(lx, ly, lz, B0.inner, 1, i, sy, sz);
          ap(i) = cutcellApplyFaceCell(p, B0.AC, B0.AFX, B0.AFY, B0.AFZ, i, 1L, sy, sz, w.xp, w.xm,
                                       w.yp, w.ym, w.zp, w.zm);
        });
        t.team_barrier();
        const double pAp = dot(t, B0, p, ap);
        if (!(Kokkos::isfinite(pAp) && pAp > 1e-300)) {
          fail = !Kokkos::isfinite(pAp);  // a tiny pAp is a converged direction, not a failure
          break;
        }
        const double a = rz / pAp;
        // x += a p; r -= a Ap on the fluid cells (a cell with AC <= 1e-30 keeps x = 0), then
        // r -= its component mean, then max|r|
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nInner(B0)), [&](int q) {
          int lx, ly, lz;
          const long i = cell(B0, q, lx, ly, lz);
          if (comp(i) >= 0) {
            x(i) += a * p(i);
            r(i) -= a * ap(i);
          }
        });
        t.team_barrier();
        removeMeanBottom(t, r);
        const double rn = teamMax(t, nInner(B0), rmax);
        if (rn <= kBottomTau * r0)
          break;
        applyM(t, r, z, &zp);  // zp = z (the previous one), z = M r
        // <r, z - zp>: Polak-Ribiere (robust to M's rounding)
        const double rzc = teamSum(t, nInner(B0), [&](int q, double& acc) {
          int lx, ly, lz;
          const long i = cell(B0, q, lx, ly, lz);
          if (B0.AC(i) > 1e-30f)
            acc += r(i) * (z(i) - zp(i));
        });
        const double beta = rzc / rz;
        rz = dot(t, B0, r, z);
        if (!(Kokkos::isfinite(rz) && Kokkos::isfinite(beta))) {
          fail = true;
          break;
        }
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nInner(B0)), [&](int q) {
          int lx, ly, lz;
          const long i = cell(B0, q, lx, ly, lz);
          p(i) = z(i) + beta * p(i);
        });
        t.team_barrier();
      }
    }
    if (fail) {  // x = 0 on the bottom and the device flag; the host turns it into solveFailed_
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, nExt(B0)), [&](int i) { x(i) = 0.0; });
      Kokkos::single(Kokkos::PerTeam(t), [&]() { ks(flagSlot) = 1.0; });
      t.team_barrier();
    } else {
      removeMeanBottom(t, x);  // x -= mean_fluid(x), per component
    }
    Kokkos::single(Kokkos::PerTeam(t), [&]() { info(0) = it; });
  }
};

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MG_BOTTOM_KERNELS_HPP
