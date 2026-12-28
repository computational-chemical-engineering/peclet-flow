/// @file
/// @brief flow — batched execution of the VoF block container's stages (C1,
/// `doc/vof_step_performance_design.md` §4.6, §5.9).
///
/// The block container runs one `WyAdvector` per marker on a small box (~24^3). Run block by block,
/// every stage is ~60 launches and ~8 host reads per block: on a GPU the step is launch latency and
/// pipeline drains, not work. Here each stage runs for ALL master blocks in ONE launch, through a
/// by-value job table of raw device pointers plus extents (the pattern of `DebrisTable` and
/// `VofCurvFallbackTable`); a flat index is mapped to (job, local cell) by walking the table's
/// prefix offsets. Nothing about the container's DATA changes -- every block keeps its own Views --
/// and every per-cell body is the existing inline function (`wyReconstructCell`, `wyFaceFlux`, the
/// update and ghost-fill expressions verbatim), so the state is bit-identical to the per-block
/// path.
///
/// Compaction counts stay on the device: a scan writes each job's list start and end, and the
/// consumer launches over the upper bound (the job's region) and exits at `t >= count`.
///
/// The table rides in the functor by value. With nvcc's grid-constant kernel parameters (Kokkos
/// `KOKKOS_IMPL_CUDA_USE_GRID_CONSTANT`, 32 KiB) a table of 16 jobs is passed as a kernel argument
/// -- no constant-memory staging, no host synchronisation per launch.
///
/// This file holds the job tables and the advection / ghost stages; the later stages live in the
/// stage files it includes at its bottom, in stage order: block_batch_debris.hpp (stage 4, debris),
/// block_batch_bbox.hpp (the tiled job reductions: bubble boxes), block_batch_curvature.hpp
/// (stage 6, the curvature cascade) and block_batch_stats.hpp (the batched statistics).
#ifndef PECLET_FLOW_VOF_BLOCK_BATCH_HPP
#define PECLET_FLOW_VOF_BLOCK_BATCH_HPP

#include <Kokkos_Core.hpp>

#include "mac_stencils.hpp"  // peclet::flow::SExec, SField, I3, L3
#include "vof/advect_wy.hpp"
#include "vof/curvature_field.hpp"  // VofRawField
#include "vof/primitives.hpp"       // vofIsInterface

namespace peclet::flow::vof {

/// Read-only raw accessor of an unsigned-char field (the WO-R out-of-domain mask).
struct VofRawMask {
  const unsigned char* p;
  KOKKOS_INLINE_FUNCTION unsigned char operator()(long i) const { return p[i]; }
};

/// One master block's share of a batched container launch. Every pointer is a View the block's own
/// `WyAdvector` owns; nothing is copied.
struct VofBlockJob {
  double *c, *mx, *my, *mz, *al, *fl;
  double* u[3];                  ///< face velocities uf, vf, wf
  unsigned char* cc;             ///< the frozen dilation flag
  const unsigned char* outside;  ///< the WO-R out-of-domain mask; null when there is none
  I3 e, n, o;                    ///< extended extent, inner counts, global index of inner (0,0,0)
  int g;                         ///< ghost width
  double dth;                    ///< dt / h of this block's advector
  double weps;                   ///< the advector's wisp tolerance
  bool interfaceCfl;             ///< `interfaceLocalCfl`: maxCourantInterface, else maxCourant
  bool span[3];                  ///< the block spans this globally periodic axis (wrap in-block)
  unsigned char bcOwn[6];        ///< WO-R: the global domain faces this block owns
};

/// Jobs per launch; a container with more master blocks runs each stage in chunks.
inline constexpr int kVofBlockBatch = 16;

/// The job table of one launch, by value. `off[k]` is the prefix offset of job k's range in the
/// launch's flat index (the RANGE differs per stage: the extended block, the inner region, the
/// inner region grown by one, a sweep's face range); `base` is the global index of job 0 (for the
/// per-job device arrays shared by the chunks).
struct VofBlockTable {
  VofBlockJob job[kVofBlockBatch];
  long off[kVofBlockBatch + 1];
  int nj;
  int base;
};

/// Job of flat index `t` (`off[0] <= t < off[nj]`): a walk over at most 16 offsets.
KOKKOS_INLINE_FUNCTION int vofJobOf(const long* off, long t) {
  int b = 0;
  while (t >= off[b + 1])
    ++b;
  return b;
}

/// Fill `T.off` from a per-job range size.
template <class F>
inline long vofSetOffsets(VofBlockTable& T, F size) {
  T.off[0] = 0;
  for (int k = 0; k < T.nj; ++k)
    T.off[k + 1] = T.off[k] + size(T.job[k]);
  for (int k = T.nj; k < kVofBlockBatch; ++k)
    T.off[k + 1] = T.off[T.nj];
  return T.off[T.nj];
}

inline long vofJobLen(const VofBlockJob& J) {
  return static_cast<long>(J.e.x) * J.e.y * J.e.z;
}
KOKKOS_INLINE_FUNCTION long vofJobInner(const VofBlockJob& J) {
  return static_cast<long>(J.n.x) * J.n.y * J.n.z;
}
/// The inner region grown by one cell per side: `WyAdvector::reconstructImpl`'s range.
inline long vofJobGrown1(const VofBlockJob& J) {
  return static_cast<long>(J.n.x + 2) * (J.n.y + 2) * (J.n.z + 2);
}

// ---- H-4: the host launch forms (`doc/vof_step_performance_design.md` §14.3) --------------------
//
// On a host backend GCC compiles a static `RangePolicy` to `schedule(static)`: one contiguous block
// of the flat index per thread. The device forms above therefore serialise on a host -- a list
// kernel launched over the upper bound has each block's active entries at the head of its range,
// on one thread -- and every region kernel pays 64-bit div/mod per cell. The launchers below are
// the host branches; each batched launcher selects them at compile time on its execution space's
// memory space (as `ccdetail::ccRows3` does), so a device build never instantiates them and its
// launches are untouched. Every host form visits the same cells with the same per-cell body, and
// every body writes only its own cell(s) or adds integers atomically, so the state is bitwise the
// device form's on the same host.

/// The host branches select on this (§14.2).
template <class Exec>
inline constexpr bool kVofHostExec = std::is_same_v<typename Exec::memory_space, Kokkos::HostSpace>;

/// The exact offset table of a host list launch: job k's entries are [o[k], o[k + 1]).
struct VofCountTable {
  long o[kVofBlockBatch + 1];
};

/// H-4(a): a host list kernel over the EXACT entry counts, `cnt(k)` (read directly: the count
/// Views are HostSpace), with a dynamic schedule in chunks of 16 -- so the active entries spread
/// over every thread instead of sitting at the head of one block's static share. `body(k, t)` is
/// entry t (0-based) of job k: the device form's entry `q = start + t`, which exits for `t >= cnt`.
template <class Exec, class Cnt, class F>
inline void vofHostListFor(const char* name, int nj, Cnt cnt, F body) {
  Exec().fence();  // the counts were written by an earlier launch
  VofCountTable C;
  C.o[0] = 0;
  for (int k = 0; k < nj; ++k) {
    const long n = cnt(k);
    C.o[k + 1] = C.o[k] + (n > 0 ? n : 0);
  }
  for (int k = nj; k < kVofBlockBatch; ++k)
    C.o[k + 1] = C.o[nj];
  Kokkos::RangePolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>> pol(Exec(), 0, C.o[nj]);
  pol.set_chunk_size(16);
  Kokkos::parallel_for(name, pol, [=](const long t) {
    const int k = vofJobOf(C.o, t);
    body(k, t - C.o[k]);
  });
}

/// The `[start, end)` count of job k of a list launch.
template <class Tab>
inline auto vofListCount(const Tab& T, LField start, LField end) {
  return [=](int k) { return end(T.base + k) - start(T.base + k); };
}

// The host x loops of the region kernels carry `omp simd` where `ccFor3`'s contract holds (an
// iteration writes only its own cell and reads no cell another iteration of the row writes); with
// the host's -ffp-contract=off that is bit-identical to the scalar loop. Same definition as
// `mac_cutcell.hpp`'s.
#ifndef PECLET_FLOW_OMP_SIMD
#if defined(_OPENMP)
#define PECLET_FLOW_OMP_SIMD _Pragma("omp simd")
#else
#define PECLET_FLOW_OMP_SIMD
#endif
#endif

/// The row offsets of a host region launch: job k's rows are [off[k], off[k + 1]).
struct VofRowTable {
  long off[kVofBlockBatch + 1];
};

/// H-4(b): a host region kernel over ROWS -- `rows(k)` x-runs for job k, `row(k, r)` handling job
/// k's local row r with the x loop inside -- so the job search and the index math run once per row,
/// not once per cell. Static schedule: the rows are uniform, as in `ccFor3`.
template <class Exec, class Rows, class F>
inline void vofHostRowFor(const char* name, int nj, Rows rows, F row) {
  VofRowTable R;
  R.off[0] = 0;
  for (int k = 0; k < nj; ++k)
    R.off[k + 1] = R.off[k] + rows(k);
  for (int k = nj; k < kVofBlockBatch; ++k)
    R.off[k + 1] = R.off[nj];
  Kokkos::parallel_for(name, Kokkos::RangePolicy<Exec>(Exec(), 0, R.off[nj]), [=](const long t) {
    const int k = vofJobOf(R.off, t);
    row(k, t - R.off[k]);
  });
}

/// H-4(d): a host compaction scan over ROWS. `rowOf(k, r, x0, x1)` returns the index of x = 0 on
/// job k's local row r and sets its x range; a row's value is its count of `hit(k, i)` cells, and
/// the final pass writes the row's hits at [prefix, prefix + count) in x order -- so the list, and
/// each job's `start(base + k)` / `end(base + k)`, are the device scan's exactly.
template <class Exec, class Rows, class RowOf, class Hit>
inline void vofHostRowScan(const char* name, int nj, int base, Rows rows, RowOf rowOf, Hit hit,
                           LField list, LField start, LField end) {
  VofRowTable R;
  R.off[0] = 0;
  for (int k = 0; k < nj; ++k)
    R.off[k + 1] = R.off[k] + rows(k);
  for (int k = nj; k < kVofBlockBatch; ++k)
    R.off[k + 1] = R.off[nj];
  Kokkos::parallel_scan(name, Kokkos::RangePolicy<Exec>(Exec(), 0, R.off[nj]),
                        [=](const long t, long& upd, const bool final) {
                          const int k = vofJobOf(R.off, t);
                          const long r = t - R.off[k];
                          int x0, x1;
                          const long i0 = rowOf(k, r, x0, x1);
                          long q = upd;
                          if (final) {
                            if (r == 0)
                              start(base + k) = q;
                            for (int x = x0; x < x1; ++x)
                              if (hit(k, i0 + x))
                                list(q++) = i0 + x;
                            if (t + 1 == R.off[k + 1])
                              end(base + k) = q;
                          } else {
                            for (int x = x0; x < x1; ++x)
                              if (hit(k, i0 + x))
                                ++q;
                          }
                          upd = q;
                        });
}

// ---- stage 1: the Courant numbers ---------------------------------------------------------------

/// One team per job: `WyAdvector::maxCourant` or `maxCourantInterface` (per the job's
/// `interfaceCfl`), the same predicates and the same `fmax` chain. Max is order-free, so the team
/// reduction returns the per-block reduction's value exactly. `outFace(base + k)` and
/// `outSum(base + k)` = the two members of the job's `WyCourant` (not all-reduced: a block advector
/// has no `globalMax`).
inline void vofBatchCfl(const VofBlockTable& T, SField outFace, SField outSum) {
  using Team = Kokkos::TeamPolicy<SExec>;
  Kokkos::parallel_for(
      "vof::block::batch_cfl", Team(SExec(), T.nj, Kokkos::AUTO),
      KOKKOS_LAMBDA(const typename Team::member_type& tm) {
        const int k = tm.league_rank();
        const VofBlockJob& J = T.job[k];
        const I3 e = J.e, n = J.n;
        const int g = J.g;
        const long sx = 1, sy = e.x, sz = static_cast<long>(e.x) * e.y;
        const long region = static_cast<long>(n.x) * n.y * n.z;
        const VofRawField c{J.c}, u{J.u[0]}, v{J.u[1]}, w{J.u[2]};
        const double weps = J.weps;
        const bool band0 = J.interfaceCfl;
        WyCourant m;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(tm, region),
            [&](const long r, WyCourant& acc) {
              const int x = static_cast<int>(r % n.x) + g;
              const int y = static_cast<int>((r / n.x) % n.y) + g;
              const int z = static_cast<int>(r / (static_cast<long>(n.x) * n.y)) + g;
              const long i = L3(x, y, z, e);
              if (!band0) {  // WyAdvector::maxCourant: every owned face, the sum over the band
                acc.face = Kokkos::fmax(acc.face, Kokkos::fabs(u(i)));
                acc.face = Kokkos::fmax(acc.face, Kokkos::fabs(v(i)));
                acc.face = Kokkos::fmax(acc.face, Kokkos::fabs(w(i)));
              }
              const double ci = c(i);
              const bool band =
                  wyIsMixed(ci, weps) || wyColourJump(c(i - sx), ci, weps) ||
                  wyColourJump(c(i + sx), ci, weps) || wyColourJump(c(i - sy), ci, weps) ||
                  wyColourJump(c(i + sy), ci, weps) || wyColourJump(c(i - sz), ci, weps) ||
                  wyColourJump(c(i + sz), ci, weps);
              if (!band)
                return;
              const double ax = Kokkos::fmax(Kokkos::fabs(u(i)), Kokkos::fabs(u(i - sx)));
              const double ay = Kokkos::fmax(Kokkos::fabs(v(i)), Kokkos::fabs(v(i - sy)));
              const double az = Kokkos::fmax(Kokkos::fabs(w(i)), Kokkos::fabs(w(i - sz)));
              if (band0)  // WyAdvector::maxCourantInterface
                acc.addCell(ax, ay, az);
              else
                acc.sum = Kokkos::fmax(acc.sum, ax + ay + az);
            },
            WyCourantMax(m));
        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
          outFace(T.base + k) = m.face * J.dth;
          outSum(T.base + k) = m.sum * J.dth;
        });
      });
}

// ---- stage 2: the frozen dilation flag ----------------------------------------------------------

/// `WyAdvector::freezeDilationFlag` over every job's extended block. `T.off` = extended lengths.
/// Host: the extended block's rows (H-4b).
template <class Exec = SExec>
inline void vofBatchFreeze(const VofBlockTable& T) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_freeze", T.nj,
        [&](const int k) { return static_cast<long>(T.job[k].e.y) * T.job[k].e.z; },
        [=](const int k, const long r) {
          const VofBlockJob& J = T.job[k];
          const long i0 = r * J.e.x;  // extended row r = (r % e.y, r / e.y)
          const double* c = J.c;
          unsigned char* cc = J.cc;
          PECLET_FLOW_OMP_SIMD
          for (int x = 0; x < J.e.x; ++x)
            cc[i0 + x] = c[i0 + x] > 0.5 ? 1u : 0u;
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_freeze", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofBlockJob& J = T.job[k];
        const long i = t - T.off[k];
        J.cc[i] = J.c[i] > 0.5 ? 1u : 0u;
      });
}

// ---- stage 3a/b: the worklist and the PLIC reconstruction --------------------------------------

/// `WyAdvector::reconstructImpl`'s worklist scan, over the concatenated grown-by-one regions
/// (`T.off` = `vofJobGrown1`). The list of job k is written at `list(listBase + start(k) ...)` in
/// the per-block scan's order; `start(base + k)` / `end(base + k)` receive the job's list range
/// (absolute positions), so its count never leaves the device.
template <class Exec = SExec>
inline void vofBatchWorklist(const VofBlockTable& T, LField list, LField start, LField end) {
  if constexpr (kVofHostExec<Exec>) {  // H-4(d): the grown-by-one rows
    vofHostRowScan<Exec>(
        "vof::block::batch_worklist", T.nj, T.base,
        [&](const int k) { return static_cast<long>(T.job[k].n.y + 2) * (T.job[k].n.z + 2); },
        [=](const int k, const long r, int& x0, int& x1) {
          const VofBlockJob& J = T.job[k];
          const int ry = J.n.y + 2, g = J.g;
          x0 = g - 1;
          x1 = g + J.n.x + 1;
          return L3(0, g - 1 + static_cast<int>(r % ry), g - 1 + static_cast<int>(r / ry), J.e);
        },
        [=](const int k, const long i) { return wyIsMixed(T.job[k].c[i], T.job[k].weps); }, list,
        start, end);
    return;
  }
  Kokkos::parallel_scan(
      "vof::block::batch_worklist", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t, long& upd, const bool final) {
        const int k = vofJobOf(T.off, t);
        const VofBlockJob& J = T.job[k];
        const long r = t - T.off[k];
        const int rx = J.n.x + 2, ry = J.n.y + 2;
        const int ix = static_cast<int>(r % rx);
        const int iy = static_cast<int>((r / rx) % ry);
        const int iz = static_cast<int>(r / (static_cast<long>(rx) * ry));
        const int g = J.g;
        const long i = L3(g - 1 + ix, g - 1 + iy, g - 1 + iz, J.e);
        const bool mixed = wyIsMixed(J.c[i], J.weps);
        if (final) {
          if (r == 0)
            start(T.base + k) = upd;
          if (mixed)
            list(upd) = i;
          if (t + 1 == T.off[k + 1])
            end(T.base + k) = upd + (mixed ? 1 : 0);
        }
        if (mixed)
          ++upd;
      });
}

/// `wyReconstructCell` over each job's compacted list: launched over the upper bound (the job's
/// region), a thread past its job's count exits. Host: the exact counts (H-4a).
template <class Exec = SExec>
inline void vofBatchPlic(const VofBlockTable& T, LField list, LField start, LField end) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostListFor<Exec>("vof::block::batch_plic", T.nj, vofListCount(T, start, end),
                         [=](const int k, const long t) {
                           const long q = start(T.base + k) + t;
                           const VofBlockJob& J = T.job[k];
                           const long sy = J.e.x, sz = static_cast<long>(J.e.x) * J.e.y;
                           wyReconstructCell(VofRawField{J.c}, list(q), sy, sz, VofRawField{J.mx},
                                             VofRawField{J.my}, VofRawField{J.mz},
                                             VofRawField{J.al});
                         });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_plic", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const long s0 = start(T.base + k);
        const long q = s0 + (t - T.off[k]);
        if (q >= end(T.base + k))
          return;
        const VofBlockJob& J = T.job[k];
        const long sy = J.e.x, sz = static_cast<long>(J.e.x) * J.e.y;
        wyReconstructCell(VofRawField{J.c}, list(q), sy, sz, VofRawField{J.mx}, VofRawField{J.my},
                          VofRawField{J.mz}, VofRawField{J.al});
      });
}

// ---- stage 3c/d: fluxes and the sweep update ----------------------------------------------------

/// A sweep's face range of one job: the inner region with one extra layer on the low side of `d`.
inline long vofJobFaces(const VofBlockJob& J, int d) {
  return static_cast<long>(J.n.x + (d == 0)) * (J.n.y + (d == 1)) * (J.n.z + (d == 2));
}

/// The flux of `d`-face `p` of job `J` (the per-cell body of `vofBatchFlux`, both launch forms).
KOKKOS_INLINE_FUNCTION void vofBatchFluxCell(const VofBlockJob& J, int d, long p) {
  const I3 e = J.e;
  const long sd = d == 0 ? 1 : (d == 1 ? static_cast<long>(e.x) : static_cast<long>(e.x) * e.y);
  const VofRawField c{J.c}, mx{J.mx}, my{J.my}, mz{J.mz}, al{J.al}, u{J.u[d]};
  if (J.outside != nullptr) {
    J.fl[p] =
        wyFaceFluxBc(u(p) * J.dth, p, sd, d, c, mx, my, mz, al, VofRawMask{J.outside}, J.weps);
    return;
  }
  J.fl[p] = wyFaceFlux(u(p) * J.dth, p, sd, d, c, mx, my, mz, al, J.weps);
}

/// `WyAdvector::computeFluxesImpl` (uncut): one flux per `d`-face, `wyFaceFlux` (or, for a job
/// carrying the WO-R mask, `wyFaceFluxBc`). `T.off` = `vofJobFaces(d)`. Host: the face range's
/// rows (H-4b).
template <class Exec = SExec>
inline void vofBatchFlux(const VofBlockTable& T, int d) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_flux", T.nj,
        [&](const int k) {
          const VofBlockJob& J = T.job[k];
          return static_cast<long>(J.n.y + (d == 1)) * (J.n.z + (d == 2));
        },
        [=](const int k, const long r) {
          const VofBlockJob& J = T.job[k];
          const int ay = J.n.y + (d == 1), g = J.g;
          const int y = static_cast<int>(r % ay) + g - (d == 1);
          const int z = static_cast<int>(r / ay) + g - (d == 2);
          const long i0 = L3(0, y, z, J.e);
          const int x0 = g - (d == 0), x1 = g + J.n.x;
          PECLET_FLOW_OMP_SIMD
          for (int x = x0; x < x1; ++x)
            vofBatchFluxCell(J, d, i0 + x);
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_flux", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofBlockJob& J = T.job[k];
        const long r = t - T.off[k];
        const int ax = J.n.x + (d == 0), ay = J.n.y + (d == 1);
        const int g = J.g;
        const int x = static_cast<int>(r % ax) + g - (d == 0);
        const int y = static_cast<int>((r / ax) % ay) + g - (d == 1);
        const int z = static_cast<int>(r / (static_cast<long>(ax) * ay)) + g - (d == 2);
        vofBatchFluxCell(J, d, L3(x, y, z, J.e));
      });
}

/// The WO-R boundary ledger (`WyAdvector::accumulateBcFaceVolume`) of the jobs carrying the mask:
/// one thread per (job, side), summing its plane of `d`-fluxes in (p0 fastest, p1) row order into
/// `out(stride (base + k) + slot0 + face)` -- a fixed order, which is a C2 order change against the
/// per-block MDRange2 reduction (recorded; `doc/vof_step_performance_design.md` §5.9). The block
/// container installs no mask today, so the path is inert on every shipped configuration.
inline void vofBatchBcLedger(const VofBlockTable& T, int d, SField out, int stride, int slot0) {
  Kokkos::parallel_for(
      "vof::block::batch_bcvol", Kokkos::RangePolicy<SExec>(SExec(), 0, 2 * T.nj),
      KOKKOS_LAMBDA(const long t) {
        const int k = static_cast<int>(t / 2), s = static_cast<int>(t % 2);
        const VofBlockJob& J = T.job[k];
        const int f = 2 * d + s;
        if (J.outside == nullptr || !J.bcOwn[f])
          return;
        const I3 e = J.e, n = J.n;
        const int g = J.g;
        const int b = (d + 1) % 3, c2 = (d + 2) % 3;
        const long st[3] = {1, e.x, static_cast<long>(e.x) * e.y};
        const long sd = st[d], sb = st[b], sc = st[c2];
        const int nn[3] = {n.x, n.y, n.z};
        const int fa = (s == 0) ? (g - 1) : (g + nn[d] - 1);
        double acc = 0.0;
        for (int p1 = g; p1 < g + nn[c2]; ++p1)
          for (int p0 = g; p0 < g + nn[b]; ++p0)
            acc += J.fl[static_cast<long>(p0) * sb + static_cast<long>(p1) * sc +
                        static_cast<long>(fa) * sd];
        out(static_cast<long>(stride) * (T.base + k) + slot0 + f) += (s == 0) ? acc : -acc;
      });
}

/// The sweep update of inner cell `i` of job `J` (the per-cell body of `vofBatchUpdate`).
KOKKOS_INLINE_FUNCTION void vofBatchUpdateCell(const VofBlockJob& J, int d, long i) {
  const I3 e = J.e;
  const long sd = d == 0 ? 1 : (d == 1 ? static_cast<long>(e.x) : static_cast<long>(e.x) * e.y);
  const double dth = J.dth;
  const VofRawField c{J.c}, fl{J.fl}, u{J.u[d]};
  const unsigned char* cc = J.cc;
  // The dilation term must scale the SAME uf by the SAME dt/h as the flux, or the exact
  // cancellation in full cells (advect_wy.hpp header) is lost to rounding.
  const double aP = u(i) * dth, aM = u(i - sd) * dth;
  const double dil = cc[i] ? (aP - aM) : 0.0;
  c(i) = c(i) + (fl(i - sd) - fl(i)) + dil;
}

/// `WyAdvector::applySweepImpl` (uncut) over the inner regions (`T.off` = `vofJobInner`); the
/// expression verbatim. Host: the inner rows (H-4b).
template <class Exec = SExec>
inline void vofBatchUpdate(const VofBlockTable& T, int d) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_update", T.nj,
        [&](const int k) { return static_cast<long>(T.job[k].n.y) * T.job[k].n.z; },
        [=](const int k, const long r) {
          const VofBlockJob& J = T.job[k];
          const int g = J.g;
          const long i0 =
              L3(0, static_cast<int>(r % J.n.y) + g, static_cast<int>(r / J.n.y) + g, J.e);
          PECLET_FLOW_OMP_SIMD
          for (int x = g; x < g + J.n.x; ++x)
            vofBatchUpdateCell(J, d, i0 + x);
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_update", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofBlockJob& J = T.job[k];
        const long r = t - T.off[k];
        const I3 e = J.e, n = J.n;
        const int g = J.g;
        const int x = static_cast<int>(r % n.x) + g;
        const int y = static_cast<int>((r / n.x) % n.y) + g;
        const int z = static_cast<int>(r / (static_cast<long>(n.x) * n.y)) + g;
        vofBatchUpdateCell(J, d, L3(x, y, z, e));
      });
}

// ---- stage 3e: the block ghost policy (`VofBlockSet::fillBlockGhosts`), pass by pass ------------

/// Pass 1: every ghost cell of every job -> 0. `T.off` = extended lengths. Host: only the ghost
/// shell's rows, in `CutcellMG::fillWrap`'s three-slab split (H-4b) -- the z-ghost planes (every
/// y), the y-ghost rows of the inner z range, then the two x-ghost runs of each inner row.
template <class Exec = SExec>
inline void vofBatchGhostZero(const VofBlockTable& T) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_ghost_zero", T.nj,
        [&](const int k) {
          const VofBlockJob& J = T.job[k];
          return static_cast<long>(J.e.z - J.n.z) * J.e.y +
                 static_cast<long>(J.n.z) * (J.e.y - J.n.y) + static_cast<long>(J.n.z) * J.n.y;
        },
        [=](const int k, const long r) {
          const VofBlockJob& J = T.job[k];
          const I3 e = J.e, n = J.n;
          const int g = J.g;
          const long rZ = static_cast<long>(e.z - n.z) * e.y,
                     rY = static_cast<long>(n.z) * (e.y - n.y);
          double* c = J.c;
          if (r < rZ + rY) {  // a whole ghost row
            int y, z;
            if (r < rZ) {  // z-ghost plane row
              const int l = static_cast<int>(r / e.y);
              y = static_cast<int>(r - static_cast<long>(l) * e.y);
              z = l < g ? l : n.z + l;
            } else {  // y-ghost row of the inner z range
              const long t2 = r - rZ;
              const int zi = static_cast<int>(t2 / (e.y - n.y));
              const int l = static_cast<int>(t2 - static_cast<long>(zi) * (e.y - n.y));
              y = l < g ? l : n.y + l;
              z = g + zi;
            }
            const long i0 = L3(0, y, z, e);
            PECLET_FLOW_OMP_SIMD
            for (int x = 0; x < e.x; ++x)
              c[i0 + x] = 0.0;
            return;
          }
          const long t3 = r - rZ - rY;  // the x-ghost runs of inner row (yi, zi)
          const int zi = static_cast<int>(t3 / n.y),
                    yi = static_cast<int>(t3 - static_cast<long>(zi) * n.y);
          const long i0 = L3(0, g + yi, g + zi, e);
          for (int x = 0; x < g; ++x)
            c[i0 + x] = 0.0;
          for (int x = g + n.x; x < e.x; ++x)
            c[i0 + x] = 0.0;
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_ghost_zero", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofBlockJob& J = T.job[k];
        const long i = t - T.off[k];
        const I3 e = J.e, n = J.n;
        const int g = J.g;
        const int x = static_cast<int>(i % e.x);
        const int y = static_cast<int>((i / e.x) % e.y);
        const int z = static_cast<int>(i / (static_cast<long>(e.x) * e.y));
        if (x >= g && x < g + n.x && y >= g && y < g + n.y && z >= g && z < g + n.z)
          return;
        J.c[i] = 0.0;
      });
}

/// Pass 2 on axis `a` (`colour_field.hpp::periodicFill`, one axis): only the jobs whose block spans
/// the periodic axis `a` are in `T`; `T.off` = the transverse plane sizes `dims[b] * dims[c]`.
/// Host: only the rows of the two `a`-ghost slabs (H-4b) -- for `a` = x the `g` cells at each end
/// of every extended row, for `a` = y or z whole x-rows. Each ghost cell is written once, from a
/// cell inside along `a`, as in the device form.
template <class Exec = SExec>
inline void vofBatchPeriodic(const VofBlockTable& T, int a) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_periodic", T.nj,
        [&](const int k) {
          const I3 e = T.job[k].e;
          const int g = T.job[k].g;
          return a == 0 ? static_cast<long>(e.y) * e.z
                        : (a == 1 ? 2L * g * e.z : static_cast<long>(e.y) * 2 * g);
        },
        [=](const int k, const long r) {
          const VofBlockJob& J = T.job[k];
          const I3 e = J.e;
          const int g = J.g;
          double* f = J.c;
          if (a == 0) {  // extended row r: the g x-ghosts at each end
            const int N = e.x - 2 * g;
            const long base = r * e.x;
            for (int gl = 0; gl < g; ++gl) {
              f[base + gl] = f[base + gl + N];
              f[base + g + N + gl] = f[base + g + gl];
            }
            return;
          }
          long dst, src;
          if (a == 1) {  // ghost row (l, z): y = l (low) or g + N + (l - g) (high)
            const int N = e.y - 2 * g;
            const int z = static_cast<int>(r / (2 * g)), l = static_cast<int>(r % (2 * g));
            const int y = l < g ? l : N + l, sy = l < g ? l + N : l;  // high: y - N = g + (l - g)
            dst = L3(0, y, z, e);
            src = L3(0, sy, z, e);
          } else {  // ghost row (y, l)
            const int N = e.z - 2 * g;
            const int l = static_cast<int>(r / e.y), y = static_cast<int>(r % e.y);
            const int z = l < g ? l : N + l, sz = l < g ? l + N : l;
            dst = L3(0, y, z, e);
            src = L3(0, y, sz, e);
          }
          PECLET_FLOW_OMP_SIMD
          for (int x = 0; x < e.x; ++x)
            f[dst + x] = f[src + x];
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_periodic", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofBlockJob& J = T.job[k];
        const long r = t - T.off[k];
        const I3 e = J.e;
        const int g = J.g;
        const long st[3] = {1, e.x, static_cast<long>(e.x) * e.y};
        const int dims[3] = {e.x, e.y, e.z};
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        const long sa = st[a], sb = st[b], sc = st[c];
        const int N = dims[a] - 2 * g;
        const int p0 = static_cast<int>(r % dims[b]);
        const int p1 = static_cast<int>(r / dims[b]);
        const VofRawField f{J.c};
        const long base = static_cast<long>(p0) * sb + static_cast<long>(p1) * sc;
        for (int gl = 0; gl < g; ++gl) {
          f(base + static_cast<long>(gl) * sa) = f(base + static_cast<long>(gl + N) * sa);
          f(base + static_cast<long>(g + N + gl) * sa) = f(base + static_cast<long>(g + gl) * sa);
        }
      });
}

/// The clamp of extended cell (x, y, z) of job `J` (the per-cell body of `vofBatchClamp`).
KOKKOS_INLINE_FUNCTION void vofBatchClampCell(const VofBlockJob& J, int x, int y, int z, int q0,
                                              int q1, int q2, bool p0, bool p1, bool p2) {
  const I3 e = J.e, o = J.o;
  const int g = J.g;
  const int gx = x - g + o.x, gy = y - g + o.y, gz = z - g + o.z;
  const int cx = p0 ? gx : (gx < 0 ? 0 : (gx >= q0 ? q0 - 1 : gx));
  const int cy = p1 ? gy : (gy < 0 ? 0 : (gy >= q1 ? q1 - 1 : gy));
  const int cz = p2 ? gz : (gz < 0 ? 0 : (gz >= q2 ? q2 - 1 : gz));
  if (cx != gx || cy != gy || cz != gz)
    J.c[L3(x, y, z, e)] = J.c[L3(cx - o.x + g, cy - o.y + g, cz - o.z + g, e)];
}

/// Pass 3 (`colour_field.hpp::clampFill`, `skip = 0`): the part of each extended block outside a
/// NON-periodic domain takes the globally clamped value. `T.off` = extended lengths. Host: the
/// extended rows, skipping a row inside the domain on every non-periodic axis -- no cell of it
/// writes (H-4b). A source cell is inside on every non-periodic axis, so it is never written.
template <class Exec = SExec>
inline void vofBatchClamp(const VofBlockTable& T, I3 gs, bool px, bool py, bool pz) {
  const bool p0 = px, p1 = py, p2 = pz;
  const int q0 = gs.x, q1 = gs.y, q2 = gs.z;
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_clamp", T.nj,
        [&](const int k) { return static_cast<long>(T.job[k].e.y) * T.job[k].e.z; },
        [=](const int k, const long r) {
          const VofBlockJob& J = T.job[k];
          const I3 e = J.e, o = J.o;
          const int g = J.g;
          const int y = static_cast<int>(r % e.y), z = static_cast<int>(r / e.y);
          const int gy = y - g + o.y, gz = z - g + o.z, gx0 = o.x - g, gx1 = o.x - g + e.x;
          if ((p1 || (gy >= 0 && gy < q1)) && (p2 || (gz >= 0 && gz < q2)) &&
              (p0 || (gx0 >= 0 && gx1 <= q0)))
            return;  // inside on every non-periodic axis: nothing in this row writes
          for (int x = 0; x < e.x; ++x)
            vofBatchClampCell(J, x, y, z, q0, q1, q2, p0, p1, p2);
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_clamp", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofBlockJob& J = T.job[k];
        const long i = t - T.off[k];
        const I3 e = J.e;
        const int x = static_cast<int>(i % e.x);
        const int y = static_cast<int>((i / e.x) % e.y);
        const int z = static_cast<int>(i / (static_cast<long>(e.x) * e.y));
        vofBatchClampCell(J, x, y, z, q0, q1, q2, p0, p1, p2);
      });
}

}  // namespace peclet::flow::vof

// The stage parts, in stage order (each continues the namespace where the previous one ends).
// clang-format off
#include "vof/block_batch_debris.hpp"
#include "vof/block_batch_bbox.hpp"
#include "vof/block_batch_curvature.hpp"
#include "vof/block_batch_stats.hpp"
// clang-format on

#endif  // PECLET_FLOW_VOF_BLOCK_BATCH_HPP
