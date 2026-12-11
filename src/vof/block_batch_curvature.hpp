/// @file
/// @brief flow — batched VoF block stage 6: the curvature cascade (the batched worklist) and the
/// CSF face force (`VofBlockSet::computeCsf`).
///
/// One stage file of vof/block_batch.hpp (the batched VoF block-container stages, C1), which
/// includes this file at its bottom, in stage order; this file is never included on its own.
#ifndef PECLET_FLOW_VOF_BLOCK_BATCH_CURVATURE_HPP
#define PECLET_FLOW_VOF_BLOCK_BATCH_CURVATURE_HPP

namespace peclet::flow::vof {

// ---- stage 6: the curvature cascade and the CSF face force (`VofBlockSet::computeCsf`) ---------

/// One master block's cascade (`VofCurvature`, worklist mode) for the batched launches: its planes,
/// curvature, branch and force fields, and every argument the per-cascade passes give the shared
/// cell bodies (`wyReconstructCell`, `curvHeightCell`, `curvFallbackCell`, the clip, the census,
/// `csfFaceCurvature` + `csfFaceForce`).
struct VofCurvJob {
  double *c, *mx, *my, *mz, *al, *kap, *br;
  int* slot;     ///< the block's slot map (design G §5.2): absolute `cListG_` positions
  double* f[3];  ///< the block's CSF face force, per component
  I3 e, n;
  int g;
  double ieps, mtol, ptW, peps, dW, cmin, km;
  bool forceFb, oneDir, useFit;
  VofMetric gm;
};

struct VofCurvTable {
  VofCurvJob job[kVofBlockBatch];
  long off[kVofBlockBatch + 1];
  int nj;
  int base;
  PvMoments* cache;  ///< the chunk's moment cache, indexed like the grown list (design G §5.2)
};

template <class F>
inline long vofSetOffsets(VofCurvTable& T, F size) {
  T.off[0] = 0;
  for (int k = 0; k < T.nj; ++k)
    T.off[k + 1] = T.off[k] + size(T.job[k]);
  for (int k = T.nj; k < kVofBlockBatch; ++k)
    T.off[k + 1] = T.off[T.nj];
  return T.off[T.nj];
}
inline long vofCurvInner(const VofCurvJob& J) {
  return static_cast<long>(J.n.x) * J.n.y * J.n.z;
}
/// The inner region grown by `kPvHalf`: every cell `VofCurvature::reconstructPlanes` writes.
inline long vofCurvGrown(const VofCurvJob& J) {
  return static_cast<long>(J.n.x + 2 * kPvHalf) * (J.n.y + 2 * kPvHalf) * (J.n.z + 2 * kPvHalf);
}

/// Cell `r` of job `J`'s grown (`grown`) or inner region, in the region's x-fastest order.
KOKKOS_INLINE_FUNCTION long vofCurvCell(const VofCurvJob& J, long r, bool grown) {
  const int gr = grown ? kPvHalf : 0;
  const int rx = J.n.x + 2 * gr, ry = J.n.y + 2 * gr;
  const int ix = static_cast<int>(r % rx);
  const int iy = static_cast<int>((r / rx) % ry);
  const int iz = static_cast<int>(r / (static_cast<long>(rx) * ry));
  return L3(J.g - gr + ix, J.g - gr + iy, J.g - gr + iz, J.e);
}

/// Rows of job `J`'s grown (`grown`) or inner region, for the host row forms (H-4b).
inline long vofCurvRows(const VofCurvJob& J, bool grown) {
  const int gr = grown ? kPvHalf : 0;
  return static_cast<long>(J.n.y + 2 * gr) * (J.n.z + 2 * gr);
}

/// The first cell of row `r` of job `J`'s grown or inner region, and the region's x range.
inline long vofCurvRow(const VofCurvJob& J, long r, bool grown, int& x0, int& x1) {
  const int gr = grown ? kPvHalf : 0;
  const int ry = J.n.y + 2 * gr;
  x0 = J.g - gr;
  x1 = J.g + J.n.x + gr;
  return L3(0, J.g - gr + static_cast<int>(r % ry), J.g - gr + static_cast<int>(r / ry), J.e);
}

/// `VofCurvature::compact`: the interfacial cells of the grown (`grown`) or inner region, in the
/// per-cascade scan's order; each job's range lands in `start`/`end` (absolute list positions).
template <class Exec = SExec>
inline void vofCurvCompact(const VofCurvTable& T, bool grown, LField list, LField start,
                           LField end) {
  if constexpr (kVofHostExec<Exec>) {  // H-4(d): the grown or inner rows
    vofHostRowScan<Exec>(
        "vof::block::batch_curv_compact", T.nj, T.base,
        [&](const int k) { return vofCurvRows(T.job[k], grown); },
        [=](const int k, const long r, int& x0, int& x1) {
          return vofCurvRow(T.job[k], r, grown, x0, x1);
        },
        [=](const int k, const long i) { return vofIsInterface(T.job[k].c[i], T.job[k].ieps); },
        list, start, end);
    return;
  }
  Kokkos::parallel_scan(
      "vof::block::batch_curv_compact", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t, long& upd, const bool final) {
        const int k = vofJobOf(T.off, t);
        const VofCurvJob& J = T.job[k];
        const long r = t - T.off[k];
        const long i = vofCurvCell(J, r, grown);
        const bool hit = vofIsInterface(J.c[i], J.ieps);
        if (final) {
          if (r == 0)
            start(T.base + k) = upd;
          if (hit)
            list(upd) = i;
          if (t + 1 == T.off[k + 1])
            end(T.base + k) = upd + (hit ? 1 : 0);
        }
        if (hit)
          ++upd;
      });
}

/// `reconstructPlanes` (worklist mode), part 1: zero the four plane fields and clear the slot map
/// (design G §5.2) over the grown region. Host: the grown rows (H-4b).
template <class Exec = SExec>
inline void vofCurvPlanesZero(const VofCurvTable& T) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_curv_planes_zero", T.nj,
        [&](const int k) { return vofCurvRows(T.job[k], true); },
        [=](const int k, const long r) {
          const VofCurvJob& J = T.job[k];
          int x0, x1;
          const long i0 = vofCurvRow(J, r, true, x0, x1);
          PECLET_FLOW_OMP_SIMD
          for (int x = x0; x < x1; ++x) {
            J.mx[i0 + x] = 0.0;
            J.my[i0 + x] = 0.0;
            J.mz[i0 + x] = 0.0;
            J.al[i0 + x] = 0.0;
            J.slot[i0 + x] = -1;
          }
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_curv_planes_zero", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofCurvJob& J = T.job[k];
        const long i = vofCurvCell(J, t - T.off[k], true);
        J.mx[i] = 0.0;
        J.my[i] = 0.0;
        J.mz[i] = 0.0;
        J.al[i] = 0.0;
        J.slot[i] = -1;
      });
}

/// Entry `q` (an absolute grown-list position) of job `k` of the planes pass (below).
KOKKOS_INLINE_FUNCTION void vofCurvPlaneEntry(const VofCurvTable& T, int k, long q, LField list) {
  const VofCurvJob& J = T.job[k];
  const long sy = J.e.x, sz = static_cast<long>(J.e.x) * J.e.y;
  const long i = list(q);
  wyReconstructCell(VofRawField{J.c}, i, sy, sz, VofRawField{J.mx}, VofRawField{J.my},
                    VofRawField{J.mz}, VofRawField{J.al});
  curvMomentsBuild(J.mx[i], J.my[i], J.mz[i], J.al[i], J.gm, T.cache[q]);
  J.slot[i] = static_cast<int>(q);
}

/// Part 2: `wyReconstructCell` over the grown interfacial list (upper bound: the grown region), and
/// each cell's moment cache entry from the plane it just wrote, at its list position `q`, which
/// becomes its slot (design G §5.2). Host: the exact counts (H-4a).
template <class Exec = SExec>
inline void vofCurvPlanesList(const VofCurvTable& T, LField list, LField start, LField end) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostListFor<Exec>(
        "vof::block::batch_curv_planes", T.nj, vofListCount(T, start, end),
        [=](const int k, const long t) { vofCurvPlaneEntry(T, k, start(T.base + k) + t, list); });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_curv_planes", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const long q = start(T.base + k) + (t - T.off[k]);
        if (q >= end(T.base + k))
          return;
        vofCurvPlaneEntry(T, k, q, list);
      });
}

/// `heightPass` (worklist mode), part 1: every inner cell to kappa = 0, branch = kCurvNone. Host:
/// the inner rows (H-4b).
template <class Exec = SExec>
inline void vofCurvHfReset(const VofCurvTable& T) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_curv_hf_reset", T.nj,
        [&](const int k) { return vofCurvRows(T.job[k], false); },
        [=](const int k, const long r) {
          const VofCurvJob& J = T.job[k];
          int x0, x1;
          const long i0 = vofCurvRow(J, r, false, x0, x1);
          PECLET_FLOW_OMP_SIMD
          for (int x = x0; x < x1; ++x) {
            J.kap[i0 + x] = 0.0;
            J.br[i0 + x] = static_cast<double>(kCurvNone);
          }
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_curv_hf_reset", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const VofCurvJob& J = T.job[k];
        const long i = vofCurvCell(J, t - T.off[k], false);
        J.kap[i] = 0.0;
        J.br[i] = static_cast<double>(kCurvNone);
      });
}

/// Tier 3 of the batched cascade on a DEVICE (C3, `doc/vof_step_performance_design.md` §4.7,
/// §5.11; launch shape: coordinator decision 2026-10-02, option C). The interfacial counts stay on
/// the device (§4.6), so the league cannot be the number of entries; instead a FIXED league of
/// persistent warp-teams strides over the concatenated device-counted entries
/// `g = league_rank, league_rank + league_size, ...`, each entry handled by `curvFallbackTeam` (the
/// same body as `VofCurvature::fallbackBatch`'s team path: neighbour compaction + canonical-order
/// accumulation, design G §5.4, bit for bit the one-thread `curvFallbackCell`). No host read, no
/// empty teams.
///
/// League size: one team per hardware warp slot, `concurrency() / kVofWarp` (on CUDA = SMs x
/// resident threads per SM / 32), capped by `kVofTier3MaxTeams`. Teams beyond the resident
/// number simply start later; the stride covers every entry whatever the league.
inline constexpr int kVofTier3MaxTeams = 1 << 16;
inline void vofCurvFallbackTeams(const VofCurvTable& T, LField list, LField start, LField end) {
  using Policy = Kokkos::TeamPolicy<SExec>;
  constexpr int side = 2 * kPvHalf + 1, nk = side * side * side;
  const int league =
      std::max(1, std::min(kVofTier3MaxTeams, static_cast<int>(SExec().concurrency() / kVofWarp)));
  Policy pol(SExec(), league, kVofWarp);
  pol.set_scratch_size(0, Kokkos::PerTeam(VofPvTeamScratch::shmem(nk)));
  Kokkos::parallel_for(
      "vof::block::batch_curv_pv_team", pol, KOKKOS_LAMBDA(const typename Policy::member_type& tm) {
        const VofPvTeamScratch sc(tm, nk);
        long cum[kVofBlockBatch + 1];  // device prefix of the jobs' entry counts
        cum[0] = 0;
        for (int k = 0; k < T.nj; ++k)
          cum[k + 1] = cum[k] + (end(T.base + k) - start(T.base + k));
        for (long g = tm.league_rank(); g < cum[T.nj]; g += tm.league_size()) {
          int k = 0;
          while (g >= cum[k + 1])
            ++k;
          const VofCurvJob& J = T.job[k];
          const long i = list(start(T.base + k) + (g - cum[k]));
          const long sy = J.e.x, sz = static_cast<long>(J.e.x) * J.e.y;
          curvFallbackTeam(tm, sc, i, VofPvCached{J.slot, T.cache}, VofRawField{J.kap},
                           VofRawField{J.br}, sy, sz, kPvHalf, J.dW, J.cmin, J.gm);
          tm.team_barrier();  // the single lane is done with the scratch before the next entry's
                              // scan
        }
      });
}

/// Entry `q` (an absolute list position) of job `k` of a cascade list pass (see below): the body
/// shared by the device and host launch forms. `pass` 0 = tiers 1-2, 1 = tier 3, 2 = the clip,
/// 3 = the census, 4 = all four in that order (the host's fused pass, design G §5.5).
KOKKOS_INLINE_FUNCTION void vofCurvListEntry(const VofCurvTable& T, int pass, int k, long q,
                                             LField list, LField cnt) {
  const VofCurvJob& J = T.job[k];
  const long i = list(q);
  const long sy = J.e.x, sz = static_cast<long>(J.e.x) * J.e.y;
  const VofRawField c{J.c}, mx{J.mx}, my{J.my}, mz{J.mz}, al{J.al}, kap{J.kap}, br{J.br};
  const bool all = pass == 4;
  if (pass == 0 || all) {
    curvHeightCell(i, c, mx, my, mz, al, kap, br, 1L, sy, sz, J.mtol, J.ptW, J.ieps, J.forceFb,
                   J.oneDir, J.useFit, J.gm, J.peps);
    if (!all)
      return;
  }
  if (pass == 1 || all) {
    curvFallbackCell(i, VofPvCached{J.slot, T.cache}, kap, br, sy, sz, kPvHalf, J.dW, J.cmin, J.gm);
    if (!all)
      return;
  }
  long* ct = &cnt(8 * (T.base + k));
  if (pass == 2 || all) {
    const double km = J.km;
    // km <= 0: this cascade's clip is off (VofCurvature::clipPass returns 0).
    // `!(|k| <= km)` rather than `|k| > km`: a NaN curvature is clipped (to +km, the sign of
    // a NaN is meaningless) and counted, never silently kept.
    if (km > 0.0 && csfKappaDefined(br(i)) && !(Kokkos::fabs(kap(i)) <= km)) {
      kap(i) = (kap(i) == kap(i)) ? Kokkos::copysign(km, kap(i)) : km;
      Kokkos::atomic_add(&ct[7], 1L);
    }
    if (!all)
      return;
  }
  const int b = static_cast<int>(br(i));
  if (b == kCurvNone)
    return;
  Kokkos::atomic_add(&ct[0], 1L);
  if (b == kCurvHf)
    Kokkos::atomic_add(&ct[1], 1L);
  else if (b == kCurvHfMixed)
    Kokkos::atomic_add(&ct[2], 1L);
  else if (b == kCurvHfFit)
    Kokkos::atomic_add(&ct[3], 1L);
  else if (b == kCurvPv)
    Kokkos::atomic_add(&ct[4], 1L);
  else if (b == kCurvPvReduced)
    Kokkos::atomic_add(&ct[5], 1L);
  else
    Kokkos::atomic_add(&ct[6], 1L);
}

/// The per-list-cell passes of the cascade over the inner interfacial list (upper bound: the inner
/// region): `pass` 0 = tiers 1-2 (`curvHeightCell`), 1 = tier 3 (`curvFallbackCell`), 2 = the
/// admissibility clip (its count into `cnt(8 (base + k) + 7)`), 3 = the branch census (its seven
/// counters into `cnt(8 (base + k) + 0..6)`, in `VofCurvature::census`'s order). The counts are
/// integer atomics: exact whatever the order. Host: the exact counts (H-4a).
template <class Exec = SExec>
inline void vofCurvListPass(const VofCurvTable& T, int pass, LField list, LField start, LField end,
                            LField cnt) {
  if constexpr (kVofHostExec<Exec>) {  // tier 3 included: the host keeps the loop
    vofHostListFor<Exec>("vof::block::batch_curv_list", T.nj, vofListCount(T, start, end),
                         [=](const int k, const long t) {
                           vofCurvListEntry(T, pass, k, start(T.base + k) + t, list, cnt);
                         });
    return;
  }
  if constexpr (!Kokkos::SpaceAccessibility<Kokkos::HostSpace, SField::memory_space>::accessible) {
    if (pass == 1) {  // tier 3 on a device: persistent warp-teams (C3); the host keeps the loop
      vofCurvFallbackTeams(T, list, start, end);
      return;
    }
  }
  Kokkos::parallel_for(
      "vof::block::batch_curv_list", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        const long q = start(T.base + k) + (t - T.off[k]);
        if (q >= end(T.base + k))
          return;
        vofCurvListEntry(T, pass, k, q, list, cnt);
      });
}

/// The whole cascade list stage of a chunk: tiers 1-2, tier 3, the clip (only if some job clips),
/// the census. A device runs the four passes (tier 3 as teams); a HOST runs ONE fused list pass
/// that calls them in that order per entry (design G §5.5) — bitwise, because each entry's tier 3
/// reads only its own branch (written by its own tiers 1-2) plus planes, colour and cache written
/// before the launch, the clip touches only its own kappa, and the census counts are integer
/// atomics.
template <class Exec = SExec>
inline void vofCurvListPasses(const VofCurvTable& T, bool anyClip, LField list, LField start,
                              LField end, LField cnt) {
  if constexpr (kVofHostExec<Exec>) {
    vofCurvListPass<Exec>(T, 4, list, start, end, cnt);
    return;
  }
  vofCurvListPass<Exec>(T, 0, list, start, end, cnt);  // tiers 1-2
  vofCurvListPass<Exec>(T, 1, list, start, end, cnt);  // tier 3
  if (anyClip)
    vofCurvListPass<Exec>(T, 2, list, start, end, cnt);  // the admissibility clip
  vofCurvListPass<Exec>(T, 3, list, start, end, cnt);    // the census
}

/// The three CSF face-force components at the low faces of inner cell `i` of job `J` (the
/// per-cell body of `vofCsfForceBatch`).
KOKKOS_INLINE_FUNCTION void vofCsfForceCell(const VofCurvJob& J, long i, double sig, double w0,
                                            double w1, double w2) {
  const long sy = J.e.x, sz = static_cast<long>(J.e.x) * J.e.y;
  const VofRawField cv{J.c}, kp{J.kap}, kb{J.br};
  for (int cc = 0; cc < 3; ++cc) {
    const double wc = cc == 0 ? w0 : (cc == 1 ? w1 : w2);
    const long strd = (cc == 0) ? 1 : (cc == 1 ? sy : sz);
    const double dC = cv(i) - cv(i - strd);
    double f = 0.0;
    if (dC != 0.0) {
      double kf = 0.0;
      vof::csfFaceCurvature(kp(i - strd), kb(i - strd), kp(i), kb(i), kf);
      f = vof::csfFaceForce(sig, kf, dC, wc);
    }
    J.f[cc][i] = f;
  }
}

/// `VofBlockSet::buildCsfForce` for every job, the three components per cell: the V4 balanced-force
/// CSF at the LOW face of each inner cell, the per-block kernel's expressions verbatim. Host: the
/// inner rows (H-4b).
template <class Exec = SExec>
inline void vofCsfForceBatch(const VofCurvTable& T, double sig, double w0, double w1, double w2) {
  if constexpr (kVofHostExec<Exec>) {
    vofHostRowFor<Exec>(
        "vof::block::batch_csf_force", T.nj,
        [&](const int k) { return vofCurvRows(T.job[k], false); },
        [=](const int k, const long r) {
          const VofCurvJob& J = T.job[k];
          int x0, x1;
          const long i0 = vofCurvRow(J, r, false, x0, x1);
          PECLET_FLOW_OMP_SIMD
          for (int x = x0; x < x1; ++x)
            vofCsfForceCell(J, i0 + x, sig, w0, w1, w2);
        });
    return;
  }
  Kokkos::parallel_for(
      "vof::block::batch_csf_force", Kokkos::RangePolicy<SExec>(SExec(), 0, T.off[T.nj]),
      KOKKOS_LAMBDA(const long t) {
        const int k = vofJobOf(T.off, t);
        vofCsfForceCell(T.job[k], vofCurvCell(T.job[k], t - T.off[k], false), sig, w0, w1, w2);
      });
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_BLOCK_BATCH_CURVATURE_HPP
