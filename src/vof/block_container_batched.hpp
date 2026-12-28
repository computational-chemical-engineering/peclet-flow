/// @file
/// @brief flow — VoF block container, C1: the batched container stages over `vof/block_batch.hpp`
/// (eligibility, job tables, ghost fill, measure, advect, debris, recentre, batched CSF).
///
/// Out-of-line member definitions of `peclet::flow::vof::VofBlockSet`. Declarations, docstrings
/// and the class state live in vof/block_container.hpp, which includes this file at its bottom;
/// this file is never included on its own.
#ifndef PECLET_FLOW_VOF_BLOCK_CONTAINER_BATCHED_HPP
#define PECLET_FLOW_VOF_BLOCK_CONTAINER_BATCHED_HPP

namespace peclet::flow::vof {

inline bool VofBlockSet::csfBatchEligible() const {
  if (!batchEligible())
    return false;
  for (const auto& b : blocks_) {
    if (!b.mine_)
      continue;
    if (!b.curv_.ready() || !b.curv_.useWorklist || b.curv_.timingOn || !b.f_[0].extent(0))
      return false;
  }
  return true;
}

inline void VofBlockSet::computeCsfBatched() {
  std::vector<VofBlock*> mb;
  for (auto& b : blocks_)
    if (b.mine_)
      mb.push_back(&b);
  const std::size_t nb = mb.size();
  if (nb == 0)
    return;
  std::vector<VofCurvJob> jobs(nb);
  bool anyClip = false;
  for (std::size_t k = 0; k < nb; ++k) {
    VofBlock& b = *mb[k];
    const VofCurvature& cv = b.curv_;
    const VofCurvFallbackJob fj = cv.fallbackJob(b.adv_.colour());
    VofCurvJob J;
    J.c = fj.c;
    J.mx = fj.mx;
    J.my = fj.my;
    J.mz = fj.mz;
    J.al = fj.al;
    J.kap = fj.kap;
    J.br = fj.br;
    J.slot = cv.slotMap().data();
    for (int c = 0; c < 3; ++c)
      J.f[c] = b.f_[c].data();
    J.e = cv.extent();
    J.n = cv.inner();
    J.g = cv.ghost();
    J.ieps = cv.interfaceEps;
    J.mtol = cv.monoTol;
    J.ptW = cv.ptWeightWidth * cv.metric.maxH();  // heightPass's `ptW`
    J.peps = cv.pureEps;
    J.dW = fj.dW;  // fallbackPass's `weightWidth * metric.maxH()`
    J.cmin = fj.cmin;
    J.km = cv.kappaClipValue();
    J.forceFb = cv.debugForceFallback;
    J.oneDir = cv.debugSingleDirection;
    J.useFit = cv.useMixedHeightFit;
    J.gm = cv.metric;
    anyClip = anyClip || (J.km > 0.0);
    jobs[k] = J;
  }
  if (static_cast<std::size_t>(cStartG_.extent(0)) < nb) {
    cStartG_ = LField("vof::block::batch_curv_sG", nb);
    cEndG_ = LField("vof::block::batch_curv_eG", nb);
    cStartI_ = LField("vof::block::batch_curv_sI", nb);
    cEndI_ = LField("vof::block::batch_curv_eI", nb);
    cCnt_ = LField("vof::block::batch_curv_counts", 8 * nb);
    cCntHost_ = Kokkos::create_mirror_view(cCnt_);
  }
  Kokkos::deep_copy(SExec(), cCnt_, 0L);
  const double wgt[3] = {metric_.h[0] * metric_.h[0], metric_.h[1] * metric_.h[1],
                         metric_.h[2] * metric_.h[2]};  // buildCsfForce's `1/h_a'^2` weights
  for (std::size_t j0 = 0; j0 < nb; j0 += kVofBlockBatch) {
    VofCurvTable T;
    T.nj = static_cast<int>(std::min<std::size_t>(kVofBlockBatch, nb - j0));
    T.base = static_cast<int>(j0);
    for (int k = 0; k < T.nj; ++k)
      T.job[k] = jobs[j0 + k];
    const long rg = vofSetOffsets(T, vofCurvGrown);
    if (static_cast<long>(cListG_.extent(0)) < rg)
      cListG_ = LField(Kokkos::view_alloc(std::string("vof::block::batch_curv_listG"),
                                          Kokkos::WithoutInitializing),
                       rg);
    // design G §5.2: the chunk's moment cache, sized and reallocated exactly like cListG_ (the
    // counts stay on the device); its positions are the slots, hence the int guard
    if (rg >= (1L << 31))
      throw std::runtime_error(
          "peclet::flow::vof::VofBlockSet: grown list capacity >= 2^31 (the slot map is int)");
    if (static_cast<long>(cCacheG_.extent(0)) < rg)
      cCacheG_ = Kokkos::View<PvMoments*, SMem>(
          Kokkos::view_alloc(std::string("vof::block::batch_curv_cacheG"),
                             Kokkos::WithoutInitializing),
          rg);
    T.cache = cCacheG_.data();
    vofCurvCompact(T, true, cListG_, cStartG_, cEndG_);
    vofCurvPlanesZero(T);
    vofCurvPlanesList(T, cListG_, cStartG_, cEndG_);
    const long ri = vofSetOffsets(T, vofCurvInner);
    if (static_cast<long>(cListI_.extent(0)) < ri)
      cListI_ = LField(Kokkos::view_alloc(std::string("vof::block::batch_curv_listI"),
                                          Kokkos::WithoutInitializing),
                       ri);
    vofCurvCompact(T, false, cListI_, cStartI_, cEndI_);
    vofCurvHfReset(T);
    vofCurvListPasses(T, anyClip, cListI_, cStartI_, cEndI_, cCnt_);  // tiers 1-3, clip, census
    vofCsfForceBatch(T, sigma, wgt[0], wgt[1], wgt[2]);
  }
  // the one read of the curvature stage (S4: instance-scoped copy + fence, not global)
  Kokkos::deep_copy(SExec(), cCntHost_, cCnt_);
  SExec().fence("vof::block::curv_census_read");
  for (std::size_t k = 0; k < nb; ++k) {
    const long* ct = &cCntHost_(8 * k);
    curvStats_.interfacial += ct[0];
    curvStats_.hf += ct[1];
    curvStats_.hfMixed += ct[2];
    curvStats_.hfFit += ct[3];
    curvStats_.pv += ct[4];
    curvStats_.pvReduced += ct[5];
    curvStats_.noEstimate += ct[6];
    curvStats_.clipped += ct[7];
  }
}

inline bool VofBlockSet::batchEligible() const {
  if (!batched)
    return false;
  for (const auto& b : blocks_) {
    if (!b.mine_)
      continue;
    const WyAdvector& a = b.adv_;
    if (!b.allocated_ || a.hasGeometry() || a.debugRecomputeDilation || !a.useWorklist ||
        a.timingOn || a.globalMax || !a.exchange || a.ghost() != ghost_)
      return false;
  }
  return true;
}

inline VofBlockJob VofBlockSet::makeJob(VofBlock& b, double dt) const {
  WyAdvector& a = b.adv_;
  VofBlockJob J;
  J.c = a.colour().data();
  J.mx = a.planeM(0).data();
  J.my = a.planeM(1).data();
  J.mz = a.planeM(2).data();
  J.al = a.planeAlpha().data();
  J.fl = a.faceFlux().data();
  for (int d = 0; d < 3; ++d)
    J.u[d] = a.faceVel(d).data();
  J.cc = a.dilationFlag().data();
  J.outside = a.hasOutsideMask() ? a.outsideMask().data() : nullptr;
  J.e = a.extent();
  J.n = a.inner();
  J.o = b.box.origin();
  J.g = a.ghost();
  J.dth = dt / a.h();  // WyAdvector::advect's `dth`
  J.weps = a.wispEps;
  J.interfaceCfl = a.interfaceLocalCfl;
  const int L[3] = {gs_.x, gs_.y, gs_.z};
  for (int d = 0; d < 3; ++d)
    J.span[d] = per_[d] && b.box.n(d) == L[d];
  for (int f = 0; f < 6; ++f)
    J.bcOwn[f] = a.bcFaceOwned(f) ? 1u : 0u;
  return J;
}

inline VofBlockTable VofBlockSet::batchTable(const std::vector<VofBlockJob>& jobs, std::size_t j0) {
  VofBlockTable T;
  T.nj = static_cast<int>(std::min<std::size_t>(kVofBlockBatch, jobs.size() - j0));
  T.base = static_cast<int>(j0);
  for (int k = 0; k < T.nj; ++k)
    T.job[k] = jobs[j0 + k];
  return T;
}

inline void VofBlockSet::batchGhostFill(VofBlockTable T) {
  vofSetOffsets(T, vofJobLen);
  vofBatchGhostZero(T);
  for (int a = 0; a < 3; ++a) {
    VofBlockTable P;
    P.nj = 0;
    P.base = T.base;
    for (int k = 0; k < T.nj; ++k)
      if (T.job[k].span[a])
        P.job[P.nj++] = T.job[k];
    if (P.nj == 0)
      continue;
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    vofSetOffsets(P, [b, c](const VofBlockJob& J) {
      const int dims[3] = {J.e.x, J.e.y, J.e.z};
      return static_cast<long>(dims[b]) * dims[c];
    });
    vofBatchPeriodic(P, a);
  }
  if (!per_[0] || !per_[1] || !per_[2])
    vofBatchClamp(T, gs_, per_[0], per_[1], per_[2]);
}

inline void VofBlockSet::ensureRead1(std::size_t len) {
  if (static_cast<std::size_t>(bRead1_.extent(0)) >= len)
    return;
  if (bRead1_.extent(0) == 0)
    bRead1_ = SField("vof::block::batch_read1", len);
  else
    Kokkos::resize(bRead1_, len);
  bRead1Host_ = Kokkos::create_mirror_view(bRead1_);
}

inline void VofBlockSet::measureBatched(double dt) {
  flushStats();
  std::vector<std::size_t> idx;
  for (std::size_t k = 0; k < blocks_.size(); ++k)
    if (blocks_[k].mine_)
      idx.push_back(k);
  const std::size_t nb = idx.size();
  if (nb == 0)
    return;
  std::vector<VofBlockJob> jobs(nb);
  for (std::size_t k = 0; k < nb; ++k) {
    VofBlock& b = blocks_[idx[k]];
    jobs[k] = makeJob(b, 0.0);
    b.st_.id = b.id;
    b.st_.master = b.master;
    for (int d = 0; d < 3; ++d) {
      b.st_.lo[d] = b.box.lo[d];
      b.st_.hi[d] = b.box.hi[d];
    }
    b.st_.cells = b.box.cells();
  }
  ensureRead1(kVofStats * nb);
  for (std::size_t j0 = 0; j0 < nb; j0 += kVofBlockBatch) {
    const VofBlockTable T = batchTable(jobs, j0);
    VofStatsPrev P;
    for (int k = 0; k < T.nj; ++k) {
      const VofBlock& b = blocks_[idx[j0 + k]];
      for (int d = 0; d < 3; ++d)
        P.c[k][d] = b.prevCentroid_[d];
      P.valid[k] = b.hasPrev_ ? 1u : 0u;
    }
    vofBatchStats(T, P, h_, areaEps, dt, bRead1_, 0, bTile_);
  }
  statsPend_ = std::move(idx);
}

inline void VofBlockSet::applyStats(const double* hs) {
  for (std::size_t k = 0; k < statsPend_.size(); ++k) {
    VofBlock& b = blocks_[statsPend_[k]];
    const double* q = hs + kVofStats * k;
    b.st_.volume = q[0];
    if (q[0] <= 0.0) {
      b.st_.area = 0.0;
      for (int d = 0; d < 3; ++d)
        b.st_.centroid[d] = b.st_.velocity[d] = 0.0;
      for (int d = 0; d < 6; ++d)
        b.st_.moment[d] = 0.0;
      continue;
    }
    for (int d = 0; d < 3; ++d) {
      b.st_.velocity[d] = q[4 + d];
      b.prevCentroid_[d] = q[1 + d];
      b.st_.centroid[d] = q[1 + d];
    }
    b.hasPrev_ = true;
    b.st_.area = q[7];
    for (int d = 0; d < 6; ++d)
      b.st_.moment[d] = q[8 + d];
  }
  statsPend_.clear();
}

inline void VofBlockSet::flushStats() {
  if (statsPend_.empty())
    return;
  const std::size_t len = kVofStats * statsPend_.size();
  Kokkos::deep_copy(Kokkos::subview(bRead1Host_, std::make_pair(std::size_t(0), len)),
                    Kokkos::subview(bRead1_, std::make_pair(std::size_t(0), len)));
  applyStats(bRead1Host_.data());
}

inline void VofBlockSet::advectBatched(double dt) {
  std::vector<VofBlock*> mb;
  for (auto& b : blocks_)
    if (b.mine_)
      mb.push_back(&b);
  if (mb.empty()) {
    flushStats();
    return;
  }
  const std::size_t nb = mb.size();
  std::vector<VofBlockJob> jobs(nb);
  bool anyMask = false;
  for (std::size_t k = 0; k < nb; ++k) {
    jobs[k] = makeJob(*mb[k], dt);
    anyMask = anyMask || (jobs[k].outside != nullptr);
  }
  if (static_cast<std::size_t>(bStart_.extent(0)) < nb) {
    bStart_ = LField("vof::block::batch_start", nb);
    bEnd_ = LField("vof::block::batch_end", nb);
  }
  // read #1's packet: the deferred statistics of the last batched measure (C2) first, then this
  // step's Courant numbers (nb face maxima, then nb axis sums) -- one device->host copy for all
  const std::size_t off = kVofStats * statsPend_.size();
  const std::size_t len = off + 2 * nb;
  ensureRead1(len);
  auto cflFace = Kokkos::subview(bRead1_, std::make_pair(off, off + nb));
  auto cflSum = Kokkos::subview(bRead1_, std::make_pair(off + nb, len));
  ensurePacket(nb);
  // (1) Courant numbers: one launch, one read, the throw before any block moves (R4)
  for (std::size_t j0 = 0; j0 < nb; j0 += kVofBlockBatch)
    vofBatchCfl(batchTable(jobs, j0), cflFace, cflSum);
  // S4: instance-scoped copy + fence (an exec-less deep_copy drains every stream twice)
  Kokkos::deep_copy(SExec(), Kokkos::subview(bRead1Host_, std::make_pair(std::size_t(0), len)),
                    Kokkos::subview(bRead1_, std::make_pair(std::size_t(0), len)));
  SExec().fence("vof::block::read1");
  applyStats(bRead1Host_.data());
  for (std::size_t k = 0; k < nb; ++k)
    mb[k]->adv_.enforceCfl(WyCourant{bRead1Host_(off + k), bRead1Host_(off + nb + k)}, dt);
  Kokkos::deep_copy(SExec(), pk_, 0.0);  // the WO-R ledger slots accumulate over the sweeps
  const int* perm = kWySweepPerm[static_cast<int>(step_ % 6)];
  for (std::size_t j0 = 0; j0 < nb; j0 += kVofBlockBatch) {
    VofBlockTable T = batchTable(jobs, j0);
    // (2) THE dilation flag, frozen once from C^n
    vofSetOffsets(T, vofJobLen);
    vofBatchFreeze(T);
    // (3) three directional sweeps
    for (int s = 0; s < 3; ++s) {
      const int d = perm[s];
      const long region = vofSetOffsets(T, vofJobGrown1);
      if (static_cast<long>(bList_.extent(0)) < region)
        bList_ = LField(
            Kokkos::view_alloc(std::string("vof::block::batch_list"), Kokkos::WithoutInitializing),
            region);
      vofBatchWorklist(T, bList_, bStart_, bEnd_);
      vofBatchPlic(T, bList_, bStart_, bEnd_);
      vofSetOffsets(T, [d](const VofBlockJob& J) { return vofJobFaces(J, d); });
      vofBatchFlux(T, d);
      if (anyMask)
        vofBatchBcLedger(T, d, pk_, kPk, kPkBcv);
      vofSetOffsets(T, vofJobInner);
      vofBatchUpdate(T, d);
      batchGhostFill(T);
    }
  }
  for (std::size_t k = 0; k < nb; ++k)
    mb[k]->adv_.noteBatchedStep();
}

inline void VofBlockSet::debrisBatched(std::vector<VofBlock*>& bs) {
  const std::size_t nb = bs.size();
  if (nb == 0)
    return;
  VofDebrisFlags F;
  F.doDebris = csfEnabled && debrisCensus;
  F.doResidue = wispEps > 0.0;
  F.remove = debrisRemove;
  F.vaMin = kDebrisMinAttached;
  // the predicates of debrisPassBatchImpl (review finding 7 there: the three lists are disjoint)
  const double weps = wispEps, cfull = kDebrisMaxC;
  const double ieps = curvProto.interfaceEps > weps ? curvProto.interfaceEps : weps;
  std::vector<VofBlockJob> jobs(nb);
  for (std::size_t k = 0; k < nb; ++k) {
    bs[k]->st_.debrisCells = 0;
    bs[k]->st_.debrisVolume = 0.0;
    jobs[k] = makeJob(*bs[k], 0.0);
  }
  if (static_cast<std::size_t>(dCap_.extent(0)) < nb) {
    for (int q = 0; q < 6; ++q)
      dRange_[q] = LField("vof::block::batch_debris_range", nb);
    dCap_ = Kokkos::View<int*, SMem>("vof::block::batch_debris_cap", nb);
  }
  ensurePacket(nb);
  Kokkos::deep_copy(SExec(), dCap_, 0);
  const LField sD = dRange_[0], eD = dRange_[1], sR = dRange_[2], eR = dRange_[3], sA = dRange_[4],
               eA = dRange_[5];
  for (std::size_t j0 = 0; j0 < nb; j0 += kVofBlockBatch) {
    VofBlockTable T = batchTable(jobs, j0);
    const long region = vofSetOffsets(T, vofJobInner);
    auto ensure = [&](LField& f, const char* name) {
      if (static_cast<long>(f.extent(0)) < region)
        f = LField(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), region);
    };
    if (F.doDebris) {
      ensure(listD_, "vof::block::debris_list");
      vofBatchMark(T, 0, ieps, cfull, weps, listD_, sD, eD);
    }
    if (F.doResidue) {
      ensure(listR_, "vof::block::residue_list");
      vofBatchMark(T, 1, ieps, cfull, weps, listR_, sR, eR);
    }
    ensure(listA_, "vof::block::attached_list");
    vofBatchMark(T, 2, ieps, cfull, weps, listA_, sA, eA);
    vofBatchDebrisSums(T, F, listD_, listR_, listA_, sD, eD, sR, eR, sA, eA, pk_, kPk, 0);
    if (static_cast<long>(debrisEx_.extent(0)) < region)
      debrisEx_ = SField(
          Kokkos::view_alloc("vof::block::debris_excess", Kokkos::WithoutInitializing), region);
    vofBatchDebrisWrite(T, F, listD_, listR_, listA_, sD, sR, sA, eA, pk_, kPk, 0, debrisEx_,
                        dCap_);
    vofBatchDebrisLost(T, sA, eA, pk_, kPk, 0, debrisEx_, dCap_);
    batchGhostFill(T);  // the inner colour moved; the next reader expects valid ghosts
  }
}

inline void VofBlockSet::applyDebrisLedger(std::vector<VofBlock*>& bs, bool doDebris) {
  for (std::size_t k = 0; k < bs.size(); ++k) {
    VofBlockStats& st = bs[k]->st_;
    const double* ho = &pkHost_(kPk * k);
    const long nD = static_cast<long>(ho[kDbND]);
    const bool removeD = doDebris && debrisRemove && nD > 0;
    const bool acted = ho[kDbActed] != 0.0;
    if (ho[kDbPending] == 0.0) {
      if (doDebris && nD > 0) {  // census only: report what WOULD be removed
        st.debrisCells = nD;
        st.debrisVolume = ho[kDbSumD];
      }
      continue;  // nothing to remove: nothing else ran
    }
    if (doDebris && !debrisRemove && nD > 0) {  // census of what WOULD be removed
      st.debrisCells = nD;
      st.debrisVolume = ho[kDbSumD];
    }
    if (!acted) {  // step 3: no attached interface worth a cell -- the clip bounds it
      if (removeD)
        st.debrisUnresolved += nD;
      continue;
    }
    if (removeD) {
      st.debrisCells = nD;
      st.debrisVolume = ho[kDbSumD];
      st.debrisReturned += ho[kDbSumD];
    }
    st.residueReturned += ho[kDbSumR];
    st.debrisLost += ho[kDbDV];  // `lost`, written over the dV slot by the act
  }
}

inline void VofBlockSet::ensurePacket(std::size_t nb) {
  if (static_cast<std::size_t>(pk_.extent(0)) < kPk * nb) {
    pk_ = SField("vof::block::batch_packet", kPk * nb);
    pkHost_ = Kokkos::create_mirror_view(pk_);
  }
}

inline void VofBlockSet::recentreBatched(bool ranDebris) {
  std::vector<std::size_t> idx;
  std::vector<VofBlock*> mb;
  for (std::size_t k = 0; k < blocks_.size(); ++k)
    if (blocks_[k].mine_) {
      idx.push_back(k);
      mb.push_back(&blocks_[k]);
    }
  const std::size_t nb = idx.size();
  if (nb == 0)
    return;
  std::vector<VofBlockJob> jobs(nb);
  for (std::size_t k = 0; k < nb; ++k)
    jobs[k] = makeJob(*mb[k], 0.0);
  ensurePacket(nb);
  const double eps = bubbleEps > wispEps ? bubbleEps : wispEps;  // bubbleBox's threshold (§12.2)
  for (std::size_t j0 = 0; j0 < nb; j0 += kVofBlockBatch)
    vofBatchBox(batchTable(jobs, j0), eps, pk_, kPk, kPkBox, bTile_);
  // S4b (doc/vof_gpu_coarse_tail_design.md §5.5): read #2 as read #1 -- instance-scoped copy +
  // fence (an exec-less deep_copy drains every stream twice); pk_'s producers are all on SExec()
  Kokkos::deep_copy(SExec(), pkHost_, pk_);  // read #2
  SExec().fence("vof::block::read2");
  if (ranDebris)
    applyDebrisLedger(mb, csfEnabled && debrisCensus);
  for (std::size_t k = 0; k < nb; ++k) {  // the WO-R ledger (no block installs a mask today)
    if (jobs[k].outside == nullptr)
      continue;
    for (int f = 0; f < 6; ++f)
      if (jobs[k].bcOwn[f])
        mb[k]->adv_.addBcFaceVolume(f, pkHost_(kPk * k + kPkBcv + f));
  }
  for (std::size_t k = 0; k < nb; ++k) {
    const double* hb = &pkHost_(kPk * k + kPkBox);
    const int lo[3] = {static_cast<int>(hb[0]), static_cast<int>(hb[1]), static_cast<int>(hb[2])};
    const int hi[3] = {static_cast<int>(hb[3]), static_cast<int>(hb[4]), static_cast<int>(hb[5])};
    if (hi[0] < lo[0])
      continue;  // the block is empty (bubbleBox returned false)
    VofBlock& b = *mb[k];
    VofBox bb;
    for (int d = 0; d < 3; ++d) {
      bb.lo[d] = lo[d] + b.box.lo[d];
      bb.hi[d] = hi[d] + 1 + b.box.lo[d];
    }
    recentreTo(idx[k], bb);
  }
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_BLOCK_CONTAINER_BATCHED_HPP
