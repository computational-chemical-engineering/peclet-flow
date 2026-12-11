/// @file
/// @brief flow — VoF block container, per-block marker debris and the volume sums: debrisPass,
/// debrisPassBatch(Impl), debrisSums, debrisApply, outOfBoxSum, innerSum.
///
/// Out-of-line member definitions of `peclet::flow::vof::VofBlockSet`. Declarations, docstrings
/// and the class state live in vof/block_container.hpp, which includes this file at its bottom;
/// this file is never included on its own.
#ifndef PECLET_FLOW_VOF_BLOCK_CONTAINER_DEBRIS_HPP
#define PECLET_FLOW_VOF_BLOCK_CONTAINER_DEBRIS_HPP

namespace peclet::flow::vof {

inline void VofBlockSet::debrisPass(VofBlock& b) {
  std::vector<VofBlock*> one{&b};
  debrisPassBatch(one);
}

inline void VofBlockSet::debrisPassBatch(std::vector<VofBlock*>& bs, bool deferLedger) {
  const double t0 = timingOn ? tick_() : 0.0;
  if (batchEligible()) {
    debrisBatched(bs);
    if (!deferLedger) {
      Kokkos::deep_copy(pkHost_, pk_);
      applyDebrisLedger(bs, csfEnabled && debrisCensus);
    }
  } else {
    debrisPassBatchImpl(bs);
  }
  if (timingOn) {
    Kokkos::fence();
    debrisSeconds += tick_() - t0;
  }
  debrisCalls += static_cast<long>(bs.size());
}

inline void VofBlockSet::debrisPassBatchImpl(std::vector<VofBlock*>& bs) {
  const bool doDebris = csfEnabled && debrisCensus, doResidue = wispEps > 0.0;
  const int g = ghost_;
  // The interfacial predicate of D and A is `max(interfaceEps, wispEps)` (review finding 7): R
  // is `0 < |C| <= wispEps`, so the three lists are DISJOINT whatever the two thresholds are --
  // on a kinematic block run curvProto.interfaceEps is 0 while wispEps is 1e-8, and an A/R or
  // D/R overlap would drop a W share or count one cell in both ledgers.
  const double weps = wispEps, cfull = kDebrisMaxC;
  const double ieps = curvProto.interfaceEps > weps ? curvProto.interfaceEps : weps;
  // per-block list offsets into the shared scratch
  std::vector<long> off(bs.size() + 1, 0);
  for (std::size_t k = 0; k < bs.size(); ++k) {
    const I3 n = bs[k]->adv_.inner();
    off[k + 1] = off[k] + static_cast<long>(n.x) * n.y * n.z;
  }
  auto ensure = [&](LField& f, const char* name) {
    if (static_cast<long>(f.extent(0)) < off.back())
      f = LField(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), off.back());
  };
  if (doDebris)
    ensure(listD_, "vof::block::debris_list");
  if (doResidue)
    ensure(listR_, "vof::block::residue_list");
  std::vector<DebrisPending> pend;
  std::vector<DebrisJob> jobs;
  for (std::size_t k = 0; k < bs.size(); ++k) {
    VofBlock& b = *bs[k];
    b.st_.debrisCells = 0;
    b.st_.debrisVolume = 0.0;
    const I3 e = b.adv_.extent(), n = b.adv_.inner();
    const long region = static_cast<long>(n.x) * n.y * n.z, o = off[k];
    const long sy = e.x, sz = static_cast<long>(e.x) * e.y;
    const int nx = n.x, ny = n.y;
    SField c = b.adv_.colour();
    long nD = 0, nR = 0;
    if (doDebris) {
      LField listD = listD_;
      Kokkos::parallel_scan(
          "vof::block::debris_mark", Kokkos::RangePolicy<SExec>(SExec(), 0, region),
          KOKKOS_LAMBDA(const long r, long& upd, const bool final) {
            const int ix = static_cast<int>(r % nx);
            const int iy = static_cast<int>((r / nx) % ny);
            const int iz = static_cast<int>(r / (static_cast<long>(nx) * ny));
            const long i = L3(g + ix, g + iy, g + iz, e);
            if (!vofDebrisCell(c, i, sy, sz, ieps, cfull))
              return;
            if (final)
              listD(o + upd) = i;
            ++upd;
          },
          nD);
    }
    if (doResidue) {
      LField listR = listR_;
      Kokkos::parallel_scan(
          "vof::block::residue_mark", Kokkos::RangePolicy<SExec>(SExec(), 0, region),
          KOKKOS_LAMBDA(const long r, long& upd, const bool final) {
            const int ix = static_cast<int>(r % nx);
            const int iy = static_cast<int>((r / nx) % ny);
            const int iz = static_cast<int>(r / (static_cast<long>(nx) * ny));
            const double ci = c(L3(g + ix, g + iy, g + iz, e));
            if (!vofResidueCell(ci, weps))
              return;
            if (final)
              listR(o + upd) = L3(g + ix, g + iy, g + iz, e);
            ++upd;
          },
          nR);
    }
    const bool removeD = doDebris && debrisRemove && nD > 0;
    if (!removeD && nR == 0) {
      if (doDebris && nD > 0) {  // census only: report what WOULD be removed
        LField listD = listD_;
        double dVd = 0.0;
        Kokkos::parallel_reduce(
            "vof::block::debris_census", Kokkos::RangePolicy<SExec>(SExec(), 0, 1),
            KOKKOS_LAMBDA(const long, double& acc) {
              double a = 0.0;
              for (long t = 0; t < nD; ++t)
                a += c(listD(o + t));
              acc += a;
            },
            dVd);
        b.st_.debrisCells = nD;
        b.st_.debrisVolume = dVd;
      }
      continue;  // nothing to remove: nothing else runs
    }
    ensure(listA_, "vof::block::attached_list");
    LField listA = listA_;
    long nA = 0;
    Kokkos::parallel_scan(
        "vof::block::debris_attached", Kokkos::RangePolicy<SExec>(SExec(), 0, region),
        KOKKOS_LAMBDA(const long r, long& upd, const bool final) {
          const int ix = static_cast<int>(r % nx);
          const int iy = static_cast<int>((r / nx) % ny);
          const int iz = static_cast<int>(r / (static_cast<long>(nx) * ny));
          const long i = L3(g + ix, g + iy, g + iz, e);
          if (!vofAttachedCell(c, i, sy, sz, ieps, cfull))
            return;
          if (final)
            listA(o + upd) = i;
          ++upd;
        },
        nA);
    DebrisPending pb{&b, static_cast<long>(k), nD, nR, nA, removeD ? nD : 0, removeD};
    pend.push_back(pb);
    DebrisJob j;
    j.c = c.data();
    j.listD = doDebris ? listD_.data() + o : nullptr;
    j.listR = doResidue ? listR_.data() + o : nullptr;
    j.listA = listA_.data() + o;
    j.nDc = doDebris ? nD : 0;
    j.nDr = pb.nDr;
    j.nR = nR;
    j.nA = nA;
    jobs.push_back(j);
  }
  if (pend.empty())
    return;
  // [0] sum_D, [1] sum_R, [2] W, [3] VA, [4] removed volume (then `lost`), [5] acted?
  // The SUMS run on one thread per block in list order (a fixed summation order: the state stays
  // decomposition-independent bitwise); the per-cell writes are independent once dV and W are
  // known -- D, R and A are disjoint -- so they run in parallel and every cell receives exactly
  // the double the serial loop gave it (review finding 4). `lost` (a cap at 1, expected never to
  // fire) is summed in list order from a per-cell scratch only when some cell was capped.
  const long np = static_cast<long>(pend.size());
  debrisSums(jobs, np);
  debrisApply(pend, off, doDebris, np);
}

inline void VofBlockSet::debrisSums(const std::vector<DebrisJob>& jobs, long np) {
  if (static_cast<long>(debrisOut_.extent(0)) < 6 * np) {
    debrisOut_ = SField("vof::block::debris_out", 6 * np);
    debrisOutHost_ = Kokkos::create_mirror_view(debrisOut_);
  }
  SField out = debrisOut_;
  const double vaMin = kDebrisMinAttached;
  for (long j0 = 0; j0 < np; j0 += kDebrisBatch) {
    DebrisTable T;
    T.nj = static_cast<int>(std::min<long>(kDebrisBatch, np - j0));
    for (int q = 0; q < T.nj; ++q)
      T.job[q] = jobs[j0 + q];
    const long base = 6 * j0;
    Kokkos::parallel_for(
        "vof::block::debris_sums", Kokkos::RangePolicy<SExec>(SExec(), 0, T.nj),
        KOKKOS_LAMBDA(const long q) {
          const DebrisJob& J = T.job[q];
          const VofRawField c{J.c};
          const long nDc = J.nDc, nDr = J.nDr, nR = J.nR, nA = J.nA;
          double sD = 0.0, sR = 0.0, W = 0.0, VA = 0.0;
          for (long t = 0; t < nDc; ++t)
            sD += c(J.listD[t]);
          for (long t = 0; t < nR; ++t)
            sR += c(J.listR[t]);
          for (long t = 0; t < nA; ++t) {
            const double ca = c(J.listA[t]);
            W += ca * (1.0 - ca);
            VA += ca;
          }
          const long ob = base + 6 * q;
          out(ob + 0) = sD;
          out(ob + 1) = sR;
          out(ob + 2) = W;
          out(ob + 3) = VA;
          out(ob + 4) = 0.0;
          out(ob + 5) = (VA < vaMin || !(W > 0.0)) ? 0.0 : 1.0;
          // the removed volume, in the fixed order D (if removing) then R -- the serial order
          double dV = 0.0;
          for (long t = 0; t < nDr; ++t)
            dV += c(J.listD[t]);
          for (long t = 0; t < nR; ++t)
            dV += c(J.listR[t]);
          out(ob + 4) = dV;  // carried to the write kernel; `lost` replaces it below
        });
  }
  Kokkos::deep_copy(debrisOutHost_, out);  // ONE device->host copy for every block
}

inline void VofBlockSet::debrisApply(const std::vector<DebrisPending>& pend,
                                     const std::vector<long>& off, bool doDebris, long np) {
  auto hoAll = debrisOutHost_;
  for (long p = 0; p < np; ++p) {
    const DebrisPending& pb = pend[p];
    VofBlock& b = *pb.b;
    const long o = off[pb.k];
    const I3 n = b.adv_.inner();
    const long region = static_cast<long>(n.x) * n.y * n.z;
    double ho[6];
    for (int q = 0; q < 6; ++q)
      ho[q] = hoAll(6 * p + q);
    const long nD = pb.nD, nR = pb.nR, nA = pb.nA, nDr = pb.nDr;
    const bool removeD = pb.removeD;
    if (ho[5] != 0.0) {
      const double dV = ho[4], W = ho[2];
      if (static_cast<long>(debrisEx_.extent(0)) < region)
        debrisEx_ = SField(
            Kokkos::view_alloc("vof::block::debris_excess", Kokkos::WithoutInitializing), region);
      SField ex = debrisEx_;
      SField c = b.adv_.colour();
      LField listD = listD_, listR = listR_, listA = listA_;
      const long nZ = nDr + nR, nTot = nZ + nA;
      long capped = 0;
      Kokkos::parallel_reduce(
          "vof::block::debris_write", Kokkos::RangePolicy<SExec>(SExec(), 0, nTot),
          KOKKOS_LAMBDA(const long t, long& cap) {
            if (t < nDr) {
              c(listD(o + t)) = 0.0;
              return;
            }
            if (t < nZ) {
              c(listR(o + t - nDr)) = 0.0;
              return;
            }
            const long ta = t - nZ;
            const long i = listA(o + ta);
            const double ca = c(i);
            const double d = dV * (ca * (1.0 - ca)) / W;
            double cn = ca + d;
            double e = 0.0;
            if (cn > 1.0) {
              e = cn - 1.0;
              cn = 1.0;
              ++cap;
            }
            ex(ta) = e;
            c(i) = cn;
          },
          capped);
      double lost = 0.0;
      if (capped > 0) {
        Kokkos::parallel_reduce(
            "vof::block::debris_lost", Kokkos::RangePolicy<SExec>(SExec(), 0, 1),
            KOKKOS_LAMBDA(const long, double& acc) {
              double a = 0.0;  // list order, as the serial loop accumulated it
              for (long t = 0; t < nA; ++t)
                a += ex(t);
              acc += a;
            },
            lost);
      }
      ho[4] = lost;
    }
    if (doDebris && !debrisRemove && nD > 0) {  // census of what WOULD be removed
      b.st_.debrisCells = nD;
      b.st_.debrisVolume = ho[0];
    }
    if (ho[5] == 0.0) {  // step 3: no attached interface worth a cell -- the clip bounds it
      if (removeD)
        b.st_.debrisUnresolved += nD;
      continue;
    }
    fillBlockGhosts(b);  // the inner colour moved; the next reader expects valid ghosts
    if (removeD) {
      b.st_.debrisCells = nD;
      b.st_.debrisVolume = ho[0];
      b.st_.debrisReturned += ho[0];
    }
    b.st_.residueReturned += ho[1];
    b.st_.debrisLost += ho[4];
  }
}

inline double VofBlockSet::outOfBoxSum(const VofBlock& b, const VofBox& nb) const {
  const bool nowrap[3] = {false, false, false};
  return outOfBoxSum(b, nb, nowrap);
}

inline double VofBlockSet::outOfBoxSum(const VofBlock& b, const VofBox& nb,
                                       const bool wrap[3]) const {
  const I3 e = b.adv_.extent(), n = b.adv_.inner();
  const int g = ghost_;
  const int sx = b.box.lo[0], sy = b.box.lo[1], sz = b.box.lo[2];
  const int lx = nb.lo[0], ly = nb.lo[1], lz = nb.lo[2];
  const int hx = nb.hi[0], hy = nb.hi[1], hz = nb.hi[2];
  const bool wx = wrap[0], wy = wrap[1], wz = wrap[2];
  SField c = b.adv_.colour();
  double v = 0.0;
  Kokkos::parallel_reduce(
      "vof::block::out_of_box", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
      KOKKOS_LAMBDA(int x, int y, int z, double& a) {
        const int gx = x - g + sx, gy = y - g + sy, gz = z - g + sz;
        const bool inX = wx || (gx >= lx && gx < hx), inY = wy || (gy >= ly && gy < hy),
                   inZ = wz || (gz >= lz && gz < hz);
        if (inX && inY && inZ)
          return;
        a += c(L3(x, y, z, e));
      },
      v);
  SExec().fence("vof::block::out_of_box");  // S4: instance, not global
  return v;
}

inline double VofBlockSet::innerSum(const VofBlock& b) const {
  const I3 e = b.adv_.extent(), n = b.adv_.inner();
  const int g = ghost_;
  SField c = b.adv_.colour();
  double v = 0.0;
  Kokkos::parallel_reduce(
      "vof::block::inner_sum", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
      KOKKOS_LAMBDA(int x, int y, int z, double& a) { a += c(L3(x, y, z, e)); }, v);
  Kokkos::fence();
  return v;
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_BLOCK_CONTAINER_DEBRIS_HPP
