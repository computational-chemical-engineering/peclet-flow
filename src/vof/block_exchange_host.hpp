/// @file
/// @brief flow — VoF Part III rung W0: the HOST-staged block gather/scatter of `VofBlockExchange`
/// (the `deviceStaging = false` arm, `set_vof_block_device_staging(False)`).
///
/// Out-of-line member definitions of `peclet::flow::vof::VofBlockExchange`. Declarations,
/// docstrings and the class state live in vof/block_exchange.hpp, which includes this file at the
/// bottom; this file is never included on its own. The arm is the reference implementation and the
/// ablation side of the W1 measurement: it mirrors the whole local patch to the host, packs with
/// host loops, and mirrors the block arrays back; the device-staged default produces BIT-IDENTICAL
/// buffers.
#ifndef PECLET_FLOW_VOF_BLOCK_EXCHANGE_HOST_HPP
#define PECLET_FLOW_VOF_BLOCK_EXCHANGE_HOST_HPP

namespace peclet::flow::vof {

inline void VofBlockExchange::gatherFaceVelHost(std::vector<VofBlock>& blocks, int ghost) {
  gBytes_ = 0;
  gMsgs_ = 0;
  auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), lu_);
  auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), lv_);
  auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), lw_);

  std::vector<std::vector<double>> sendBuf(blocks.size());
  std::vector<HostView> hbu(blocks.size()), hbv(blocks.size()), hbw(blocks.size());
  struct Recv {
    std::size_t bi;
    int from;
    std::vector<double> buf;
  };
  std::vector<Recv> recvs;
#ifdef PECLET_FLOW_MPI
  std::vector<MPI_Request> reqs;
#endif

  // 1. post receives (master side) and pack+send (owner side); do the master's own cells locally.
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    VofBlock& b = blocks[bi];
    const VofBox eb = b.extended(ghost);
    vofBuildPieces(eb, gs_, per_, rankBox_, pieces_, /*outside=*/ghost);
    const bool master = (b.master == rank_);
    if (master) {
      hbu[bi] = Kokkos::create_mirror_view(b.advector().faceU());
      hbv[bi] = Kokkos::create_mirror_view(b.advector().faceV());
      hbw[bi] = Kokkos::create_mirror_view(b.advector().faceW());
      zero(hbu[bi]);
      zero(hbv[bi]);
      zero(hbw[bi]);
    }
    // per-rank aggregated counts, in the canonical piece order
    std::map<int, long> counts;
    for (const auto& p : pieces_)
      counts[p.rank] += p.cells();
    if (master) {
      for (const auto& kv : counts) {
        if (kv.first == rank_)
          continue;
        recvs.push_back(Recv{bi, kv.first, std::vector<double>(3 * kv.second)});
      }
    }
    if (counts.count(rank_)) {
      if (master) {
        // local: straight copy, no buffer
        long off = 0;
        for (const auto& p : pieces_) {
          if (p.rank != rank_)
            continue;
          copyPatchToBlock(p, hu, hv, hw, hbu[bi], hbv[bi], hbw[bi], b, ghost);
          off += p.cells();
        }
        (void)off;
      } else {
        std::vector<double>& sb = sendBuf[bi];
        sb.resize(3 * counts[rank_]);
        long off = 0;
        for (const auto& p : pieces_) {
          if (p.rank != rank_)
            continue;
          packPatch(p, hu, hv, hw, sb, off);
        }
      }
    }
  }
#ifdef PECLET_FLOW_MPI
  if (size_ > 1) {
    requireComm();
    for (auto& r : recvs) {
      reqs.push_back(MPI_REQUEST_NULL);
      MPI_Irecv(r.buf.data(), static_cast<int>(r.buf.size()), MPI_DOUBLE, r.from,
                tagOf(blocks[r.bi].id, 0), comm_, &reqs.back());
      gBytes_ += static_cast<long>(r.buf.size()) * 8;
      ++gMsgs_;
    }
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      if (sendBuf[bi].empty())
        continue;
      reqs.push_back(MPI_REQUEST_NULL);
      MPI_Isend(sendBuf[bi].data(), static_cast<int>(sendBuf[bi].size()), MPI_DOUBLE,
                blocks[bi].master, tagOf(blocks[bi].id, 0), comm_, &reqs.back());
      gBytes_ += static_cast<long>(sendBuf[bi].size()) * 8;
      ++gMsgs_;
    }
    if (!reqs.empty())
      MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
  }
#endif
  // 2. unpack
  for (auto& r : recvs) {
    VofBlock& b = blocks[r.bi];
    vofBuildPieces(b.extended(ghost), gs_, per_, rankBox_, pieces_, /*outside=*/ghost);
    long off = 0;
    for (const auto& p : pieces_) {
      if (p.rank != r.from)
        continue;
      unpackBlock(p, r.buf, off, hbu[r.bi], hbv[r.bi], hbw[r.bi], b, ghost);
    }
  }
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    if (blocks[bi].master != rank_)
      continue;
    Kokkos::deep_copy(blocks[bi].advector().faceU(), hbu[bi]);
    Kokkos::deep_copy(blocks[bi].advector().faceV(), hbv[bi]);
    Kokkos::deep_copy(blocks[bi].advector().faceW(), hbw[bi]);
  }
}

inline void VofBlockExchange::scatterColourMaxHost(std::vector<VofBlock>& blocks, SField cLocal) {
  sBytes_ = 0;
  sMsgs_ = 0;
  auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cLocal);
  // UNPACK_MAX starts from an empty union: every inner cell not covered by a block is gas.
  const I3 e = patch_.e, n = patch_.n;
  const int g = patch_.g;
  for (int z = 0; z < n.z; ++z)
    for (int y = 0; y < n.y; ++y)
      for (int x = 0; x < n.x; ++x)
        hc(L3(x + g, y + g, z + g, e)) = 0.0;

  struct Recv {
    std::size_t bi;
    int from;
    std::vector<double> buf;
  };
  std::vector<Recv> recvs;
  std::vector<std::vector<double>> sendBuf;
  std::vector<int> sendTo;
  std::vector<long> sendTag;
#ifdef PECLET_FLOW_MPI
  std::vector<MPI_Request> reqs;
#endif
  std::vector<HostView> hbc(blocks.size());

  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    VofBlock& b = blocks[bi];
    vofBuildPieces(b.box, gs_, per_, rankBox_, pieces_);
    const bool master = (b.master == rank_);
    if (master) {
      hbc[bi] = Kokkos::create_mirror_view(b.advector().colour());
      Kokkos::deep_copy(hbc[bi], b.advector().colour());
    }
    std::map<int, long> counts;
    for (const auto& p : pieces_)
      counts[p.rank] += p.cells();
    if (master) {
      for (const auto& kv : counts) {
        if (kv.first == rank_) {
          for (const auto& p : pieces_)
            if (p.rank == rank_)
              maxBlockIntoPatch(p, hbc[bi], b, hc);
          continue;
        }
        std::vector<double> sb(kv.second);
        long off = 0;
        for (const auto& p : pieces_)
          if (p.rank == kv.first)
            packBlockColour(p, hbc[bi], b, sb, off);
        sendBuf.push_back(std::move(sb));
        sendTo.push_back(kv.first);
        sendTag.push_back(b.id);
      }
    } else if (counts.count(rank_)) {
      recvs.push_back(Recv{bi, b.master, std::vector<double>(counts[rank_])});
    }
  }
#ifdef PECLET_FLOW_MPI
  if (size_ > 1) {
    requireComm();
    for (auto& r : recvs) {
      reqs.push_back(MPI_REQUEST_NULL);
      MPI_Irecv(r.buf.data(), static_cast<int>(r.buf.size()), MPI_DOUBLE, r.from,
                tagOf(blocks[r.bi].id, 1), comm_, &reqs.back());
      sBytes_ += static_cast<long>(r.buf.size()) * 8;
      ++sMsgs_;
    }
    for (std::size_t k = 0; k < sendBuf.size(); ++k) {
      reqs.push_back(MPI_REQUEST_NULL);
      MPI_Isend(sendBuf[k].data(), static_cast<int>(sendBuf[k].size()), MPI_DOUBLE, sendTo[k],
                tagOf(sendTag[k], 1), comm_, &reqs.back());
      sBytes_ += static_cast<long>(sendBuf[k].size()) * 8;
      ++sMsgs_;
    }
    if (!reqs.empty())
      MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
  }
#endif
  for (auto& r : recvs) {
    VofBlock& b = blocks[r.bi];
    vofBuildPieces(b.box, gs_, per_, rankBox_, pieces_);
    long off = 0;
    for (const auto& p : pieces_)
      if (p.rank == rank_)
        maxBufIntoPatch(p, r.buf, off, hc);
  }
  Kokkos::deep_copy(cLocal, hc);
}

inline void VofBlockExchange::zero(HostView v) {
  for (std::size_t i = 0; i < v.extent(0); ++i)
    v(i) = 0.0;
}

inline long VofBlockExchange::patchIdx(int gx, int gy, int gz) const {
  return L3(gx - patch_.o.x + patch_.g, gy - patch_.o.y + patch_.g, gz - patch_.o.z + patch_.g,
            patch_.e);
}

template <class HV>
inline void VofBlockExchange::packPatch(const VofPiece& p, const HV& hu, const HV& hv, const HV& hw,
                                        std::vector<double>& buf, long& off) const {
  for (int z = p.g.lo[2]; z < p.g.hi[2]; ++z)
    for (int y = p.g.lo[1]; y < p.g.hi[1]; ++y)
      for (int x = p.g.lo[0]; x < p.g.hi[0]; ++x) {
        const long i = patchIdx(x, y, z);
        buf[3 * off + 0] = hu(i);
        buf[3 * off + 1] = hv(i);
        buf[3 * off + 2] = hw(i);
        ++off;
      }
}

template <class HV, class HB>
inline void VofBlockExchange::copyPatchToBlock(const VofPiece& p, const HV& hu, const HV& hv,
                                               const HV& hw, HB bu, HB bv, HB bw, const VofBlock& b,
                                               int ghost) const {
  const I3 be = b.advector().extent();
  for (int z = p.g.lo[2]; z < p.g.hi[2]; ++z)
    for (int y = p.g.lo[1]; y < p.g.hi[1]; ++y)
      for (int x = p.g.lo[0]; x < p.g.hi[0]; ++x) {
        const long i = patchIdx(x, y, z);
        // block-local EXTENDED index: `loc` is the index inside the extended box, whose cell
        // (0,0,0) sits at the advector's (0,0,0) — i.e. `ghost` cells before the inner region.
        const int lx = p.loc[0] + (x - p.g.lo[0]);
        const int ly = p.loc[1] + (y - p.g.lo[1]);
        const int lz = p.loc[2] + (z - p.g.lo[2]);
        const long j = L3(lx, ly, lz, be);
        bu(j) = hu(i);
        bv(j) = hv(i);
        bw(j) = hw(i);
      }
  (void)ghost;
}

template <class HB>
inline void VofBlockExchange::unpackBlock(const VofPiece& p, const std::vector<double>& buf,
                                          long& off, HB bu, HB bv, HB bw, const VofBlock& b,
                                          int ghost) const {
  const I3 be = b.advector().extent();
  for (int z = p.g.lo[2]; z < p.g.hi[2]; ++z)
    for (int y = p.g.lo[1]; y < p.g.hi[1]; ++y)
      for (int x = p.g.lo[0]; x < p.g.hi[0]; ++x) {
        const int lx = p.loc[0] + (x - p.g.lo[0]);
        const int ly = p.loc[1] + (y - p.g.lo[1]);
        const int lz = p.loc[2] + (z - p.g.lo[2]);
        const long j = L3(lx, ly, lz, be);
        bu(j) = buf[3 * off + 0];
        bv(j) = buf[3 * off + 1];
        bw(j) = buf[3 * off + 2];
        ++off;
      }
  (void)ghost;
}

template <class HB>
inline void VofBlockExchange::packBlockColour(const VofPiece& p, const HB& bc, const VofBlock& b,
                                              std::vector<double>& buf, long& off) const {
  const I3 be = b.advector().extent();
  const int g = b.advector().ghost();
  for (int z = p.g.lo[2]; z < p.g.hi[2]; ++z)
    for (int y = p.g.lo[1]; y < p.g.hi[1]; ++y)
      for (int x = p.g.lo[0]; x < p.g.hi[0]; ++x) {
        const int lx = p.loc[0] + (x - p.g.lo[0]);
        const int ly = p.loc[1] + (y - p.g.lo[1]);
        const int lz = p.loc[2] + (z - p.g.lo[2]);
        buf[off++] = bc(L3(lx + g, ly + g, lz + g, be));
      }
}

template <class HB, class HC>
inline void VofBlockExchange::maxBlockIntoPatch(const VofPiece& p, const HB& bc, const VofBlock& b,
                                                HC& hc) const {
  const I3 be = b.advector().extent();
  const int g = b.advector().ghost();
  for (int z = p.g.lo[2]; z < p.g.hi[2]; ++z)
    for (int y = p.g.lo[1]; y < p.g.hi[1]; ++y)
      for (int x = p.g.lo[0]; x < p.g.hi[0]; ++x) {
        const int lx = p.loc[0] + (x - p.g.lo[0]);
        const int ly = p.loc[1] + (y - p.g.lo[1]);
        const int lz = p.loc[2] + (z - p.g.lo[2]);
        const double v = bc(L3(lx + g, ly + g, lz + g, be));
        double& d = hc(patchIdx(x, y, z));
        if (v > d)
          d = v;
      }
}

template <class HC>
inline void VofBlockExchange::maxBufIntoPatch(const VofPiece& p, const std::vector<double>& buf,
                                              long& off, HC& hc) const {
  for (int z = p.g.lo[2]; z < p.g.hi[2]; ++z)
    for (int y = p.g.lo[1]; y < p.g.hi[1]; ++y)
      for (int x = p.g.lo[0]; x < p.g.hi[0]; ++x) {
        const double v = buf[off++];
        double& d = hc(patchIdx(x, y, z));
        if (v > d)
          d = v;
      }
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_BLOCK_EXCHANGE_HOST_HPP
