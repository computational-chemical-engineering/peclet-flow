/// @file
/// @brief flow — VoF block container, seeding and master assignment: seedSphere, seedBox,
/// seedBoxWithColour, clipToSeed, finishSeeding, plannedMasters, assignMasters.
///
/// Out-of-line member definitions of `peclet::flow::vof::VofBlockSet`. Declarations, docstrings
/// and the class state live in vof/block_container.hpp, which includes this file at its bottom;
/// this file is never included on its own.
#ifndef PECLET_FLOW_VOF_BLOCK_CONTAINER_SEEDING_HPP
#define PECLET_FLOW_VOF_BLOCK_CONTAINER_SEEDING_HPP

namespace peclet::flow::vof {

inline void VofBlockSet::seedSphere(double cx, double cy, double cz, double r, int subLevels,
                                    int extraPad) {
  flushStats();  // C2: deferred statistics are indexed by block; apply them before the table grows
  VofBox bb;
  const double c[3] = {cx, cy, cz};
  for (int d = 0; d < 3; ++d) {
    bb.lo[d] = static_cast<int>(std::floor((c[d] - r) / h_)) - 1;
    bb.hi[d] = static_cast<int>(std::ceil((c[d] + r) / h_)) + 1;
  }
  VofBlock b;
  b.id = static_cast<long>(blocks_.size());
  b.master = masterOf(b.id);
  b.box = vofClampBox(VofBox::grown(bb, margin_ + extraPad), gs_, per_);
  b.mine_ = (b.master == rank_);
  blocks_.push_back(std::move(b));
  const std::size_t idx = blocks_.size() - 1;
  // Re-install every earlier block's hook: `push_back` may have reallocated the table, and the
  // hooks capture `this` + an index (so they survive it), but the advectors themselves moved.
  for (std::size_t k = 0; k + 1 < blocks_.size(); ++k)
    if (blocks_[k].mine_ && blocks_[k].allocated_)
      installHook(k);
  VofBlock& nb = blocks_[idx];
  if (nb.mine_) {
    allocate(idx);
    const I3 e = nb.adv_.extent();
    const int g = ghost_;
    const I3 o = nb.box.origin();
    const double hh = h_;
    SField cf = nb.adv_.colour();
    Kokkos::parallel_for(
        "vof::block::seed_sphere", MDRange3<SExec>(SExec(), {0, 0, 0}, {e.x, e.y, e.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const double gx = (x - g + o.x) * hh, gy = (y - g + o.y) * hh, gz = (z - g + o.z) * hh;
          cf(L3(x, y, z, e)) = sphereCellFraction(cx, cy, cz, r, gx, gy, gz, hh, subLevels);
        });
    Kokkos::fence();
    fillBlockGhosts(blocks_[idx]);
    measure(blocks_[idx], 0.0);
  }
}

inline std::vector<int> VofBlockSet::plannedMasters() const {
  std::vector<long> w(blocks_.size());
  for (std::size_t i = 0; i < blocks_.size(); ++i)
    w[i] = blocks_[i].box.cells();
  std::vector<int> m;
  switch (assignMode) {
    case VofMasterAssign::Lpt:
      vofAssignLpt(w, size_, m);
      break;
    case VofMasterAssign::WeightedOrb:
      vofAssignOrb(w, size_, m);
      break;
    case VofMasterAssign::RoundRobin:
    default:
      m.assign(blocks_.size(), 0);
      for (std::size_t i = 0; i < blocks_.size(); ++i)
        m[i] = static_cast<int>(blocks_[i].id % size_);
      break;
  }
  return m;
}

inline long VofBlockSet::assignMasters() {
  flushStats();  // C2: a migrating block carries its previous centroid (serializeAux)
  if (blocks_.empty() || size_ <= 1)
    return 0;
  const std::vector<int> want = plannedMasters();
  std::vector<int> old(blocks_.size());
  long moved = 0;
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    old[i] = blocks_[i].master;
    if (old[i] != want[i])
      ++moved;
  }
  if (moved == 0)
    return 0;
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    blocks_[i].master = want[i];
    blocks_[i].st_.master = want[i];
  }
  // gaining ranks allocate FIRST (zeroed), so the migration has somewhere to land
  for (std::size_t i = 0; i < blocks_.size(); ++i)
    if (want[i] == rank_ && old[i] != rank_) {
      blocks_[i].mine_ = true;
      allocate(i);
    }
  if (exch_)
    exch_->migrateColour(blocks_, old);
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    if (old[i] == rank_ && want[i] != rank_) {
      release(i);
      blocks_[i].mine_ = false;
    } else if (want[i] == rank_ && old[i] != rank_) {
      // A GAINED block only. A block this rank keeps is left completely alone -- `measure` would
      // reset its previous centroid and blank one step of its reported velocity.
      blocks_[i].mine_ = true;
      fillBlockGhosts(blocks_[i]);
      double aux[VofBlock::kAuxLen];
      blocks_[i].serializeAux(aux);  // the migrated previous centroid survives the re-measure
      measure(blocks_[i], 0.0);
      blocks_[i].deserializeAux(aux);
    }
  }
  return moved;
}

inline void VofBlockSet::seedBox(const VofBox& bb, int extraPad) {
  flushStats();  // C2, as in seedSphere
  VofBlock b;
  b.id = static_cast<long>(blocks_.size());
  b.master = static_cast<int>(b.id % size_);
  b.box = vofClampBox(VofBox::grown(bb, margin_ + extraPad), gs_, per_);
  b.seed_ = bb;
  b.mine_ = (b.master == rank_);
  blocks_.push_back(std::move(b));
  const std::size_t idx = blocks_.size() - 1;
  for (std::size_t k = 0; k + 1 < blocks_.size(); ++k)
    if (blocks_[k].mine_ && blocks_[k].allocated_)
      installHook(k);
  if (blocks_[idx].mine_)
    allocate(idx);
}

inline void VofBlockSet::finishSeeding(SField cLocal) {
  if (!exch_)
    throw std::runtime_error("peclet::flow::vof::VofBlockSet: no exchange installed");
  flushStats();  // C2: its per-block measure() must not be overwritten by an older packet
  exch_->gatherColour(blocks_, cLocal);
  for (auto& b : blocks_)
    if (b.mine_) {
      clipToSeed(b);
      fillBlockGhosts(b);
      measure(b, 0.0);
    }
}

inline void VofBlockSet::seedBoxWithColour(const VofBox& bb, const std::vector<double>& colour) {
  flushStats();  // C2, as in seedSphere
  VofBlock b;
  b.id = static_cast<long>(blocks_.size());
  b.master = masterOf(b.id);
  b.box = vofClampBox(bb, gs_, per_);
  b.mine_ = (b.master == rank_);
  blocks_.push_back(std::move(b));
  const std::size_t idx = blocks_.size() - 1;
  for (std::size_t k = 0; k + 1 < blocks_.size(); ++k)
    if (blocks_[k].mine_ && blocks_[k].allocated_)
      installHook(k);
  if (!blocks_[idx].mine_)
    return;
  allocate(idx);
  VofBlock& nb = blocks_[idx];
  const I3 n = nb.adv_.inner();
  const std::size_t want =
      static_cast<std::size_t>(n.x) * static_cast<std::size_t>(n.y) * static_cast<std::size_t>(n.z);
  if (colour.size() != want)
    throw std::runtime_error(
        "peclet::flow::vof::VofBlockSet::seedBoxWithColour: colour size does not match the box");
  SField c = nb.adv_.colour();
  auto hc = Kokkos::create_mirror_view(c);
  Kokkos::deep_copy(hc, c);  // ghosts as allocated (zero); the fill below re-does them anyway
  std::size_t q = 0;
  for (int z = 0; z < n.z; ++z)
    for (int y = 0; y < n.y; ++y)
      for (int x = 0; x < n.x; ++x)
        hc(nb.adv_.index(x, y, z)) = colour[q++];
  Kokkos::deep_copy(c, hc);
  Kokkos::fence();
  fillBlockGhosts(nb);
  measure(nb, 0.0);
}

inline void VofBlockSet::clipToSeed(VofBlock& b) {
  const I3 e = b.adv_.extent(), n = b.adv_.inner(), o = b.box.origin();
  const int g = ghost_;
  const int lx = b.seed_.lo[0], hx = b.seed_.hi[0], ly = b.seed_.lo[1], hy = b.seed_.hi[1],
            lz = b.seed_.lo[2], hz = b.seed_.hi[2];
  if (hx <= lx || hy <= ly || hz <= lz)
    return;  // no seed box recorded (a sphere seed): nothing to clip
  SField c = b.adv_.colour();
  Kokkos::parallel_for(
      "vof::block::clip_seed", MDRange3<SExec>(SExec(), {0, 0, 0}, {n.x, n.y, n.z}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const int gx = x + o.x, gy = y + o.y, gz = z + o.z;
        if (gx < lx || gx >= hx || gy < ly || gy >= hy || gz < lz || gz >= hz)
          c(L3(x + g, y + g, z + g, e)) = 0.0;
      });
  Kokkos::fence();
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_BLOCK_CONTAINER_SEEDING_HPP
