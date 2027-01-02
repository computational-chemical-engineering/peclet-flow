/// @file
/// @brief flow — VoF on several ranks: the ghost cells OUTSIDE the domain that belong to another
/// rank's side of a domain face.
///
/// `core::halo::GridHaloTopology` fills the ghost cells that lie inside the domain; those outside a
/// non-periodic face are left to the boundary rule of the field. That is enough for a rule each
/// rank can evaluate itself, such as the zero-gradient copy. The contact-angle fill of a domain
/// wall is not such a rule: it reads up to three cells sideways, so a cell outside the wall and
/// beyond a rank edge can only be filled by the rank whose block touches the wall there.
///
/// The holder of a ghost cell is the rank that owns the cell next to it in the domain: the index is
/// clamped on the non-periodic axes and wrapped on the periodic ones. On one rank this is what
/// `periodicFill` does, which copies whole ghost lines, the cells outside the other axes included.
///
/// The decomposition is known on every rank, so both sides of a message derive the same list of
/// cells in the same order and the build does not communicate. Only ranks at a non-periodic face
/// have such cells.
#ifndef PECLET_FLOW_VOF_OUTSIDE_HALO_HPP
#define PECLET_FLOW_VOF_OUTSIDE_HALO_HPP

#include <mpi.h>

#include <algorithm>
#include <array>
#include <Kokkos_Core.hpp>
#include <map>
#include <vector>

#include "mac_stencils.hpp"  // peclet::flow::SExec, SField
#include "peclet/core/common/types.hpp"
#include "peclet/core/decomp/block_decomposer.hpp"
#include "peclet/core/decomp/block_indexer.hpp"

namespace peclet::flow::vof {

/// A list of cells of the block, and `f(cells(k))` <-> `buf(k)`.
struct OutsideCells {
  Kokkos::View<long*, SMem> cells;
  SField buf;
  decltype(Kokkos::create_mirror_view(SField())) host;
  std::vector<int> ranks, counts;  // the partners, in the order of their cells in the list

  void set(const std::map<int, std::vector<long>>& byRank) {
    std::vector<long> all;
    ranks.clear();
    counts.clear();
    for (const auto& [rank, list] : byRank) {
      ranks.push_back(rank);
      counts.push_back(static_cast<int>(list.size()));
      all.insert(all.end(), list.begin(), list.end());
    }
    cells = Kokkos::View<long*, SMem>("vof::outside::cells", all.size());
    auto h = Kokkos::create_mirror_view(cells);
    std::copy(all.begin(), all.end(), h.data());
    Kokkos::deep_copy(cells, h);
    buf = SField("vof::outside::buf", all.size());
    host = Kokkos::create_mirror_view(buf);
  }
  long size() const { return static_cast<long>(cells.extent(0)); }

  void gather(SField f) const {
    auto c = cells;
    SField b = buf;
    Kokkos::parallel_for(
        "vof::outside::gather", Kokkos::RangePolicy<SExec>(SExec(), 0, size()),
        KOKKOS_LAMBDA(long k) { b(k) = f(c(k)); });
  }
  void scatter(SField f) const {
    auto c = cells;
    SField b = buf;
    Kokkos::parallel_for(
        "vof::outside::scatter", Kokkos::RangePolicy<SExec>(SExec(), 0, size()),
        KOKKOS_LAMBDA(long k) { f(c(k)) = b(k); });
  }
};

class OutsideHalo {
 public:
  using Decomposer = peclet::core::decomp::BlockDecomposer<3>;
  using Cell = peclet::core::IVec<3>;

  /// The lists for `rank`'s block of `dec` with `g` ghost layers. Not collective.
  void build(const Decomposer& dec, int rank, int g, const std::array<bool, 3>& periodic,
             MPI_Comm comm) {
    comm_ = comm;
    std::map<int, std::vector<long>> recv, send, selfFrom, selfTo;
    const auto mine = indexer(dec, rank, g);
    forEachOutside(dec, rank, g, periodic, [&](const Cell& ghost, const Held& held) {
      const bool self = held.rank == rank;
      (self ? selfTo : recv)[held.rank].push_back(mine.globalToLocal(ghost));
      if (self)
        selfFrom[rank].push_back(mine.globalToLocal(held.cell));
    });
    const auto collectFor = [&](int r) {
      forEachOutside(dec, r, g, periodic, [&](const Cell&, const Held& held) {
        if (held.rank == rank)
          send[r].push_back(mine.globalToLocal(held.cell));
      });
    };
    for (int r = 0; r < static_cast<int>(dec.numBlocks()); ++r)
      if (r != rank && withinReach(dec, r, rank, g, periodic))
        collectFor(r);
    recv_.set(recv);
    send_.set(send);
    selfFrom_.set(selfFrom);
    selfTo_.set(selfTo);
  }

  /// Every ghost cell outside the domain that another rank holds, or this block across a periodic
  /// axis, takes the holder's value. The cells this block holds itself keep theirs.
  void exchange(SField f) {
    if (selfTo_.size() > 0) {
      selfFrom_.gather(f);
      Kokkos::deep_copy(SExec(), selfTo_.buf, selfFrom_.buf);
    }
    if (send_.size() > 0)
      send_.gather(f);
    transfer();
    if (recv_.size() > 0)
      recv_.scatter(f);
    if (selfTo_.size() > 0)
      selfTo_.scatter(f);
    SExec().fence("vof::outside::exchange");
  }

 private:
  static constexpr int kTag = 47;  // below core's reserved range, not used elsewhere in flow

  static peclet::core::decomp::BlockIndexer<3> indexer(const Decomposer& dec, int rank, int g) {
    return {dec.origins()[rank], dec.sizes()[rank], g};
  }

  static bool outside(const Decomposer& dec, int axis, peclet::core::Index q) {
    return q < 0 || q >= dec.globalSize()[axis];
  }

  /// A cell in the indices of the rank that holds it.
  struct Held {
    int rank;
    Cell cell;
  };
  static Held holderOf(const Decomposer& dec, const Cell& ghost,
                       const std::array<bool, 3>& periodic) {
    Cell cell = ghost, inner = ghost;
    for (int a = 0; a < 3; ++a) {
      const auto n = dec.globalSize()[a];
      if (periodic[a])
        cell[a] = (ghost[a] % n + n) % n;
      inner[a] = std::clamp(cell[a], peclet::core::Index{0}, n - 1);
    }
    return {dec.ownerOf(inner), cell};
  }

  /// The part [lo, hi) of the extended block beyond one face of the domain; empty if there is none.
  struct Beyond {
    Cell lo, hi;
  };
  static Beyond beyondFace(const Decomposer& dec,
                           const peclet::core::decomp::BlockIndexer<3>& block, int face) {
    Beyond box{block.originInclGhost(), block.originInclGhost()};
    for (int a = 0; a < 3; ++a)
      box.hi[a] += block.sizeInclGhost()[a];
    const int axis = face / 2;
    if (face % 2)
      box.lo[axis] = std::max(box.lo[axis], dec.globalSize()[axis]);
    else
      box.hi[axis] = std::min(box.hi[axis], peclet::core::Index{0});
    return box;
  }

  /// Calls `visit(ghost, held)` for every ghost cell of `rank`'s block that lies outside the domain
  /// and is not held by that block itself. A cell outside several axes is met on the first of them.
  template <class Visit>
  static void forEachOutside(const Decomposer& dec, int rank, int g,
                             const std::array<bool, 3>& periodic, Visit&& visit) {
    const auto block = indexer(dec, rank, g);
    const auto metBefore = [&](int axis, const Cell& ghost) {
      bool met = false;
      for (int a = 0; a < axis; ++a)
        met = met || (!periodic[a] && outside(dec, a, ghost[a]));
      return met;
    };
    for (int face = 0; face < 6; ++face) {
      if (periodic[face / 2])
        continue;
      const Beyond box = beyondFace(dec, block, face);
      peclet::core::forEachInBox<3>(box.lo, box.hi, [&](const Cell& ghost) {
        const Held held = holderOf(dec, ghost, periodic);
        if (!metBefore(face / 2, ghost) && (held.rank != rank || held.cell != ghost))
          visit(ghost, held);
      });
    }
  }

  /// Can a ghost layer of `g` cells around block `a` touch block `b`?
  static bool withinReach(const Decomposer& dec, int a, int b, int g,
                          const std::array<bool, 3>& periodic) {
    bool reach = true;
    for (int k = 0; k < 3; ++k) {
      const auto oa = dec.origins()[a][k], ob = dec.origins()[b][k];
      const auto touches = [&](auto shift) {
        return oa + shift - g < ob + dec.sizes()[b][k] && ob < oa + shift + dec.sizes()[a][k] + g;
      };
      const auto period = periodic[k] ? dec.globalSize()[k] : 0;
      reach = reach && (touches(0 * period) || touches(period) || touches(-period));
    }
    return reach;
  }

  void transfer() {
    if (send_.ranks.empty() && recv_.ranks.empty())
      return;
    SExec().fence("vof::outside::gather");
    Kokkos::deep_copy(send_.host, send_.buf);
    std::vector<MPI_Request> requests(recv_.ranks.size() + send_.ranks.size());
    double* at = recv_.host.data();
    std::size_t q = 0;
    for (std::size_t k = 0; k < recv_.ranks.size(); at += recv_.counts[k++])
      MPI_Irecv(at, recv_.counts[k], MPI_DOUBLE, recv_.ranks[k], kTag, comm_, &requests[q++]);
    at = send_.host.data();
    for (std::size_t k = 0; k < send_.ranks.size(); at += send_.counts[k++])
      MPI_Isend(at, send_.counts[k], MPI_DOUBLE, send_.ranks[k], kTag, comm_, &requests[q++]);
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    Kokkos::deep_copy(recv_.buf, recv_.host);
  }

  MPI_Comm comm_ = MPI_COMM_NULL;
  OutsideCells recv_, send_, selfFrom_, selfTo_;
};

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_OUTSIDE_HALO_HPP
