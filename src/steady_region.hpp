/// @file
/// @brief flow — the unknowns of a steady region solve: the unknown/held split of a region mask,
/// the compact vectors over the unknowns, their segments and the consistency of a right-hand side
/// (study A7, route C, Amendment T.1–T.2).
///
/// The unknown/held rule (Amendment T.2 (c), exact). R = the region cell mask.
/// - An unknown velocity face of component a: both its cells in R and not pinned
///   (`C[a].mask <= 0.5`). Face a of cell i is the face between cells i - e_a and i (flow's MAC
///   convention); its momentum row is active.
/// - An unknown pressure cell: c in R and the sum of the openness over its unknown faces > 0; its
///   continuity row is active.
/// - Components: the connected sets of unknown pressure cells linked by unknown faces with
///   openness > 0 (steady_components.hpp). Gauge: per component the cell with the largest sampled
///   SDF, ties to the lowest global flat index. The gauge pressure is HELD (at the input value); its
///   continuity row stays active.
/// - Everything else is held.
///
/// Compact vectors hold the unknown faces and the unknown pressure cells, gauges included, in
/// natural flat order: u faces, v faces, w faces, p cells, each x fastest over this rank's inner
/// block (offsets()). The same index set numbers the active rows, so a compact residual and a
/// compact unknown share one layout (square). At a gauge the INPUT slot is a zero column (its
/// pressure is held: scatter writes 0 there, zeroUnknowns keeps the input value) and the OUTPUT
/// slot carries the gauge's continuity row, which stays active (T.2 (c): consistent, square up to
/// the n_comp redundant rows; no row dropped). Segments partition the compact entries for per-component norms: a pressure entry
/// belongs to its component; a face entry to the component of its unknown pressure cells (the lower
/// id when they differ, possible only across a closed face), or to the extra segment numComponents()
/// when neither cell is an unknown pressure.
///
/// Consistency (Amendment S.8 (3)(ii), T.2 (c)): per component c,
/// delta_c = |sum_{rows p in c} b_p| / sum_{rows p in c} |b_p| over all its continuity rows, the
/// gauge's included (0 when the component carries no data); a right-hand side with
/// max delta_c > rtol is inconsistent.
/// The continuity entries are sorted by component once (unique keys component * n + entry), and
/// delta_c is one team per component reducing its contiguous range: a fixed launch with no floating
/// atomics, so a rerun at fixed rank count and backend is bitwise, and the scratch is independent
/// of the number of components.
#ifndef PECLET_FLOW_STEADY_REGION_HPP
#define PECLET_FLOW_STEADY_REGION_HPP

#include <array>
#include <cstdint>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#include <stdexcept>
#include <vector>

#include "flow_ibm.hpp"
#include "steady_access.hpp"
#include "steady_components.hpp"

namespace peclet::flow::steady {

using IndexView = Kokkos::View<long*, CCMem>;
using Fields4 = std::array<CCField, 4>;    // u, v, w, p on the padded block
using Fields4C = std::array<CCConst, 4>;

// The compact layout: entry k of segment t (u, v, w, p) maps to padded index idx(k).
struct CompactMap {
  IndexView idx;
  std::array<long, 5> off{0, 0, 0, 0, 0};  // t's entries are [off[t], off[t+1])
};

namespace detail {

inline long stride(const BlockIndex& b, int a) {
  return a == 0 ? 1 : a == 1 ? (long)b.e.x : (long)b.e.x * b.e.y;
}

// uk(i) = 1 on the unknown faces of component a (inner cells only).
inline void unknownFaces(const BlockIndex& b, CCConst region, CCConst pin, int a, CCField uk) {
  const long s = stride(b, a);
  Kokkos::parallel_for(
      "peclet::flow::steady_unknown_faces", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n) {
        const long i = b.padded(n);
        uk(i) = (region(i) > 0.5 && region(i - s) > 0.5 && pin(i) <= 0.5) ? 1.0 : 0.0;
      });
}

// pk(i) = 1 on the unknown pressure cells (inner cells only); uk and open need valid ghosts.
inline void unknownCells(const BlockIndex& b, CCConst region, const std::array<CCConst, 3>& uk,
                         const std::array<CCConst, 3>& open, CCField pk) {
  const CCConst u0 = uk[0], u1 = uk[1], u2 = uk[2], o0 = open[0], o1 = open[1], o2 = open[2];
  const long sy = b.e.x, sz = (long)b.e.x * b.e.y;
  Kokkos::parallel_for(
      "peclet::flow::steady_unknown_cells", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n) {
        const long i = b.padded(n);
        const double sum = (u0(i) * o0(i) + u0(i + 1) * o0(i + 1)) +
                           (u1(i) * o1(i) + u1(i + sy) * o1(i + sy)) +
                           (u2(i) * o2(i) + u2(i + sz) * o2(i + sz));
        pk(i) = (region(i) > 0.5 && sum > 0.0) ? 1.0 : 0.0;
      });
}

// a += b (no lambda in a constructor: nvcc forbids extended lambdas there).
inline void addInto(CCField a, CCConst b) {
  Kokkos::parallel_for(
      "peclet::flow::steady_add", Kokkos::RangePolicy<CCExec>(0, (long)a.extent(0)),
      KOKKOS_LAMBDA(long i) { a(i) += b(i); });
}

// The compact map of the four masks (> 0.5 = unknown), natural flat order per segment.
inline CompactMap compactMap(const BlockIndex& b, const std::array<CCConst, 4>& mask) {
  CompactMap m;
  std::array<long, 4> count{};
  for (int t = 0; t < 4; ++t) {
    const CCConst mk = mask[t];
    Kokkos::parallel_reduce(
        "peclet::flow::steady_count", Kokkos::RangePolicy<CCExec>(0, b.inner()),
        KOKKOS_LAMBDA(long n, long& acc) { acc += mk(b.padded(n)) > 0.5 ? 1 : 0; }, count[t]);
    m.off[t + 1] = m.off[t] + count[t];
  }
  m.idx = IndexView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_compact_index"),
                    m.off[4]);
  for (int t = 0; t < 4; ++t) {
    const CCConst mk = mask[t];
    const IndexView idx = m.idx;
    const long base = m.off[t];
    Kokkos::parallel_scan(
        "peclet::flow::steady_map", Kokkos::RangePolicy<CCExec>(0, b.inner()),
        KOKKOS_LAMBDA(long n, long& k, bool final) {
          const long i = b.padded(n);
          if (!(mk(i) > 0.5))
            return;
          if (final)
            idx(base + k) = i;
          ++k;
        });
  }
  return m;
}

// The segment of every compact entry (see the file comment).
inline IdView segments(const BlockIndex& b, const CompactMap& m, const Components& c) {
  IdView seg(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_segments"), m.off[4]);
  const IndexView idx = m.idx;
  const CCConst cid = c.idHalo;
  const long o1 = m.off[1], o2 = m.off[2], o3 = m.off[3];
  const long st[3] = {stride(b, 0), stride(b, 1), stride(b, 2)};
  const int extra = c.count;
  Kokkos::parallel_for(
      "peclet::flow::steady_segments", Kokkos::RangePolicy<CCExec>(0, m.off[4]),
      KOKKOS_LAMBDA(long k) {
        const long i = idx(k);
        if (k >= o3) {
          seg(k) = (int)cid(i);
          return;
        }
        const int a = k < o1 ? 0 : k < o2 ? 1 : 2;
        const double lo = cid(i - st[a]), hi = cid(i);
        const double id = (lo >= 0.0 && hi >= 0.0) ? (lo < hi ? lo : hi) : (lo >= 0.0 ? lo : hi);
        seg(k) = id >= 0.0 ? (int)id : extra;
      });
  return seg;
}

// The continuity entries [lo, hi) of the compact layout grouped by component, natural order
// within each: order(j) = the compact entry, entries of component c at [off(c), off(c + 1)).
struct ComponentOrder {
  IndexView order;
  IndexView off;  // count + 1
};

// The first position in the sorted keys [0, n) whose key is >= v.
KOKKOS_INLINE_FUNCTION long lowerBound(const IndexView& key, long n, long v) {
  long lo = 0, hi = n;
  while (lo < hi) {
    const long mid = (lo + hi) / 2;
    if (key(mid) < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

inline ComponentOrder componentOrder(Kokkos::View<const int*, CCMem> seg, long lo, long hi,
                                     int count) {
  const long n = hi - lo;
  ComponentOrder co{IndexView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_con_order"),
                              n),
                    IndexView("steady_con_off", (long)count + 1)};
  const IndexView key = co.order, off = co.off;
  Kokkos::parallel_for(
      "peclet::flow::steady_con_keys", Kokkos::RangePolicy<CCExec>(0, n),
      KOKKOS_LAMBDA(long j) { key(j) = (long)seg(lo + j) * n + j; });
  Kokkos::sort(key);  // unique keys: the result does not depend on the sort's order
  Kokkos::parallel_for(
      "peclet::flow::steady_con_off", Kokkos::RangePolicy<CCExec>(0, (long)count + 1),
      KOKKOS_LAMBDA(long c) { off(c) = lowerBound(key, n, c * n); });  // empty components too
  Kokkos::parallel_for(
      "peclet::flow::steady_con_index", Kokkos::RangePolicy<CCExec>(0, n),
      KOKKOS_LAMBDA(long j) { key(j) = lo + key(j) % n; });
  return co;
}

// sums(2c) = sum b, sums(2c + 1) = sum |b| over component c's continuity entries.
inline void componentSums(const ComponentOrder& co, CCConst b, int count,
                          Kokkos::View<double*, CCMem> sums) {
  using Member = Kokkos::TeamPolicy<CCExec>::member_type;
  const IndexView order = co.order, off = co.off;
  Kokkos::parallel_for(
      "peclet::flow::steady_consistency", Kokkos::TeamPolicy<CCExec>(count, Kokkos::AUTO),
      KOKKOS_LAMBDA(const Member& t) {
        const int c = t.league_rank();
        const auto range = Kokkos::TeamThreadRange(t, off(c), off(c + 1));
        double sum = 0.0, mag = 0.0;
        Kokkos::parallel_reduce(
            range, [&](long j, double& acc) { acc += b(order(j)); }, sum);
        Kokkos::parallel_reduce(
            range, [&](long j, double& acc) { acc += Kokkos::abs(b(order(j))); }, mag);
        Kokkos::single(Kokkos::PerTeam(t), [&] {
          sums(2 * c) = sum;
          sums(2 * c + 1) = mag;
        });
      });
}

}  // namespace detail

// The unknown/held split of one region on one Solver, with its compact layout. Built once per
// region (collective under MPI); the views stay valid while the Solver's geometry, properties and
// partition are unchanged (it holds a SteadyAccess bundle).
template <class Grid>
class SteadyRegion {
 public:
  using Access = typename Solver<Grid>::SteadyAccess;

  // `cells`: this rank's inner block, x fastest, nonzero = in the region.
  SteadyRegion(Solver<Grid>& solver, const std::vector<std::uint8_t>& cells);

  int numComponents() const { return comp_.count; }
  int numSegments() const { return comp_.count + 1; }
  // Global flat index (x + NX (y + NY z)) of each component's gauge cell, ascending component id.
  const std::vector<double>& gaugeCells() const { return comp_.gauge; }
  int sweeps() const { return comp_.sweeps; }
  // Padded fields: unknown faces of component a (1/0); unknown pressures (1, gauge 2, else 0).
  CCConst unknownFaces(int a) const { return uk_[a]; }
  CCConst unknownCells() const { return pm_; }
  Kokkos::View<const int*, CCMem> componentIds() const { return comp_.id; }
  // The compact layout and the segment of each entry.
  long size() const { return map_.off[4]; }
  const std::array<long, 5>& offsets() const { return map_.off; }
  Kokkos::View<const long*, CCMem> index() const { return map_.idx; }
  Kokkos::View<const int*, CCMem> segments() const { return seg_; }
  const BlockIndex& block() const { return blk_; }
  const Access& access() const { return acc_; }

  // y = f on the compact entries (rows or unknowns).
  void gather(const Fields4C& f, CCField y) const;
  // f = x on the unknowns and 0 everywhere else (the gauge's input slot included: its pressure is
  // held, a zero column of K; its row is still gathered).
  void scatter(CCConst x, const Fields4& f) const;
  // f = 0 on the unknowns (gauges keep their value); held entries untouched.
  void zeroUnknowns(const Fields4& f) const;
  // delta_c of a compact right-hand side b, per component. Collective under MPI.
  std::vector<double> consistency(CCConst b) const;

 private:
  Access acc_;
  BlockIndex blk_;
  std::array<CCField, 3> uk_;
  CCField pm_;
  Components comp_;
  CompactMap map_;
  IdView seg_;
  detail::ComponentOrder conOrder_;  // the continuity entries grouped by component
};

template <class Grid>
SteadyRegion<Grid>::SteadyRegion(Solver<Grid>& solver, const std::vector<std::uint8_t>& cells)
    : acc_(solver.steadyAccess()) {
  blk_ = BlockIndex{acc_.e, acc_.ghost, C3{acc_.origin[0], acc_.origin[1], acc_.origin[2]},
                    C3{acc_.globalCells[0], acc_.globalCells[1], acc_.globalCells[2]}};
  if ((long)cells.size() != blk_.inner())
    throw std::runtime_error("SteadyRegion: the region must be an (nx, ny, nz) mask of this rank's "
                             "block");
  const auto fill = [&solver](CCField f) { solver.fillGhosts(f); };
  const long np = (long)acc_.e.x * acc_.e.y * acc_.e.z;  // padded cells

  CCField region("steady_region", np);
  solver.scatterInner(region, std::vector<double>(cells.begin(), cells.end()));
  fill(region);
  const std::array<CCConst, 3> open{acc_.ox, acc_.oy, acc_.oz};
  std::array<CCConst, 3> ukc;
  for (int a = 0; a < 3; ++a) {
    uk_[a] = CCField("steady_unknown_face", np);
    detail::unknownFaces(blk_, region, acc_.mom[a].mask, a, uk_[a]);
    fill(uk_[a]);
    ukc[a] = uk_[a];
  }
  CCField pk("steady_unknown_cell", np);
  detail::unknownCells(blk_, region, ukc, open, pk);

  ComponentInput in{pk, ukc, open, acc_.sdf, blk_};
#ifdef PECLET_FLOW_MPI
  in.comm = acc_.comm;
#endif
  comp_ = findComponents(in, fill);
  pm_ = pk;
  detail::addInto(pm_, comp_.isGauge);  // 2 on the gauge cells
  map_ = detail::compactMap(blk_, {ukc[0], ukc[1], ukc[2], CCConst(pm_)});
  seg_ = detail::segments(blk_, map_, comp_);
  conOrder_ = detail::componentOrder(seg_, map_.off[3], map_.off[4], comp_.count);
}

template <class Grid>
void SteadyRegion<Grid>::gather(const Fields4C& f, CCField y) const {
  const IndexView idx = map_.idx;
  const long o1 = map_.off[1], o2 = map_.off[2], o3 = map_.off[3];
  const CCConst f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
  Kokkos::parallel_for(
      "peclet::flow::steady_gather", Kokkos::RangePolicy<CCExec>(0, size()),
      KOKKOS_LAMBDA(long k) {
        const long i = idx(k);
        y(k) = k < o1 ? f0(i) : k < o2 ? f1(i) : k < o3 ? f2(i) : f3(i);
      });
}

template <class Grid>
void SteadyRegion<Grid>::scatter(CCConst x, const Fields4& f) const {
  for (const CCField& g : f)
    Kokkos::deep_copy(g, 0.0);
  const IndexView idx = map_.idx;
  const long o1 = map_.off[1], o2 = map_.off[2], o3 = map_.off[3];
  const CCField f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
  const CCConst pm = pm_;
  Kokkos::parallel_for(
      "peclet::flow::steady_scatter", Kokkos::RangePolicy<CCExec>(0, size()),
      KOKKOS_LAMBDA(long k) {
        const long i = idx(k);
        if (k < o1)
          f0(i) = x(k);
        else if (k < o2)
          f1(i) = x(k);
        else if (k < o3)
          f2(i) = x(k);
        else if (pm(i) < 1.5)
          f3(i) = x(k);
      });
}

template <class Grid>
void SteadyRegion<Grid>::zeroUnknowns(const Fields4& f) const {
  const IndexView idx = map_.idx;
  const long o1 = map_.off[1], o2 = map_.off[2], o3 = map_.off[3];
  const CCField f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
  const CCConst pm = pm_;
  Kokkos::parallel_for(
      "peclet::flow::steady_zero_unknowns", Kokkos::RangePolicy<CCExec>(0, size()),
      KOKKOS_LAMBDA(long k) {
        const long i = idx(k);
        if (k < o1)
          f0(i) = 0.0;
        else if (k < o2)
          f1(i) = 0.0;
        else if (k < o3)
          f2(i) = 0.0;
        else if (pm(i) < 1.5)
          f3(i) = 0.0;
      });
}

template <class Grid>
std::vector<double> SteadyRegion<Grid>::consistency(CCConst b) const {
  const int nc = comp_.count;
  std::vector<double> sums(2 * (std::size_t)nc, 0.0);
  if (nc > 0) {
    Kokkos::View<double*, CCMem> d("steady_component_sums", 2L * nc);
    detail::componentSums(conOrder_, b, nc, d);
    Kokkos::deep_copy(Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                          sums.data(), sums.size()),
                      d);
  }
#ifdef PECLET_FLOW_MPI
  if (acc_.comm != MPI_COMM_NULL && nc > 0)
    MPI_Allreduce(MPI_IN_PLACE, sums.data(), 2 * nc, MPI_DOUBLE, MPI_SUM, acc_.comm);
#endif
  std::vector<double> delta((std::size_t)nc, 0.0);
  for (int c = 0; c < nc; ++c) {
    const double s = sums[2 * (std::size_t)c], a = sums[2 * (std::size_t)c + 1];
    delta[(std::size_t)c] = a > 0.0 ? (s < 0.0 ? -s : s) / a : 0.0;
  }
  return delta;
}

}  // namespace peclet::flow::steady

#endif  // PECLET_FLOW_STEADY_REGION_HPP
