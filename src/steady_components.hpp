/// @file
/// @brief flow — the connected components of a steady region's unknown pressures and their gauge
/// cells, on the device (study A7, route C, Amendment T.2 (c) and T.7).
///
/// A component is a connected set of unknown pressure cells, linked by unknown velocity faces with
/// openness > 0. Its gauge is the cell with the largest sampled SDF; ties go to the lowest GLOBAL
/// flat index (x + NX (y + NY z)). Both follow from min-label propagation: every unknown pressure
/// cell starts with the key (label = its global flat index, gauge = (its sdf, its index)) and each
/// Jacobi sweep takes the minimum label and the lexicographic maximum of (sdf, -index) over the
/// cell and its linked neighbours, followed by one ghost fill (the Solver's own halo, periodic
/// wrap included). The fixed point is reached when a sweep changes nothing on any rank; the change
/// count is reduced every sweep and allreduced every kCheckEvery sweeps. Components are then
/// numbered densely in the order of their root labels (the minimum global index), gathered from
/// every rank and sorted, so ids and gauges are identical for every rank count. Global indices
/// are exact in double (< 2^53).
#ifndef PECLET_FLOW_STEADY_COMPONENTS_HPP
#define PECLET_FLOW_STEADY_COMPONENTS_HPP

#include <algorithm>
#include <array>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef PECLET_FLOW_MPI
#include <mpi.h>
#endif

#include "mac_cutcell.hpp"

namespace peclet::flow::steady {

using IdView = Kokkos::View<int*, CCMem>;

// One rank's padded block and its place in the global grid: everything a kernel needs to turn a
// padded index into a global flat index.
struct BlockIndex {
  C3 e{0, 0, 0};        // padded extents (inner + 2 ghost)
  int g = 0;            // ghost width
  C3 origin{0, 0, 0};   // global index of the first inner cell
  C3 global{0, 0, 0};   // the global inner grid
  long inner() const { return (long)(e.x - 2 * g) * (e.y - 2 * g) * (e.z - 2 * g); }
  // The padded index of the n-th inner cell (x fastest).
  KOKKOS_INLINE_FUNCTION long padded(long n) const {
    const int nx = e.x - 2 * g, ny = e.y - 2 * g;
    const int x = (int)(n % nx), y = (int)((n / nx) % ny), z = (int)(n / ((long)nx * ny));
    return (long)(x + g) + (long)(y + g) * e.x + (long)(z + g) * (long)e.x * e.y;
  }
  // The global flat index of the n-th inner cell, as a double (exact).
  KOKKOS_INLINE_FUNCTION double flat(long n) const {
    const int nx = e.x - 2 * g, ny = e.y - 2 * g;
    const long x = origin.x + n % nx, y = origin.y + (n / nx) % ny, z = origin.z + n / ((long)nx * ny);
    return (double)(x + (long)global.x * (y + (long)global.y * z));
  }
};

// What the components are computed from. uk and open must have valid ghosts (the high face of the
// last inner cell is read); pk is read on the inner cells only.
struct ComponentInput {
  CCConst pk;                     // unknown pressure cell (> 0)
  std::array<CCConst, 3> uk;      // unknown velocity face (> 0.5), face a of cell i = i - e_a | i
  std::array<CCConst, 3> open;    // face openness, same indexing
  CCConst sdf;                    // sampled SDF on the cells
  BlockIndex blk;
#ifdef PECLET_FLOW_MPI
  MPI_Comm comm = MPI_COMM_NULL;  // null: one rank
#endif
};

struct Components {
  int count = 0;
  IdView id;                    // padded: dense component id of an unknown pressure, -1 elsewhere
  CCField idHalo;               // id as a double, ghosts filled (for faces on the block boundary)
  std::vector<double> gauge;    // global flat index of each component's gauge cell
  CCField isGauge;              // padded: 1 on the gauge cells, 0 elsewhere (inner only)
  int sweeps = 0;               // propagation sweeps to the fixed point
};

namespace detail {

constexpr int kCheckEvery = 8;

// The propagated key of a cell: its component label and its gauge candidate.
struct Keys {
  CCField lab, gsdf, gidx;
};

inline Keys allocKeys(long n) {
  const auto alloc = [n](const char* name) {
    return CCField(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)), n);
  };
  return {alloc("steady_lab"), alloc("steady_gsdf"), alloc("steady_gidx")};
}

// Every unknown pressure cell starts as its own component and gauge candidate; every other cell
// carries a key no link ever reads (links join unknown pressure cells only).
inline void seedKeys(const ComponentInput& in, const Keys& k) {
  Kokkos::deep_copy(k.lab, -1.0);
  Kokkos::deep_copy(k.gsdf, 0.0);
  Kokkos::deep_copy(k.gidx, -1.0);
  const BlockIndex b = in.blk;
  const CCConst pk = in.pk, sdf = in.sdf;
  const CCField lab = k.lab, gs = k.gsdf, gi = k.gidx;
  Kokkos::parallel_for(
      "peclet::flow::steady_seed", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n) {
        const long i = b.padded(n);
        if (pk(i) > 0.0) {
          lab(i) = b.flat(n);
          gs(i) = sdf(i);
          gi(i) = b.flat(n);
        }
      });
}

// True when face a of cell i (the face i - e_a | i) links two unknown pressure cells.
KOKKOS_INLINE_FUNCTION bool linked(const CCConst& uk, const CCConst& open, long i) {
  return uk(i) > 0.5 && open(i) > 0.0;
}

// The propagated key of one cell during a sweep: the minimum label and the lexicographic maximum
// of (gauge sdf, -gauge index) seen so far.
struct Key {
  double lab, sdf, idx;
  KOKKOS_INLINE_FUNCTION void absorb(const CCConst& sl, const CCConst& ss, const CCConst& si,
                                     long j) {
    lab = sl(j) < lab ? sl(j) : lab;
    if (ss(j) > sdf || (ss(j) == sdf && si(j) < idx)) {
      sdf = ss(j);
      idx = si(j);
    }
  }
};

// One Jacobi sweep src -> dst over the inner cells; returns the number of cells that changed.
inline long sweep(const ComponentInput& in, const Keys& src, const Keys& dst) {
  const BlockIndex b = in.blk;
  const CCConst pk = in.pk;
  const CCConst u0 = in.uk[0], u1 = in.uk[1], u2 = in.uk[2];
  const CCConst o0 = in.open[0], o1 = in.open[1], o2 = in.open[2];
  const CCConst sl = src.lab, ss = src.gsdf, si = src.gidx;
  const CCField dl = dst.lab, ds = dst.gsdf, di = dst.gidx;
  const long st[3] = {1, (long)b.e.x, (long)b.e.x * b.e.y};
  long changed = 0;
  Kokkos::parallel_reduce(
      "peclet::flow::steady_sweep", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n, long& acc) {
        const long i = b.padded(n);
        Key key{sl(i), ss(i), si(i)};
        if (pk(i) > 0.0) {
          const CCConst uk[3] = {u0, u1, u2}, op[3] = {o0, o1, o2};
          for (int a = 0; a < 3; ++a) {
            if (linked(uk[a], op[a], i))
              key.absorb(sl, ss, si, i - st[a]);
            if (linked(uk[a], op[a], i + st[a]))
              key.absorb(sl, ss, si, i + st[a]);
          }
          acc += (key.lab != sl(i) || key.idx != si(i)) ? 1 : 0;
        }
        dl(i) = key.lab;
        ds(i) = key.sdf;
        di(i) = key.idx;
      },
      changed);
  return changed;
}

inline long allreduceSum(const ComponentInput& in, long v) {
#ifdef PECLET_FLOW_MPI
  if (in.comm != MPI_COMM_NULL)
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_LONG, MPI_SUM, in.comm);
#else
  (void)in;
#endif
  return v;
}

// Run the sweeps to the fixed point; the converged keys end in the returned buffer.
template <class Fill>
Keys propagate(const ComponentInput& in, Fill&& fill, int& sweeps) {
  Keys a = allocKeys(in.pk.extent(0)), b = allocKeys(in.pk.extent(0));
  seedKeys(in, a);
  for (CCField f : {a.lab, a.gsdf, a.gidx})
    fill(f);
  const long cap = (long)in.blk.global.x * in.blk.global.y * in.blk.global.z + kCheckEvery;
  for (sweeps = 1;; ++sweeps) {
    long changed = sweep(in, a, b);
    for (CCField f : {b.lab, b.gsdf, b.gidx})
      fill(f);
    std::swap(a, b);
    if (sweeps % kCheckEvery == 0 && allreduceSum(in, changed) == 0)
      return a;
    if (sweeps > cap)
      throw std::runtime_error("steady components: label propagation did not converge");
  }
}

// The (root label, gauge index) pairs of this rank's component roots (label == own index).
inline std::vector<std::pair<double, double>> localRoots(const ComponentInput& in, const Keys& k) {
  const BlockIndex b = in.blk;
  const CCConst pk = in.pk, lab = k.lab, gi = k.gidx;
  const auto isRoot = KOKKOS_LAMBDA(long n) {
    const long i = b.padded(n);
    return pk(i) > 0.0 && lab(i) == b.flat(n);
  };
  long count = 0;
  Kokkos::parallel_reduce(
      "peclet::flow::steady_roots_count", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n, long& acc) { acc += isRoot(n) ? 1 : 0; }, count);
  Kokkos::View<double*, CCMem> rl("steady_root_lab", count), rg("steady_root_gauge", count);
  Kokkos::parallel_scan(
      "peclet::flow::steady_roots", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n, long& off, bool final) {
        if (!isRoot(n))
          return;
        if (final) {
          const long i = b.padded(n);
          rl(off) = lab(i);
          rg(off) = gi(i);
        }
        ++off;
      });
  auto hl = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rl);
  auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rg);
  std::vector<std::pair<double, double>> out((std::size_t)count);
  for (long r = 0; r < count; ++r)
    out[(std::size_t)r] = {hl(r), hg(r)};
  return out;
}

// Every rank's roots, sorted by label (the dense numbering).
inline std::vector<std::pair<double, double>> globalRoots(const ComponentInput& in,
                                                          std::vector<std::pair<double, double>> mine) {
#ifdef PECLET_FLOW_MPI
  if (in.comm != MPI_COMM_NULL) {
    int np = 1;
    MPI_Comm_size(in.comm, &np);
    int n2 = 2 * (int)mine.size();
    std::vector<int> counts((std::size_t)np), displs((std::size_t)np, 0);
    MPI_Allgather(&n2, 1, MPI_INT, counts.data(), 1, MPI_INT, in.comm);
    for (int r = 1; r < np; ++r)
      displs[(std::size_t)r] = displs[(std::size_t)r - 1] + counts[(std::size_t)r - 1];
    std::vector<double> flat((std::size_t)(displs.back() + counts.back()));
    MPI_Allgatherv(mine.data(), n2, MPI_DOUBLE, flat.data(), counts.data(), displs.data(),
                   MPI_DOUBLE, in.comm);
    mine.resize(flat.size() / 2);
    for (std::size_t r = 0; r < mine.size(); ++r)
      mine[r] = {flat[2 * r], flat[2 * r + 1]};
  }
#else
  (void)in;
#endif
  std::sort(mine.begin(), mine.end());
  return mine;
}

// Dense ids (binary search of a cell's label among the sorted roots) and the gauge marks.
inline void numberCells(const ComponentInput& in, const Keys& k,
                        const std::vector<std::pair<double, double>>& roots, Components& out) {
  const long nr = (long)roots.size();
  Kokkos::View<double*, CCMem> rl("steady_sorted_roots", nr);
  auto hl = Kokkos::create_mirror_view(rl);
  for (long r = 0; r < nr; ++r)
    hl(r) = roots[(std::size_t)r].first;
  Kokkos::deep_copy(rl, hl);
  const BlockIndex b = in.blk;
  const CCConst pk = in.pk, lab = k.lab, gi = k.gidx;
  const IdView id = out.id;
  const CCField idd = out.idHalo, gm = out.isGauge;
  Kokkos::parallel_for(
      "peclet::flow::steady_number", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n) {
        const long i = b.padded(n);
        if (!(pk(i) > 0.0))
          return;
        long lo = 0, hi = nr;  // first root >= lab(i); it exists and equals lab(i)
        while (lo < hi) {
          const long mid = (lo + hi) / 2;
          if (rl(mid) < lab(i))
            lo = mid + 1;
          else
            hi = mid;
        }
        id(i) = (int)lo;
        idd(i) = (double)lo;
        gm(i) = gi(i) == b.flat(n) ? 1.0 : 0.0;
      });
}

}  // namespace detail

// The components and gauges of the unknown pressures in `in`. `fill(CCField)` fills a field's
// ghosts (the Solver's fillGhosts). Collective under MPI.
template <class Fill>
Components findComponents(const ComponentInput& in, Fill&& fill) {
  Components out;
  const long n = (long)in.pk.extent(0);
  const detail::Keys k = detail::propagate(in, fill, out.sweeps);
  const auto roots = detail::globalRoots(in, detail::localRoots(in, k));
  out.count = (int)roots.size();
  for (const auto& r : roots)
    out.gauge.push_back(r.second);
  out.id = IdView("steady_component_id", n);
  Kokkos::deep_copy(out.id, -1);
  out.idHalo = CCField("steady_component_id_halo", n);
  Kokkos::deep_copy(out.idHalo, -1.0);
  out.isGauge = CCField("steady_gauge_mask", n);
  detail::numberCells(in, k, roots, out);
  fill(out.idHalo);
  return out;
}

}  // namespace peclet::flow::steady

#endif  // PECLET_FLOW_STEADY_COMPONENTS_HPP
