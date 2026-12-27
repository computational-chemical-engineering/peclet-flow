/// @file
/// @brief flow — pocket deflation of the steady region solve's Schur inverse: the coarse space of
/// pockets, the balancing (BNN) map around the CutcellMG V-cycle and the deflated FCG, on compact
/// pressure vectors (the p segment of the region's compact layout, gauges included).
///
/// Definitions (internal units; face a of cell c is the face c - e_a | c):
/// - W_f = w_a omega_f (L_P's weight), w^S_f = w_a uk_f open_f s_f / A_ff, D_s,c = sum w^S over
///   the faces of c (the preconditioner's D_s).
/// - A face is STRONG when w^S_f >= theta min(D_s,lo, D_s,hi). Pieces = the connected components
///   of the unknown pressure cells over the strong faces (steady_components.hpp, openness of the
///   weak faces set to 0). The piece of each component's gauge cell is its ANCHOR; every other
///   piece is a POCKET, numbered by ascending piece id (= ascending root, the minimum global flat
///   index), so pockets are identical for every rank count.
/// - P_ca = 1 iff c in pocket a; A_c = P^T L_P P; Q = P A_c^-1 P^T. A_c is assembled from every
///   rank's F2 faces between two pieces (at least one a pocket), allgathered and summed in the
///   order (lower pocket, higher pocket, face key 3 g + a; g = the high cell's global flat index,
///   an anchor side counts as pocket m): bitwise on every rank and rank count. Coarse groups =
///   the connected components of the pocket graph, each factored by a dense host Cholesky in a
///   fixed loop order (a group above kMaxGroup pockets throws) and uploaded once; the group
///   solves run on the device: a group of at most kMaxThreadGroup pockets on one thread, in the
///   host substitution's loop order, a larger one on a team (same bits for every team size).
/// - M_B q = Q q + (I - Q L_P) V (I - L_P Q) q (V = the caller's V-cycle). Lambda_1 = M_B;
///   Lambda_k = k FCG(1) iterations on L_P preconditioned by M_B from x = 0 (no stop decision).
///
/// Apply cost: two L_P applies and two coarse solves (restriction, group solves) per M_B, all on
/// the device; on more than one rank each coarse solve also stages the m pocket sums through the
/// host for their allreduce (CUDA-aware MPI is not assumed). Per further FCG iteration one M_B,
/// one L_P apply and two reductions.
/// The restriction sums each pocket's entries in ascending order in chunks of kChunk (the chunk
/// sums then in order): a rerun at fixed rank count and backend is bitwise.
#ifndef PECLET_FLOW_STEADY_DEFLATION_HPP
#define PECLET_FLOW_STEADY_DEFLATION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef PECLET_FLOW_MPI
#include <mpi.h>
#endif

#include "steady_components.hpp"
#include "steady_region.hpp"

namespace peclet::flow::steady {

// The largest pocket group factored densely.
constexpr int kMaxGroup = 4096;

// The largest group solved by one thread: every group on a host backend; on a device a larger one
// takes a team, 2 s barriers instead of s^2 dependent operations (RTX 5080, one thread against a
// team: s = 9, 11 and 10 us; s = 32, 72 and 27 us; s = 2397, 436 and 13 ms).
constexpr int kMaxThreadGroup = std::is_same_v<CCMem, Kokkos::HostSpace> ? kMaxGroup : 32;

using EntryIndex = Kokkos::View<const long*, CCMem>;
using PocketIds = Kokkos::View<int*, CCMem>;

// theta in [0, 1] (0 = off); refuses by name otherwise.
inline void checkDeflation(double theta) {
  if (!(theta >= 0.0 && theta <= 1.0))
    throw std::invalid_argument(
        "SteadyStokes.diagnostics.set_schur_deflation: threshold must be in [0, 1]");
}

// What the pockets are built from (all padded fields with valid ghosts, unless noted).
struct DeflationInput {
  BlockIndex blk;
  CCConst pm;                              // unknown pressure cells: 1, gauge 2 (inner)
  std::array<CCConst, 3> uk, open;         // unknown faces, face openness
  std::array<CCConst, 3> ws;               // w^S / w_a: uk open s / A_ff
  std::array<CCConst, 3> wf;               // omega_a (L_P's weight / w_a)
  CCConst ds, sdf;                         // D_s per compact p entry; the cell SDF
  EntryIndex pidx;                         // compact p entry -> padded index
  std::array<double, 3> w{1.0, 1.0, 1.0};  // the metric w_a
  double theta = 0.0;
#ifdef PECLET_FLOW_MPI
  MPI_Comm comm = MPI_COMM_NULL;
#endif
};

// The set-up record and the inner-solve breakdowns.
struct DeflationInfo {
  double theta = 0.0;
  int pieces = 0;   // anchors included
  int pockets = 0;  // m_c
  long cells = 0;   // unknown pressure cells in pockets (global)
  int groups = 0;
  int groupMax = 0;     // pockets of the largest group
  int sweeps = 0;       // label-propagation sweeps of the pieces
  long breakdowns = 0;  // FCG iterations stopped at p^T L_P p <= 0
};

// One F2 face between two pieces, at least one a pocket (an anchor side is pocket m).
struct PocketFace {
  long key = 0;  // 3 g + a, g = global flat index of the face's high cell
  int lo = 0, hi = 0;
  double w = 0.0;  // W_f
};

namespace detail {

#ifdef PECLET_FLOW_MPI
// Every rank's v, concatenated in rank order.
template <class T>
std::vector<T> allgatherv(MPI_Comm comm, const std::vector<T>& v, MPI_Datatype type) {
  if (comm == MPI_COMM_NULL)
    return v;
  int np = 1;
  MPI_Comm_size(comm, &np);
  int n = (int)v.size();
  std::vector<int> counts((std::size_t)np), displs((std::size_t)np, 0);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
  for (int r = 1; r < np; ++r)
    displs[(std::size_t)r] = displs[(std::size_t)r - 1] + counts[(std::size_t)r - 1];
  std::vector<T> out((std::size_t)(displs.back() + counts.back()));
  MPI_Allgatherv(v.data(), n, type, out.data(), counts.data(), displs.data(), type, comm);
  return out;
}
#endif

// f = 0, then f(pidx(k)) = v(k): a compact p vector on the padded block.
inline void padCompact(CCConst v, const EntryIndex& pidx, CCField f) {
  Kokkos::deep_copy(f, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_pad", Kokkos::RangePolicy<CCExec>(0, (long)pidx.extent(0)),
      KOKKOS_LAMBDA(long k) { f(pidx(k)) = v(k); });
}

struct StrengthAxis {
  CCConst open, ws, dpad;  // dpad: D_s on the padded block, ghosts filled
  long stride = 1;
  double w = 1.0, theta = 0.0;
};

// os = open on the strong faces of one axis, 0 on the weak ones (inner cells; ghosts 0).
inline void strongOpenness(const BlockIndex& b, const StrengthAxis& s, CCField os) {
  const CCConst open = s.open, ws = s.ws, d = s.dpad;
  const long st = s.stride;
  const double w = s.w, theta = s.theta;
  Kokkos::deep_copy(os, 0.0);
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_strength", Kokkos::RangePolicy<CCExec>(0, b.inner()),
      KOKKOS_LAMBDA(long n) {
        const long i = b.padded(n);
        const double lo = d(i - st), hi = d(i);
        os(i) = ws(i) * w >= theta * (lo < hi ? lo : hi) ? open(i) : 0.0;
      });
}

// The piece ids of this rank's gauge cells.
inline std::vector<int> gaugePieces(CCConst pm, const IdView& id, const EntryIndex& pidx) {
  const long np = (long)pidx.extent(0);
  long count = 0;
  Kokkos::parallel_reduce(
      "peclet::flow::steady_defl_gauges_count", Kokkos::RangePolicy<CCExec>(0, np),
      KOKKOS_LAMBDA(long k, long& acc) { acc += pm(pidx(k)) > 1.5 ? 1 : 0; }, count);
  Kokkos::View<int*, CCMem> g("steady_defl_gauge_pieces", count);
  Kokkos::parallel_scan(
      "peclet::flow::steady_defl_gauges", Kokkos::RangePolicy<CCExec>(0, np),
      KOKKOS_LAMBDA(long k, long& off, bool final) {
        if (!(pm(pidx(k)) > 1.5))
          return;
        if (final)
          g(off) = id(pidx(k));
        ++off;
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g);
  return std::vector<int>(h.data(), h.data() + count);
}

// pocket(k) = pocketOf(piece(k)); piece(k) = id(pidx(k)).
inline void entryPockets(const IdView& id, const EntryIndex& pidx,
                         Kokkos::View<const int*, CCMem> pocketOf, PocketIds piece,
                         PocketIds pocket) {
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_entries", Kokkos::RangePolicy<CCExec>(0, (long)pidx.extent(0)),
      KOKKOS_LAMBDA(long k) {
        piece(k) = id(pidx(k));
        pocket(k) = pocketOf(piece(k));
      });
}

// The compact entries grouped by pocket, ascending within each: order(j) the entry, pocket a's
// at [off(a), off(a + 1)); the anchors' entries after off(m).
inline void pocketOrder(Kokkos::View<const int*, CCMem> pocket, int m,
                        Kokkos::View<long*, CCMem> order, Kokkos::View<long*, CCMem> off) {
  const long n = (long)pocket.extent(0);
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_keys", Kokkos::RangePolicy<CCExec>(0, n),
      KOKKOS_LAMBDA(long k) { order(k) = (long)(pocket(k) >= 0 ? pocket(k) : m) * n + k; });
  Kokkos::sort(order);  // unique keys
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_off", Kokkos::RangePolicy<CCExec>(0, (long)m + 1),
      KOKKOS_LAMBDA(long a) { off(a) = lowerBound(order, n, a * n); });
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_order", Kokkos::RangePolicy<CCExec>(0, n),
      KOKKOS_LAMBDA(long j) { order(j) = order(j) % n; });
}

struct FaceInput {
  BlockIndex blk;
  std::array<CCConst, 3> uk, open, wf;
  CCConst piece;  // the piece id as a double on the padded block (ghosts filled), -1 off it
  Kokkos::View<const int*, CCMem> pocketOf;
  std::array<double, 3> w{1.0, 1.0, 1.0};
  int m = 0;
};

// The records of inner cell n's three faces lo_a(i) | i (written when `write`; counted always).
struct FaceScan {
  using value_type = long;
  BlockIndex blk;
  CCConst uk[3], op[3], wf[3], piece;
  Kokkos::View<const int*, CCMem> pocketOf;
  double w[3];
  int m = 0;
  bool write = false;
  Kokkos::View<long*, CCMem> key;
  Kokkos::View<int*, CCMem> lo, hi;
  Kokkos::View<double*, CCMem> wt;

  explicit FaceScan(const FaceInput& in)
      : blk(in.blk), piece(in.piece), pocketOf(in.pocketOf), m(in.m) {
    for (int a = 0; a < 3; ++a) {
      uk[a] = in.uk[a];
      op[a] = in.open[a];
      wf[a] = in.wf[a];
      w[a] = in.w[a];
    }
  }

  // The pocket of a piece, m for an anchor.
  KOKKOS_INLINE_FUNCTION int side(double p) const {
    const int q = pocketOf((int)p);
    return q < 0 ? m : q;
  }
  // Face a of cell i (stride st) between two pieces, at least one a pocket: their pockets.
  KOKKOS_INLINE_FUNCTION bool pair(long i, int a, long st, int& ql, int& qh) const {
    if (!(uk[a](i) > 0.5 && op[a](i) > 0.0))
      return false;  // not an F2 face
    const double pl = piece(i - st), ph = piece(i);
    if (pl < 0.0 || ph < 0.0 || pl == ph)
      return false;
    ql = side(pl);
    qh = side(ph);
    return ql != m || qh != m;
  }

  KOKKOS_INLINE_FUNCTION void operator()(long n, long& off, bool final) const {
    const long i = blk.padded(n);
    const long st[3] = {1, (long)blk.e.x, (long)blk.e.x * blk.e.y};
    for (int a = 0; a < 3; ++a) {
      int ql = 0, qh = 0;
      if (!pair(i, a, st[a], ql, qh))
        continue;
      if (final && write) {
        key(off) = 3 * (long)blk.flat(n) + a;
        lo(off) = ql < qh ? ql : qh;
        hi(off) = ql < qh ? qh : ql;
        wt(off) = w[a] * wf[a](i);
      }
      ++off;
    }
  }
};

// This rank's pocket faces (unsorted).
inline std::vector<PocketFace> localPocketFaces(const FaceInput& in) {
  FaceScan f(in);
  long count = 0;
  Kokkos::parallel_scan("peclet::flow::steady_defl_faces_count",
                        Kokkos::RangePolicy<CCExec>(0, in.blk.inner()), f, count);
  f.write = true;
  f.key = Kokkos::View<long*, CCMem>("steady_defl_face_key", count);
  f.lo = Kokkos::View<int*, CCMem>("steady_defl_face_lo", count);
  f.hi = Kokkos::View<int*, CCMem>("steady_defl_face_hi", count);
  f.wt = Kokkos::View<double*, CCMem>("steady_defl_face_w", count);
  Kokkos::parallel_scan("peclet::flow::steady_defl_faces",
                        Kokkos::RangePolicy<CCExec>(0, in.blk.inner()), f);
  auto hk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.key);
  auto hl = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.lo);
  auto hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.hi);
  auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.wt);
  std::vector<PocketFace> out((std::size_t)count);
  for (long r = 0; r < count; ++r)
    out[(std::size_t)r] = PocketFace{hk(r), hl(r), hh(r), hw(r)};
  return out;
}

// Fused compact dots: acc[0] = <a0, b0>, acc[1] = <a1, b1> when value_count == 2.
struct DotPair {
  using value_type = double[];
  using size_type = int;
  CCConst a0, b0, a1, b1;
  int value_count = 1;

  KOKKOS_INLINE_FUNCTION void operator()(long i, value_type acc) const {
    acc[0] += a0(i) * b0(i);
    if (value_count > 1)
      acc[1] += a1(i) * b1(i);
  }
  KOKKOS_INLINE_FUNCTION void init(value_type acc) const {
    for (int j = 0; j < value_count; ++j)
      acc[j] = 0.0;
  }
  KOKKOS_INLINE_FUNCTION void join(value_type dst, const value_type src) const {
    for (int j = 0; j < value_count; ++j)
      dst[j] += src[j];
  }
};

}  // namespace detail

// The pocket groups' lower Cholesky factors packed for the device: group g holds the pockets
// mem(goff(g)) .. mem(goff(g + 1) - 1) (ascending) and its s x s factor, row-major, from
// fac(foff(g)). teamed = the groups above kMaxThreadGroup pockets.
struct CoarseGroupsView {
  Kokkos::View<const int*, CCMem> goff, mem, teamed;
  Kokkos::View<const long*, CCMem> foff;
  Kokkos::View<const double*, CCMem> fac;

  long count() const { return goff.extent(0) > 0 ? (long)goff.extent(0) - 1 : 0; }
};

namespace detail {

// a - b c rounded as two operations (never contracted to an FMA): the host substitution's rounding
// on every backend (host builds compile with -ffp-contract=off; nvcc contracts by default).
KOKKOS_INLINE_FUNCTION double subProduct(double a, double b, double c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __dadd_rn(a, -__dmul_rn(b, c));
#else
  return a - b * c;
#endif
}

// y = A_c^-1 c, one thread per group of at most kMaxThreadGroup pockets: the forward and back
// substitution in CoarseGroups' (host) loop order, the group's solution held in y at its pockets.
struct GroupSolve {
  CoarseGroupsView g;
  CCConst c;
  CCField y;

  KOKKOS_INLINE_FUNCTION double l(long f, int s, int i, int k) const {
    return g.fac(f + (long)i * s + k);
  }
  KOKKOS_INLINE_FUNCTION void operator()(long q) const {
    const int b = g.goff(q), s = g.goff(q + 1) - b;
    if (s > kMaxThreadGroup)
      return;
    const long f = g.foff(q);
    for (int i = 0; i < s; ++i) {  // L y = c
      double v = c(g.mem(b + i));
      for (int k = 0; k < i; ++k)
        v = subProduct(v, l(f, s, i, k), y(g.mem(b + k)));
      y(g.mem(b + i)) = v / l(f, s, i, i);
    }
    for (int i = s - 1; i >= 0; --i) {  // L^T x = y
      double v = y(g.mem(b + i));
      for (int k = i + 1; k < s; ++k)
        v = subProduct(v, l(f, s, k, i), y(g.mem(b + k)));
      y(g.mem(b + i)) = v / l(f, s, i, i);
    }
  }
};

// y = A_c^-1 c on the groups above kMaxThreadGroup pockets, one team per group: the same two
// substitutions by columns. Once unknown k is final, its term leaves every open row in parallel,
// and the next unknown is divided in the same pass (one barrier per column). A row takes its terms
// in ascending k forward, as GroupSolve does (bitwise the same L^-1 c), and in descending k
// backward, for any team size.
struct GroupTeamSolve {
  using Member = Kokkos::TeamPolicy<CCExec>::member_type;
  CoarseGroupsView g;
  CCConst c;
  CCField y;

  KOKKOS_INLINE_FUNCTION void operator()(const Member& t) const {
    const int q = g.teamed(t.league_rank()), b = g.goff(q), s = g.goff(q + 1) - b;
    const double* const l = g.fac.data() + g.foff(q);
    const auto x = [&](int i) -> double& { return y(g.mem(b + i)); };
    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, s),
                         [&](int i) { x(i) = i == 0 ? c(g.mem(b)) / l[0] : c(g.mem(b + i)); });
    t.team_barrier();
    for (int k = 0; k + 1 < s; ++k) {  // L y = c
      const double yk = x(k);
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, k + 1, s), [&](int i) {
        const double v = subProduct(x(i), l[(long)i * s + k], yk);
        x(i) = i == k + 1 ? v / l[(long)i * s + i] : v;
      });
      t.team_barrier();
    }
    Kokkos::single(Kokkos::PerTeam(t), [&]() { x(s - 1) /= l[(long)s * s - 1]; });
    t.team_barrier();
    for (int k = s - 1; k > 0; --k) {  // L^T x = y
      const double xk = x(k);
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, k), [&](int i) {
        const double v = subProduct(x(i), l[(long)k * s + i], xk);
        x(i) = i == k - 1 ? v / l[(long)i * s + i] : v;
      });
      t.team_barrier();
    }
  }
};

}  // namespace detail

// The pocket groups' dense Cholesky factors (host set-up; solved on the device).
class CoarseGroups {
 public:
  // faces sorted by (lo, hi, key); m pockets.
  CoarseGroups() = default;
  CoarseGroups(int m, const std::vector<PocketFace>& faces);
  int count() const { return (int)members_.size(); }
  int largest() const;
  // The factors packed and uploaded (once, at set-up).
  CoarseGroupsView upload() const;

 private:
  void group(int m, const std::vector<PocketFace>& faces);
  static void factor(std::vector<double>& a, int s);

  std::vector<int> group_, slot_;            // pocket -> group, position in it
  std::vector<std::vector<int>> members_;    // per group: ascending pockets
  std::vector<std::vector<double>> factor_;  // per group: lower factor, row-major s x s
};

inline CoarseGroups::CoarseGroups(int m, const std::vector<PocketFace>& faces) {
  group(m, faces);
  factor_.resize(members_.size());
  for (std::size_t g = 0; g < members_.size(); ++g) {
    const std::size_t s = members_[g].size();
    factor_[g].assign(s * s, 0.0);
  }
  for (const PocketFace& f : faces) {  // A_c in the fixed (lo, hi, key) order
    std::vector<double>& a = factor_[(std::size_t)group_[(std::size_t)f.lo]];
    const std::size_t s = members_[(std::size_t)group_[(std::size_t)f.lo]].size();
    const std::size_t i = (std::size_t)slot_[(std::size_t)f.lo];
    a[i * s + i] += f.w;
    if (f.hi < m) {
      const std::size_t j = (std::size_t)slot_[(std::size_t)f.hi];
      a[j * s + j] += f.w;
      a[i * s + j] -= f.w;
      a[j * s + i] -= f.w;
    }
  }
  for (std::size_t g = 0; g < members_.size(); ++g)
    factor(factor_[g], (int)members_[g].size());
}

// Union-find over the pocket-pocket faces; groups numbered by their smallest pocket.
inline void CoarseGroups::group(int m, const std::vector<PocketFace>& faces) {
  std::vector<int> parent((std::size_t)m);
  for (int a = 0; a < m; ++a)
    parent[(std::size_t)a] = a;
  const auto find = [&parent](int a) {
    while (parent[(std::size_t)a] != a)
      a = parent[(std::size_t)a] = parent[(std::size_t)parent[(std::size_t)a]];
    return a;
  };
  for (const PocketFace& f : faces)
    if (f.hi < m) {
      const int x = find(f.lo), y = find(f.hi);
      parent[(std::size_t)std::max(x, y)] = std::min(x, y);
    }
  group_.assign((std::size_t)m, -1);
  slot_.assign((std::size_t)m, 0);
  std::vector<int> ofRoot((std::size_t)m, -1);
  for (int a = 0; a < m; ++a) {
    int& g = ofRoot[(std::size_t)find(a)];
    if (g < 0) {
      g = (int)members_.size();
      members_.emplace_back();
    }
    group_[(std::size_t)a] = g;
    slot_[(std::size_t)a] = (int)members_[(std::size_t)g].size();
    members_[(std::size_t)g].push_back(a);
    if ((int)members_[(std::size_t)g].size() > kMaxGroup)
      throw std::runtime_error(
          "SteadyStokes.diagnostics.set_schur_deflation: a pocket group exceeds " +
          std::to_string(kMaxGroup) + " pockets; lower the threshold");
  }
}

// In-place unblocked Cholesky (lower, row-major), fixed loop order.
inline void CoarseGroups::factor(std::vector<double>& a, int s) {
  for (int j = 0; j < s; ++j) {
    double d = a[(std::size_t)j * s + j];
    for (int k = 0; k < j; ++k)
      d -= a[(std::size_t)j * s + k] * a[(std::size_t)j * s + k];
    if (!(d > 0.0))
      throw std::runtime_error(
          "SteadyStokes.diagnostics.set_schur_deflation: the pocket coarse matrix is not positive "
          "definite");
    const double ljj = std::sqrt(d);
    a[(std::size_t)j * s + j] = ljj;
    for (int i = j + 1; i < s; ++i) {
      double v = a[(std::size_t)i * s + j];
      for (int k = 0; k < j; ++k)
        v -= a[(std::size_t)i * s + k] * a[(std::size_t)j * s + k];
      a[(std::size_t)i * s + j] = v / ljj;
    }
  }
}

inline int CoarseGroups::largest() const {
  std::size_t s = 0;
  for (const auto& g : members_)
    s = std::max(s, g.size());
  return (int)s;
}

inline CoarseGroupsView CoarseGroups::upload() const {
  std::vector<int> goff(1, 0), mem, teamed;
  std::vector<long> foff(1, 0);
  std::vector<double> fac;
  for (std::size_t g = 0; g < members_.size(); ++g) {
    mem.insert(mem.end(), members_[g].begin(), members_[g].end());
    fac.insert(fac.end(), factor_[g].begin(), factor_[g].end());
    goff.push_back((int)mem.size());
    foff.push_back((long)fac.size());
    if ((int)members_[g].size() > kMaxThreadGroup)
      teamed.push_back((int)g);
  }
  const auto up = [](const auto& h, const char* name) {
    using T = typename std::decay_t<decltype(h)>::value_type;
    Kokkos::View<T*, CCMem> d(name, (long)h.size());
    Kokkos::deep_copy(d, Kokkos::View<const T*, Kokkos::HostSpace>(h.data(), h.size()));
    return Kokkos::View<const T*, CCMem>(d);
  };
  return {up(goff, "steady_defl_group_off"), up(mem, "steady_defl_group_mem"),
          up(teamed, "steady_defl_group_teamed"), up(foff, "steady_defl_group_fac_off"),
          up(fac, "steady_defl_group_fac")};
}

// The pocket coarse space of one region and the maps built on it (file comment). Built once
// (collective); the views it holds are the caller's and must outlive it.
class PocketDeflation {
 public:
  using Fill = std::function<void(CCField)>;
  using Vcycle = std::function<void(CCConst, CCField)>;  // compact p in, compact p out

  PocketDeflation(const DeflationInput& in, const Fill& fill);

  const DeflationInfo& info() const { return info_; }
  // z = M_B q (compact p vectors).
  void balance(CCConst q, CCField z, const Vcycle& v);
  // x = Lambda_k q; returns the FCG iterations run (k unless a breakdown stopped it).
  int solve(CCConst q, CCField x, int k, const Vcycle& v);
  // y = L_P x.
  void applyLp(CCConst x, CCField y);
  // Test views: pocket (-1 on anchors) and piece of every compact p entry; A_c dense (row-major).
  Kokkos::View<const int*, CCMem> pockets() const { return pocket_; }
  Kokkos::View<const int*, CCMem> pieces() const { return piece_; }
  std::vector<double> coarseMatrix() const;

  // (public for nvcc extended lambdas) the set-up steps and the coarse round trip.
  void buildPieces(const DeflationInput& in);
  void buildOrder();
  void buildCoarse(const DeflationInput& in, const Components& pieces);
  void coarseSolve(CCConst v, CCField y);
  void reduceCoarse();
  void prolong(CCConst y, CCField x);
  void combine(CCConst y2, CCField z);
  void sum(double* v, int n) const;
  void dots(const detail::DotPair& d, double* out) const;
  int fcg(CCConst q, CCField x, int k, const Vcycle& v);

 private:
  Fill fill_;
  BlockIndex blk_;
  EntryIndex pidx_;
  std::array<CCConst, 3> wf_;
  std::array<double, 3> w_{1.0, 1.0, 1.0};
#ifdef PECLET_FLOW_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
#endif
  int ranks_ = 1;  // the communicator's size (1 without MPI)
  DeflationInfo info_;
  Kokkos::View<int*, CCMem> pocketOf_;                       // piece -> pocket, -1 on anchors
  PocketIds piece_, pocket_;                                 // compact p entry -> piece, pocket
  Kokkos::View<long*, CCMem> order_, off_;                   // entries by pocket (off: m + 1)
  Kokkos::View<long*, CCMem> chunkLo_, chunkHi_, chunkOff_;  // chunks of <= kChunk entries
  CCField chunkSum_, coarse_, y1_, y2_;  // per chunk, per pocket (restriction, two solutions)
  std::vector<double> host_;
  std::vector<PocketFace> faces_;  // sorted (lo, hi, key), every rank's
  CoarseGroupsView groups_;
  CCField pad_;               // padded scratch of the L_P apply
  CCField x0_, r1_, v_, t_;   // M_B scratch
  std::array<CCField, 4> k_;  // FCG: r, z, p, Ap
};

constexpr long kChunk = 4096;

inline PocketDeflation::PocketDeflation(const DeflationInput& in, const Fill& fill)
    : fill_(fill), blk_(in.blk), pidx_(in.pidx), wf_(in.wf), w_(in.w) {
#ifdef PECLET_FLOW_MPI
  comm_ = in.comm;
  if (comm_ != MPI_COMM_NULL)
    MPI_Comm_size(comm_, &ranks_);
#endif
  info_.theta = in.theta;
  const long np = (long)pidx_.extent(0);
  pad_ = CCField("steady_defl_pad", (long)blk_.e.x * blk_.e.y * blk_.e.z);
  for (CCField* f : {&x0_, &r1_, &v_, &t_})
    *f = CCField("steady_defl_mb", np);
  buildPieces(in);
}

// Strength, pieces, anchors and pockets, then the order and A_c.
inline void PocketDeflation::buildPieces(const DeflationInput& in) {
  const long n = (long)blk_.e.x * blk_.e.y * blk_.e.z;
  CCField dpad("steady_defl_ds", n);
  detail::padCompact(in.ds, pidx_, dpad);
  fill_(dpad);
  std::array<CCField, 3> os;
  ComponentInput ci{in.pm, in.uk, {}, in.sdf, blk_};
  const long st[3] = {1, (long)blk_.e.x, (long)blk_.e.x * blk_.e.y};
  for (int a = 0; a < 3; ++a) {
    os[a] = CCField("steady_defl_strong", n);
    detail::strongOpenness(blk_, {in.open[a], in.ws[a], dpad, st[a], in.w[a], in.theta}, os[a]);
    fill_(os[a]);
    ci.open[a] = os[a];
  }
#ifdef PECLET_FLOW_MPI
  ci.comm = comm_;
#endif
  const Components pc = findComponents(ci, fill_);
  info_.pieces = pc.count;
  info_.sweeps = pc.sweeps;
  std::vector<int> anchors = detail::gaugePieces(in.pm, pc.id, pidx_);
#ifdef PECLET_FLOW_MPI
  anchors = detail::allgatherv(comm_, anchors, MPI_INT);
#endif
  std::vector<int> pocketOf((std::size_t)pc.count, 0);
  for (const int a : anchors)
    pocketOf[(std::size_t)a] = -1;
  int m = 0;
  for (int& p : pocketOf)
    p = p < 0 ? -1 : m++;
  info_.pockets = m;
  pocketOf_ = Kokkos::View<int*, CCMem>("steady_defl_pocket_of", (long)pocketOf.size());
  Kokkos::deep_copy(pocketOf_,
                    Kokkos::View<const int*, Kokkos::HostSpace>(pocketOf.data(), pocketOf.size()));
  const long np = (long)pidx_.extent(0);
  piece_ = PocketIds("steady_defl_piece", np);
  pocket_ = PocketIds("steady_defl_pocket", np);
  detail::entryPockets(pc.id, pidx_, pocketOf_, piece_, pocket_);
  buildOrder();
  buildCoarse(in, pc);
}

// The entries by pocket, their chunks and the global pocket-cell count.
inline void PocketDeflation::buildOrder() {
  const int m = info_.pockets;
  const long np = (long)pidx_.extent(0);
  order_ = Kokkos::View<long*, CCMem>("steady_defl_order", np);
  off_ = Kokkos::View<long*, CCMem>("steady_defl_off", (long)m + 1);
  detail::pocketOrder(pocket_, m, order_, off_);
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), off_);
  std::vector<long> lo, hi, co(1, 0);
  for (int a = 0; a < m; ++a) {
    for (long j = ho(a); j < ho(a + 1); j += kChunk) {
      lo.push_back(j);
      hi.push_back(std::min(j + kChunk, ho(a + 1)));
    }
    co.push_back((long)lo.size());
  }
  const auto upload = [](const std::vector<long>& h, const char* name) {
    Kokkos::View<long*, CCMem> d(name, (long)h.size());
    Kokkos::deep_copy(d, Kokkos::View<const long*, Kokkos::HostSpace>(h.data(), h.size()));
    return d;
  };
  chunkLo_ = upload(lo, "steady_defl_chunk_lo");
  chunkHi_ = upload(hi, "steady_defl_chunk_hi");
  chunkOff_ = upload(co, "steady_defl_chunk_off");
  chunkSum_ = CCField("steady_defl_chunk_sum", (long)lo.size());
  coarse_ = CCField("steady_defl_coarse", m);
  y1_ = CCField("steady_defl_y1", m);
  y2_ = CCField("steady_defl_y2", m);
  host_.assign((std::size_t)m, 0.0);
  double cells = m > 0 ? (double)ho(m) : 0.0;
  sum(&cells, 1);
  info_.cells = (long)cells;
}

// A_c's faces from every rank, sorted, and the groups' factors.
inline void PocketDeflation::buildCoarse(const DeflationInput& in, const Components& pc) {
  const int m = info_.pockets;
  detail::FaceInput fi{blk_, in.uk, in.open, in.wf, pc.idHalo, pocketOf_, in.w, m};
  std::vector<PocketFace> faces = m > 0 ? detail::localPocketFaces(fi) : std::vector<PocketFace>{};
#ifdef PECLET_FLOW_MPI
  if (comm_ != MPI_COMM_NULL) {
    std::vector<long> key;
    std::vector<int> lohi;
    std::vector<double> w;
    for (const PocketFace& f : faces) {
      key.push_back(f.key);
      lohi.push_back(f.lo);
      lohi.push_back(f.hi);
      w.push_back(f.w);
    }
    key = detail::allgatherv(comm_, key, MPI_LONG);
    lohi = detail::allgatherv(comm_, lohi, MPI_INT);
    w = detail::allgatherv(comm_, w, MPI_DOUBLE);
    faces.resize(key.size());
    for (std::size_t r = 0; r < key.size(); ++r)
      faces[r] = PocketFace{key[r], lohi[2 * r], lohi[2 * r + 1], w[r]};
  }
#endif
  std::sort(faces.begin(), faces.end(), [](const PocketFace& a, const PocketFace& b) {
    return std::tie(a.lo, a.hi, a.key) < std::tie(b.lo, b.hi, b.key);
  });
  faces_ = std::move(faces);
  const CoarseGroups groups(m, faces_);
  info_.groups = groups.count();
  info_.groupMax = groups.largest();
  groups_ = groups.upload();
}

inline std::vector<double> PocketDeflation::coarseMatrix() const {
  const std::size_t m = (std::size_t)info_.pockets;
  std::vector<double> a(m * m, 0.0);
  for (const PocketFace& f : faces_) {  // the order CoarseGroups assembles in
    const std::size_t i = (std::size_t)f.lo;
    a[i * m + i] += f.w;
    if ((std::size_t)f.hi < m) {
      const std::size_t j = (std::size_t)f.hi;
      a[j * m + j] += f.w;
      a[i * m + j] -= f.w;
      a[j * m + i] -= f.w;
    }
  }
  return a;
}

inline void PocketDeflation::sum(double* v, int n) const {
#ifdef PECLET_FLOW_MPI
  if (comm_ != MPI_COMM_NULL)
    MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, MPI_SUM, comm_);
#else
  (void)v;
  (void)n;
#endif
}

// y = A_c^-1 P^T v (every rank): chunk sums in order, pocket sums of the chunks in order, on more
// than one rank the allreduce of the m values, the device group solves. No fence on one rank.
inline void PocketDeflation::coarseSolve(CCConst v, CCField y) {
  const Kokkos::View<const long*, CCMem> order = order_, lo = chunkLo_, hi = chunkHi_,
                                         co = chunkOff_;
  const CCField cs = chunkSum_, c = coarse_;
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_chunks", Kokkos::RangePolicy<CCExec>(0, (long)cs.extent(0)),
      KOKKOS_LAMBDA(long t) {
        double s = 0.0;
        for (long j = lo(t); j < hi(t); ++j)
          s += v(order(j));
        cs(t) = s;
      });
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_restrict", Kokkos::RangePolicy<CCExec>(0, (long)c.extent(0)),
      KOKKOS_LAMBDA(long a) {
        double s = 0.0;
        for (long t = co(a); t < co(a + 1); ++t)
          s += cs(t);
        c(a) = s;
      });
  if (ranks_ > 1)
    reduceCoarse();
  Kokkos::parallel_for("peclet::flow::steady_defl_group_solve",
                       Kokkos::RangePolicy<CCExec>(0, groups_.count()),
                       detail::GroupSolve{groups_, c, y});
  if (const int teamed = (int)groups_.teamed.extent(0); teamed > 0)
    Kokkos::parallel_for("peclet::flow::steady_defl_group_team_solve",
                         Kokkos::TeamPolicy<CCExec>(teamed, Kokkos::AUTO),
                         detail::GroupTeamSolve{groups_, c, y});
}

// The allreduce of the m pocket sums in place, staged through the host (one D2H, one H2D).
inline void PocketDeflation::reduceCoarse() {
  using HostV = Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  const HostV h(host_.data(), host_.size());
  Kokkos::deep_copy(h, coarse_);
  sum(host_.data(), (int)host_.size());
  Kokkos::deep_copy(coarse_, h);
}

// x = P y.
inline void PocketDeflation::prolong(CCConst y, CCField x) {
  const PocketIds pk = pocket_;
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_prolong", Kokkos::RangePolicy<CCExec>(0, (long)x.extent(0)),
      KOKKOS_LAMBDA(long k) { x(k) = pk(k) >= 0 ? y(pk(k)) : 0.0; });
}

// z = x0 + v - P y2.
inline void PocketDeflation::combine(CCConst y2, CCField z) {
  const PocketIds pk = pocket_;
  const CCConst x0 = x0_, v = v_;
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_combine", Kokkos::RangePolicy<CCExec>(0, (long)z.extent(0)),
      KOKKOS_LAMBDA(long k) { z(k) = x0(k) + v(k) - (pk(k) >= 0 ? y2(pk(k)) : 0.0); });
}

inline void PocketDeflation::applyLp(CCConst x, CCField y) {
  detail::padCompact(x, pidx_, pad_);
  fill_(pad_);
  const CCConst f = pad_, w0 = wf_[0], w1 = wf_[1], w2 = wf_[2];
  const EntryIndex pidx = pidx_;
  const long sy = blk_.e.x, sz = (long)blk_.e.x * blk_.e.y;
  const double m0 = w_[0], m1 = w_[1], m2 = w_[2];
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_lp", Kokkos::RangePolicy<CCExec>(0, (long)y.extent(0)),
      KOKKOS_LAMBDA(long k) {
        const long i = pidx(k);
        const double xc = f(i);
        double s = m0 * (w0(i) * (xc - f(i - 1)) + w0(i + 1) * (xc - f(i + 1)));
        s += m1 * (w1(i) * (xc - f(i - sy)) + w1(i + sy) * (xc - f(i + sy)));
        s += m2 * (w2(i) * (xc - f(i - sz)) + w2(i + sz) * (xc - f(i + sz)));
        y(k) = s;
      });
}

inline void PocketDeflation::balance(CCConst q, CCField z, const Vcycle& v) {
  if (info_.pockets == 0) {
    v(q, z);
    return;
  }
  coarseSolve(q, y1_);
  prolong(y1_, x0_);
  applyLp(x0_, t_);
  const CCConst t = t_;
  const CCField r1 = r1_;
  Kokkos::parallel_for(
      "peclet::flow::steady_defl_r1", Kokkos::RangePolicy<CCExec>(0, (long)r1.extent(0)),
      KOKKOS_LAMBDA(long k) { r1(k) = q(k) - t(k); });
  v(r1_, v_);
  applyLp(v_, t_);
  coarseSolve(t_, y2_);
  combine(y2_, z);
}

inline void PocketDeflation::dots(const detail::DotPair& d, double* out) const {
  Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> res(out,
                                                                        (std::size_t)d.value_count);
  Kokkos::parallel_reduce("peclet::flow::steady_defl_dots",
                          Kokkos::RangePolicy<CCExec>(0, (long)d.a0.extent(0)), d, res);
  sum(out, d.value_count);
}

inline int PocketDeflation::solve(CCConst q, CCField x, int k, const Vcycle& v) {
  if (k == 1) {
    balance(q, x, v);
    return 1;
  }
  if (k_[0].extent(0) == 0)
    for (CCField& f : k_)
      f = CCField("steady_defl_fcg", (long)pidx_.extent(0));
  return fcg(q, x, k, v);
}

// Exactly k FCG(1) iterations from x = 0; p^T L_P p <= 0 returns the current x.
inline int PocketDeflation::fcg(CCConst q, CCField x, int k, const Vcycle& v) {
  const CCField r = k_[0], z = k_[1], p = k_[2], ap = k_[3];
  Kokkos::deep_copy(x, 0.0);
  Kokkos::deep_copy(r, q);
  double pap = 0.0;
  for (int it = 0; it < k; ++it) {
    balance(r, z, v);
    double beta = 0.0;
    if (it > 0) {
      double zap = 0.0;
      dots({z, ap, {}, {}, 1}, &zap);
      beta = zap / pap;
      if (!std::isfinite(beta))
        throw std::runtime_error(
            "SteadyStokes: the Schur inner solve (deflated FCG) failed: a "
            "non-finite recurrence scalar (beta)");
    }
    Kokkos::parallel_for(
        "peclet::flow::steady_defl_p", Kokkos::RangePolicy<CCExec>(0, (long)p.extent(0)),
        KOKKOS_LAMBDA(long j) { p(j) = it == 0 ? z(j) : z(j) - beta * p(j); });
    applyLp(p, ap);
    double d[2] = {0.0, 0.0};
    dots({p, r, p, ap, 2}, d);
    pap = d[1];
    if (pap <= 0.0) {
      ++info_.breakdowns;
      return it;
    }
    const double alpha = d[0] / pap;
    if (!std::isfinite(alpha))
      throw std::runtime_error(
          "SteadyStokes: the Schur inner solve (deflated FCG) failed: a "
          "non-finite recurrence scalar (alpha)");
    Kokkos::parallel_for(
        "peclet::flow::steady_defl_update", Kokkos::RangePolicy<CCExec>(0, (long)x.extent(0)),
        KOKKOS_LAMBDA(long j) {
          x(j) += alpha * p(j);
          r(j) -= alpha * ap(j);
        });
  }
  return k;
}

}  // namespace peclet::flow::steady

#endif  // PECLET_FLOW_STEADY_DEFLATION_HPP
