/// @file
/// @brief flow — recombination of the cycles of a linear stationary iteration: restarted GCR with
/// the cycle as preconditioner, in the norm of the correction of a cycle.
///
/// Design: doc/velocity_mg_sw_design.md §3.5 (the algorithm) and claim C11 (why it is safe). One
/// cycle is an affine map x -> G(x) with the solution as its only fixed point. The correction
/// f(x) = G(x) - x of the point xb is lowered step by step over the last few cycles; in exact
/// arithmetic |f|_2 cannot grow, so the iteration can stall but not diverge, whatever G is. f is
/// updated, not recomputed, and drifts by rounding: restart() recomputes it. No knowledge of the
/// multigrid: the caller runs the cycles and the stop test.
///
///   begin(x0);
///   loop: x = G(x); stop test on x;              // the result of a solve is the output of a cycle
///         if (no progress || !step(x)) restart(x);
///
/// The class keeps ten values per inner cell. begin() takes arrays that are idle during the solve
/// and allocates only what they do not cover; all ten are indexed over the inner cells alone
/// (Cells), so any array of at least that many values serves, whatever its own ghost width.
///
/// step() costs one reduction of six sums and one elementwise pass over the inner cells; ghosts of
/// x are not written. On several ranks the six sums are added up in ONE message, and every branch
/// follows from them alone: all ranks take the same one, also a rank whose block is all solid.
#ifndef PECLET_FLOW_CYCLE_RECOMBINATION_HPP
#define PECLET_FLOW_CYCLE_RECOMBINATION_HPP

#include <Kokkos_Core.hpp>
#ifdef PECLET_FLOW_MPI
#include <mpi.h>
#endif
#include <type_traits>
#include <vector>

#include "mac_cutcell.hpp"

namespace peclet::flow {

class CycleRecombination {
 public:
  static constexpr int M = 4;  // stored pairs; a full window is emptied, not slid (§7: no bound)
  // Below this fraction of |y|^2 left after the projection, the difference is rounding of the
  // single reduction: start a new window. 1e-10 to 1e-14 give the same cycles.
  static constexpr double kDependent = 1e-12;
#ifdef PECLET_FLOW_MPI
  using Comm = MPI_Comm;
  static MPI_Comm nullComm() { return MPI_COMM_NULL; }
#else
  using Comm = void*;  // non-MPI build: inert
  static void* nullComm() { return nullptr; }
#endif

  // Index of the ten stored arrays (inner cells, no ghosts) and of x, at block cell (lx, ly, lz).
  struct Cells {
    C3 ext, inner;
    int g;
    KOKKOS_INLINE_FUNCTION long x(int lx, int ly, int lz) const {
      return (long)lx + (long)ly * ext.x + (long)lz * (long)ext.x * ext.y;
    }
    KOKKOS_INLINE_FUNCTION long stored(int lx, int ly, int lz) const {
      return (long)(lx - g) + (long)(ly - g) * inner.x + (long)(lz - g) * (long)inner.x * inner.y;
    }
    std::size_t count() const { return (std::size_t)inner.x * inner.y * inner.z; }
  };

  // A new solve from x0 on a block of extent `ext` with ghost width `g`. `comm`: the ranks that
  // hold the blocks of x; null = this block is all of it. `idle`: arrays that nobody reads or
  // writes until release() or the next begin(); their contents are lost.
  void begin(CCConst x0, C3 ext, int g, Comm comm = nullComm(),
             const std::vector<CCField>& idle = {}) {
    cells_ = Cells{ext, C3{ext.x - 2 * g, ext.y - 2 * g, ext.z - 2 * g}, g};
    lo_ = C3{g, g, g};
    hi_ = C3{ext.x - g, ext.y - g, ext.z - g};
    comm_ = comm;
    stored_ = 0;
    first_ = true;
    assignArrays(idle);
    setPoint(x0);
  }

  // Lets go of the arrays, except those allocated here.
  void release() {
    xb_ = f_ = CCField();
    for (int j = 0; j < M; ++j)
      p_[j] = y_[j] = CCField();
  }

  // x = the output of the cycle that started from the x of the previous step (or from x0) -> the
  // start of the next cycle. False when the correction did not change over the step: nothing is
  // done then, and the caller has to restart.
  bool step(CCField x) {
    if (first_) {  // xb = x0: x is xb + f already
      first_ = false;
      setCorrection(x, /*advance=*/false);
      return true;
    }
    Sums q;
    withPairs(stored_, [&](auto m) { sums<m()>(x, q); });
    sumOverRanks(q);
    if (q.yy == 0.0)
      return false;
    double left = q.yy, coef[M] = {};
    for (int j = 0; j < stored_; ++j) {
      coef[j] = q.a[j] / norm2_[j];
      left -= q.a[j] * coef[j];  // not a^2 / c: the square underflows first
    }
    if (left < kDependent * q.yy) {
      stored_ = 0;
      left = q.yy;
    }
    const double alpha = q.fy / left;
    const int used = stored_, slot = stored_ == M ? 0 : stored_;
    withPairs(used, [&](auto m) { update<m()>(x, coef, alpha, slot); });
    norm2_[slot] = left;
    stored_ = slot + 1;
    return true;
  }

  // Forgets the pairs and recomputes the correction from the cycle just run, x = G(xb + f): xb
  // becomes the start of that cycle, as after the first one. x is not changed; no extra cycle.
  void restart(CCConst x) {
    setCorrection(x, /*advance=*/!first_);
    first_ = false;
    stored_ = 0;
  }

  CCConst correction() const { return f_; }  // f at the present point, indexed by Cells::stored

  // The six sums of one step, reduced as one value.
  struct Sums {
    double a[M];                           // <y, y_j>
    double yy, fy;                         // <y, y>, <f, y>
    KOKKOS_FUNCTION Sums() : Sums(0.0) {}  // not explicit: Kokkos' CUDA reduction writes T v = {}
    KOKKOS_FUNCTION explicit Sums(double v) : a{v, v, v, v}, yy(v), fy(v) {}
    KOKKOS_FUNCTION Sums& operator+=(const Sums& o) {
      for (int j = 0; j < M; ++j)
        a[j] += o.a[j];
      yy += o.yy;
      fy += o.fy;
      return *this;
    }
    KOKKOS_FUNCTION friend Sums operator+(Sums l, const Sums& r) { return l += r; }
  };

  // public: device lambdas
  // xb = x0
  void setPoint(CCConst x0) {
    CCField xb = xb_;
    const Cells cells = cells_;
    ccFor3(
        "peclet::flow::recomb_begin", lo_, hi_, KOKKOS_LAMBDA(int lx, int ly, int lz) {
          xb(cells.stored(lx, ly, lz)) = x0(cells.x(lx, ly, lz));
        });
  }

  // xb += f if `advance`; f = x - xb
  void setCorrection(CCConst x, bool advance) {
    CCField f = f_, xb = xb_;
    const Cells cells = cells_;
    ccFor3(
        "peclet::flow::recomb_restart", lo_, hi_, KOKKOS_LAMBDA(int lx, int ly, int lz) {
          const long i = cells.stored(lx, ly, lz), ix = cells.x(lx, ly, lz);
          if (advance)
            xb(i) += f(i);
          f(i) = x(ix) - xb(i);
        });
  }

  // y = f - (x - (xb + f)), the change of the correction over the step p = f, against the first m
  // stored y_j.
  template <int m>
  void sums(CCConst x, Sums& q) {
    const CCConst xb = xb_, f = f_, y0 = y_[0], y1 = y_[1], y2 = y_[2], y3 = y_[3];
    const Cells cells = cells_;
    ccReduce3Lanes(
        "peclet::flow::recomb_sums", lo_, hi_,
        KOKKOS_LAMBDA(int lx, int ly, int lz, Sums& s) {
          const long i = cells.stored(lx, ly, lz), ix = cells.x(lx, ly, lz);
          const double y = f(i) - (x(ix) - (xb(i) + f(i)));
          if (m > 0)
            s.a[0] += y * y0(i);
          if (m > 1)
            s.a[1] += y * y1(i);
          if (m > 2)
            s.a[2] += y * y2(i);
          if (m > 3)
            s.a[3] += y * y3(i);
          s.yy += y * y;
          s.fy += f(i) * y;
        },
        q);
  }

  // p = f - sum c_j p_j, y -= sum c_j y_j (first m pairs), stored in `slot`; xb += alpha p,
  // f -= alpha y, x = xb + f. All stored values of a cell are read before the slot is written.
  template <int m>
  void update(CCField x, const double (&c)[M], double alpha, int slot) {
    const CCConst p0 = p_[0], p1 = p_[1], p2 = p_[2], p3 = p_[3];
    const CCConst y0 = y_[0], y1 = y_[1], y2 = y_[2], y3 = y_[3];
    CCField xb = xb_, f = f_, pOut = p_[slot], yOut = y_[slot];
    const Cells cells = cells_;
    const double c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
    ccFor3(
        "peclet::flow::recomb_update", lo_, hi_, KOKKOS_LAMBDA(int lx, int ly, int lz) {
          const long i = cells.stored(lx, ly, lz), ix = cells.x(lx, ly, lz);
          double p = f(i), y = f(i) - (x(ix) - (xb(i) + f(i)));
          if (m > 0) {
            p -= c0 * p0(i);
            y -= c0 * y0(i);
          }
          if (m > 1) {
            p -= c1 * p1(i);
            y -= c1 * y1(i);
          }
          if (m > 2) {
            p -= c2 * p2(i);
            y -= c2 * y2(i);
          }
          if (m > 3) {
            p -= c3 * p3(i);
            y -= c3 * y3(i);
          }
          pOut(i) = p;
          yOut(i) = y;
          xb(i) += alpha * p;
          f(i) -= alpha * y;
          x(ix) = xb(i) + f(i);
        });
  }

 private:
  // run(std::integral_constant<int, m>) for the m pairs in the window: the kernels are compiled
  // per m.
  template <class Run>
  static void withPairs(int m, Run&& run) {
    if (m == 0)
      run(std::integral_constant<int, 0>{});
    else if (m == 1)
      run(std::integral_constant<int, 1>{});
    else if (m == 2)
      run(std::integral_constant<int, 2>{});
    else if (m == 3)
      run(std::integral_constant<int, 3>{});
    else
      run(std::integral_constant<int, M>{});
  }

  // The idle arrays that are large enough first, then arrays of this object.
  void assignArrays(const std::vector<CCField>& idle) {
    std::vector<CCField> use;
    for (const CCField& a : idle)
      if (a.extent(0) >= cells_.count() && (int)use.size() < kArrays)
        use.push_back(a);
    own_.resize(kArrays - use.size());
    for (CCField& a : own_) {
      if (a.extent(0) < cells_.count())
        a = CCField("recomb", cells_.count());
      use.push_back(a);
    }
    xb_ = use[0];
    f_ = use[1];
    for (int j = 0; j < M; ++j) {
      p_[j] = use[2 + j];
      y_[j] = use[2 + M + j];
    }
  }

  void sumOverRanks([[maybe_unused]] Sums& q) const {
#ifdef PECLET_FLOW_MPI
    if (comm_ == MPI_COMM_NULL)
      return;
    double v[M + 2];
    for (int j = 0; j < M; ++j)
      v[j] = q.a[j];
    v[M] = q.yy;
    v[M + 1] = q.fy;
    MPI_Allreduce(MPI_IN_PLACE, v, M + 2, MPI_DOUBLE, MPI_SUM, comm_);
    for (int j = 0; j < M; ++j)
      q.a[j] = v[j];
    q.yy = v[M];
    q.fy = v[M + 1];
#endif
  }

  static constexpr int kArrays = 2 + 2 * M;
  CCField xb_, f_, p_[M], y_[M];  // the point, its correction, the pairs
  std::vector<CCField> own_;      // those of them that are allocated here
  double norm2_[M] = {};          // <y_j, y_j>
  int stored_ = 0;                // pairs in the window
  bool first_ = true;
  Comm comm_ = nullComm();
  C3 lo_{0, 0, 0}, hi_{0, 0, 0};
  Cells cells_{{0, 0, 0}, {0, 0, 0}, 0};
};

}  // namespace peclet::flow

#endif  // PECLET_FLOW_CYCLE_RECOMBINATION_HPP
