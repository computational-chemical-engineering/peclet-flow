/// @file
/// @brief flow — restarted flexible GMRES (FGMRES(m), Saad 1993) on Kokkos vectors: right
/// preconditioned, classical Gram–Schmidt applied twice (CGS2), Givens rotations on the host
/// (study A7, route C, Amendment T.3).
///
/// Generic: free of flow types. The operator, the preconditioner, the global sum and the
/// true-residual acceptance test are the caller's (Ops). Every reduction is a fixed launch of one
/// array reduction (no floating atomics) followed by Ops::sum, so a rerun at a fixed rank count and
/// backend is bitwise. Per iteration: one operator apply, one preconditioner apply and two fused
/// multi-dot reductions (the second carries the norm: ||w''||^2 = ||w'||^2 - ||h2||^2, exact for
/// orthonormal V; recomputed directly when that difference cancels).
///
/// The stop: the Arnoldi residual estimate reaching `target` ends a cycle, and so do the
/// restart length, a breakdown and the iteration cap. At the end of every cycle the solution is
/// updated and the TRUE residual r = b - A x is formed (one apply) and handed to Ops::accept, which
/// alone decides convergence; otherwise the next cycle restarts from r.
#ifndef PECLET_FLOW_FGMRES_HPP
#define PECLET_FLOW_FGMRES_HPP

#include <cmath>
#include <functional>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace peclet::flow::krylov {

constexpr int kMaxRestart = 63;  // the coefficient packets below are passed by value

struct FgmresParams {
  int restart = 40;         // m, the Krylov dimension of one cycle (<= kMaxRestart)
  int maxIterations = 400;  // total over all cycles
  double target = 0.0;      // the Arnoldi estimate that ends a cycle (absolute)
};

struct FgmresResult {
  bool converged = false;
  int iterations = 0;            // operator applies inside the Arnoldi cycles
  int restarts = 0;              // cycles started after the first
  bool breakdown = false;        // a cycle ended on a vanishing Krylov direction
  std::vector<double> estimate;  // the Arnoldi residual estimate after every iteration
  std::vector<double> trueNorm;  // ||r||_2 of the true residual at the end of every cycle
};

template <class Exec, class Mem>
class Fgmres {
 public:
  using Vec = Kokkos::View<double*, Mem>;
  using Basis = Kokkos::View<double**, Kokkos::LayoutLeft, Mem>;

  struct Ops {
    std::function<void(const Vec& x, const Vec& y)> apply;    // y = A x
    std::function<void(const Vec& v, const Vec& z)> precond;  // z = M^-1 v
    std::function<void(double* v, int n)> sum;                // in-place global sum (MPI)
    std::function<bool(const Vec& r)> accept;                 // the true-residual test
  };

  // n: this rank's vector length; restart: m. Allocates the 2m + 1 basis columns and two work
  // vectors once.
  Fgmres(long n, int restart);
  int restartLength() const { return m_; }

  // Solves A x = b from the zero initial guess (x is overwritten).
  FgmresResult solve(const Ops& ops, const Vec& b, const Vec& x, const FgmresParams& p);

  struct Coeffs {
    double c[kMaxRestart + 1];
  };

  // (public for nvcc extended lambdas) y += sum_{j<k} c_j B(:, j)  (B = V or Z).
  void combine(const Vec& y, const Basis& B, int k, const Coeffs& c) const;
  // out[j] = <B(:, j), w> for j < k, out[k] = <w, w> when withNorm; then the global sum.
  void multiDot(const Basis& B, int k, const Vec& w, bool withNorm, double* out) const;
  // V(:, j) = scale * src.
  void copyColumn(int j, const Vec& src, double scale);

 private:
  double& H(int i, int j) { return H_[(std::size_t)j * (m_ + 1) + i]; }
  // One Arnoldi step on column j: Z_j = M^-1 V_j, w = A Z_j, CGS2 into H(:, j); returns ||w||.
  double arnoldi(int j);
  // The Givens rotations on column j; returns the new residual estimate |g_{j+1}|.
  double rotate(int j);
  // y = H(0:k, 0:k)^-1 g(0:k).
  void backSolve(int k, std::vector<double>& y);
  int cycle(int budget, double target, FgmresResult& res, std::vector<double>& y);

  const Ops* ops_ = nullptr;  // the solve in progress
  long n_;
  int m_;
  Basis V_, Z_;
  Vec w_, r_;
  std::vector<double> H_;  // (m + 1) x m, column-major, the rotated Hessenberg matrix
  std::vector<double> cs_, sn_, g_;
};

namespace detail {

// The fused multi-dot: k column dots against w, plus <w, w> when `norm`.
template <class Mem>
struct MultiDot {
  using value_type = double[];
  using size_type = int;
  Kokkos::View<const double**, Kokkos::LayoutLeft, Mem> B;
  Kokkos::View<const double*, Mem> w;
  int k;
  bool norm;
  int value_count;

  KOKKOS_INLINE_FUNCTION void operator()(long i, value_type acc) const {
    const double wi = w(i);
    for (int j = 0; j < k; ++j)
      acc[j] += B(i, j) * wi;
    if (norm)
      acc[k] += wi * wi;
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

template <class Exec, class Mem>
Fgmres<Exec, Mem>::Fgmres(long n, int restart) : n_(n), m_(restart) {
  if (restart < 1 || restart > kMaxRestart)
    throw std::invalid_argument("Fgmres: restart must be in [1, " + std::to_string(kMaxRestart) +
                                "]");
  V_ = Basis(Kokkos::view_alloc(Kokkos::WithoutInitializing, "fgmres_V"), n, m_ + 1);
  Z_ = Basis(Kokkos::view_alloc(Kokkos::WithoutInitializing, "fgmres_Z"), n, m_);
  w_ = Vec(Kokkos::view_alloc(Kokkos::WithoutInitializing, "fgmres_w"), n);
  r_ = Vec(Kokkos::view_alloc(Kokkos::WithoutInitializing, "fgmres_r"), n);
  H_.assign((std::size_t)(m_ + 1) * m_, 0.0);
  cs_.assign((std::size_t)m_, 0.0);
  sn_.assign((std::size_t)m_, 0.0);
  g_.assign((std::size_t)m_ + 1, 0.0);
}

template <class Exec, class Mem>
void Fgmres<Exec, Mem>::multiDot(const Basis& B, int k, const Vec& w, bool withNorm,
                                 double* out) const {
  const int count = k + (withNorm ? 1 : 0);
  detail::MultiDot<Mem> f{B, w, k, withNorm, count};
  Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> res(out, (std::size_t)count);
  Kokkos::parallel_reduce("peclet::flow::fgmres_multidot", Kokkos::RangePolicy<Exec>(0, n_), f,
                          res);
  ops_->sum(out, count);
}

template <class Exec, class Mem>
void Fgmres<Exec, Mem>::combine(const Vec& y, const Basis& B, int k, const Coeffs& c) const {
  Kokkos::parallel_for(
      "peclet::flow::fgmres_combine", Kokkos::RangePolicy<Exec>(0, n_), KOKKOS_LAMBDA(long i) {
        double s = 0.0;
        for (int j = 0; j < k; ++j)
          s += c.c[j] * B(i, j);
        y(i) += s;
      });
}

template <class Exec, class Mem>
void Fgmres<Exec, Mem>::copyColumn(int j, const Vec& src, double scale) {
  const Basis V = V_;
  Kokkos::parallel_for(
      "peclet::flow::fgmres_column", Kokkos::RangePolicy<Exec>(0, n_),
      KOKKOS_LAMBDA(long i) { V(i, j) = scale * src(i); });
}

template <class Exec, class Mem>
double Fgmres<Exec, Mem>::arnoldi(int j) {
  const auto vj = Kokkos::subview(V_, Kokkos::ALL, j);
  const auto zj = Kokkos::subview(Z_, Kokkos::ALL, j);
  ops_->precond(Vec(vj), Vec(zj));
  ops_->apply(Vec(zj), w_);
  // CGS2: h1 = V^T w, w -= V h1; h2 = V^T w (+ ||w||^2), w -= V h2.
  double h1[kMaxRestart + 2], h2[kMaxRestart + 2];
  multiDot(V_, j + 1, w_, false, h1);
  Coeffs c1{}, c2{};
  for (int i = 0; i <= j; ++i)
    c1.c[i] = -h1[i];
  combine(w_, V_, j + 1, c1);
  multiDot(V_, j + 1, w_, true, h2);
  double hh = 0.0;
  for (int i = 0; i <= j; ++i) {
    c2.c[i] = -h2[i];
    hh += h2[i] * h2[i];
    H(i, j) = h1[i] + h2[i];
  }
  combine(w_, V_, j + 1, c2);
  double nn = h2[j + 1] - hh;
  if (!(nn > 1e-8 * h2[j + 1]))  // cancellation: measure the norm directly
    multiDot(V_, 0, w_, true, &nn);
  const double hn = std::sqrt(std::max(nn, 0.0));
  H(j + 1, j) = hn;
  return hn;
}

template <class Exec, class Mem>
double Fgmres<Exec, Mem>::rotate(int j) {
  const std::size_t J = (std::size_t)j;
  for (int i = 0; i < j; ++i) {
    const std::size_t I = (std::size_t)i;
    const double a = H(i, j), b = H(i + 1, j);
    H(i, j) = cs_[I] * a + sn_[I] * b;
    H(i + 1, j) = -sn_[I] * a + cs_[I] * b;
  }
  const double a = H(j, j), b = H(j + 1, j), d = std::hypot(a, b);
  cs_[J] = d > 0.0 ? a / d : 1.0;
  sn_[J] = d > 0.0 ? b / d : 0.0;
  H(j, j) = d;
  H(j + 1, j) = 0.0;
  g_[J + 1] = -sn_[J] * g_[J];
  g_[J] = cs_[J] * g_[J];
  return std::abs(g_[J + 1]);
}

template <class Exec, class Mem>
void Fgmres<Exec, Mem>::backSolve(int k, std::vector<double>& y) {
  y.assign((std::size_t)k, 0.0);
  for (int i = k - 1; i >= 0; --i) {
    double s = g_[(std::size_t)i];
    for (int l = i + 1; l < k; ++l)
      s -= H(i, l) * y[(std::size_t)l];
    y[(std::size_t)i] = H(i, i) != 0.0 ? s / H(i, i) : 0.0;
  }
}

// One Arnoldi cycle from V(:, 0) = r_ / ||r_|| (g_[0] = ||r_||); returns the columns built and
// leaves the least-squares coefficients in y.
template <class Exec, class Mem>
int Fgmres<Exec, Mem>::cycle(int budget, double target, FgmresResult& res,
                             std::vector<double>& y) {
  int k = 0;
  for (int j = 0; j < m_ && j < budget; ++j) {
    const double hn = arnoldi(j);
    ++res.iterations;
    k = j + 1;
    const double est = rotate(j);
    res.estimate.push_back(est);
    const bool broke = !(hn > 0.0) || !std::isfinite(hn);
    res.breakdown = res.breakdown || broke;
    if (est <= target || broke)
      break;
    copyColumn(j + 1, w_, 1.0 / hn);
  }
  backSolve(k, y);
  return k;
}

template <class Exec, class Mem>
FgmresResult Fgmres<Exec, Mem>::solve(const Ops& ops, const Vec& b, const Vec& x,
                                      const FgmresParams& p) {
  if (p.restart != m_)
    throw std::invalid_argument("Fgmres::solve: the restart length is fixed at construction");
  ops_ = &ops;
  FgmresResult res;
  Kokkos::deep_copy(Exec(), x, 0.0);
  Kokkos::deep_copy(Exec(), r_, b);
  std::vector<double> y;
  for (;;) {
    double beta2 = 0.0;
    multiDot(V_, 0, r_, true, &beta2);
    const double beta = std::sqrt(beta2);
    res.trueNorm.push_back(beta);
    res.converged = ops.accept(r_);
    const int budget = p.maxIterations - res.iterations;
    if (res.converged || budget <= 0 || !(beta > 0.0) || !std::isfinite(beta))
      break;
    if (!res.estimate.empty())
      ++res.restarts;
    std::fill(g_.begin(), g_.end(), 0.0);
    g_[0] = beta;
    copyColumn(0, r_, 1.0 / beta);
    const int k = cycle(budget, p.target, res, y);
    Coeffs c{};
    for (int j = 0; j < k; ++j)
      c.c[j] = y[(std::size_t)j];
    combine(x, Z_, k, c);
    ops.apply(x, r_);  // the true residual r = b - A x
    const Vec r = r_;
    Kokkos::parallel_for(
        "peclet::flow::fgmres_residual", Kokkos::RangePolicy<Exec>(0, n_),
        KOKKOS_LAMBDA(long i) { r(i) = b(i) - r(i); });
  }
  ops_ = nullptr;
  return res;
}

}  // namespace peclet::flow::krylov

#endif  // PECLET_FLOW_FGMRES_HPP
