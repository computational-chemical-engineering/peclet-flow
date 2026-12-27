// CycleRecombination alone (doc/velocity_mg_sw_design.md §3.5; gate U3), on a diagonal iteration
// G(x)_i = x*_i + e_i (x_i - x*_i) over 12^3 cells whose plain cycles diverge (e_0 = -3, e_1 =
// -1.5, else 0.3 cos i): the error after each cycle against the reference to the digits given
// there, 1e-11 after 19 +- 1 cycles, |f|_2 never increases. The last check runs the same cycles
// without the recombination: they must diverge.
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <vector>

#include "cycle_recombination.hpp"

namespace {
int failures = 0;
#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "CHECK failed: %s\n  at %s:%d\n", #cond, __FILE__, __LINE__); \
      ++failures;                                                                        \
    }                                                                                    \
  } while (0)

using namespace peclet::flow;
constexpr int G = 2, N = 12, kCells = N * N * N;
const C3 kExt{N + 2 * G, N + 2 * G, N + 2 * G};

long cell(int k) {
  const int x = k % N, y = (k / N) % N, z = k / (N * N);
  return (x + G) + (long)(y + G) * kExt.x + (long)(z + G) * kExt.x * kExt.y;
}

struct Run {
  std::vector<double> error, correction;  // max|G(x) - x*| per cycle, |f|_2 per step
};

Run iterate(int cycles, bool recombine) {
  const std::size_t n = (std::size_t)kExt.x * kExt.y * kExt.z;
  CCField x("x", n);
  auto xh = Kokkos::create_mirror_view(x);
  CycleRecombination rec;
  rec.begin(CCConst(x), kExt, G);
  Run run;
  for (int c = 0; c < cycles; ++c) {
    Kokkos::deep_copy(xh, x);
    double err = 0.0;
    for (int k = 0; k < kCells; ++k) {
      const double e = k == 0 ? -3.0 : k == 1 ? -1.5 : 0.3 * std::cos((double)k);
      const double star = std::sin(k + 1.0);
      double& v = xh(cell(k));
      v = star + e * (v - star);
      err = std::max(err, std::fabs(v - star));
    }
    run.error.push_back(err);
    Kokkos::deep_copy(x, xh);
    if (!recombine)
      continue;
    rec.step(x);
    auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rec.correction());
    double s = 0.0;
    for (int k = 0; k < kCells; ++k)
      s += f(cell(k)) * f(cell(k));
    run.correction.push_back(std::sqrt(s));
  }
  return run;
}
}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    const double want[8] = {2.524, 7.573, 16.05, 1.807, 1.133, 4.982e-2, 8.124e-4, 5.033e-5};
    const Run r = iterate(20, true);
    std::printf("error after cycles 1 to 8:");
    for (int k = 0; k < 8; ++k) {
      std::printf(" %.3e", r.error[k]);
      const double unit = std::pow(10.0, std::floor(std::log10(want[k])) - 3);  // fourth digit
      CHECK(std::fabs(r.error[k] - want[k]) <= 0.5001 * unit);
    }
    int first = 0;  // the first cycle with an error <= 1e-11
    while (first < (int)r.error.size() && r.error[first] > 1e-11)
      ++first;
    ++first;
    std::printf("\n1e-11 after %d cycles\n", first);
    CHECK(first >= 18 && first <= 20);
    for (int k = 1; k < first; ++k)
      CHECK(r.correction[k] <= r.correction[k - 1]);
    const double plain = iterate(12, false).error.back();
    std::printf("plain cycles: %.1e after 12\n", plain);
    CHECK(plain > 4.4e5 && plain < 4.6e5);
  }
  Kokkos::finalize();
  if (failures) {
    std::printf("FAIL (%d)\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
