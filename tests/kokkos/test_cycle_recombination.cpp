// CycleRecombination alone (doc/velocity_mg_sw_design.md §3.5; gate U3), on a diagonal iteration
// G(x)_i = x*_i + e_i (x_i - x*_i) over 12^3 cells whose plain cycles diverge (e_0 = -3, e_1 =
// -1.5, else 0.3 cos i): the error after each cycle against the reference to the digits given
// there, 1e-11 after 19 +- 1 cycles, |f|_2 never increases. The same cycles without the
// recombination must diverge.
//   restart — two cycles that only translate, G(x) = x + c: the correction c does not change,
//   step()
//             reports it and restart() must take the start of the second cycle as its point. The
//             iteration then goes over to the diagonal map (one more restart) and must converge as
//             before. From the solution itself: nothing moves.
//   idle    — arrays lent to begin(), filled with NaN, one too small and one larger than needed:
//             the same errors bit for bit, and the lent ones are really used.
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <vector>

#include "cycle_recombination.hpp"
#include "mac_velocity_mg.hpp"  // maxAbsDiffInner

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

double maxError(CCField x) {
  const auto xh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
  double err = 0.0;
  for (int k = 0; k < kCells; ++k)
    err = std::max(err, std::fabs(xh(cell(k)) - std::sin(k + 1.0)));
  return err;
}

// x = G(x) of the diagonal map, or x += c with an exactly representable c
void cycle(CCField x, bool translate) {
  auto xh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
  for (int k = 0; k < kCells; ++k) {
    const double e = k == 0 ? -3.0 : k == 1 ? -1.5 : 0.3 * std::cos((double)k);
    double& v = xh(cell(k));
    v = translate ? v + 1.0 + 0.25 * (k % 4) : std::sin(k + 1.0) + e * (v - std::sin(k + 1.0));
  }
  Kokkos::deep_copy(x, xh);
}

struct Run {
  std::vector<double> error, correction;  // max|G(x) - x*| per cycle, |f|_2 per step
};

Run iterate(int cycles, bool recombine, const std::vector<CCField>& idle = {}) {
  CCField x("x", (std::size_t)kExt.x * kExt.y * kExt.z);
  CycleRecombination rec;
  rec.begin(CCConst(x), kExt, G, CycleRecombination::nullComm(), idle);
  Run run;
  for (int c = 0; c < cycles; ++c) {
    cycle(x, false);
    run.error.push_back(maxError(x));
    if (!recombine)
      continue;
    rec.step(x);
    auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rec.correction());
    double s = 0.0;
    for (int k = 0; k < kCells; ++k)
      s += f(k) * f(k);  // stored without ghosts
    run.correction.push_back(std::sqrt(s));
  }
  return run;
}

void testIdleArrays(const Run& own) {
  const std::size_t sizes[4] = {kCells, kCells - 1, (N + 2) * (N + 2) * (N + 2), kCells};
  std::vector<CCField> idle;
  for (std::size_t n : sizes) {
    idle.emplace_back("idle", n);
    Kokkos::deep_copy(idle.back(), std::nan(""));
  }
  const Run lent = iterate((int)own.error.size(), true, idle);
  CHECK(lent.error == own.error);
  CHECK(lent.correction == own.correction);
  for (int k = 0; k < 4; ++k) {
    double first = 0.0;
    Kokkos::deep_copy(first, Kokkos::subview(idle[k], 0));
    CHECK(std::isnan(first) == (k == 1));  // the one that is too small is left alone
  }
}

void testRestart() {
  const std::size_t n = (std::size_t)kExt.x * kExt.y * kExt.z;
  CCField x("x", n), before("before", n);
  CycleRecombination rec;
  rec.begin(CCConst(x), kExt, G);
  cycle(x, true);
  CHECK(rec.step(x));
  cycle(x, true);
  Kokkos::deep_copy(before, x);
  CHECK(!rec.step(x));  // <y, y> = 0
  rec.restart(CCConst(x));
  CHECK(maxAbsDiffInner(CCConst(x), CCConst(before), kExt, G) == 0.0);
  cycle(x, false);
  rec.restart(CCConst(x));  // another map: its first correction
  int cycles = 1;
  for (; maxError(x) > 1e-11 && cycles < 40; ++cycles) {
    if (cycles > 1)
      CHECK(rec.step(x));
    cycle(x, false);
  }
  std::printf("restart: 1e-11 after %d cycles of the diagonal map\n", cycles);
  CHECK(cycles <= 21);

  auto h = Kokkos::create_mirror_view(x);
  for (int k = 0; k < kCells; ++k)
    h(cell(k)) = std::sin(k + 1.0);
  Kokkos::deep_copy(x, h);
  Kokkos::deep_copy(before, x);
  rec.begin(CCConst(x), kExt, G);
  for (int k = 0; k < 4; ++k) {
    cycle(x, false);
    CHECK(rec.step(x) == (k == 0));
    if (k > 0)
      rec.restart(CCConst(x));
  }
  CHECK(maxAbsDiffInner(CCConst(x), CCConst(before), kExt, G) == 0.0);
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
    testIdleArrays(r);
    testRestart();
  }
  Kokkos::finalize();
  if (failures) {
    std::printf("FAIL (%d)\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
