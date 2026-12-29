// The cut-cell coarse operator of VelocityMG (doc/velocity_mg_sw_design.md §3.1, §3.2; WO-1).
//
//   rows (U1)     — buildCutCellRows against level 0's own closure (buildIbmOverlay<0> +
//                   ibmModifyStencil) divided by the row factor D, on > 1e4 random rows: slivers
//                   down to a crossing fraction below the 1e-4 clamp, walls on both sides, points
//                   exactly on a wall, a different coefficient per axis. The difference is taken
//                   relative to the diagonal of the row, because ibmModifyStencil forms an
//                   off-diagonal as b + b (D - 1): divided by D = 1e-8 that carries 1e-8 b, which
//                   is round-off of the diagonal 2 b / D. Off-diagonals are <= 0; the row sums are
//                   idiag plus, per axis, 0, 2 b / (th (1 + th)) or 2 b / (th- th+).
//   general row   — cutCellAxisClosure on unequal off-diagonals: the closed row, applied to a
//                   parabola that vanishes at the wall, equals the open row.
//   distance (U2) — the coarse distance of a plane is the plane at the mean position of the
//                   children, for each component and the coarsening factors (2,2,2), (4,4,4) and
//                   (2,2,1); the ghosts are the periodic images.
//   walls (§3.4)  — two domain walls and no solid. Normal component: the coarse rows are exact for
//                   the parabola that vanishes on both walls, also on an axis that is not coarsened
//                   (first point on the wall: pinned). Tangential component: the diagonal has + b
//                   beside a wall.
//   depth         — a cycle on the first n levels of a deeper table is bitwise the cycle of a
//                   table of n levels.
//   warm start    — recombined cycles on two levels from 1.01 times the solution, one sphere of
//   solid
//                   fraction 0.01 at 64^3, mu dt/(rho h^2) = 1e4: the solve must restart its
//                   recombination and reach 1e-10. Ended at the first 4 cycles without a new
//                   minimum, it stays above.
//   stall         — an exit above the tolerance (given up after the restart; the round-off floor)
//   is
//                   in lastStallResidual, an exit within it or out of cycles is not.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <random>

#include "mac_velocity_mg.hpp"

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
constexpr int G = VelocityMG::G;

template <class V>
auto host(const V& f) {
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f);
}

struct Rows {
  FPV a[7];  // AC, AW, AE, AS, AN, AB, AT
  explicit Rows(std::size_t n) {
    for (FPV& v : a)
      v = FPV("row", n);
  }
};

void testRows() {
  const int N = 24;
  const C3 e{N + 2 * G, N + 2 * G, N + 2 * G};
  const std::size_t n = (std::size_t)e.x * e.y * e.z;
  const double b[3] = {0.7, 1.3, 2.9}, idiag = 1e-2;
  std::mt19937_64 gen(7);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  CCField s("s", n);
  auto hs = Kokkos::create_mirror_view(s);
  for (std::size_t i = 0; i < n; ++i) {
    const double kind = u01(gen), size = u01(gen) < 0.3 ? std::pow(10.0, -9.0 * u01(gen)) : 1.0;
    hs(i) = kind < 0.02 ? 0.0 : (kind < 0.65 ? 1.0 : -1.0) * size * (0.01 + u01(gen));
  }
  Kokkos::deep_copy(s, hs);

  Rows sw(n), ref(n);
  CCField pin("pin", n), scale("scale", n), inhom("inhom", n), solid("solid", n);
  buildCutCellRows(CutCellRows{sw.a[0], sw.a[1], sw.a[2], sw.a[3], sw.a[4], sw.a[5], sw.a[6], pin},
                   CCConst(s), e, G, HelmholtzRow{b[0], b[1], b[2], idiag});

  Kokkos::deep_copy(scale, 1.0);
  ibmBuildDiffusion(ref.a[0], ref.a[1], ref.a[2], ref.a[3], ref.a[4], ref.a[5], ref.a[6], e.x, e.y,
                    e.z, b[0], b[1], b[2], idiag);
  IbmOverlay ov = ibmMakeOverlay(n);
  Kokkos::View<int*, CCMem> idMap("id", n);
  Kokkos::View<int, CCMem> counter("count");
  const Off3 none{0.0f, 0.0f, 0.0f};
  const int cut = buildIbmOverlay<0>(CCConst(s), e, G, none, 0, ov, idMap, counter);
  ibmModifyStencil(ref.a[0], ref.a[1], ref.a[2], ref.a[3], ref.a[4], ref.a[5], ref.a[6], inhom,
                   scale, ov, cut, mreal(0));
  ibmSolidMask(solid, CCConst(s), e, none);

  const auto hp = host(pin), hD = host(scale), hsol = host(solid);
  decltype(host(sw.a[0])) hw[7], hr[7];
  for (int k = 0; k < 7; ++k) {
    hw[k] = host(sw.a[k]);
    hr[k] = host(ref.a[k]);
  }
  const long st[3] = {1, e.x, (long)e.x * e.y};
  double diff = 0.0, diffEntry = 0.0, sumErr = 0.0, minD = 1.0;
  long rows = 0, slivers = 0, both = 0, positive = 0, badPin = 0, badIdentity = 0;
  auto theta = [](double c, double o) { return std::clamp(c / (c - o), 1e-4, 1.0); };
  for (int z = G; z < e.z - G; ++z)
    for (int y = G; y < e.y - G; ++y)
      for (int x = G; x < e.x - G; ++x) {
        const long i = x * st[0] + y * st[1] + z * st[2];
        ++rows;
        badPin += hp(i) != hsol(i) || (hp(i) == 1.0) != (hs(i) <= 0.0);
        if (hs(i) <= 0.0) {
          badIdentity += hw[0](i) != 1.0;
          for (int k = 1; k < 7; ++k)
            badIdentity += hw[k](i) != 0.0;
          continue;
        }
        const double D = hD(i), diag = hw[0](i);
        minD = std::min(minD, D);
        double sum = 0.0, expected = idiag;
        for (int k = 0; k < 7; ++k) {
          const double want = (double)hr[k](i) / D, got = hw[k](i);
          diff = std::max(diff, std::fabs(got - want) / diag);
          if (D > 1e-3 && want != 0.0)
            diffEntry = std::max(diffEntry, std::fabs(got - want) / std::fabs(want));
          positive += k > 0 && got > 0.0;
          sum += got;
        }
        for (int a = 0; a < 3; ++a) {
          const double sm = hs(i - st[a]), sp = hs(i + st[a]);
          const double tm = theta(hs(i), sm), tp = theta(hs(i), sp);
          if (sm < 0.0 && sp < 0.0) {
            expected += 2.0 * b[a] / (tm * tp);
            ++both;
          } else if (sm < 0.0 || sp < 0.0) {
            const double t = sm < 0.0 ? tm : tp;
            expected += 2.0 * b[a] / (t * (1.0 + t));
            slivers += t == 1e-4;
          }
        }
        sumErr = std::max(sumErr, std::fabs(sum - expected) / diag);
      }
  std::printf(
      "rows: %ld (%d cut, %ld axes cut on both sides, %ld at the clamp, min D %.1e); max "
      "difference / diagonal %.2e, max relative entry difference where D > 1e-3 %.2e, row sums "
      "%.2e\n",
      rows, cut, both, slivers, minD, diff, diffEntry, sumErr);
  const double tol = sizeof(MReal) == 8 ? 1e-12 : 1e-6;
  CHECK(rows >= 10000);
  CHECK(cut > 1000 && both > 100 && slivers > 100);
  CHECK(badPin == 0);
  CHECK(badIdentity == 0);
  CHECK(diff <= tol);
  CHECK(diffEntry <= tol);
  CHECK(sumErr <= tol);
  CHECK(positive == 0);
}

// The closure replaces the value at the solid neighbour by the parabola through the wall and the
// remaining points, so on such a parabola the closed and the open row agree.
void testGeneralRow() {
  std::mt19937_64 gen(11);
  std::uniform_real_distribution<double> u(0.05, 1.0);
  double worst = 0.0;
  for (int it = 0; it < 1000; ++it) {
    const double om = -u(gen), op = -u(gen), t = u(gen), t2 = u(gen), c = u(gen), d = u(gen);
    for (int side = 0; side < 3; ++side) {  // 0: plus side solid, 1: minus side, 2: both
      auto v = [&](double x) {
        return side == 0   ? (t - x) * (c + d * x)
               : side == 1 ? (t + x) * (c - d * x)
                           : c * (t - x) * (t2 + x);
      };
      const double s = 1.0, sp = side == 1 ? 1.0 : 1.0 - 1.0 / t;
      const double sm = side == 0 ? 1.0 : 1.0 - 1.0 / (side == 1 ? t : t2);
      double ac = 3.0;
      AxisOffDiagonals w{om, op};
      cutCellAxisClosure(s, sm, sp, ac, w);
      const double open = 3.0 * v(0) + om * v(-1) + op * v(1);
      const double closed = ac * v(0) + w.minus * v(-1) + w.plus * v(1);
      worst = std::max(worst, std::fabs(closed - open) / (std::fabs(ac * v(0)) + 1.0));
    }
  }
  std::printf("general row: max difference on parabolas %.2e\n", worst);
  CHECK(worst <= 1e-12);
}

void testDistance() {
  struct Case {
    int n[3], level, cfac[3];
  };
  const Case cases[] = {
      {{16, 24, 32}, 1, {2, 2, 2}}, {{16, 24, 32}, 2, {4, 4, 4}}, {{16, 24, 5}, 1, {2, 2, 1}}};
  const double p[4] = {0.37, -0.61, 0.83, -3.1};
  double worst = 0.0, ghost = 0.0;
  for (const Case& cs : cases) {
    VelocityMG mg;
    mg.init(cs.n[0], cs.n[1], cs.n[2], cs.level + 1);
    const C3 e0 = mg.level(0).ext;
    CCField sdf("sdf", mg.level(0).n);
    auto h = Kokkos::create_mirror_view(sdf);
    for (int z = 0; z < e0.z; ++z)
      for (int y = 0; y < e0.y; ++y)
        for (int x = 0; x < e0.x; ++x)
          h(x + (long)y * e0.x + (long)z * e0.x * e0.y) = p[0] * x + p[1] * y + p[2] * z + p[3];
    Kokkos::deep_copy(sdf, h);
    const auto& lv = mg.level(cs.level);
    CHECK(lv.cfac.x == cs.cfac[0] && lv.cfac.y == cs.cfac[1] && lv.cfac.z == cs.cfac[2]);
    for (int comp = 0; comp < 3; ++comp) {
      const Off3 off{comp == 0 ? -0.5f : 0.0f, comp == 1 ? -0.5f : 0.0f, comp == 2 ? -0.5f : 0.0f};
      mg.setCoarseDistance(comp, CCConst(sdf), off);
      const auto s = host(mg.level(cs.level).sd[comp]);
      const C3 e = lv.ext, in = lv.inner;
      auto at = [&](int x, int y, int z) { return s(x + (long)y * e.x + (long)z * e.x * e.y); };
      auto wrap = [](int i, int m) { return G + ((i - G) % m + m) % m; };
      for (int z = 0; z < e.z; ++z)
        for (int y = 0; y < e.y; ++y)
          for (int x = 0; x < e.x; ++x) {
            const int I[3] = {x, y, z}, m[3] = {in.x, in.y, in.z};
            const int w[3] = {wrap(x, m[0]), wrap(y, m[1]), wrap(z, m[2])};
            if (I[0] != w[0] || I[1] != w[1] || I[2] != w[2]) {
              ghost = std::max(ghost, std::fabs(at(x, y, z) - at(w[0], w[1], w[2])));
              continue;
            }
            double want = p[3];  // the mean over the children of the plane at their points
            for (int a = 0; a < 3; ++a) {
              double mean = 0.0;
              for (int k = 0; k < cs.cfac[a]; ++k)
                mean += G + cs.cfac[a] * (I[a] - G) + k + (a == comp ? -0.5 : 0.0);
              want += p[a] * mean / cs.cfac[a];
            }
            worst = std::max(worst, std::fabs(at(x, y, z) - want));
          }
    }
  }
  std::printf("distance: max difference from the plane %.2e, ghosts %.2e\n", worst, ghost);
  CHECK(worst <= 1e-13);
  CHECK(ghost == 0.0);
}

// Largest error of the coarse rows of `mg` along `axis`, on one line of cells, for u = X (n - X).
double parabolaError(VelocityMG& mg, int level, int axis, int n, double idiag) {
  const auto& lv = mg.level(level);
  const auto AC = host(lv.AC), lo = host(axis == 0 ? lv.AW : lv.AB),
             hi = host(axis == 0 ? lv.AE : lv.AT);
  const auto pin = host(lv.pin);
  const int cfac[3] = {lv.cfac.x, lv.cfac.y, lv.cfac.z}, m = cfac[axis];
  const long st[3] = {1, lv.ext.x, (long)lv.ext.x * lv.ext.y};
  double across = 0.0;  // the diagonal's part of the two other axes
  for (int a = 0; a < 3; ++a)
    across += a == axis ? 0.0 : 2.0 / (cfac[a] * cfac[a]);
  auto u = [&](int k) {
    const double X = m * k + 0.5 * (m - 1);
    return X > 0.0 && X < n ? X * (n - X) : 0.0;
  };
  double worst = 0.0;
  for (int k = 0; k < n / m; ++k) {
    const long i = (G + k) * st[axis] + (G + 1) * (st[(axis + 1) % 3] + st[(axis + 2) % 3]);
    const bool held = m == 1 && k == 0;
    CHECK((pin(i) > 0.5) == held);
    if (!held)
      worst = std::max(worst, std::fabs((AC(i) - idiag - across) * u(k) + lo(i) * u(k - 1) +
                                        hi(i) * u(k + 1) - 2.0));
  }
  return worst;
}

void testWalls() {
  const double idiag = 0.25, tol = sizeof(MReal) == 8 ? 1e-12 : 1e-4;
  double worst = 0.0;
  for (int axis : {0, 2}) {
    VelocityMG mg;
    mg.init(16, 16, axis == 0 ? 16 : 5, 3);  // an axis of 5 cells is not coarsened
    int bc[6] = {0, 0, 0, 0, 0, 0};
    bc[2 * axis] = bc[2 * axis + 1] = 1;
    mg.setBC(bc);
    CCField far("far", mg.level(0).n), none("none", mg.level(0).n);
    Kokkos::deep_copy(far, 100.0);
    for (int comp : {axis, 1}) {
      const Off3 off{comp == 0 ? -0.5f : 0.0f, comp == 1 ? -0.5f : 0.0f, comp == 2 ? -0.5f : 0.0f};
      mg.setCoarseDistance(comp, CCConst(far), off);
      mg.setCutCell(comp, CCConst(none), CCConst(none), 1.0, idiag);
      for (int L = 1; L < mg.nLevels(); ++L) {
        if (comp == axis) {
          worst = std::max(worst, parabolaError(mg, L, axis, axis == 0 ? 16 : 5, idiag));
          continue;
        }
        const auto& lv = mg.level(L);
        const auto AC = host(lv.AC);
        const long st = axis == 0 ? 1 : (long)lv.ext.x * lv.ext.y;
        const long i = G * (1 + lv.ext.x + (long)lv.ext.x * lv.ext.y);
        const int m = axis == 0 ? lv.cfac.x : lv.cfac.z;
        CHECK(std::fabs(AC(i) - AC(i + st) - 1.0 / (m * m)) <= tol);
      }
    }
  }
  std::printf("walls: max error for the parabola %.2e\n", worst);
  CHECK(worst <= tol);
}

void testDepth() {
  const int N = 32;
  VelocityMG deep, flat;
  deep.init(N, N, N, 5);
  flat.init(N, N, N, 3);
  CHECK(deep.activeLevels() == 5);
  deep.setActiveLevels(3);
  const C3 e = deep.level(0).ext;
  const std::size_t n = deep.level(0).n;
  CCField sdf("sdf", n), solid("solid", n), clean("clean", n), b("b", n);
  auto h = Kokkos::create_mirror_view(sdf);
  auto wrapped = [N](int i) { return (i - G + N) % N + 0.5 - 0.5 * N; };
  for (int z = 0; z < e.z; ++z)
    for (int y = 0; y < e.y; ++y)
      for (int x = 0; x < e.x; ++x)
        h(x + (long)y * e.x + (long)z * e.x * e.y) =
            std::hypot(wrapped(x), wrapped(y), wrapped(z)) - 0.37 * N;
  Kokkos::deep_copy(sdf, h);
  const Off3 off{-0.5f, 0.0f, 0.0f};
  const double beta = 100.0;
  ibmSolidMask(solid, CCConst(sdf), e, off);
  ibmCleanFluidMask(clean, CCConst(sdf), e, off);
  Rows row(n);
  ibmBuildDiffusion(row.a[0], row.a[1], row.a[2], row.a[3], row.a[4], row.a[5], row.a[6], e.x, e.y,
                    e.z, beta, 1.0);
  Kokkos::deep_copy(b, 1.0);
  mulMask(b, CCConst(clean));
  CCField x[2] = {CCField("x0", n), CCField("x1", n)};
  VelocityMG* mgs[2] = {&deep, &flat};
  for (int k = 0; k < 2; ++k) {
    mgs[k]->setFineStencil(row.a[0], row.a[1], row.a[2], row.a[3], row.a[4], row.a[5], row.a[6]);
    mgs[k]->setCoarseDistance(0, CCConst(sdf), off);
    mgs[k]->setCutCell(0, CCConst(solid), CCConst(clean), beta, 1.0);
    mgs[k]->solve(CCConst(b), x[k], 3, 2, 2, 8);
  }
  const double diff = maxAbsDiffInner(CCConst(x[0]), CCConst(x[1]), e, G);
  std::printf("depth: max|x| %.3e, difference %.1e\n", maxAbsInner(CCConst(x[0]), e, G), diff);
  CHECK(diff == 0.0);
  CHECK(maxAbsInner(CCConst(x[0]), e, G) > 0.0);
}

void testWarmStart() {
  const int N = 64;
  const double beta = 1e4, radius = std::cbrt(3.0 * 0.01 / (4.0 * M_PI)) * N;
  VelocityMG mg;
  mg.init(N, N, N, 5, {4, 1});
  const C3 e = mg.level(0).ext;
  const std::size_t n = mg.level(0).n;
  CCField sdf("sdf", n), solid("solid", n), clean("clean", n), scale("scale", n), inhom("inhom", n);
  auto h = Kokkos::create_mirror_view(sdf);
  auto wrapped = [N](int i) { return (i - G + N) % N + 0.5 - 0.5 * N; };
  for (int z = 0; z < e.z; ++z)
    for (int y = 0; y < e.y; ++y)
      for (int x = 0; x < e.x; ++x)
        h(x + (long)y * e.x + (long)z * e.x * e.y) =
            std::sqrt(wrapped(x) * wrapped(x) + wrapped(y) * wrapped(y) + wrapped(z) * wrapped(z)) -
            radius;
  Kokkos::deep_copy(sdf, h);
  const Off3 off{-0.5f, 0.0f, 0.0f};
  ibmSolidMask(solid, CCConst(sdf), e, off);
  ibmCleanFluidMask(clean, CCConst(sdf), e, off);
  Kokkos::deep_copy(scale, 1.0);
  Rows row(n);
  ibmBuildDiffusion(row.a[0], row.a[1], row.a[2], row.a[3], row.a[4], row.a[5], row.a[6], e.x, e.y,
                    e.z, 1.0, 1.0 / beta);
  IbmOverlay ov = ibmMakeOverlay(n);
  Kokkos::View<int*, CCMem> idMap("id", n);
  Kokkos::View<int, CCMem> counter("count");
  const int cut = buildIbmOverlay<0>(CCConst(sdf), e, G, off, 0, ov, idMap, counter);
  ibmModifyStencil(row.a[0], row.a[1], row.a[2], row.a[3], row.a[4], row.a[5], row.a[6], inhom,
                   scale, ov, cut, mreal(0));
  CCField b("b", n), x("x", n);  // unit force: b = the row factor in the fluid
  thresholdMask(b, CCConst(solid), 0.5);
  mulMask(b, CCConst(scale));
  mg.setFineStencil(row.a[0], row.a[1], row.a[2], row.a[3], row.a[4], row.a[5], row.a[6]);
  mg.setCoarseDistance(0, CCConst(sdf), off);
  mg.setCutCell(0, CCConst(solid), CCConst(clean), 1.0, 1.0 / beta);
  mg.recombineCycles(true);
  mg.solve(CCConst(b), x, 60, 2, 2, 8, 0.0, VelocityMG::nullComm(), 1e-13);
  std::printf("warm start: solution to %.1e", mg.lastResidualRatio());
  CHECK(mg.lastResidualRatio() <= 1e-11);
  auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
  for (std::size_t i = 0; i < n; ++i)
    hx(i) *= 1.01;
  Kokkos::deep_copy(x, hx);
  mg.setActiveLevels(2);
  mg.setCutCell(0, CCConst(solid), CCConst(clean), 1.0, 1.0 / beta);
  mg.recombineCycles(true);
  const int cycles = mg.solve(CCConst(b), x, 120, 2, 2, 8, 0.0, VelocityMG::nullComm(), 1e-10);
  std::printf("; from 1.01 x* on 2 levels %d cycles to %.1e\n", cycles, mg.lastResidualRatio());
  CHECK(mg.lastResidualRatio() <= 1e-10);
  CHECK(mg.lastStallResidual() < 0.0);
  // The exits above the tolerance: given up after the restart, and the round-off floor of 1e-14.
  Kokkos::deep_copy(x, 0.0);
  const int given = mg.solve(CCConst(b), x, 400, 2, 2, 8, 0.0, VelocityMG::nullComm(), 1e-15);
  std::printf("stall: given up after %d cycles at %.1e, reported %.1e", given,
              mg.lastResidualRatio(), mg.lastStallResidual());
  CHECK(given < 400 && mg.lastResidualRatio() > 1e-14 && mg.lastStallResidual() > 0.0);
  // A genuine failure: coarse rows 1000 times too small, so every coarse correction is 1000 times
  // too large and the combination of a few cycles cannot make up for it.
  mg.setCutCell(0, CCConst(solid), CCConst(clean), 1e-3, 1e-3 / beta);
  mg.recombineCycles(true);
  Kokkos::deep_copy(x, 0.0);
  const int bad = mg.solve(CCConst(b), x, 400, 2, 2, 8, 0.0, VelocityMG::nullComm(), 1e-10);
  std::printf("; bad coarse rows: %d cycles, %.1e, reported %.1e", bad, mg.lastResidualRatio(),
              mg.lastStallResidual());
  CHECK(bad < 400 && mg.lastResidualRatio() > 1.0 && mg.lastStallResidual() > 0.0);
  Kokkos::deep_copy(x, 0.0);
  const int capped = mg.solve(CCConst(b), x, 2, 2, 2, 8, 0.0, VelocityMG::nullComm(), 1e-15);
  CHECK(capped == 2 && mg.lastStallResidual() < 0.0);  // out of cycles is not a stall
}

// Round-off floor: a residual of 1e-14 or less ends the solve; above the tolerance it is reported.
void testFloor() {
  const int N = 16;
  VelocityMG mg;
  mg.init(N, N, N, 3, {4, 1});
  const C3 e = mg.level(0).ext;
  const std::size_t n = mg.level(0).n;
  CCField sdf("sdf", n), solid("solid", n), clean("clean", n), b("b", n), x("x", n);
  Kokkos::deep_copy(sdf, 100.0);
  Kokkos::deep_copy(clean, 1.0);
  auto h = Kokkos::create_mirror_view(b);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (std::size_t i = 0; i < n; ++i)
    h(i) = uniform(rng);
  Kokkos::deep_copy(b, h);
  Rows row(n);
  ibmBuildDiffusion(row.a[0], row.a[1], row.a[2], row.a[3], row.a[4], row.a[5], row.a[6], e.x, e.y,
                    e.z, 0.1, 1.0);
  mg.setFineStencil(row.a[0], row.a[1], row.a[2], row.a[3], row.a[4], row.a[5], row.a[6]);
  mg.setCoarseDistance(0, CCConst(sdf), Off3{-0.5f, 0.0f, 0.0f});
  mg.setCutCell(0, CCConst(solid), CCConst(clean), 0.1, 1.0);
  mg.recombineCycles(true);
  const int cycles = mg.solve(CCConst(b), x, 100, 2, 2, 8, 0.0, VelocityMG::nullComm(), 1e-18);
  std::printf("; floor after %d cycles at %.1e, reported %.1e\n", cycles, mg.lastResidualRatio(),
              mg.lastStallResidual());
  CHECK(cycles < 100 && mg.lastResidualRatio() <= 1e-14 && mg.lastStallResidual() > 0.0);
}
}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    testRows();
    testGeneralRow();
    testDistance();
    testWalls();
    testDepth();
    testWarmStart();
    testFloor();
  }
  Kokkos::finalize();
  if (failures) {
    std::printf("FAIL (%d)\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
