// VoF Part III rung W0 (WO-W0) — the per-bubble BLOCK container, single rank.
//
//   P  plan self-check      : the gather/scatter pieces PARTITION a block's box (every cell exactly
//                             once, from exactly one owner) for periodic, walled and seam-crossing
//                             boxes -- the property that makes arrival order irrelevant.
//   G1 one bubble, bitwise  : the V1 LeVeque scene (32^3, T = 3 reversal) with one sphere carried
//                             as a block: the UNION field equals the global-field WyAdvector result
//                             BIT FOR BIT at every step.
//   G2 two bubbles          : two spheres pushed together by a prescribed solenoidal
//   (discrete-curl)
//                             field: the two markers OVERLAP in space, each keeps its own volume,
//                             the reversal recovers two intact bubbles -- while the single-field
//                             control merges them irreversibly. The raison d'etre gate.
//   G3 re-centring          : a sphere translated 20 cells; the moving block is bitwise equal to a
//                             block large enough never to move, and its volume is exact.
//   W  marker at a wall     : a sphere cut by the no-slip wall y = 0 (colour in the wall-adjacent
//                             layer) in a solenoidal field with v = 0 ON the wall face and v != 0
//                             one face in: the block conserves its volume to round-off and equals
//                             the global field. The LOW wall face is the advector's global index
//                             -1 (high-face convention), outside the domain; a zero-gradient clamp
//                             of the block's face velocity there put the first interior face's
//                             velocity on the wall (bubble column 2026-09-25, 1e-5 of a marker per
//                             step). Fails with that clamp restored.
//   D1 seeded debris        : doc/vof_overlap_design.md gate G1(ii) -- two R = 5 markers 16 cells
//                             apart plus three cells of B's colour painted into A's interface
//                             band, through a real Solver with the block CSF: one step removes
//                             the speck, returns its volume to B exactly and leaves A alone. (The
//                             speck is more than two cells from any other B colour, so it gets NO
//                             curvature estimate at all; the clip's G1(i) gate is gate K of
//                             test_vof_blocks_overlap, with a speck at B's own fringe.)
//   M  momentum refused    : enable_vof_momentum and the block container are refused together,
//                             in BOTH call orders, with the message naming the cause (the
//                             momentum rides the structured colour's fluxes and step() then skips
//                             the slot that advects the markers).
//   N  axis-sum limit       : S > 1/2 (every face under the cap 0.25) is refused with the same
//                             message on the batched and the per-block path, nothing moved.
//
// Everything is compared against a plain `WyAdvector` on the whole grid seeded with the SAME exact
// `sphereCellFraction` and driven by the SAME face field, so "bitwise" is a real statement about
// the container and not about the scene.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "flow_ibm.hpp"
#include "vof/block_container.hpp"
#include "vof/block_exchange.hpp"
#include "vof_advect_scenes.hpp"

using peclet::flow::I3;
using peclet::flow::L3;
using peclet::flow::SExec;
using peclet::flow::SField;
using peclet::flow::vof::VofBlockExchange;
using peclet::flow::vof::VofBlockSet;
using peclet::flow::vof::VofBox;
using peclet::flow::vof::VofPiece;
using peclet::flow::vof::WyAdvector;

namespace {

int failures = 0;
#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "CHECK failed: %s\n  at %s:%d\n", #cond, __FILE__, __LINE__); \
      ++failures;                                                                        \
    }                                                                                    \
  } while (0)

constexpr int G = 3;

/// A whole-grid patch: the "rank-local" face velocity + union colour of the serial case.
struct Patch {
  WyAdvector adv;
  vofscene::Block blk;
  int n = 0;
  double h = 1.0;
  void init(int nx, double hh) {
    n = nx;
    h = hh;
    adv.init(nx, nx, nx, hh, G);
    blk = vofscene::blockOf(adv, I3{0, 0, 0});
  }
};

std::shared_ptr<VofBlockExchange> serialExchange(VofBlockSet& set, Patch& p) {
  auto ex = std::make_shared<VofBlockExchange>();
  std::vector<VofBox> rb(1);
  rb[0].lo[0] = rb[0].lo[1] = rb[0].lo[2] = 0;
  rb[0].hi[0] = rb[0].hi[1] = rb[0].hi[2] = p.n;
  ex->init(I3{p.n, p.n, p.n}, set.periodic(), rb, 0);
  VofBlockExchange::Patch pp;
  pp.e = p.adv.extent();
  pp.n = p.adv.inner();
  pp.o = I3{0, 0, 0};
  pp.g = G;
  ex->setPatch(pp, p.adv.faceU(), p.adv.faceV(), p.adv.faceW());
  set.setExchange(ex);
  return ex;
}

/// Seed a reference (global-field) advector with the SAME sphere fraction the block set uses.
void refSphere(WyAdvector& a, vofscene::Block b, double h, double cx, double cy, double cz,
               double r) {
  vofscene::initSphere(a.colour(), b, h, cx, cy, cz, r);
}

/// Bitwise comparison over a global index box (default: the whole grid).
long bitwiseDiffBox(SField a, SField b, I3 e, int n, int g, const int lo[3], const int hi[3],
                    double* worst, double* worstMag) {
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
  long d = 0;
  double w = 0.0, wm = 0.0;
  for (int z = 0; z < n; ++z)
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        if (x < lo[0] || x >= hi[0] || y < lo[1] || y >= hi[1] || z < lo[2] || z >= hi[2])
          continue;
        const double va = ha(L3(x + g, y + g, z + g, e)), vb = hb(L3(x + g, y + g, z + g, e));
        if (std::memcmp(&va, &vb, sizeof(double)) != 0) {
          ++d;
          w = std::fmax(w, std::fabs(va - vb));
          wm = std::fmax(wm, std::fmax(std::fabs(va), std::fabs(vb)));
        }
      }
  if (worst)
    *worst = w;
  if (worstMag)
    *worstMag = wm;
  return d;
}

/// The block's own colour on its inner box, lifted onto a whole-grid host array (NaN elsewhere).
std::vector<double> blockOnGrid(const peclet::flow::vof::VofBlock& b, int gn) {
  std::vector<double> v(static_cast<std::size_t>(gn) * gn * gn,
                        std::numeric_limits<double>::quiet_NaN());
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b.advector().colour());
  const I3 be = b.advector().extent();
  const int g = b.advector().ghost();
  for (int z = 0; z < b.box.n(2); ++z)
    for (int y = 0; y < b.box.n(1); ++y)
      for (int x = 0; x < b.box.n(0); ++x) {
        const int gx = ((b.box.lo[0] + x) % gn + gn) % gn;
        const int gy = ((b.box.lo[1] + y) % gn + gn) % gn;
        const int gz = ((b.box.lo[2] + z) % gn + gn) % gn;
        v[static_cast<std::size_t>(gx) + static_cast<std::size_t>(gy) * gn +
          static_cast<std::size_t>(gz) * gn * gn] = hb(L3(x + g, y + g, z + g, be));
      }
  return v;
}

std::vector<double> fieldOnGrid(SField f, I3 e, int gn, int g) {
  std::vector<double> v(static_cast<std::size_t>(gn) * gn * gn, 0.0);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f);
  for (int z = 0; z < gn; ++z)
    for (int y = 0; y < gn; ++y)
      for (int x = 0; x < gn; ++x)
        v[static_cast<std::size_t>(x) + static_cast<std::size_t>(y) * gn +
          static_cast<std::size_t>(z) * gn * gn] = h(L3(x + g, y + g, z + g, e));
  return v;
}

/// bitwise differences between two whole-grid arrays, skipping cells where either is NaN
long gridDiff(const std::vector<double>& a, const std::vector<double>& b, double* worst) {
  long d = 0;
  double w = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) || std::isnan(b[i]))
      continue;
    if (std::memcmp(&a[i], &b[i], sizeof(double)) != 0) {
      ++d;
      w = std::fmax(w, std::fabs(a[i] - b[i]));
    }
  }
  if (worst)
    *worst = w;
  return d;
}

long bitwiseDiff(SField a, SField b, I3 e, int n, int g, double* worst) {
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
  long d = 0;
  double w = 0.0;
  for (int z = 0; z < n; ++z)
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const double va = ha(L3(x + g, y + g, z + g, e)), vb = hb(L3(x + g, y + g, z + g, e));
        if (std::memcmp(&va, &vb, sizeof(double)) != 0) {
          ++d;
          w = std::fmax(w, std::fabs(va - vb));
        }
      }
  if (worst)
    *worst = w;
  return d;
}

double sumInner(SField f, I3 e, int n, int g) {
  double s = 0.0;
  Kokkos::parallel_reduce(
      "sumInner",
      peclet::flow::MDRange3<SExec>(SExec(), {g, g, g}, {g + n, g + n, g + n}),
      KOKKOS_LAMBDA(int x, int y, int z, double& a) { a += f(L3(x, y, z, e)); }, s);
  Kokkos::fence();
  return s;
}

// ======================================================================== P: the plan partitions
void gatePlan() {
  std::printf("\n=== P  the gather/scatter plan partitions the block box exactly once\n");
  const int gn = 32;
  const I3 gs{gn, gn, gn};
  // three rank boxes that tile the grid (a 2x2x1 ORB plus a slab), so overlaps are non-trivial
  std::vector<VofBox> rb(4);
  const int cuts[4][6] = {{0, 0, 0, 16, 16, 32},
                          {16, 0, 0, 32, 16, 32},
                          {0, 16, 0, 16, 32, 32},
                          {16, 16, 0, 32, 32, 32}};
  for (int r = 0; r < 4; ++r)
    for (int d = 0; d < 3; ++d) {
      rb[r].lo[d] = cuts[r][d];
      rb[r].hi[d] = cuts[r][3 + d];
    }
  struct Case {
    VofBox box;
    std::array<bool, 3> per;
    const char* what;
    long expect;
    int outside = 0;  // the face-velocity gather's reach beyond a non-periodic domain face
  };
  std::vector<Case> cases = {
      {VofBox{{4, 4, 4}, {20, 20, 20}}, {true, true, true}, "interior, periodic", 16L * 16 * 16},
      {VofBox{{-3, 4, 4}, {13, 20, 20}}, {true, true, true}, "crosses the -x seam", 16L * 16 * 16},
      {VofBox{{28, 4, 4}, {44, 20, 20}}, {true, true, true}, "crosses the +x seam", 16L * 16 * 16},
      // a walled axis: the part outside the domain has no owner and is the block's own clamp fill
      {VofBox{{-3, 4, 4}, {13, 20, 20}},
       {false, true, true},
       "walled -x, hangs out",
       13L * 16 * 16},
      // the face-velocity gather reads the out-of-domain part from the boundary rank's patch ghosts
      {VofBox{{-3, 4, 4}, {13, 20, 20}},
       {false, true, true},
       "walled -x, face gather",
       16L * 16 * 16,
       3},
      {VofBox{{-3, -3, 4}, {35, 13, 20}},
       {false, false, true},
       "walled x+y corners, face gather",
       38L * 16 * 16,
       3},
      {VofBox{{-2, -2, -2}, {34, 34, 34}},
       {true, true, true},
       "spans the whole grid (clamped)",
       32L * 32 * 32},
  };
  for (auto& c : cases) {
    // an extended box may hang `outside` cells beyond a walled face; only the inner box is clamped
    const VofBox box = c.outside ? c.box : peclet::flow::vof::vofClampBox(c.box, gs, c.per);
    std::vector<VofPiece> pieces;
    peclet::flow::vof::vofBuildPieces(box, gs, c.per, rb, pieces, c.outside);
    // mark every block-local cell each piece writes; assert each is written at most once
    std::vector<int> hits(static_cast<std::size_t>(box.cells()), 0);
    long total = 0;
    bool oob = false;
    for (const auto& p : pieces) {
      total += p.cells();
      for (int z = 0; z < p.g.n(2); ++z)
        for (int y = 0; y < p.g.n(1); ++y)
          for (int x = 0; x < p.g.n(0); ++x) {
            const int lx = p.loc[0] + x, ly = p.loc[1] + y, lz = p.loc[2] + z;
            if (lx < 0 || ly < 0 || lz < 0 || lx >= box.n(0) || ly >= box.n(1) || lz >= box.n(2)) {
              oob = true;
              continue;
            }
            ++hits[static_cast<std::size_t>(lx) + static_cast<std::size_t>(ly) * box.n(0) +
                   static_cast<std::size_t>(lz) * box.n(0) * box.n(1)];
          }
    }
    long once = 0, twice = 0;
    for (int v : hits) {
      if (v == 1)
        ++once;
      else if (v > 1)
        ++twice;
    }
    std::printf("  %-32s pieces %2zu  cells %7ld  written-once %7ld  multiply-written %ld\n",
                c.what, pieces.size(), total, once, twice);
    CHECK(!oob);
    CHECK(twice == 0);
    CHECK(once == c.expect);
    CHECK(total == c.expect);
  }
}

// ======================================================================== G1: one bubble, bitwise
//
// Run the SAME scene with two block sets that differ only in `bubbleEps`, the threshold that
// defines the bubble extent (and hence the box):
//   eps = 0      the box contains the ENTIRE support of the colour, wisps included -> nothing is
//                ever dropped and the block is bitwise the global field for all 768 steps. This is
//                the gate the work order asks for, and it also measures what the wisp WAKE costs:
//                the box grows to cover everywhere the interface has been.
//   eps = 1e-12  the production default: the box tracks the BUBBLE, the round-off wake outside it
//                is dropped, and the block then differs from the global field by exactly that
//                residue (reported).
void gateOneBubble() {
  std::printf("\n=== G1 one bubble as a block == the global field, BITWISE (LeVeque, T = 3)\n");
  const int gn = 32;
  const double h = 1.0 / gn, T = 3.0;
  const long steps = 768;  // the V1 gate-D schedule at 32^3 (CFL 0.25)
  const double dt = T / steps;
  const double cx = 0.35, cy = 0.35, cz = 0.35, r = 0.15;

  Patch patch;   // supplies the face velocity; also carries the eps = 0 union
  Patch patch2;  // carries the eps = 1e-12 union
  patch.init(gn, h);
  patch2.init(gn, h);
  WyAdvector ref;
  ref.init(gn, gn, gn, h, G);
  const vofscene::Block rblk = vofscene::blockOf(ref, I3{0, 0, 0});
  const I3 e = ref.extent();
  ref.exchange = [e](SField f) { vofscene::periodicFill(f, e, G, true, true, true); };
  refSphere(ref, rblk, h, cx, cy, cz, r);
  ref.syncGhosts();

  VofBlockSet exact, prod;
  exact.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, h);
  prod.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, h);
  exact.bubbleEps = 0.0;
  serialExchange(exact, patch);
  serialExchange(prod, patch2);
  exact.seedSphere(cx, cy, cz, r);
  prod.seedSphere(cx, cy, cz, r);
  exact.scatter(patch.adv.colour());
  prod.scatter(patch2.adv.colour());

  double worst = 0.0;
  const long d0 = bitwiseDiff(patch.adv.colour(), ref.colour(), e, gn, G, &worst);
  std::printf("  seed: bitwise diffs union vs global field %ld\n", d0);
  CHECK(d0 == 0);

  const double v0 = sumInner(ref.colour(), e, gn, G);
  long nRecentre = 0, nRecentreP = 0, maxCells = 0, maxCellsP = 0;
  long firstBad0 = -1;
  double afterWorst = 0.0;
  long unionDiffs = 0, unionOther = 0;
  double unionWorst = 0.0, prodWorst = 0.0;
  long prodFirst = -1;
  for (long s = 0; s < steps; ++s) {
    const double phase = std::cos(M_PI * (s + 0.5) * dt / T);
    vofscene::fillLeVeque(patch.adv, patch.blk, h, phase);
    // The block GATHERS its ghost face velocity from the owner of the WRAPPED global cell, so the
    // reference must consume the wrapped value too. Evaluating the analytic potential at the
    // out-of-domain index instead agrees only to round-off (sin^2(-pi h) against sin^2(pi(1-h)))
    // and that 1e-19 alone breaks a bitwise gate -- a property of the scene, not of the container.
    vofscene::periodicFill(patch.adv.faceU(), e, G, true, true, true);
    vofscene::periodicFill(patch.adv.faceV(), e, G, true, true, true);
    vofscene::periodicFill(patch.adv.faceW(), e, G, true, true, true);
    Kokkos::deep_copy(ref.faceU(), patch.adv.faceU());
    Kokkos::deep_copy(ref.faceV(), patch.adv.faceV());
    Kokkos::deep_copy(ref.faceW(), patch.adv.faceW());
    Kokkos::deep_copy(patch2.adv.faceU(), patch.adv.faceU());
    Kokkos::deep_copy(patch2.adv.faceV(), patch.adv.faceV());
    Kokkos::deep_copy(patch2.adv.faceW(), patch.adv.faceW());
    ref.advect(dt, s);
    exact.advect(dt, patch.adv.colour());
    prod.advect(dt, patch2.adv.colour());
    nRecentre += exact.blocks()[0].stats().recentred ? 1 : 0;
    nRecentreP += prod.blocks()[0].stats().recentred ? 1 : 0;
    maxCells = std::max(maxCells, exact.blocks()[0].stats().cells);
    maxCellsP = std::max(maxCellsP, prod.blocks()[0].stats().cells);

    const std::vector<double> gr = fieldOnGrid(ref.colour(), e, gn, G);
    // THE gate: the block's own colour == the global field's, bit for bit, over the block's box
    const std::vector<double> ge = blockOnGrid(exact.blocks()[0], gn);
    const long dBox = gridDiff(ge, gr, &worst);
    // The block is bitwise the global field until the Weymouth-Yue round-off RESIDUE — which the
    // sweeps leave in every cell they touch, down to +-1e-300 and to signed zeros — leaves the
    // block's support. That residue is part of the global field's state and is deliberately NOT
    // part of the block's: the block's ghost policy says "outside my box it is pure gas", which is
    // the marker model (the alternative, ghosting from the UNION, would reproduce the global field
    // bit for bit and let a neighbouring marker's colour flux in, i.e. coalesce). So record the
    // BITWISE HORIZON and bound what happens after it, rather than asserting bitwise forever.
    if (dBox != 0 && firstBad0 < 0)
      firstBad0 = s;
    afterWorst = std::fmax(afterWorst, worst);
    // the production default: the same comparison, now with the wake dropped
    double wp = 0.0;
    const long dp = gridDiff(blockOnGrid(prod.blocks()[0], gn), gr, &wp);
    if (dp != 0 && prodFirst < 0)
      prodFirst = s;
    prodWorst = std::fmax(prodWorst, wp);
    // The UNION is a different object: `C = max_blocks C_block` from an empty union, so it CLIPS
    // the NEGATIVE Weymouth-Yue round-off residue to an exact 0. Every union/reference difference
    // must be exactly that, and nothing else.
    const std::vector<double> gu = fieldOnGrid(patch.adv.colour(), e, gn, G);
    double wu = 0.0;
    const long dUni = gridDiff(gu, gr, &wu);
    long other = 0;
    for (std::size_t i = 0; i < gu.size(); ++i)
      if (std::memcmp(&gu[i], &gr[i], sizeof(double)) != 0 && !(gr[i] < 0.0 && gu[i] == 0.0))
        ++other;
    unionDiffs = std::max(unionDiffs, dUni);
    unionWorst = std::fmax(unionWorst, wu);
    unionOther = std::max(unionOther, other);
  }
  const double v1 = sumInner(patch.adv.colour(), e, gn, G);
  const double v2 = sumInner(patch2.adv.colour(), e, gn, G);
  const double vr = sumInner(ref.colour(), e, gn, G);
  const auto& st = exact.blocks()[0].stats();
  const auto& sp = prod.blocks()[0].stats();
  std::printf("  eps = 0     : bitwise horizon %ld steps; after it max|d| %.3e over %ld steps\n",
              firstBad0 < 0 ? steps : firstBad0, afterWorst, steps);
  std::printf(
      "                %ld re-centrings, largest box %ld cells (%.1f%% of the grid) -- the WAKE\n",
      nRecentre, maxCells, 100.0 * maxCells / (gn * gn * gn));
  std::printf(
      "  eps = 1e-12 : bitwise horizon %ld steps; max|d| over the run %.3e, colour dropped %.3e\n",
      prodFirst < 0 ? steps : prodFirst, prodWorst, sp.discarded);
  std::printf("                %ld re-centrings, largest box %ld cells (%.1f%% of the grid)\n",
              nRecentreP, maxCellsP, 100.0 * maxCellsP / (gn * gn * gn));
  std::printf(
      "  union vs the global field: worst-case %ld cells differ (max|d| %.3e); of those %ld\n"
      "                are NOT the UNPACK_MAX clip of a negative WY residue\n",
      unionDiffs, unionWorst, unionOther);
  std::printf("  volume: union(eps=0) %.17g  union(prod) %.17g  global %.17g  drift %.3e / %.3e\n",
              v1, v2, vr, std::fabs(v1 - v0) / v0, std::fabs(v2 - v0) / v0);
  std::printf("  block stats: V %.6f  centroid (%.4f, %.4f, %.4f)  moments (%.3e, %.3e, %.3e)\n",
              st.volume, st.centroid[0], st.centroid[1], st.centroid[2], st.moment[0], st.moment[1],
              st.moment[2]);
  CHECK(firstBad0 != 0);      // the first step is bitwise by construction
  CHECK(afterWorst < 1e-15);  // and never more than the WY round-off residue after
  CHECK(nRecentre > 0);
  CHECK(nRecentreP > 0);
  CHECK(unionOther == 0);
  // Round-off bound, not structural (Decision Desk vof-blocks-prodworst, 2026-11-16): the eps =
  // 1e-12 drift depends on which glibc libm variant (FMA or not) evaluates acos/cos/cbrt in the
  // PLIC inversion, picked by CPU: 4.3e-19 with FMA, 7.4e-15 under
  // GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA, 7.9e-15 on the ubuntu-26.04 CI runner. A real container
  // defect shows at the eps scale (1e-12) or above.
  CHECK(prodWorst < 1e-13);
  CHECK(std::fabs(sp.discarded) < 1e-15);
  CHECK(std::fabs(v1 - v0) / v0 < 1e-13);
  CHECK(std::fabs(v2 - v0) / v0 < 1e-13);
}

// ======================================================================== G2: two bubbles
/// A 2-D cellular stream function, sampled as the DISCRETE curl on z-edges so the discrete face
/// divergence telescopes to round-off (the same construction `fillLeVeque` uses):
///     psi(x, y) = -(A / 2pi) sin(2pi x) sin(2pi y) * phase
/// Along y = 1/2 the motion is purely in x with u = A sin(2pi x) phase, i.e. x = 1/2 attracts:
/// two bubbles placed either side of it are pushed together and, when `phase` reverses, apart.
///
/// `x0` shifts the attracting plane onto a cell CENTRE. On a cell FACE the two markers can never
/// share a cell — each stays on its own side of the face and the overlap the gate is looking for is
/// structurally impossible. (Measured: with the plane at x = 1/2 on a 48^3 grid, i.e. exactly a
/// face, the two bubbles flatten against it and `max cells with BOTH markers liquid` is 0.)
KOKKOS_INLINE_FUNCTION double cellPsi(double x, double y, double A, double phase, double x0) {
  const double PI = 3.14159265358979323846;
  return -(A / (2.0 * PI)) * Kokkos::sin(2.0 * PI * (x - x0)) * Kokkos::sin(2.0 * PI * y) * phase;
}
void fillCellular(WyAdvector& a, vofscene::Block b, double h, double A, double phase,
                  double x0 = 0.0) {
  SField u = a.faceU(), v = a.faceV(), w = a.faceW();
  const double invh = 1.0 / h;
  vofscene::forEachExtended(
      b, KOKKOS_LAMBDA(long i, int gx, int gy, int) {
        const double xn = gx * h, yn = gy * h;
        const double xp = (gx + 1) * h, yp = (gy + 1) * h;
        u(i) = (cellPsi(xp, yp, A, phase, x0) - cellPsi(xp, yn, A, phase, x0)) * invh;
        v(i) = -(cellPsi(xp, yp, A, phase, x0) - cellPsi(xn, yp, A, phase, x0)) * invh;
        w(i) = 0.0;
      });
}

void gateTwoBubbles() {
  std::printf(
      "\n=== G2 two bubbles: overlap without coalescence, and the reversal recovers both\n");
  const int gn = 48;
  const double h = 1.0 / gn;
  const double A = 1.0, T = 0.9;
  const long steps = 216;
  const double dt = T / steps;
  // u ~ +A sin(2pi(x - x0)) along y = 1/2, so the ATTRACTING plane is x = x0 + 1/2. Shift it onto
  // a cell CENTRE: on a cell FACE the two markers can never share a cell and the overlap this gate
  // looks for is structurally impossible (measured: 0 shared cells with the plane at x = 1/2).
  const double x0 = 0.5 * h, xatt = x0 + 0.5;
  const double r = 0.10, y0 = 0.5, z0 = 0.5;
  const double x1 = xatt - 0.1208, x2 = xatt + 0.1208;  // 2 cells of gap between the surfaces

  Patch patch;
  patch.init(gn, h);
  const I3 e = patch.adv.extent();

  VofBlockSet set;
  set.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, h);
  serialExchange(set, patch);
  set.seedSphere(x1, y0, z0, r);
  set.seedSphere(x2, y0, z0, r);
  set.scatter(patch.adv.colour());
  SField c0 = vofscene::copyOf(patch.adv.colour(), "c0");

  // the single-field CONTROL: both spheres in ONE colour field
  WyAdvector ctl;
  ctl.init(gn, gn, gn, h, G);
  const vofscene::Block cblk = vofscene::blockOf(ctl, I3{0, 0, 0});
  ctl.exchange = [e](SField f) { vofscene::periodicFill(f, e, G, true, true, true); };
  Kokkos::deep_copy(ctl.colour(), c0);
  ctl.syncGhosts();

  const double vb0[2] = {set.blocks()[0].stats().volume, set.blocks()[1].stats().volume};
  double drift[2] = {0.0, 0.0};
  long overlapMax = 0;
  double unionDeficitMax = 0.0;
  for (long s = 0; s < steps; ++s) {
    const double phase = std::cos(M_PI * (s + 0.5) * dt / T);
    fillCellular(patch.adv, patch.blk, h, A, phase, x0);
    vofscene::periodicFill(patch.adv.faceU(), e, G, true, true, true);
    vofscene::periodicFill(patch.adv.faceV(), e, G, true, true, true);
    vofscene::periodicFill(patch.adv.faceW(), e, G, true, true, true);
    Kokkos::deep_copy(ctl.faceU(), patch.adv.faceU());
    Kokkos::deep_copy(ctl.faceV(), patch.adv.faceV());
    Kokkos::deep_copy(ctl.faceW(), patch.adv.faceW());
    ctl.advect(dt, s);
    set.advect(dt, patch.adv.colour());
    for (int b = 0; b < 2; ++b)
      drift[b] = std::fmax(drift[b], std::fabs(set.blocks()[b].stats().volume - vb0[b]) / vb0[b]);
    // cells where BOTH markers carry liquid: impossible in a single field, which is the point
    const VofBox& b0 = set.blocks()[0].box;
    const VofBox& b1 = set.blocks()[1].box;
    const VofBox ov = VofBox::intersect(b0, b1);
    if (!ov.empty()) {
      auto h0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                    set.blocks()[0].advector().colour());
      auto h1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                    set.blocks()[1].advector().colour());
      const I3 e0 = set.blocks()[0].advector().extent(), e1 = set.blocks()[1].advector().extent();
      long cnt = 0;
      for (int z = ov.lo[2]; z < ov.hi[2]; ++z)
        for (int y = ov.lo[1]; y < ov.hi[1]; ++y)
          for (int x = ov.lo[0]; x < ov.hi[0]; ++x) {
            const double a = h0(L3(x - b0.lo[0] + G, y - b0.lo[1] + G, z - b0.lo[2] + G, e0));
            const double bb = h1(L3(x - b1.lo[0] + G, y - b1.lo[1] + G, z - b1.lo[2] + G, e1));
            if (a > 1e-12 && bb > 1e-12)
              ++cnt;
          }
      overlapMax = std::max(overlapMax, cnt);
    }
    // the union is a max, so it is SMALLER than the sum of the markers wherever they overlap
    const double su = sumInner(patch.adv.colour(), e, gn, G);
    const double sm = set.blocks()[0].stats().volume + set.blocks()[1].stats().volume;
    unionDeficitMax = std::fmax(unionDeficitMax, sm - su);
  }
  // recovery: L1 distance of the final field from the initial one
  const double l1blk = vofscene::l1Diff(patch.adv.colour(), c0, e, I3{gn, gn, gn}, G);
  const double l1ctl = vofscene::l1Diff(ctl.colour(), c0, e, I3{gn, gn, gn}, G);
  // the "neck": liquid exactly halfway between the two seeds at the END (0 => two separate bubbles)
  auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), patch.adv.colour());
  auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ctl.colour());
  const int mx = static_cast<int>(xatt * gn), my = static_cast<int>(y0 * gn),
            mz = static_cast<int>(z0 * gn);
  const double neckB = hu(L3(mx + G, my + G, mz + G, e));
  const double neckC = hc(L3(mx + G, my + G, mz + G, e));
  const double v0 = sumInner(c0, e, gn, G);
  const double vB = sumInner(patch.adv.colour(), e, gn, G);
  const double vC = sumInner(ctl.colour(), e, gn, G);
  std::printf("  %ld steps, CFL %.3f: max cells with BOTH markers liquid = %ld\n", steps,
              A * dt / h, overlapMax);
  std::printf("  max union DEFICIT (V_0 + V_1 - V_union) = %.4f cells of shared liquid\n",
              unionDeficitMax);
  std::printf("  per-marker volume drift: block0 %.3e  block1 %.3e\n", drift[0], drift[1]);
  std::printf("  union volume drift %.3e   control volume drift %.3e\n", std::fabs(vB - v0) / v0,
              std::fabs(vC - v0) / v0);
  std::printf(
      "  recovery L1 vs the initial field: BLOCKS %.4e   single-field CONTROL %.4e"
      "  (ratio %.2f)\n",
      l1blk, l1ctl, l1ctl / l1blk);
  std::printf("  neck cell (%d,%d,%d) at the end: blocks %.3e   control %.3e\n", mx, my, mz, neckB,
              neckC);
  CHECK(overlapMax > 0);
  CHECK(unionDeficitMax > 0.0);
  CHECK(drift[0] < 1e-14);
  CHECK(drift[1] < 1e-14);
  CHECK(l1ctl > l1blk);
}

// ======================================================================== G3: re-centring
//
// A sphere translated 20 cells. The moving block (margin 3 + pad 2) is compared with a block large
// enough that it never has to move, at both `bubbleEps` settings -- so the gate separates "the
// re-centring copy is exact" (which is bitwise at eps = 0) from "the wake the production threshold
// drops" (a 1e-19 residue and nothing else).
void gateRecentre() {
  std::printf("\n=== G3 re-centring: a block that MOVES is bitwise a block that never has to\n");
  const int gn = 48;
  const double h = 1.0 / gn;
  const double dt = 0.2 * h;  // CFL 0.2 with |u| = 1
  const long steps = 100;     // 20 cells of translation
  const double r = 5.0 * h;
  const double epsList[2] = {0.0, 1e-12};

  for (int k = 0; k < 2; ++k) {
    Patch pa, pb;
    pa.init(gn, h);
    pb.init(gn, h);
    vofscene::fillUniform(pa.adv, pa.blk, 1.0, 0.0, 0.0);
    vofscene::fillUniform(pb.adv, pb.blk, 1.0, 0.0, 0.0);

    VofBlockSet moving, fixed;
    moving.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, h);
    fixed.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, h);
    moving.bubbleEps = epsList[k];
    fixed.bubbleEps = epsList[k];
    fixed.allowShrink = false;  // a block large enough that it never has to move
    serialExchange(moving, pa);
    serialExchange(fixed, pb);
    moving.seedSphere(10.5 * h, 24.5 * h, 24.5 * h, r);
    fixed.seedSphere(10.5 * h, 24.5 * h, 24.5 * h, r, 4, 30);
    moving.scatter(pa.adv.colour());
    fixed.scatter(pb.adv.colour());

    const double v0 = moving.blocks()[0].stats().volume;
    const int lo0 = moving.blocks()[0].box.lo[0];
    long nMove = 0, nFix = 0, firstBad = -1;
    double worst = 0.0;
    for (long s = 0; s < steps; ++s) {
      moving.advect(dt, pa.adv.colour());
      fixed.advect(dt, pb.adv.colour());
      nMove += moving.blocks()[0].stats().recentred ? 1 : 0;
      nFix += fixed.blocks()[0].stats().recentred ? 1 : 0;
      double w = 0.0;
      const long d =
          gridDiff(blockOnGrid(moving.blocks()[0], gn), blockOnGrid(fixed.blocks()[0], gn), &w);
      worst = std::fmax(worst, w);
      if (d != 0 && firstBad < 0)
        firstBad = s;
    }
    const auto& sm = moving.blocks()[0].stats();
    const auto& sf = fixed.blocks()[0].stats();
    std::printf("  -- bubbleEps = %.0e\n", epsList[k]);
    std::printf(
        "     moving: box [%d,%d)x[%d,%d)x[%d,%d)  lo_x %d -> %d  %ld re-centrings, %ld cells\n",
        sm.lo[0], sm.hi[0], sm.lo[1], sm.hi[1], sm.lo[2], sm.hi[2], lo0, sm.lo[0], nMove, sm.cells);
    std::printf("     fixed : box [%d,%d)x...  %ld re-centrings, %ld cells\n", sf.lo[0], sf.hi[0],
                nFix, sf.cells);
    std::printf("     first differing step %ld (-1 = none)   max|d| over the run %.3e\n", firstBad,
                worst);
    std::printf(
        "     volume %.17g -> %.17g  drift %.3e  dropped %.3e  centroid x %.5f (exact %.5f)\n", v0,
        sm.volume, std::fabs(sm.volume - v0) / v0, sm.discarded, sm.centroid[0],
        (10.5 + steps * 0.2) * h);
    CHECK(nMove > 0);
    CHECK(nFix == 0);
    CHECK(std::fabs(sm.volume - v0) / v0 < 1e-14);
    CHECK(std::fabs(sm.centroid[0] - (10.5 + steps * 0.2) * h) < 0.5 * h);
    if (k == 0)
      CHECK(firstBad < 0);  // nothing dropped => bitwise
    else
      CHECK(worst < 1e-15);  // only the dropped wake, at round-off magnitude
  }
}

// ================================================= W1: assignment, pool, device pack, area
//
//   W1a  master assignment : round robin vs LPT vs weighted ORB on a 64-bubble swarm of MIXED
//                            sizes, at np 1/2/4/8 (the assignment is a pure function of the
//                            replicated table, so it is measurable without MPI).
//   W1b  device packing    : the device-resident pack/unpack produces the same union BITWISE as
//                            the W0 host-staged path, and the packing time of both is reported.
//   W1c  block pool        : `usePool` is bitwise inert, and the allocation census.
//   W1d  interface area    : a seeded sphere's PLIC area against 4 pi R^2.
void gateAssignment() {
  std::printf("\n=== W1a master assignment: round robin vs LPT vs weighted ORB (64 bubbles)\n");
  // 64 bubbles on a 4x4x4 lattice with radii spanning 2.2x, so the block SIZES differ by ~10x in
  // cell count -- exactly the regime round robin is blind to.
  const int gn = 64;
  const double h = 1.0 / gn;
  VofBlockSet set;
  set.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, h);
  Patch patch;
  patch.init(gn, h);
  serialExchange(set, patch);
  int k = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      for (int m = 0; m < 4; ++m, ++k) {
        // radii 2 .. 9 cells: the block box is the extent + 3 margin + 3 ghost, so the cell
        // counts span ~10x -- the regime a round robin by block id is blind to.
        const double r = (2.0 + 7.0 * ((k % 8) / 7.0)) / gn;
        set.seedSphere((i + 0.5) / 4, (j + 0.5) / 4, (m + 0.5) / 4, r);
      }
  CHECK(set.count() == 64);
  std::vector<long> w(set.count());
  long tot = 0, wmin = 1L << 60, wmax = 0;
  for (std::size_t b = 0; b < set.count(); ++b) {
    w[b] = set.blocks()[b].box.cells();
    tot += w[b];
    wmin = std::min(wmin, w[b]);
    wmax = std::max(wmax, w[b]);
  }
  std::printf("  block cell counts: min %ld  max %ld  (ratio %.1fx)  total %ld\n", wmin, wmax,
              double(wmax) / wmin, tot);
  std::printf("  %-4s %-14s %-14s %-14s\n", "np", "round robin", "LPT", "weighted ORB");
  const int nps[4] = {1, 2, 4, 8};
  for (int q = 0; q < 4; ++q) {
    const int np = nps[q];
    double imb[3];
    for (int mode = 0; mode < 3; ++mode) {
      std::vector<int> m;
      if (mode == 0) {
        m.assign(w.size(), 0);
        for (std::size_t b = 0; b < w.size(); ++b)
          m[b] = static_cast<int>(b % np);
      } else if (mode == 1) {
        peclet::flow::vof::vofAssignLpt(w, np, m);
      } else {
        peclet::flow::vof::vofAssignOrb(w, np, m);
      }
      std::vector<long> load(np, 0);
      for (std::size_t b = 0; b < w.size(); ++b)
        load[m[b]] += w[b];
      long mx = 0;
      for (long v : load)
        mx = std::max(mx, v);
      imb[mode] = double(mx) * np / double(tot);
    }
    std::printf("  %-4d %-14.4f %-14.4f %-14.4f\n", np, imb[0], imb[1], imb[2]);
    // LPT must never be worse than the round robin, and it must be within 4/3 of perfect
    CHECK(imb[1] <= imb[0] + 1e-12);
    CHECK(imb[1] <= 4.0 / 3.0 + 1e-12);
  }
  // W1d: the interface area of the biggest marker against the sphere formula
  std::size_t big = 0;
  for (std::size_t b = 1; b < set.count(); ++b)
    if (set.blocks()[b].stats().volume > set.blocks()[big].stats().volume)
      big = b;
  const auto& st = set.blocks()[big].stats();
  const double R = std::cbrt(st.volume * 3.0 / (4.0 * M_PI));
  const double exact = 4.0 * M_PI * R * R;
  std::printf("  W1d interface area of marker %zu: V %.6e -> R %.5f (%.2f cells), area %.6e vs "
              "4 pi R^2 %.6e (%+.2f %%)\n",
              big, st.volume, R, R / h, st.area, exact, 100.0 * (st.area / exact - 1.0));
  CHECK(std::fabs(st.area / exact - 1.0) < 0.05);
}

// The whole W1 machinery must not move a single bit: run the SAME 8-bubble LeVeque scene four
// ways -- (host packing, no pool), (device packing, no pool), (host, pool), (device, pool) -- and
// demand the four unions and the 8 marker volumes are bitwise identical.
void gateInert() {
  std::printf("\n=== W1b/W1c device-resident packing and the block pool are BITWISE inert\n");
  const int gn = 48;
  const double h = 1.0 / gn, T = 0.75;
  const long steps = 360;  // CFL 0.2 for the LeVeque field at 48^3
  const double dt = T / steps;
  struct Cfg {
    bool dev, pool;
    const char* name;
  };
  const Cfg cfgs[4] = {{false, false, "host, no pool"},
                       {true, false, "device, no pool"},
                       {false, true, "host, pool"},
                       {true, true, "device, pool"}};
  std::vector<double> ref;
  std::vector<double> refVol;
  double packMs[4] = {0, 0, 0, 0};
  for (int q = 0; q < 4; ++q) {
    Patch patch;
    patch.init(gn, h);
    VofBlockSet set;
    set.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, h);
    auto ex = serialExchange(set, patch);
    ex->deviceStaging = cfgs[q].dev;
    set.usePool = cfgs[q].pool;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int m = 0; m < 2; ++m)
          set.seedSphere(0.25 + 0.5 * i, 0.25 + 0.5 * j, 0.25 + 0.5 * m, 0.09);
    set.scatter(patch.adv.colour());
    Kokkos::Timer timer;
    double tPack = 0.0;
    for (long s = 0; s < steps; ++s) {
      const double phase = std::cos(M_PI * (s + 0.5) * dt / T);
      vofscene::fillLeVeque(patch.adv, patch.blk, h, phase);
      vofscene::periodicFill(patch.adv.faceU(), patch.adv.extent(), G, true, true, true);
      vofscene::periodicFill(patch.adv.faceV(), patch.adv.extent(), G, true, true, true);
      vofscene::periodicFill(patch.adv.faceW(), patch.adv.extent(), G, true, true, true);
      Kokkos::fence();
      const double t0 = timer.seconds();
      set.advect(dt, patch.adv.colour());
      Kokkos::fence();
      tPack += timer.seconds() - t0;
    }
    packMs[q] = 1e3 * tPack / steps;
    const std::vector<double> got = fieldOnGrid(patch.adv.colour(), patch.adv.extent(), gn, G);
    std::vector<double> vol(set.count());
    for (std::size_t b = 0; b < set.count(); ++b)
      vol[b] = set.blocks()[b].stats().volume;
    if (q == 0) {
      ref = got;
      refVol = vol;
    } else {
      double worst = 0.0;
      const long d = gridDiff(got, ref, &worst);
      double dv = 0.0;
      for (std::size_t b = 0; b < vol.size(); ++b)
        dv = std::fmax(dv, std::fabs(vol[b] - refVol[b]));
      std::printf("  %-18s vs (host, no pool): %ld cells differ, max|dV| %.3e\n", cfgs[q].name, d,
                  dv);
      CHECK(d == 0);
      CHECK(dv == 0.0);
    }
    const auto ps = std::array<long, 2>{set.poolHits(), set.poolMisses()};
    std::printf("  %-18s block-step %.3f ms   pool hits %ld misses %ld\n", cfgs[q].name, packMs[q],
                ps[0], ps[1]);
    if (cfgs[q].pool)
      CHECK(ps[0] > 0);  // the pool must actually be recycling on a moving swarm
  }
  std::printf("  device vs host block step: %.3f ms vs %.3f ms  (ratio %.2fx)\n", packMs[1],
              packMs[0], packMs[0] / packMs[1]);
}

// C1 (doc/vof_step_performance_design.md §4.6, §5.9): the BATCHED container step -- every stage
// for all master blocks in one launch -- must be the per-block step bit for bit. Same 8-bubble
// LeVeque scene as gateInert, run with `batched` on and off, on a fully periodic box and on one
// with non-periodic y (the clamp pass of the ghost policy), the wisp guard on (so the residue pass
// runs) and the block CSF on (curvature cascade, CSF face force and its scatter, the debris
// removal). Compared: the union, every block's own colour, box and every VofBlockStats field, the
// three scattered CSF face-force fields and the curvature census. Since C2 (§5.10, WO-9) the
// batched path measures with team reductions, so the measured statistics (volume, centroid,
// velocity, moments, area) are held to 1e-12 relative instead of bitwise; everything else is
// still bitwise.
void gateBatched() {
  std::printf("\n=== C1 batched container stages == per-block stages, BITWISE\n");
  const int gn = 48;
  const double h = 1.0 / gn, T = 0.75;
  const long steps = 120;
  const double dt = T / 360;  // CFL 0.2 for the LeVeque field at 48^3 (gateInert's schedule)
  for (int geo = 0; geo < 2; ++geo) {
    const std::array<bool, 3> per = {true, geo == 0, true};
    std::vector<double> ref;
    std::vector<std::vector<double>> refBlk;
    std::vector<peclet::flow::vof::VofBlockStats> refSt;
    std::vector<double> refF[3];
    peclet::flow::vof::VofCurvature::Stats refCs{};
    for (int q = 0; q < 2; ++q) {
      Patch patch;
      patch.init(gn, h);
      VofBlockSet set;
      set.init(I3{gn, gn, gn}, per, 0, 1, h);
      serialExchange(set, patch);
      set.setWispEps(1e-8);
      set.curvProto.interfaceEps = 1e-8;
      set.curvProto.pureEps = 1e-8;
      set.debrisRemove = true;
      set.enableCsf(0.5);
      set.batched = (q == 0);
      SField force[3];
      const long plen = static_cast<long>(patch.adv.extent().x) * patch.adv.extent().y *
                        patch.adv.extent().z;
      for (int c = 0; c < 3; ++c)
        force[c] = SField("gate_c1_force", plen);
      // with y walls the markers sit 5.8 cells off the walls, so their boxes are clamped at the
      // domain faces and the clamp pass of the ghost policy has cells to fill
      const double y0 = geo == 0 ? 0.25 : 0.12, dy = geo == 0 ? 0.5 : 0.76;
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          for (int m = 0; m < 2; ++m)
            set.seedSphere(0.25 + 0.5 * i, y0 + dy * j, 0.25 + 0.5 * m, 0.09);
      set.scatter(patch.adv.colour());
      long clamped = 0;
      for (const auto& b : set.blocks())
        clamped += (b.box.lo[1] == 0 || b.box.hi[1] == gn) ? 1 : 0;
      if (geo == 1)
        CHECK(clamped > 0);
      long recentred = 0;
      for (long s = 0; s < steps; ++s) {
        const double phase = std::cos(M_PI * (s + 0.5) * dt / T);
        vofscene::fillLeVeque(patch.adv, patch.blk, h, phase);
        vofscene::periodicFill(patch.adv.faceU(), patch.adv.extent(), G, true, true, true);
        vofscene::periodicFill(patch.adv.faceV(), patch.adv.extent(), G, true, true, true);
        vofscene::periodicFill(patch.adv.faceW(), patch.adv.extent(), G, true, true, true);
        Kokkos::fence();
        set.advect(dt, patch.adv.colour());
        set.computeCsf(force[0], force[1], force[2]);
        for (const auto& st : set.statsAll())
          recentred += st.recentred ? 1 : 0;
      }
      std::vector<double> fgot[3];
      for (int c = 0; c < 3; ++c)
        fgot[c] = fieldOnGrid(force[c], patch.adv.extent(), gn, G);
      const auto cs = set.csfCurvatureStats();
      const std::vector<double> got = fieldOnGrid(patch.adv.colour(), patch.adv.extent(), gn, G);
      std::vector<std::vector<double>> blk;
      for (std::size_t b = 0; b < set.count(); ++b)
        blk.push_back(set.blockColourHost(b));
      const auto st = set.statsAll();
      if (q == 0) {
        ref = got;
        refBlk = blk;
        refSt = st;
        for (int c = 0; c < 3; ++c)
          refF[c] = fgot[c];
        refCs = cs;
        std::printf("  %s: %zu blocks (%ld clamped at a wall), %ld re-centrings over %ld steps\n",
                    geo == 0 ? "periodic" : "y walls", set.count(), clamped, recentred, steps);
        CHECK(recentred > 0);  // the gate must exercise the re-centring after a batched step
        continue;
      }
      double worst = 0.0;
      const long d = gridDiff(got, ref, &worst);
      long db = 0, ds = 0;
      double c2worst = 0.0;  // C2: the measured statistics, relative (vectors: max-norm relative)
      // The centroid velocity is the difference quotient (c^n - c^{n-1}) / dt of two centroids, so
      // a centroid held to 1e-12 relative bounds it by 2e-12 |c| / dt, not by 1e-12 |v|: c2vel is
      // its difference expressed as that centroid error, |dv| dt / (2 |c|).
      double c2vel = 0.0;
      auto rel = [](const double* x, const double* y, int m) {
        double dn = 0.0, yn = 0.0;
        for (int k = 0; k < m; ++k) {
          dn = std::fmax(dn, std::fabs(x[k] - y[k]));
          yn = std::fmax(yn, std::fabs(y[k]));
        }
        return yn > 0.0 ? dn / yn : dn;
      };
      for (std::size_t b = 0; b < blk.size(); ++b) {
        db += (blk[b].size() == refBlk[b].size() &&
               std::memcmp(blk[b].data(), refBlk[b].data(), blk[b].size() * sizeof(double)) == 0)
                  ? 0
                  : 1;
        const auto &x = st[b], &y = refSt[b];
        c2worst = std::fmax(c2worst, rel(&x.volume, &y.volume, 1));
        c2worst = std::fmax(c2worst, rel(&x.area, &y.area, 1));
        c2worst = std::fmax(c2worst, rel(x.centroid, y.centroid, 3));
        {
          double dv = 0.0, cm = 0.0;
          for (int k = 0; k < 3; ++k) {
            dv = std::fmax(dv, std::fabs(x.velocity[k] - y.velocity[k]));
            cm = std::fmax(cm, std::fabs(y.centroid[k]));
          }
          c2vel = std::fmax(c2vel, cm > 0.0 ? dv * dt / (2.0 * cm) : dv);
        }
        c2worst = std::fmax(c2worst, rel(x.moment, y.moment, 6));
        bool same = x.discarded == y.discarded &&
                    x.debrisCells == y.debrisCells && x.debrisVolume == y.debrisVolume &&
                    x.debrisReturned == y.debrisReturned && x.debrisLost == y.debrisLost &&
                    x.debrisUnresolved == y.debrisUnresolved && x.fullAxis == y.fullAxis &&
                    x.residueReturned == y.residueReturned && x.recentred == y.recentred &&
                    x.cells == y.cells;
        for (int k = 0; k < 3; ++k)
          same = same && x.lo[k] == y.lo[k] && x.hi[k] == y.hi[k];
        ds += same ? 0 : 1;
      }
      long df = 0;
      double fmax = 0.0;
      for (int c = 0; c < 3; ++c) {
        df += (std::memcmp(fgot[c].data(), refF[c].data(), fgot[c].size() * sizeof(double)) == 0)
                  ? 0
                  : 1;
        for (double v : fgot[c])
          fmax = std::fmax(fmax, std::fabs(v));
      }
      const bool sameCs = cs.interfacial == refCs.interfacial && cs.hf == refCs.hf &&
                          cs.hfMixed == refCs.hfMixed && cs.hfFit == refCs.hfFit &&
                          cs.pv == refCs.pv && cs.pvReduced == refCs.pvReduced &&
                          cs.noEstimate == refCs.noEstimate && cs.clipped == refCs.clipped;
      std::printf("  %s, per-block vs batched: union %ld cells differ, block colours %ld, "
                  "stats %ld (C2 measured stats rel %.2e, velocity as a centroid error %.2e), CSF force fields %ld "
                  "(max|f| %.3e), curvature census %s (interfacial %ld, pv %ld)\n",
                  geo == 0 ? "periodic" : "y walls", d, db, ds, c2worst, c2vel, df, fmax,
                  sameCs ? "same" : "DIFFERS", cs.interfacial, cs.pv);
      CHECK(df == 0);
      CHECK(sameCs);
      CHECK(fmax > 0.0);  // the gate must carry a force
      CHECK(cs.pv > 0);   // ... and exercise tier 3
      CHECK(d == 0);
      CHECK(db == 0);
      CHECK(ds == 0);
      CHECK(c2worst <= 1e-12);
      CHECK(c2vel <= 1e-12);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// D1: seeded debris through the Solver (doc/vof_overlap_design.md G1(i), WO-4)
// ---------------------------------------------------------------------------------------------

/// Exact-ish sphere fraction by 8^3 sub-sampling (the scene only needs a resolved interface).
double sphereFrac(double cx, double cy, double cz, double R, int x, int y, int z) {
  const int NS = 8;
  int in = 0;
  for (int k = 0; k < NS; ++k)
    for (int j = 0; j < NS; ++j)
      for (int i = 0; i < NS; ++i) {
        const double px = x + (i + 0.5) / NS - cx, py = y + (j + 0.5) / NS - cy,
                     pz = z + (k + 0.5) / NS - cz;
        in += (px * px + py * py + pz * pz < R * R) ? 1 : 0;
      }
  return static_cast<double>(in) / (NS * NS * NS);
}

struct DebrisScene {
  static constexpr int NX = 48, NY = 32, NZ = 32;
  static constexpr double R = 5.0, SIGMA = 320.0, RHO_L = 1.0, RHO_G = 0.1, MU = 0.5333;
  // A at x = 16.3; B 16 cells further along x. B's box reaches back into A's +x band (x = 21).
  static constexpr double AX = 16.3, BX = 32.3, CY = 16.2, CZ = 16.1;
  // The speck: three cells of B's colour in A's interface band, in a line along y.
  static constexpr int SX = 21, SY0 = 15, SZ = 16;
  static constexpr double SPECK[3] = {1e-5, 1e-2, 3e-3};
  std::array<int, 6> box[2] = {{7, 7, 7, 26, 26, 26}, {18, 7, 7, 41, 26, 26}};

  std::vector<double> colour(int m, bool speck) const {
    const std::array<int, 6>& b = box[m];
    std::vector<double> c;
    c.reserve(static_cast<std::size_t>(b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]));
    for (int z = b[2]; z < b[5]; ++z)
      for (int y = b[1]; y < b[4]; ++y)
        for (int x = b[0]; x < b[3]; ++x) {
          double v = sphereFrac(m == 0 ? AX : BX, CY, CZ, R, x, y, z);
          if (m == 1 && speck && x == SX && z == SZ && y >= SY0 && y < SY0 + 3)
            v = SPECK[y - SY0];
          c.push_back(v);
        }
    return c;
  }
  long localIndex(int m, int x, int y, int z) const {
    const std::array<int, 6>& b = box[m];
    const long nx = b[3] - b[0], ny = b[4] - b[1];
    return (x - b[0]) + nx * ((y - b[1]) + ny * static_cast<long>(z - b[2]));
  }
  void build(peclet::flow::IbmSolver& s, bool speck, bool clip, bool debris = true) const {
    s.setAdvection(false);
    s.setRho(RHO_L);
    s.setMu(MU);
    s.setPressureGeometry(std::vector<double>(static_cast<std::size_t>(NX) * NY * NZ, 10.0));
    s.setPressureChebyshev(true, 800, 1e-12);
    s.enableVof();
    s.setVof(std::vector<double>(static_cast<std::size_t>(NX) * NY * NZ, 0.0));
    s.setPropertyModel("rho", peclet::flow::ClosureKind::LinearMix, "C", "",
                       {RHO_L, RHO_G - RHO_L});
    s.setSurfaceTension(SIGMA);
    if (!clip)
      s.setVofBlockKappaClip(false);
    if (!debris)
      s.setVofBlockDebris(false);
    std::vector<std::array<int, 6>> boxes = {box[0], box[1]};
    std::vector<std::vector<double>> cols = {colour(0, speck), colour(1, speck)};
    s.enableVofBlocksFromColours(boxes, cols);
    s.enableVofBlockCsf();
  }
};

void gateDebrisSpeck() {
  std::printf("\n=== D1 seeded debris through the Solver (vof_overlap_design G1)\n");
  DebrisScene sc;
  const double spMax = 1e-2;  // max |dC| across any face touching the speck
  const double bound = sc.SIGMA * spMax;  // sigma max|dC_speck| / Delta^2, Delta = 1
  // reference: the same two markers without the speck
  peclet::flow::IbmSolver ref(sc.NX, sc.NY, sc.NZ);
  sc.build(ref, false, true);
  peclet::flow::IbmSolver sp(sc.NX, sc.NY, sc.NZ);
  sc.build(sp, true, true);
  peclet::flow::IbmSolver raw(sc.NX, sc.NY, sc.NZ);  // the speck with the clip OFF, for scale
  sc.build(raw, true, false);
  const auto kc = sp.vofBlockKappa(1), kr = raw.vofBlockKappa(1);
  double kmax = 0.0, kraw = 0.0;
  for (int j = 0; j < 3; ++j) {
    const long q = sc.localIndex(1, sc.SX, sc.SY0 + j, sc.SZ);
    std::printf("  speck cell y=%d  C_B = %.0e  kappa_B clipped %.4f  (clip off %.4f)\n",
                sc.SY0 + j, sc.SPECK[j], kc[q], kr[q]);
    kmax = std::fmax(kmax, std::fabs(kc[q]));
    kraw = std::fmax(kraw, std::fabs(kr[q]));
  }
  double dF = 0.0, dFraw = 0.0;
  for (int c = 0; c < 3; ++c) {
    const auto f0 = ref.getVofBlockForce(c), f1 = sp.getVofBlockForce(c),
               f2 = raw.getVofBlockForce(c);
    for (std::size_t i = 0; i < f0.size(); ++i) {
      dF = std::fmax(dF, std::fabs(f1[i] - f0[i]));
      dFraw = std::fmax(dFraw, std::fabs(f2[i] - f0[i]));
    }
  }
  const auto cs = sp.vofBlockCurvatureStats(), cr = ref.vofBlockCurvatureStats();
  std::printf("  max|kappa_B| on the speck %.4f (clip off %.4f); max|F - F_ref| %.4e (clip off "
              "%.4e), bound sigma*max|dC|/h^2 = %.4e; clipped: speck run %ld, reference %ld\n",
              kmax, kraw, dF, dFraw, bound, cs.clipped, cr.clipped);
  CHECK(kmax <= 1.0);
  CHECK(dF <= bound);
  CHECK(cr.clipped == 0);  // the resolved pair never fires the clip
  // the debris census sees the speck (and only it) on B, and nothing on A or the reference
  const auto ss = sp.vofBlockStats(), rs = ref.vofBlockStats();
  std::printf("  debris census before any step: speck run B %ld, reference %ld/%ld\n",
              ss[1].debrisCells, rs[0].debrisCells, rs[1].debrisCells);
  // G1(ii): one step. The debris pass runs after the advection, so after ONE step the speck
  // (no cell of B above 1/2 within two cells) is gone and its volume is on B's interface.
  peclet::flow::IbmSolver off(sc.NX, sc.NY, sc.NZ);  // the speck with removal OFF (census only)
  sc.build(off, true, true, false);
  const double vB0 = sp.vofBlockStats()[1].volume;
  for (auto* s : {&ref, &sp, &off}) {
    s->setDt(0.25 * s->capillaryDt());
    s->step();
  }
  const auto ss1 = sp.vofBlockStats(), rs1 = ref.vofBlockStats(), os1 = off.vofBlockStats();
  double sumSpeck = 0.0;
  for (double v : sc.SPECK)
    sumSpeck += v;
  const auto cB = sp.vofBlockColour(1);
  const auto& bb = ss1[1];
  auto locB = [&](int x, int y, int z) {  // B's box may have been re-centred: index its CURRENT box
    const long nx = bb.hi[0] - bb.lo[0], ny = bb.hi[1] - bb.lo[1];
    return (x - bb.lo[0]) + nx * ((y - bb.lo[1]) + ny * static_cast<long>(z - bb.lo[2]));
  };
  double speckLeft = 0.0;
  for (int j = 0; j < 3; ++j)
    speckLeft = std::fmax(speckLeft, std::fabs(cB[locB(sc.SX, sc.SY0 + j, sc.SZ)]));
  // The debris pass runs AFTER the step's advection, which fluxes a few 1e-9 of the speck into
  // neighbours below the interfacial threshold (1e-8); those are not debris but RESIDUE (§13).
  double residue = 0.0;
  for (int z = sc.SZ - 3; z <= sc.SZ + 3; ++z)
    for (int y = sc.SY0 - 3; y <= sc.SY0 + 5; ++y)
      for (int x = bb.lo[0]; x <= sc.SX + 3; ++x)
        residue += cB[locB(x, y, z)];
  const double dVrel = std::fabs(ss1[1].volume - vB0) / vB0;
  const auto cA1 = sp.vofBlockColour(0), cA0 = off.vofBlockColour(0);
  long aDiff = (cA1.size() == cA0.size()) ? 0 : -1;
  for (std::size_t i = 0; aDiff >= 0 && i < cA1.size(); ++i)
    aDiff += (cA1[i] == cA0[i]) ? 0 : 1;
  std::printf("  after one step: B removed %ld cells / %.17g (painted %.17g, |d| %.3e), lost %.3e, "
              "unresolved %ld; speck cells now max %.3e; B volume rel change %.3e; A: %ld cells "
              "differ from the removal-OFF run; census-only run reports %ld / %.17g\n",
              ss1[1].debrisCells, ss1[1].debrisVolume, sumSpeck,
              std::fabs(ss1[1].debrisVolume - sumSpeck), ss1[1].debrisLost,
              ss1[1].debrisUnresolved, speckLeft, dVrel, aDiff, os1[1].debrisCells,
              os1[1].debrisVolume);
  // the reference pair: nothing fires (the G0 zero-counter statement on a resolved pair)
  CHECK(rs1[0].debrisCells == 0 && rs1[1].debrisCells == 0);
  CHECK(rs1[0].debrisReturned == 0.0 && rs1[1].debrisReturned == 0.0);
  CHECK(ref.vofBlockCurvatureStats().clipped == 0);
  CHECK(ss1[0].debrisCells == 0 && ss1[0].debrisReturned == 0.0);  // A has no debris
  CHECK(ss1[1].debrisCells >= 3);
  CHECK(speckLeft == 0.0);                     // the three painted cells read exactly 0
  // §13: the sub-wispEps part of the speck that the step's advection fluxed into neighbours is
  // cleared too and returned as RESIDUE (residueReturned, which also carries B's own WY residue),
  // so no B colour is left in the window and B's volume is exact.
  std::printf("  account: debris removed %.17g, residue returned %.3e (B, whole box), B left "
              "in the speck window %.3e (painted %.17g, painted - removed %.3e)\n",
              ss1[1].debrisVolume, ss1[1].residueReturned, residue, sumSpeck,
              sumSpeck - ss1[1].debrisVolume);
  CHECK(residue == 0.0);
  CHECK(ss1[1].residueReturned >= sumSpeck - ss1[1].debrisVolume - 1e-15);
  CHECK(std::fabs(ss1[1].debrisVolume - sumSpeck) <= 1e-7);  // the residue is the step's WY flux
  CHECK(ss1[1].debrisReturned == ss1[1].debrisVolume);
  CHECK(ss1[1].debrisLost == 0.0);
  CHECK(ss1[1].debrisUnresolved == 0);
  CHECK(dVrel <= 1e-12);                       // B's volume: exact return
  CHECK(aDiff == 0);                           // A bitwise untouched by the removal
  CHECK(os1[1].debrisCells == ss1[1].debrisCells && os1[1].debrisReturned == 0.0);
  double umR = 0.0, umS = 0.0;
  for (int c = 0; c < 3; ++c) {
    for (double v : ref.getVelocity(c))
      umR = std::fmax(umR, std::fabs(v));
    for (double v : sp.getVelocity(c))
      umS = std::fmax(umS, std::fabs(v));
  }
  std::printf("  max|u| after one step: reference (no speck) %.6e, speck %.6e (difference %.3e)\n",
              umR, umS, umS - umR);
  CHECK(umS <= umR + 1e-6);
}


// ======================================================================== W: a marker at a wall
/// psi(x, y) = -(A / 2pi) sin(2pi x) 4 y (1 - y): zero on both walls, so the discrete curl puts an
/// EXACT 0 on the wall-normal faces y = 0 and y = 1, and v = O(A h) on the first interior face.
KOKKOS_INLINE_FUNCTION double wallPsi(double x, double y, double A) {
  const double PI = 3.14159265358979323846;
  return -(A / (2.0 * PI)) * Kokkos::sin(2.0 * PI * x) * 4.0 * y * (1.0 - y);
}

void gateWall() {
  std::printf("\n=== W  a marker against the wall y = 0: volume exact, block == global field\n");
  const int gn = 32;
  const double h = 1.0 / gn, A = 0.5;
  const double dt = 0.25 * h / (4.0 * A);  // max|u| = 4A on the walls: CFL 0.25
  const long steps = 240;
  const double cx = 0.5, cy = 0.1, cz = 0.5, r = 0.2;  // cut by the wall: a contact line at y = 0
  const std::array<bool, 3> per{true, false, true};
  const I3 gs{gn, gn, gn};

  Patch patch;
  patch.init(gn, h);
  const I3 e = patch.adv.extent();
  {  // the analytic discrete curl on the WHOLE extended block, out-of-domain cells included
    SField u = patch.adv.faceU(), v = patch.adv.faceV(), w = patch.adv.faceW();
    const double invh = 1.0 / h;
    vofscene::forEachExtended(
        patch.blk, KOKKOS_LAMBDA(long i, int gx, int gy, int) {
          const double xn = gx * h, xp = (gx + 1) * h, yn = gy * h, yp = (gy + 1) * h;
          u(i) = (wallPsi(xp, yp, A) - wallPsi(xp, yn, A)) * invh;
          v(i) = -(wallPsi(xp, yp, A) - wallPsi(xn, yp, A)) * invh;
          w(i) = 0.0;
        });
    // the block gathers the WRAPPED owner's value on a periodic axis (see gate G1)
    for (SField f : {u, v, w})
      vofscene::periodicFill(f, e, G, true, false, true);
  }
  // the triggering condition, asserted so the gate cannot go vacuous: v = 0 on the wall face
  // (advector index -1) and v != 0 on the first interior face (index 0)
  double vWall = 0.0, vIn = 0.0;
  {
    auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), patch.adv.faceV());
    for (int z = 0; z < gn; ++z)
      for (int x = 0; x < gn; ++x) {
        vWall = std::fmax(vWall, std::fabs(hv(L3(x + G, G - 1, z + G, e))));
        vIn = std::fmax(vIn, std::fabs(hv(L3(x + G, G, z + G, e))));
      }
  }

  WyAdvector ref;
  ref.init(gn, gn, gn, h, G);
  const vofscene::Block rblk = vofscene::blockOf(ref, I3{0, 0, 0});
  ref.exchange = [rblk, gs](SField f) {
    vofscene::periodicFill(f, rblk.e, G, true, false, true);
    vofscene::clampFill(f, rblk, gs, true, false, true);
  };
  refSphere(ref, rblk, h, cx, cy, cz, r);
  ref.syncGhosts();
  Kokkos::deep_copy(ref.faceU(), patch.adv.faceU());
  Kokkos::deep_copy(ref.faceV(), patch.adv.faceV());
  Kokkos::deep_copy(ref.faceW(), patch.adv.faceW());

  VofBlockSet set;
  set.init(gs, per, 0, 1, h);
  serialExchange(set, patch);
  set.seedSphere(cx, cy, cz, r);
  set.scatter(patch.adv.colour());
  const auto& b0 = set.blocks()[0];
  const double v0 = b0.stats().volume;
  double wallLayer = 0.0;
  {
    const std::vector<double> gb = blockOnGrid(b0, gn);
    for (int z = 0; z < gn; ++z)
      for (int x = 0; x < gn; ++x) {
        const double c = gb[static_cast<std::size_t>(x) + static_cast<std::size_t>(z) * gn * gn];
        if (!std::isnan(c))
          wallLayer += c;
      }
  }
  const double vr0 = sumInner(ref.colour(), e, gn, G);

  double worstRel = 0.0, worstD = 0.0;
  long firstDiff = -1;
  for (long s = 0; s < steps; ++s) {
    ref.advect(dt, s);
    set.advect(dt, patch.adv.colour());
    worstRel = std::fmax(worstRel, std::fabs(set.blocks()[0].stats().volume / v0 - 1.0));
    double wd = 0.0;
    const long d = gridDiff(blockOnGrid(set.blocks()[0], gn), fieldOnGrid(ref.colour(), e, gn, G),
                            &wd);
    if (d != 0 && firstDiff < 0)
      firstDiff = s;
    worstD = std::fmax(worstD, wd);
  }
  const double vr1 = sumInner(ref.colour(), e, gn, G);
  const auto& st = set.blocks()[0].stats();
  std::printf("  scene: colour in the wall layer %.3f cells; max|v| on the wall face %.3e, one "
              "face in %.3e\n",
              wallLayer, vWall, vIn);
  std::printf("  %ld steps: block max|V/V0-1| %.3e (discarded %.3e, box y [%d, %d)); global field "
              "%.3e\n",
              steps, worstRel, st.discarded, set.blocks()[0].box.lo[1], set.blocks()[0].box.hi[1],
              std::fabs(vr1 / vr0 - 1.0));
  std::printf("  block vs global field: bitwise horizon %ld steps, max|d| %.3e\n",
              firstDiff < 0 ? steps : firstDiff, worstD);
  CHECK(wallLayer > 1.0);  // the marker really occupies the wall-adjacent layer
  CHECK(vWall == 0.0);
  CHECK(vIn > 1e-3);
  CHECK(set.blocks()[0].box.lo[1] == 0);
  CHECK(worstRel <= 1e-12);
  CHECK(std::fabs(vr1 / vr0 - 1.0) <= 1e-12);
  CHECK(worstD < 1e-15);
}

}  // namespace

/// Runs `f`, returns true iff it threw a std::runtime_error naming the momentum/block conflict.
template <class F>
bool refusesMomentumBlocks(F&& f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    std::printf("  refused: %.70s...\n", e.what());
    return std::strstr(e.what(), "not composable") != nullptr &&
           std::strstr(e.what(), "block markers") != nullptr;
  }
  return false;
}

void gateMomentumRefused() {
  std::printf("\n=== M  enable_vof_momentum x enable_vof_blocks: refused in either order\n");
  const int n = 16;
  const std::vector<std::array<double, 4>> seeds = {{8.0, 8.0, 8.0, 3.0}};
  {  // momentum first: the block container is refused
    peclet::flow::IbmSolver s(n, n, n);
    s.setRho(1.0);
    s.setMu(0.1);
    s.enableVofMomentum(0.001, 1.0);
    CHECK(s.vofMomentumEnabled());
    CHECK(refusesMomentumBlocks([&] { s.enableVofBlocks(seeds); }));
    CHECK(!s.vofBlocksEnabled());
  }
  {  // blocks first: momentum consistency is refused
    peclet::flow::IbmSolver s(n, n, n);
    s.setAdvection(false);
    s.setRho(1.0);
    s.setMu(0.1);
    s.enableVof();
    s.enableVofBlocks(seeds);
    CHECK(s.vofBlocksEnabled());
    CHECK(refusesMomentumBlocks([&] { s.enableVofMomentum(0.001, 1.0); }));
    CHECK(!s.vofMomentumEnabled());
  }
}

// The Courant limits of the container: the batched launch and the per-block path measure the same
// two numbers and refuse the same step with the same words, and on the batched path nothing has
// moved then.
void gateAxisSumLimit() {
  std::printf("\n=== N  the axis-sum limit S <= 1/2 on the batched and the per-block path\n");
  const int gn = 32;
  std::string said[2];
  for (int q = 0; q < 2; ++q) {
    Patch patch;
    patch.init(gn, 1.0);
    VofBlockSet set;
    set.init(I3{gn, gn, gn}, {true, true, true}, 0, 1, 1.0);
    serialExchange(set, patch);
    set.setWispEps(1e-8);
    set.batched = (q == 0);
    set.seedSphere(8.0, 8.0, 8.0, 4.0);
    set.seedSphere(24.0, 24.0, 24.0, 4.0);
    set.scatter(patch.adv.colour());
    const std::vector<double> before = fieldOnGrid(patch.adv.colour(), patch.adv.extent(), gn, G);
    vofscene::fillUniform(patch.adv, patch.blk, 0.2, 0.21, 0.22);  // faces < 0.25, S = 0.63 dt
    try {
      set.advect(1.0, patch.adv.colour());
    } catch (const std::runtime_error& ex) {
      said[q] = ex.what();
    }
    std::printf("  %s: %s\n", set.batched ? "batched  " : "per block", said[q].c_str());
    CHECK(said[q].find("= 0.63 ") != std::string::npos);
    CHECK(said[q].find("Weymouth-Yue boundedness cap 0.5 ") != std::string::npos);
    CHECK(fieldOnGrid(patch.adv.colour(), patch.adv.extent(), gn, G) == before);
    set.advect(0.49 / 0.63, patch.adv.colour());  // S = 0.49 runs
    for (const auto& b : set.blocks())
      CHECK(std::fabs(b.advector().lastCfl() - 0.22 * 0.49 / 0.63) < 1e-14);
  }
  CHECK(said[0] == said[1]);
}

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    std::printf("VoF rung W0 (WO-W0) - per-bubble block container, backend: %s\n", SExec::name());
    gatePlan();
    gateOneBubble();
    gateTwoBubbles();
    gateRecentre();
    gateAssignment();
    gateInert();
    gateBatched();
    gateDebrisSpeck();
    gateWall();
    gateMomentumRefused();
    gateAxisSumLimit();
    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
                failures == 1 ? "" : "s");
  }
  Kokkos::finalize();
  return failures ? 1 : 0;
}
