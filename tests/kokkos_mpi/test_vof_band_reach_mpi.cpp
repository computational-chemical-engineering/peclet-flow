// flow — VoF, multi-rank: the contact-angle fill of the solid cells must not depend on where the
// block edge lies.
//
// The first pass of the fill walks from a solid cell along the wall normal to a fluid cell and
// may then read the neighbours of that cell. A flat wall never leads that walk far from the solid
// cell; a sphere bed does, and there a cell at a block edge used to read other neighbours than the
// same cell inside a block. Scene: a periodic piece of a bed of overlapping spheres, contact angle
// 60 degree, on a grid small enough that many of these cells lie at a rank edge (np 2 cuts x, np 4
// cuts x and y).
//
// Every rank builds the single-rank reference of the whole grid and compares its own block:
//   1. the filled colour, the curvature and the branch it came from: bitwise, for a smooth colour
//      field and for a gas with lone cells that hold a trace of liquid (a lone cell has no
//      interface normal, so the first pass leaves some solid cells to the second one);
//   2. the same between an outflow and an inflow face, with the rank cuts perpendicular to them;
//   3. the imposed and the measured angle of the dynamic contact angle: bitwise;
//   4. the velocity after a few steps with surface tension: at the tolerance of the pressure solve;
//   5. on one rank: the scene shifted over 8 positions, i.e. the periodic edge elsewhere.
//
// A contact angle on a wall of the DOMAIN is filled in the ghost cells outside the domain, by the
// same passes. No rank owns those cells, so an exchange that wraps the domain puts the colour of
// its far side there, and beyond a rank edge only the rank at the wall can fill them. Scenes 1, 3
// and 4 therefore also run with walls of the domain: two opposite ones, walls that meet in an edge
// and in a corner, a wall that meets the bed, and a wall that meets an outflow face. On one rank
// the run with `initMpi` must equal the run without it bitwise. Last, a cap of 60 degree on such a
// wall must keep its angle over 300 steps.
//
// A backflow colour on an outflow face is decided per ghost column from the velocity through that
// face, so it depends on what a rank knows beyond its edge. The colour that a given velocity
// carries through the faces must be bitwise that of one rank; the colour and the velocity of full
// steps agree at the tolerance of the pressure solve.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <Kokkos_Core.hpp>
#include <vector>

#include "flow_ibm.hpp"
#include "peclet/core/common/types.hpp"
#include "peclet/core/decomp/block_decomposer.hpp"

using peclet::flow::IbmSolver;
using Field = std::vector<double>;

static constexpr int NX = 24, NY = 24, NZ = 16;
static constexpr double THETA = 60.0, RADIUS = 3.85, SPEED = 0.05;

struct Box {
  int o[3], n[3];
};
static constexpr Box WHOLE{{0, 0, 0}, {NX, NY, NZ}};

enum class Colour { smooth, trace };
// The types of `setDomainBc` on -x, +x, -y, +y, -z, +z.
enum Face { PERIODIC = 0, WALL = 1, INFLOW = 2, OUTFLOW = 3, SLIP = 4 };
using Faces = std::array<Face, 6>;
static constexpr Faces ALL_PERIODIC{},
    OPEN{PERIODIC, PERIODIC, PERIODIC, PERIODIC, OUTFLOW, INFLOW},
    WALLS{PERIODIC, PERIODIC, PERIODIC, PERIODIC, WALL, WALL},
    EDGES{PERIODIC, PERIODIC, WALL, SLIP, SLIP, WALL}, BOX{WALL, WALL, SLIP, WALL, WALL, WALL},
    CHANNEL{OUTFLOW, INFLOW, PERIODIC, PERIODIC, WALL, WALL},
    OPEN_UP{PERIODIC, PERIODIC, PERIODIC, PERIODIC, INFLOW, OUTFLOW},
    OUTLETS{PERIODIC, PERIODIC, PERIODIC, PERIODIC, OUTFLOW, OUTFLOW},
    OPEN_WALLED{PERIODIC, PERIODIC, WALL, WALL, OUTFLOW, INFLOW};
enum class Solid { none, bed };
struct Scene {
  const char* name;
  Faces faces;
  Solid solid;
  Colour colour;
  bool dynamic;
  bool profile = false;  // colour and velocity of the inflow vary over the face (an open face of z)
  bool angle = true;
  bool backflow = true;  // a colour for the gas or liquid that enters through an outflow face
};

static std::size_t at(int x, int y, int z) {
  return (std::size_t)x + NX * ((std::size_t)y + NY * (std::size_t)z);
}

// A reproducible number in [0, 1): the same on every rank and every platform.
static double hashed(unsigned i) {
  unsigned h = i * 2654435761u;
  h = (h ^ (h >> 15)) * 2246822519u;
  h = (h ^ (h >> 13)) * 3266489917u;
  return (h ^ (h >> 16)) / 4294967296.0;
}
static double wrapped(double d, double period) {
  return d - period * std::round(d / period);
}

static Field bedSdf(unsigned seed) {
  constexpr int SPHERES = 22;
  Field f((std::size_t)NX * NY * NZ, 1e30);
  for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
      for (int x = 0; x < NX; ++x)
        for (unsigned s = 0; s < SPHERES; ++s) {
          const unsigned k = 3 * (s + SPHERES * seed);
          const double dx = wrapped(x + 0.5 - NX * hashed(k), NX),
                       dy = wrapped(y + 0.5 - NY * hashed(k + 1), NY),
                       dz = wrapped(z + 0.5 - NZ * hashed(k + 2), NZ);
          double& v = f[at(x, y, z)];
          v = std::min(v, std::sqrt(dx * dx + dy * dy + dz * dz) - RADIUS);
        }
  return f;
}

static Field colourField(Colour kind) {
  Field f((std::size_t)NX * NY * NZ);
  const double w = 2.0 * std::acos(-1.0);
  for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
      for (int x = 0; x < NX; ++x) {
        const std::size_t i = at(x, y, z);
        const double a = std::sin(2 * w * x / NX + 0.3) * std::cos(w * y / NY) +
                         std::sin(2 * w * y / NY + 1.1) * std::cos(w * z / NZ) +
                         std::sin(w * z / NZ + 0.7) * std::cos(2 * w * x / NX);
        const bool lone = x % 3 == 1 && y % 3 == 1 && z % 3 == 1 && z < NZ - 1;
        f[i] = kind == Colour::smooth ? std::clamp(0.5 + 1.5 * a, 0.0, 1.0)
                                      : (lone ? 0.4 * hashed((unsigned)i + 7u) : 0.0);
      }
  return f;
}

static Field cut(const Field& g, const Box& b) {
  Field v;
  v.reserve((std::size_t)b.n[0] * b.n[1] * b.n[2]);
  for (int z = 0; z < b.n[2]; ++z)
    for (int y = 0; y < b.n[1]; ++y)
      for (int x = 0; x < b.n[0]; ++x)
        v.push_back(g[at(x + b.o[0], y + b.o[1], z + b.o[2])]);
  return v;
}
static Field shifted(const Field& g, int sx, int sy, int sz) {
  Field v(g.size());
  for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
      for (int x = 0; x < NX; ++x)
        v[at((x + sx) % NX, (y + sy) % NY, (z + sz) % NZ)] = g[at(x, y, z)];
  return v;
}

// A velocity along z that changes sign over the plane and a colour, both per column.
static double columnSpeed(int x, int y) {
  const double w = 2.0 * std::acos(-1.0);
  return SPEED * (0.2 + std::cos(w * (x + 0.5) / NX + 1.0) * std::sin(2 * w * (y + 0.5) / NY));
}
static double columnColour(int x, int y) {
  const double w = 2.0 * std::acos(-1.0);
  return std::clamp(0.5 + 1.2 * std::sin(w * x / NX + 0.4) * std::cos(w * y / NY), 0.0, 1.0);
}

static void setInflow(IbmSolver& s, const Box& b, const Scene& sc, int face) {
  if (!sc.profile) {
    s.setVofInflow(face, 1.0);
    return;
  }
  Field colour, velocity;
  for (int x = b.o[0]; x < b.o[0] + b.n[0]; ++x)
    for (int y = b.o[1]; y < b.o[1] + b.n[1]; ++y) {
      colour.push_back(columnColour(x, y));
      velocity.insert(velocity.end(), {0.0, 0.0, columnSpeed(x, y)});
    }
  s.setDomainBcProfile(face, velocity, b.n[0], b.n[1]);
  s.setVofInflowProfile(face, colour, b.n[0], b.n[1]);
}

static void setup(IbmSolver& s, const Box& b, const Scene& sc, const Field& sdf, const Field& c) {
  s.setAdvection(false);
  s.setRho(1.0);
  s.setMu(0.05);
  for (int f = 0; f < 6; ++f) {
    double v[3] = {0.0, 0.0, 0.0};
    if (sc.faces[f] == INFLOW)
      v[f / 2] = f % 2 ? -SPEED : SPEED;
    if (sc.faces[f] != PERIODIC)
      s.setDomainBc(f, sc.faces[f], v[0], v[1], v[2]);
  }
  s.setPressurePcg(true, 400, 1e-12);
  if (sc.solid == Solid::bed)
    s.setSolid(cut(sdf, b), true);
  else
    s.setPressureGeometry(Field((std::size_t)b.n[0] * b.n[1] * b.n[2], 10.0));
  s.enableVof();
  for (int f = 0; f < 6; ++f) {
    if (sc.faces[f] == INFLOW)
      setInflow(s, b, sc, f);
    if (sc.faces[f] == OUTFLOW && sc.backflow)
      s.setVofBackflow(f, 0.0);
  }
  s.setVof(cut(c, b));
  s.setSurfaceTension(1.0);
  if (sc.dynamic) {
    s.setVelocity(2, Field((std::size_t)b.n[0] * b.n[1] * b.n[2], SPEED));
    s.setContactAngleDynamic(THETA, 1e-2, 0.05, 1.0);
  } else if (sc.angle) {
    s.setContactAngle(THETA);
  }
  s.setDt(0.15 * s.capillaryDt());
}

struct Difference {
  long cells = 0;
  double largest = 0.0;
};
static Difference compare(const Field& a, const Field& b) {
  Difference d;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i])
      continue;
    ++d.cells;
    const double e = std::fabs(a[i] - b[i]);
    d.largest = e == e ? std::max(d.largest, e) : INFINITY;  // a NaN counts as a difference
  }
  return d;
}
static Difference overRanks(Difference d) {
  Difference g;
  MPI_Allreduce(&d.cells, &g.cells, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&d.largest, &g.largest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return g;
}

struct Reporter {
  int rank = 0, size = 1;
  bool failed = false;
  void check(const Scene& sc, const char* what, Difference local, double tol) {
    const Difference d = overRanks(local);
    const bool ok = d.largest <= tol && (tol > 0.0 || d.cells == 0);
    failed = failed || !ok;
    if (rank == 0)
      std::printf("  [%s, np=%d] %-16s cells that differ %5ld, largest difference %.3e  %s\n",
                  sc.name, size, what, d.cells, d.largest, ok ? "ok" : "FAIL");
  }
};

// The fill leaves no value outside [0, 1] behind.
static Difference outOfRange(const Field& c) {
  Difference d;
  for (double v : c)
    if (!(v >= -1e-12 && v <= 1.0 + 1e-12)) {
      ++d.cells;
      d.largest = std::max(d.largest, std::fabs(v));
    }
  return d;
}

static void compareFill(Reporter& r, const Scene& sc, IbmSolver& s, IbmSolver& ref, const Box& b) {
  const Field filled = s.getVofFilledColour();
  r.check(sc, "filled colour", compare(filled, cut(ref.getVofFilledColour(), b)), 0.0);
  r.check(sc, "out of range", outOfRange(filled), 0.0);
  s.computeVofCurvature();
  ref.computeVofCurvature();
  r.check(sc, "curvature", compare(s.getVofCurvature(), cut(ref.getVofCurvature(), b)), 0.0);
  r.check(sc, "curvature branch",
          compare(s.getVofCurvatureBranch(), cut(ref.getVofCurvatureBranch(), b)), 0.0);
  if (!sc.dynamic)
    return;
  r.check(sc, "imposed angle", compare(s.getVofDynamicField(0), cut(ref.getVofDynamicField(0), b)),
          0.0);
  r.check(sc, "measured angle", compare(s.getVofDynamicField(1), cut(ref.getVofDynamicField(1), b)),
          0.0);
}

static void compareSteps(Reporter& r, const Scene& sc, IbmSolver& s, IbmSolver& ref, const Box& b) {
  constexpr int STEPS = 5;
  for (int i = 0; i < STEPS; ++i) {
    s.step();
    ref.step();
  }
  const double tol = r.size == 1 ? 0.0 : 1e-8;
  double umax = 0.0;
  const char* names[3] = {"u after 5 steps", "v after 5 steps", "w after 5 steps"};
  for (int c = 0; c < 3; ++c) {
    const Field g = ref.getVelocity(c);
    for (double v : g)
      umax = std::max(umax, std::fabs(v));
    r.check(sc, names[c], compare(s.getVelocity(c), cut(g, b)), tol);
  }
  if (r.rank == 0)
    std::printf("  [%s, np=%d] largest velocity %.3e\n", sc.name, r.size, umax);
}

// The colour that a given velocity carries through the open faces. The velocity is the same in
// every plane z, so it has no divergence and no pressure solve enters.
static void compareCarried(Reporter& r, const Scene& sc, IbmSolver& s, IbmSolver& ref,
                           const Box& b) {
  Field w((std::size_t)NX * NY * NZ);
  for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
      for (int x = 0; x < NX; ++x)
        w[at(x, y, z)] = columnSpeed(x, y);
  s.setVelocity(2, cut(w, b));
  ref.setVelocity(2, w);
  s.setDt(3.0);
  ref.setDt(3.0);
  for (int i = 0; i < 8; ++i) {
    s.advectVof();
    ref.advectVof();
  }
  r.check(sc, "carried colour", compare(s.getVof(), cut(ref.getVof(), b)), 0.0);
  compareFill(r, sc, s, ref, b);
}

// Full steps, long enough for the flow to turn at the outflow face: colour, u, v, w.
static std::array<Difference, 4> openSteps(IbmSolver& s, IbmSolver& ref, const Box& b) {
  for (int i = 0; i < 30; ++i) {
    s.step();
    ref.step();
  }
  std::array<Difference, 4> d{compare(s.getVof(), cut(ref.getVof(), b))};
  for (int c = 0; c < 3; ++c)
    d[c + 1] = compare(s.getVelocity(c), cut(ref.getVelocity(c), b));
  return d;
}

static void checkOpenSteps(Reporter& r, const Scene& sc, const std::array<Difference, 4>& d,
                           double tol) {
  const char* names[4] = {"colour, 30 steps", "u, 30 steps", "v, 30 steps", "w, 30 steps"};
  for (int q = 0; q < 4; ++q)
    r.check(sc, names[q], d[q], tol);
}

static void compareOpenSteps(Reporter& r, const Scene& sc, IbmSolver& s, IbmSolver& ref,
                             const Box& b) {
  checkOpenSteps(r, sc, openSteps(s, ref, b), r.size == 1 ? 0.0 : 1e-12);
}

static void shiftEdge(Reporter& r, const Scene& sc, const Field& sdf, const Field& colour) {
  IbmSolver ref(NX, NY, NZ);
  setup(ref, WHOLE, sc, sdf, colour);
  const Field want = ref.getVofFilledColour();
  Difference worst;
  for (int q = 1; q <= 8; ++q) {
    IbmSolver s(NX, NY, NZ);
    const int sx = 3 * q, sy = (5 * q) % NY, sz = (2 * q) % NZ;
    setup(s, WHOLE, sc, shifted(sdf, sx, sy, sz), shifted(colour, sx, sy, sz));
    const Difference d = compare(s.getVofFilledColour(), shifted(want, sx, sy, sz));
    worst.cells = std::max(worst.cells, d.cells);
    worst.largest = std::max(worst.largest, d.largest);
  }
  r.check(sc, "edge shifted", worst, 0.0);
}

// A spherical cap of THETA on the wall -z, its shape at rest. The angle follows from the volume and
// the height on the axis.
namespace cap {
constexpr int N = 32, H = 24, STEPS = 300;
constexpr double R = 12.0;

static double coverage(int x, int y, int z) {
  const double zc = -R * std::cos(THETA * std::acos(-1.0) / 180.0);
  int in = 0;
  for (int k = 0; k < 64; ++k) {
    const double dx = x + (k % 4 + 0.5) / 4 - N / 2, dy = y + (k / 4 % 4 + 0.5) / 4 - N / 2,
                 dz = z + (k / 16 + 0.5) / 4 - zc;
    in += dx * dx + dy * dy + dz * dz < R * R;
  }
  return in / 64.0;
}

static double angleAtRest(IbmSolver& s, const Box& b, MPI_Comm comm) {
  Field c;
  c.reserve((std::size_t)b.n[0] * b.n[1] * b.n[2]);
  for (int z = 0; z < b.n[2]; ++z)
    for (int y = 0; y < b.n[1]; ++y)
      for (int x = 0; x < b.n[0]; ++x)
        c.push_back(coverage(x + b.o[0], y + b.o[1], z + b.o[2]));
  s.setAdvection(false);
  s.setRho(1.0);
  s.setMu(0.5);
  s.setDomainBc(4, WALL, 0, 0, 0);
  s.setDomainBc(5, WALL, 0, 0, 0);
  s.setPressureGeometry(Field(c.size(), 10.0));
  s.enableVof();
  s.setVof(c);
  s.setSurfaceTension(1.0);
  s.setContactAngle(THETA);
  s.setDt(0.15 * s.capillaryDt());
  for (int i = 0; i < STEPS; ++i)
    s.step();
  c = s.getVof();
  double mine[2] = {0.0, 0.0}, all[2];  // volume, and height on the axis
  std::size_t i = 0;
  for (int z = 0; z < b.n[2]; ++z)
    for (int y = b.o[1]; y < b.o[1] + b.n[1]; ++y)
      for (int x = b.o[0]; x < b.o[0] + b.n[0]; ++x, ++i) {
        mine[0] += c[i];
        if ((x == N / 2 - 1 || x == N / 2) && (y == N / 2 - 1 || y == N / 2))
          mine[1] += 0.25 * c[i];
      }
  MPI_Allreduce(mine, all, 2, MPI_DOUBLE, MPI_SUM, comm);
  const double pi = std::acos(-1.0), h = all[1];
  const double footprint = (6.0 * all[0] / (pi * h) - h * h) / 3.0;
  return 2.0 * std::atan(h / std::sqrt(footprint)) * 180.0 / pi;
}
}  // namespace cap

static Box blockOf(const peclet::core::decomp::BlockDecomposer<3>& dec, int rank) {
  const auto blk = dec.block((std::size_t)rank);
  Box b;
  for (int a = 0; a < 3; ++a) {
    b.o[a] = (int)blk.origin[a];
    b.n[a] = (int)blk.size[a];
  }
  return b;
}

static void compareCap(Reporter& r) {
  const auto dec =
      peclet::flow::CutcellMG::decomposition((std::size_t)r.size, cap::N, cap::N, cap::H);
  const Box b = blockOf(dec, r.rank);
  IbmSolver s(b.n[0], b.n[1], b.n[2]), ref(cap::N, cap::N, cap::H);
  s.initMpi(dec, MPI_COMM_WORLD);
  const double angle = cap::angleAtRest(s, b, MPI_COMM_WORLD);
  const double single =
      cap::angleAtRest(ref, Box{{0, 0, 0}, {cap::N, cap::N, cap::H}}, MPI_COMM_SELF);
  const bool ok = std::fabs(angle - single) <= (r.size == 1 ? 0.0 : 0.5);
  r.failed = r.failed || !ok;
  if (r.rank == 0)
    std::printf(
        "  [cap on a domain wall, np=%d] angle after %d steps %.4f, without initMpi %.4f  %s\n",
        r.size, cap::STEPS, angle, single, ok ? "ok" : "FAIL");
}

static void compareOpenFaces(Reporter& r, const peclet::core::decomp::BlockDecomposer<3>& dec) {
  struct Case {
    const char* name;
    Faces faces;
    bool profile;
    decltype(&compareCarried) compareRun;
  };
  const Case cases[] = {{"two outflow faces", OUTLETS, false, compareCarried},
                        {"backflow", OPEN, false, compareOpenSteps},
                        {"backflow, side walls", OPEN_WALLED, false, compareOpenSteps}};
  const Box b = blockOf(dec, r.rank);
  const Field colour = colourField(Colour::smooth);
  for (const Case& k : cases) {
    const Scene sc{k.name, k.faces, Solid::none, Colour::smooth, false, k.profile, false};
    IbmSolver s(b.n[0], b.n[1], b.n[2]), ref(NX, NY, NZ);
    s.initMpi(dec, MPI_COMM_WORLD);
    setup(s, b, sc, {}, colour);
    setup(ref, WHOLE, sc, {}, colour);
    k.compareRun(r, sc, s, ref, b);
  }
}

// Outflow on the high face. The limit is measured: the backflow colour may leave a difference of at
// most 10 times that of the same scene without it, and never more than 1e-11.
static void compareOutflowUp(Reporter& r, const peclet::core::decomp::BlockDecomposer<3>& dec) {
  const Box b = blockOf(dec, r.rank);
  const Field colour = colourField(Colour::smooth);
  Scene sc{"up, no backflow", OPEN_UP, Solid::none, Colour::smooth, false, false, false, false};
  double tol = r.size == 1 ? 0.0 : 1e-11;
  for (const bool backflow : {false, true}) {
    sc.backflow = backflow;
    if (backflow)
      sc.name = "backflow, up";
    IbmSolver s(b.n[0], b.n[1], b.n[2]), ref(NX, NY, NZ);
    s.initMpi(dec, MPI_COMM_WORLD);
    setup(s, b, sc, {}, colour);
    setup(ref, WHOLE, sc, {}, colour);
    const auto d = openSteps(s, ref, b);
    checkOpenSteps(r, sc, d, tol);
    double largest = 0.0;
    for (const Difference& q : d)
      largest = std::max(largest, overRanks(q).largest);
    tol = std::min(tol, 10.0 * largest);
    if (r.rank == 0 && !backflow)
      std::printf("  [up, np=%d] largest difference without backflow %.3e, limit with it %.3e\n",
                  r.size, largest, tol);
  }
}

static bool run(unsigned seed) {
  Reporter r;
  MPI_Comm_rank(MPI_COMM_WORLD, &r.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &r.size);
  const auto dec = peclet::flow::CutcellMG::decomposition((std::size_t)r.size, NX, NY, NZ);
  const Box b = blockOf(dec, r.rank);
  int depth = NZ;
  MPI_Allreduce(&b.n[2], &depth, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (r.rank == 0)
    std::printf("VOF BAND REACH MPI np=%d  grid %dx%dx%d  block %dx%dx%d\n", r.size, NX, NY, NZ,
                b.n[0], b.n[1], b.n[2]);
  if (depth != NZ) {
    if (r.rank == 0)
      std::printf("  FAIL: a rank edge must be perpendicular to the open faces\n");
    r.failed = true;
  }
  const Field sdf = bedSdf(seed);
  using enum Solid;
  using enum Colour;
  const Scene scenes[] = {{"periodic", ALL_PERIODIC, bed, smooth, false},
                          {"trace", ALL_PERIODIC, bed, trace, false},
                          {"open", OPEN, bed, smooth, false},
                          {"open trace", OPEN, bed, trace, false},
                          {"dynamic", ALL_PERIODIC, bed, smooth, true},
                          {"open dynamic", OPEN, bed, smooth, true},
                          {"domain walls", WALLS, none, smooth, false},
                          {"domain walls, trace", WALLS, none, trace, false},
                          {"domain walls that meet", EDGES, none, smooth, false},
                          {"box of domain walls", BOX, none, smooth, false},
                          {"domain walls and bed", WALLS, bed, smooth, false},
                          {"box and bed, trace", BOX, bed, trace, false},
                          {"domain walls, open ends", CHANNEL, none, smooth, false},
                          {"domain walls and bed, dynamic", WALLS, bed, smooth, true}};
  for (const Scene& sc : scenes) {
    const Field colour = colourField(sc.colour);
    IbmSolver s(b.n[0], b.n[1], b.n[2]), ref(NX, NY, NZ);
    s.initMpi(dec, MPI_COMM_WORLD);
    setup(s, b, sc, sdf, colour);
    setup(ref, WHOLE, sc, sdf, colour);
    compareFill(r, sc, s, ref, b);
    if (sc.colour == Colour::smooth && !sc.dynamic)
      compareSteps(r, sc, s, ref, b);
    if (r.size == 1 && sc.faces == ALL_PERIODIC && !sc.dynamic)
      shiftEdge(r, sc, sdf, colour);
  }
  compareOpenFaces(r, dec);
  compareOutflowUp(r, dec);
  compareCap(r);
  if (r.rank == 0)
    std::printf(r.failed ? "VOF BAND REACH MPI: FAILED\n"
                         : "VOF BAND REACH MPI: all checks passed\n");
  return r.failed;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  const bool failed = run(argc > 1 ? (unsigned)std::atoi(argv[1]) : 3u);
  Kokkos::finalize();
  MPI_Finalize();
  return failed ? 1 : 0;
}
