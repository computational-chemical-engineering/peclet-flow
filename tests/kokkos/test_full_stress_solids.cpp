// flow — the transpose term of the full viscous stress next to immersed solids on a real cut-cell
// geometry: doc/vof_viscous_stress_solids.md, gate G-A0 as amended by S2.3 (WO-A1).
//
//   (default, ctest)  G-A0(i). mu = mu0 everywhere except one cell >= 6 cells from the solid at
//       mu0 (1 + 1e-3), so the global uniformity skip is off; a random u^n. On the sphere array
//       (8 spheres R = 0.18 N, N = 32) and on oblique plane slabs (normal (1, 2, 0)/sqrt 5,
//       N = 64, nz = 4), every incomplete row (a regular row that lost at least one element to the
//       regular-node rule, §3.4) outside that cell's stencil must receive exactly 0.0. PASS: the
//       count of nonzero such rows is 0 on both geometries (and incomplete rows exist).
//   record <dump.npz> <out.bin>   G-A0(ii), S2.3 step 1. The 10x mu(x) sphere array of the WO-A0
//       dump (tests/study/full_stress_solids.py dump): T_c(u^n) for every dumped state u^n
//       (n = 0..3) and c = 0..2, plus the three regular-node masks, to a raw binary.
//   compare <dump.npz> <rec.bin>  G-A0(ii), S2.3 step 3: the same evaluation; complete rows must be
//       bitwise equal to the record (and the masks identical). Incomplete rows are counted.
//
// The geometry is built the way the solver builds it for a single periodic block (G = 2): the
// inner SDF periodically wrapped (setSolidUploadSdf), per component the cut-cell overlay
// (buildIbmOverlay<0>, point-value scheme, no slip, no exact crossings) and the solid mask
// (ibmSolidMask) at the staggered offset, the regular-node mask = not solid and not cut, its
// ghosts wrapped (buildFullStressRegMasks); mu and u^n periodically wrapped (fillMuGhosts,
// fillVelGhostsTo). T is the production kernel addFullStressRhs<VarFaceProps, true> into a zeroed
// RHS with rs = 1 and w_c = 1 (cell units), i.e. the transpose term itself.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <Kokkos_Core.hpp>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "face_props.hpp"
#include "full_stress.hpp"
#include "grid_layout.hpp"  // Staggered::offset; mac_ibm.hpp (buildIbmOverlay, ibmSolidMask)

using namespace peclet::flow;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
  std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
  if (!ok)
    ++failures;
}

// ---- a minimal reader for numpy's np.savez (ZIP_STORED members, float64; C or Fortran order)
// ---------
struct Npz {
  std::map<std::string, std::vector<double>> a;
  std::map<std::string, std::array<long, 3>> shape;
};

std::uint32_t le32(const unsigned char* p) {
  return (std::uint32_t)p[0] | ((std::uint32_t)p[1] << 8) | ((std::uint32_t)p[2] << 16) |
         ((std::uint32_t)p[3] << 24);
}
std::uint16_t le16(const unsigned char* p) {
  return (std::uint16_t)(p[0] | (p[1] << 8));
}

Npz readNpz(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  std::vector<unsigned char> z((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
  Npz out;
  std::size_t p = 0;
  while (p + 30 <= z.size() && le32(&z[p]) == 0x04034b50u) {
    const unsigned char* h = &z[p];
    if (le16(h + 8) != 0 || (le16(h + 6) & 0x8))
      throw std::runtime_error("npz member is compressed or streamed: use np.savez");
    std::uint64_t csz = le32(h + 18);
    const std::uint16_t nl = le16(h + 26), el = le16(h + 28);
    if (csz == 0xFFFFFFFFu) {  // zip64 (np.savez forces it): sizes in the 0x0001 extra field
      const unsigned char* x = h + 30 + nl;
      bool found = false;
      for (std::size_t o = 0; o + 4 <= el;) {
        const std::uint16_t id = le16(x + o), sz = le16(x + o + 2);
        if (id == 0x0001 && sz >= 16) {  // uncompressed size, then compressed size (8 B each)
          csz = (std::uint64_t)le32(x + o + 12) | ((std::uint64_t)le32(x + o + 16) << 32);
          found = true;
          break;
        }
        o += 4 + (std::size_t)sz;
      }
      if (!found)
        throw std::runtime_error("npz member without its zip64 sizes");
    }
    std::string name((const char*)h + 30, nl);
    const std::size_t d = p + 30 + nl + el;
    const unsigned char* q = &z[d];
    if (std::memcmp(q, "\x93NUMPY", 6) != 0)
      throw std::runtime_error("not an .npy member: " + name);
    const int major = q[6];
    const std::size_t hl = (major == 1) ? le16(q + 8) : le32(q + 8);
    const std::size_t ho = (major == 1) ? 10 : 12;
    const std::string hdr((const char*)q + ho, hl);
    if (hdr.find("'<f8'") == std::string::npos)
      throw std::runtime_error("member " + name + " is not a float64 array");
    const bool fortran = hdr.find("'fortran_order': True") != std::string::npos;
    const auto s0 = hdr.find('(', hdr.find("'shape'")), s1 = hdr.find(')', s0);
    std::array<long, 3> sh{1, 1, 1};
    {
      std::string t = hdr.substr(s0 + 1, s1 - s0 - 1);
      int k = 0;
      std::size_t b = 0;
      while (k < 3 && b < t.size()) {
        const std::size_t c = t.find(',', b);
        const std::string tok = t.substr(b, (c == std::string::npos ? t.size() : c) - b);
        if (tok.find_first_of("0123456789") != std::string::npos)
          sh[k++] = std::stol(tok);
        if (c == std::string::npos)
          break;
        b = c + 1;
      }
    }
    const std::size_t n = (std::size_t)(sh[0] * sh[1] * sh[2]);
    if (ho + hl + 8 * n != csz)
      throw std::runtime_error("member " + name + ": size mismatch");
    std::vector<double> v(n);
    std::memcpy(v.data(), q + ho + hl, 8 * n);
    if (!fortran) {  // C order (last index fastest): reorder to the solver's x-fastest layout
      std::vector<double> w(n);
      for (long a = 0; a < sh[0]; ++a)
        for (long b = 0; b < sh[1]; ++b)
          for (long c = 0; c < sh[2]; ++c)
            w[(std::size_t)(a + sh[0] * (b + sh[1] * c))] =
                v[(std::size_t)((a * sh[1] + b) * sh[2] + c)];
      v.swap(w);
    }
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0)
      name.resize(name.size() - 4);
    out.a[name] = std::move(v);
    out.shape[name] = sh;
    p = d + csz;
  }
  return out;
}

// ---- one periodic block of inner cells n[3] with the solver's ghost width G = 2 ---------------
struct Block {
  int n[3];
  int g = 2;
  int e[3];
  long st[3];
  long cells;
  Block(int nx, int ny, int nz) {
    n[0] = nx, n[1] = ny, n[2] = nz;
    for (int a = 0; a < 3; ++a)
      e[a] = n[a] + 2 * g;
    st[0] = 1, st[1] = e[0], st[2] = (long)e[0] * e[1];
    cells = (long)e[0] * e[1] * e[2];
  }
  C3 c3() const { return C3{e[0], e[1], e[2]}; }
  bool inner(long i) const {
    const int z = (int)(i / st[2]), y = (int)((i / st[1]) % e[1]), x = (int)(i % e[0]);
    return x >= g && x < e[0] - g && y >= g && y < e[1] - g && z >= g && z < e[2] - g;
  }
  // The inner field f (x-fastest, n[0] n[1] n[2] values) embedded with periodic ghosts.
  template <class T>
  std::vector<T> wrap(const std::vector<T>& f) const {
    if ((long)f.size() != (long)n[0] * n[1] * n[2])
      throw std::runtime_error("inner field size mismatch");
    std::vector<T> out(cells);
    for (int z = 0; z < e[2]; ++z)
      for (int y = 0; y < e[1]; ++y)
        for (int x = 0; x < e[0]; ++x) {
          auto w = [&](int q, int a) { return (((q - g) % n[a]) + n[a]) % n[a]; };
          out[(long)x + y * st[1] + z * st[2]] =
              f[(std::size_t)w(x, 0) + (std::size_t)n[0] * (w(y, 1) + (std::size_t)n[1] * w(z, 2))];
        }
    return out;
  }
};

template <class V>
auto toHost(const V& d) {
  auto m = Kokkos::create_mirror_view(d);
  Kokkos::deep_copy(m, d);
  using T = typename V::non_const_value_type;
  std::vector<T> h(d.extent(0));
  for (std::size_t i = 0; i < h.size(); ++i)
    h[i] = m(i);
  return h;
}
CCField toDev(const std::vector<double>& h, const char* name) {
  CCField d(name, h.size());
  auto m = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < h.size(); ++i)
    m(i) = h[i];
  Kokkos::deep_copy(d, m);
  return d;
}

// The three regular-node masks (ghosts wrapped) of the inner SDF, as buildFullStressRegMasks
// derives them from the overlays of buildVelocityOverlays (single periodic block, cell units).
void regMasks(const Block& b, const std::vector<double>& sdfInner, std::vector<std::uint8_t>* reg) {
  const CCField sdf = toDev(b.wrap(sdfInner), "sdf");
  const int maxCut = b.n[0] * b.n[1] * b.n[2];
  for (int c = 0; c < 3; ++c) {
    const Off3 off = Staggered::offset(c);
    using FV = Kokkos::View<MReal*, CCMem>;
    const IbmOverlay ov{Kokkos::View<int*, CCMem>("ci", maxCut),
                        Kokkos::View<int*, CCMem>("nb", maxCut),
                        FV("dr", maxCut),
                        Kokkos::View<int*, CCMem>("dc", (std::size_t)maxCut * 6),
                        FV("K", (std::size_t)maxCut * 6),
                        FV("M", (std::size_t)maxCut * 6),
                        FV("X", (std::size_t)maxCut * 6),
                        FV("Nbc", (std::size_t)maxCut * 6),
                        FV("R", (std::size_t)maxCut * 6)};
    Kokkos::View<int*, CCMem> idMap("idMap", b.cells);
    Kokkos::View<int, CCMem> counter("cnt");
    const int nCut =
        buildIbmOverlay<0>(CCConst(sdf), b.c3(), b.g, off, /*Dirichlet*/ 0, ov, idMap, counter,
                           CCConst(), CCConst(), CCConst(), C3{b.n[0], b.n[1], b.n[2]}, (mreal)0.0,
                           -1, Kokkos::View<int, CCMem>(), (mreal)1.0, (mreal)1.0, (mreal)1.0);
    CCField mask("mask", b.cells);
    ibmSolidMask(mask, CCConst(sdf), b.c3(), off);
    Kokkos::fence();
    const auto m = toHost(mask);
    const auto ci = toHost(ov.cell_index);
    std::vector<std::uint8_t> r(b.cells);
    for (long i = 0; i < b.cells; ++i)
      r[i] = (m[i] == 0.0) ? 1 : 0;
    for (int k = 0; k < nCut; ++k)
      r[ci[k]] = 0;
    // the ghost ring is the periodic copy of the inner mask (fillPropGhosts, edges included)
    std::vector<std::uint8_t> in((std::size_t)maxCut);
    for (int z = 0; z < b.n[2]; ++z)
      for (int y = 0; y < b.n[1]; ++y)
        for (int x = 0; x < b.n[0]; ++x)
          in[(std::size_t)x + (std::size_t)b.n[0] * (y + (std::size_t)b.n[1] * z)] =
              r[(long)(x + b.g) + (y + b.g) * b.st[1] + (z + b.g) * b.st[2]];
    reg[c] = b.wrap(in);
  }
}

// T_c(u^n), c = 0..2: the production kernel on the wrapped fields, into a zeroed RHS, rs = 1.
std::array<std::vector<double>, 3> evalT(const Block& b, const std::vector<double>& muInner,
                                         const std::vector<double>* uInner,
                                         const std::vector<std::uint8_t>* reg) {
  const CCField mu = toDev(b.wrap(muInner), "mu");
  CCField vd[3];
  for (int a = 0; a < 3; ++a)
    vd[a] = toDev(b.wrap(uInner[a]), "v");
  const CCConst v[3] = {CCConst(vd[0]), CCConst(vd[1]), CCConst(vd[2])};
  RegConst rr[3];
  for (int a = 0; a < 3; ++a) {
    RegMask r("reg", b.cells);
    auto m = Kokkos::create_mirror_view(r);
    for (long i = 0; i < b.cells; ++i)
      m(i) = reg[a][i];
    Kokkos::deep_copy(r, m);
    rr[a] = r;
  }
  CCField rs("rs", b.cells);
  Kokkos::deep_copy(rs, 1.0);
  std::array<std::vector<double>, 3> out;
  for (int c = 0; c < 3; ++c) {
    VarFaceProps fp;  // makeFaceProps(c) on the variable-property path: arithmetic mu, staggered
    fp.haveMu = true;
    fp.mu = CCConst(mu);
    fp.msc = b.st[c];
    fp.sc = b.st[c];
    fp.harmMu = false;
    CCField bb("bb", b.cells);
    addFullStressRhs<VarFaceProps, true>(c, bb, CCConst(rs), v, fp, b.c3(), b.g, 1.0,
                                         /*skipLoC=*/false, rr);
    Kokkos::fence();
    out[c] = toHost(bb);
  }
  return out;
}

// §3.4 flags of row (c, i): all six elements included.
bool rowComplete(const Block& b, const std::vector<std::uint8_t>* reg, int c, long i) {
  const int a1 = (c == 0) ? 1 : 0, a2 = (c == 2) ? 1 : 2;
  const long sc = b.st[c], s1 = b.st[a1], s2 = b.st[a2];
  const auto& rc = reg[c];
  const auto& ra1 = reg[a1];
  const auto& ra2 = reg[a2];
  return rc[i + sc] && rc[i - sc] && rc[i + s1] && ra1[i + s1] && ra1[i + s1 - sc] && rc[i - s1] &&
         ra1[i] && ra1[i - sc] && rc[i + s2] && ra2[i + s2] && ra2[i + s2 - sc] && rc[i - s2] &&
         ra2[i] && ra2[i - sc];
}

struct Record {
  int N = 0, nStates = 0;
  long cells = 0;
  std::vector<std::vector<double>> T;  // [n * 3 + c]
  std::vector<std::uint8_t> reg[3];
};

Record evaluateDump(const std::string& path) {
  const Npz d = readNpz(path);
  const auto sh = d.shape.at("mu");
  const int N = (int)sh[0];
  if (sh[1] != N || sh[2] != N)
    throw std::runtime_error("expected an N^3 dump");
  const Block b(N, N, N);
  Record r;
  r.N = N;
  regMasks(b, d.a.at("sdf"), r.reg);
  for (int n = 0; d.a.count("u" + std::to_string(n)); ++n) {
    const std::vector<double> un[3] = {d.a.at("u" + std::to_string(n)),
                                       d.a.at("v" + std::to_string(n)),
                                       d.a.at("w" + std::to_string(n))};
    const auto T = evalT(b, d.a.at("mu"), un, r.reg);
    for (int c = 0; c < 3; ++c)
      r.T.push_back(T[c]);
    ++r.nStates;
  }
  r.cells = b.cells;
  return r;
}

void writeRecord(const Record& r, const std::string& path) {
  std::ofstream f(path, std::ios::binary);
  const char magic[8] = {'F', 'S', 'S', 'T', 'R', 'E', 'C', '1'};
  f.write(magic, 8);
  const std::int64_t hdr[3] = {r.N, r.nStates, r.cells};
  f.write((const char*)hdr, sizeof(hdr));
  for (int c = 0; c < 3; ++c)
    f.write((const char*)r.reg[c].data(), (std::streamsize)r.reg[c].size());
  for (const auto& t : r.T)
    f.write((const char*)t.data(), (std::streamsize)(8 * t.size()));
  if (!f)
    throw std::runtime_error("cannot write " + path);
}

Record readRecord(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  char magic[8];
  f.read(magic, 8);
  if (!f || std::memcmp(magic, "FSSTREC1", 8) != 0)
    throw std::runtime_error("not a T record: " + path);
  std::int64_t hdr[3];
  f.read((char*)hdr, sizeof(hdr));
  Record r;
  r.N = (int)hdr[0], r.nStates = (int)hdr[1], r.cells = hdr[2];
  for (int c = 0; c < 3; ++c) {
    r.reg[c].resize(r.cells);
    f.read((char*)r.reg[c].data(), r.cells);
  }
  r.T.assign(3 * r.nStates, std::vector<double>(r.cells));
  for (auto& t : r.T)
    f.read((char*)t.data(), 8 * r.cells);
  if (!f)
    throw std::runtime_error("truncated T record: " + path);
  return r;
}

std::vector<double> sphereArraySdf(int N) {
  const double R = 0.18 * N, cs[2] = {0.25 * N, 0.75 * N};
  std::vector<double> sdf((std::size_t)N * N * N, 1e30);
  for (int z = 0; z < N; ++z)
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        double& f = sdf[(std::size_t)x + (std::size_t)N * (y + (std::size_t)N * z)];
        for (double sx : cs)
          for (double sy : cs)
            for (double sz : cs) {
              double d[3] = {x + 0.5 - sx, y + 0.5 - sy, z + 0.5 - sz};
              for (double& q : d)
                q -= N * std::nearbyint(q / N);
              f = std::min(f, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) - R);
            }
      }
  return sdf;
}

// G-A2's oblique slabs (full_stress_solids.py channel): n = (1, 2, 0)/sqrt 5, period P = N/sqrt 5,
// fluid gap H = 0.7 P; sdf = min(n', H - n'), n' the lower-wall distance extended to the slab
// middle.
std::vector<double> slabSdf(int N, int nz) {
  const double sq5 = std::sqrt(5.0), P = N / sq5, H = 0.7 * P;
  std::vector<double> sdf((std::size_t)N * N * nz);
  for (int z = 0; z < nz; ++z)
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        double sv = std::fmod((x + 0.5 + 2.0 * (y + 0.5)) / sq5, P);
        if (sv < 0.0)
          sv += P;
        const double np = (sv < H + 0.15 * P) ? sv : sv - P;
        sdf[(std::size_t)x + (std::size_t)N * (y + (std::size_t)N * z)] = std::min(np, H - np);
      }
  return sdf;
}

int cmdRecord(const std::string& npz, const std::string& out) {
  const Record r = evaluateDump(npz);
  writeRecord(r, out);
  const Block b(r.N, r.N, r.N);
  long nReg = 0, nInc = 0, nIncNz = 0;
  double maxAbs = 0.0;
  for (int n = 0; n < r.nStates; ++n)
    for (int c = 0; c < 3; ++c)
      for (long i = 0; i < b.cells; ++i) {
        if (!b.inner(i))
          continue;
        const double t = r.T[n * 3 + c][i];
        maxAbs = std::max(maxAbs, std::fabs(t));
        if (!r.reg[c][i])
          continue;
        ++nReg;
        if (!rowComplete(b, r.reg, c, i)) {
          ++nInc;
          nIncNz += (t != 0.0);
        }
      }
  std::printf(
      "record: N %d, states %d, regular rows %ld, incomplete rows %ld (nonzero %ld), "
      "max|T| %.6e -> %s\n",
      r.N, r.nStates, nReg, nInc, nIncNz, maxAbs, out.c_str());
  return 0;
}

int cmdCompare(const std::string& npz, const std::string& rec) {
  const Record ref = readRecord(rec);
  const Record r = evaluateDump(npz);
  check(r.N == ref.N && r.nStates == ref.nStates && r.cells == ref.cells, "record shape");
  if (failures)
    return 1;
  bool masks = true;
  for (int c = 0; c < 3; ++c)
    masks = masks && (r.reg[c] == ref.reg[c]);
  check(masks, "regular-node masks identical to the record");
  const Block b(r.N, r.N, r.N);
  long nComp = 0, compDiff = 0, nInc = 0, incDiff = 0, other = 0;
  double incMaxRel = 0.0;
  for (int n = 0; n < r.nStates; ++n)
    for (int c = 0; c < 3; ++c) {
      const auto& t = r.T[n * 3 + c];
      const auto& t0 = ref.T[n * 3 + c];
      double scale = 0.0;
      for (long i = 0; i < r.cells; ++i)
        scale = std::max(scale, std::fabs(t0[i]));
      for (long i = 0; i < r.cells; ++i) {
        if (!b.inner(i) || !ref.reg[c][i]) {
          other += (std::memcmp(&t[i], &t0[i], 8) != 0);
          continue;
        }
        if (rowComplete(b, ref.reg, c, i)) {
          ++nComp;
          compDiff += (std::memcmp(&t[i], &t0[i], 8) != 0);
        } else {
          ++nInc;
          incDiff += (std::memcmp(&t[i], &t0[i], 8) != 0);
          if (scale > 0.0)
            incMaxRel = std::max(incMaxRel, std::fabs(t[i] - t0[i]) / scale);
        }
      }
    }
  std::printf(
      "compare: complete rows %ld, bitwise-different %ld | incomplete rows %ld, different "
      "%ld (max |dT|/max|T_ref| %.3e) | non-regular/ghost values different %ld\n",
      nComp, compDiff, nInc, incDiff, incMaxRel, other);
  check(compDiff == 0, "G-A0(ii): complete rows bitwise equal to the record");
  check(other == 0, "non-regular rows and ghosts receive nothing, as recorded");
  std::printf("full_stress_solids compare: %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}

// The S1.3 debug check (countMuRefViolations, run by the solver under !NDEBUG): 0 violations on
// this geometry, and >= 1 once a sentinel is planted in a cell mu* reads on an incomplete row.
void muRefCheck(const Block& b, const std::vector<double>& muInner,
                const std::vector<std::uint8_t>* reg) {
  RegConst rr[3];
  for (int a = 0; a < 3; ++a) {
    RegMask r("reg", b.cells);
    auto m = Kokkos::create_mirror_view(r);
    for (long i = 0; i < b.cells; ++i)
      m(i) = reg[a][i];
    Kokkos::deep_copy(r, m);
    rr[a] = r;
  }
  auto count = [&](const std::vector<double>& muG) {
    const CCField mu = toDev(muG, "mu");
    double lo = 0.0, hi = 0.0;
    muRangeFluid(CCConst(mu), rr, b.c3(), b.g, lo, hi);
    long bad = 0;
    for (int c = 0; c < 3; ++c)
      bad += countMuRefViolations(c, CCConst(mu), rr, b.c3(), b.g, false, lo, hi);
    return bad;
  };
  std::vector<double> muG = b.wrap(muInner);
  const long clean = count(muG);
  long first = -1;  // the first incomplete u-row
  for (long i = 0; i < b.cells && first < 0; ++i)
    if (b.inner(i) && reg[0][i] && !rowComplete(b, reg, 0, i))
      first = i;
  muG[first] = -1.0;  // a solid sentinel (mu <= 0) in cell i of that row; an inner read
  const long planted = count(muG);
  std::printf("    S1.3 mu* check: violations %ld clean, %ld with a planted sentinel\n", clean,
              planted);
  check(clean == 0, "S1.3: mu* reads the fluid's mu on every incomplete row");
  check(planted >= 1, "S1.3: the check sees a planted sentinel (sensitivity)");
}

// ---- G-A0(i) -----------------------------------------------------------------------------------
// One geometry: count nonzero incomplete rows outside the bumped cell's stencil.
void uniformCase(const char* name, int nx, int ny, int nz, const std::vector<double>& sdf) {
  const double mu0 = 0.1;
  // The bumped cell: the largest SDF (farthest from the solid), first in x-fastest order.
  long kb = 0;
  for (long k = 1; k < (long)sdf.size(); ++k)
    if (sdf[k] > sdf[kb])
      kb = k;
  std::vector<double> mu(sdf.size(), mu0);
  mu[kb] = mu0 * (1.0 + 1e-3);
  std::mt19937_64 rng(20261213);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  std::vector<double> un[3];
  for (int c = 0; c < 3; ++c) {
    un[c].resize(sdf.size());
    for (auto& v : un[c])
      v = U(rng);
  }
  const Block b(nx, ny, nz);
  std::vector<std::uint8_t> reg[3];
  regMasks(b, sdf, reg);
  const auto T = evalT(b, mu, un, reg);
  // The bumped cell and its periodic images in block coordinates (ghost copies included).
  const int kx = (int)(kb % nx), ky = (int)((kb / nx) % ny), kz = (int)(kb / ((long)nx * ny));
  auto isBump = [&](long j) {
    const int z = (int)(j / b.st[2]), y = (int)((j / b.st[1]) % b.e[1]), x = (int)(j % b.e[0]);
    auto w = [&](int q, int a) { return (((q - b.g) % b.n[a]) + b.n[a]) % b.n[a]; };
    return w(x, 0) == kx && w(y, 1) == ky && w(z, 2) == kz;
  };
  long nInc = 0, nNz = 0, nStencil = 0;
  double maxAbs = 0.0;
  for (int c = 0; c < 3; ++c) {
    const int a1 = (c == 0) ? 1 : 0, a2 = (c == 2) ? 1 : 2;
    const long sc = b.st[c], s1 = b.st[a1], s2 = b.st[a2];
    for (long i = 0; i < b.cells; ++i) {
      if (!b.inner(i) || !reg[c][i] || rowComplete(b, reg, c, i))
        continue;
      // The row's ten mu cells: i, i - sc, and i +- s_a, i +- s_a - sc for a = a1, a2.
      const long cells[10] = {i,           i - sc, i + s1,      i + s1 - sc, i - s1,
                              i - s1 - sc, i + s2, i + s2 - sc, i - s2,      i - s2 - sc};
      if (std::any_of(cells, cells + 10, isBump)) {
        ++nStencil;
        continue;
      }
      ++nInc;
      if (T[c][i] != 0.0) {
        ++nNz;
        maxAbs = std::max(maxAbs, std::fabs(T[c][i]));
      }
    }
  }
  std::printf(
      "(i) %s: bumped cell at distance %.3f from the solid; incomplete rows %ld (+%ld in the "
      "bump's stencil), nonzero %ld, max|T| %.3e\n",
      name, sdf[kb], nInc, nStencil, nNz, maxAbs);
  check(sdf[kb] >= 6.0, "the bumped cell is >= 6 cells from the solid");
  check(nInc > 0, "incomplete rows exist");
  check(nNz == 0, "G-A0(i): every incomplete row outside the bump's stencil is exactly 0.0");
  muRefCheck(b, mu, reg);
}

int cmdUniform() {
  uniformCase("sphere array N=32", 32, 32, 32, sphereArraySdf(32));
  uniformCase("oblique slabs N=64 nz=4", 64, 64, 4, slabSdf(64, 4));
  std::printf("full_stress_solids: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    const std::string mode = (argc > 1) ? argv[1] : "";
    if (mode == "record" && argc == 4)
      rc = cmdRecord(argv[2], argv[3]);
    else if (mode == "compare" && argc == 4)
      rc = cmdCompare(argv[2], argv[3]);
    else if (argc == 1 || mode.rfind("--kokkos", 0) == 0)
      rc = cmdUniform();
    else {
      std::fprintf(stderr, "usage: %s [record|compare <dump.npz> <rec.bin>]\n", argv[0]);
      rc = 2;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
