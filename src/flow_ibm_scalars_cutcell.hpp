/// @file
/// @brief flow — IbmSolver cut-cell scalar transport (doc/scalar_ibm_design.md): the geometry
/// record of WO-2 — the lazy build `ensureScalarCutGeometry` (§2.5), its invalidation and the
/// diagnostics getters — and the single-phase operator, solve and outputs of WO-3 (§1.4, §4, §5.1,
/// §8). The block kernels are `scalar_cutcell_geometry.hpp` and `scalar_cutcell_operator.hpp`, the
/// Krylov driver `scalar_krylov.hpp`; the per-cell geometry and the probe ladder are core's
/// `peclet::core::scheme` (WO-1).
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_SCALARS_CUTCELL_HPP
#define PECLET_FLOW_FLOW_IBM_SCALARS_CUTCELL_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::invalidateScalarCutGeometry() {
  ++scgVersion_;
  scalarOpenValid_ = false;  // WO-5b: the captured open-face planes belong to the old block
}

template <class Grid>
void Solver<Grid>::ensureScalarCutGeometry() {
  if (!geometryBuilt_)
    throw std::runtime_error(
        "scalar cut-cell geometry: no geometry yet -- call set_solid, set_solid_from_scene or "
        "set_pressure_geometry first");
  if (scg_.version == scgVersion_)
    return;
  const std::size_t nInner = (std::size_t)nx_ * ny_ * nz_;
  scg::ScalarCutGeometry r;
  r.kappa = CCField("peclet::flow::scg_kappa", n_);
  r.sax = CCField("peclet::flow::scg_sax", n_);
  r.say = CCField("peclet::flow::scg_say", n_);
  r.saz = CCField("peclet::flow::scg_saz", n_);
  r.unknown = CCField("peclet::flow::scg_unknown", n_);
  const CCConst sd(sdf_);
  // 1. apertures (every face of every inner cell + the high face at ext - G; not exchanged)
  scg::buildApertures(r.sax, r.say, r.saz, sd, e_, G, u_.hp);
  // 2. kappa, unknown flags, facet counts
  scg::CellPass cp{Kokkos::View<std::int8_t*, CCMem>("peclet::flow::scg_nfac", nInner),
                   Kokkos::View<std::int8_t*, CCMem>("peclet::flow::scg_kind", nInner)};
  scg::buildCells(r.kappa, r.unknown, cp, sd, r.sax, r.say, r.saz, e_, G, u_.hp);
  // 3. compact facet list in x-fastest cell order + the cut-cell CSR
  scg::buildFacets(r.fac, cp, sd, r.sax, r.say, r.saz, e_, G, u_.hp);
  // 4. halo kappa / flags (the ordinary G = 2 exchange, which wraps periodically), then clear the
  //    flags beyond a non-periodic global face (rank rule touchesGlobalFace)
  fillGhosts(r.kappa);
  fillGhosts(r.unknown);
  for (int face = 0; face < 6; ++face)
    if (bc_[face] != 0 && touchesGlobalFace(face))
      scg::zeroGhostSlab(r.unknown, e_, G, face);
  // body id per facet: the scene owner AT the facet centroid (the hydro-force precedent: query at
  // the point, never from the cell-centred cutOwner_); 0 with raw-SDF geometry (§2.7)
  if (hasScene_ && sceneQ_ && r.fac.n > 0) {
    const auto q = sceneQ_->view();
    const SceneMap sm = sceneMap();
    const C3 og = og_, e = e_;
    const int g = G;
    const double h0 = u_.hp[0], h1 = u_.hp[1], h2 = u_.hp[2];
    auto fcell = r.fac.cell;
    auto fcen = r.fac.centroid;
    auto fbody = r.fac.body;
    CCExec space;
    Kokkos::parallel_for(
        "peclet::flow::scg_body", Kokkos::RangePolicy<CCExec>(space, 0, r.fac.n),
        KOKKOS_LAMBDA(const long f) {
          const long i = fcell(f);
          const long x = i % e.x, y = (i / e.x) % e.y, z = i / ((long)e.x * e.y);
          const peclet::core::Vec3<double> p{
              sm.a[0] + sm.b[0] * ((double)(x - g + og.x) + fcen(f, 0) / h0),
              sm.a[1] + sm.b[1] * ((double)(y - g + og.y) + fcen(f, 1) / h1),
              sm.a[2] + sm.b[2] * ((double)(z - g + og.z) + fcen(f, 2) / h2)};
          fbody(f) = q.owner(p);
        });
    space.fence();
  }
  // 5. the fluid probe ladder per facet (§3.3)
  scg::buildFluidProbes(r.fac, sd, CCConst(r.unknown), e_, u_.hp);
  // census, summed over ranks
  scg::ScalarCutCensus c =
      scg::localCensus(r.fac, cp, CCConst(r.kappa), CCConst(r.unknown), CCConst(r.sax),
                       CCConst(r.say), CCConst(r.saz), e_, G, u_.vol);
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    long cnt[10] = {c.numUnknowns, c.numCutCells, c.numFacets, c.numTwoSided, c.numThinSolid,
                    c.numSealed,   c.rungs[0],    c.rungs[1],  c.rungs[2],    c.rungs[3]};
    long sum[10];
    MPI_Allreduce(cnt, sum, 10, MPI_LONG, MPI_SUM, comm_);
    double v = c.sealedVolume, vs = 0.0;
    MPI_Allreduce(&v, &vs, 1, MPI_DOUBLE, MPI_SUM, comm_);
    double vf = c.fluidVolume, vfs = 0.0;
    MPI_Allreduce(&vf, &vfs, 1, MPI_DOUBLE, MPI_SUM, comm_);
    c.fluidVolume = vfs;
    c.numUnknowns = sum[0];
    c.numCutCells = sum[1];
    c.numFacets = sum[2];
    c.numTwoSided = sum[3];
    c.numThinSolid = sum[4];
    c.numSealed = sum[5];
    for (int k = 0; k < 4; ++k)
      c.rungs[k] = sum[6 + k];
    c.sealedVolume = vs;
  }
#endif
  const double l = u_.lenToPhys();
  c.sealedVolume *= l * l * l;
  c.fluidVolume *= l * l * l;
  r.census = c;
  r.version = scgVersion_;
  scg_ = r;
}

template <class Grid>
const scg::ScalarCutGeometry& Solver<Grid>::scalarCutGeometry() {
  ensureScalarCutGeometry();
  return scg_;
}

template <class Grid>
std::vector<double> Solver<Grid>::scalarGeometryField(int which) {
  ensureScalarCutGeometry();
  const CCField f[5] = {scg_.kappa, scg_.sax, scg_.say, scg_.saz, scg_.unknown};
  if (which < 0 || which > 4)
    throw std::runtime_error("scalarGeometryField: which must be 0..4");
  return gatherInner(f[which]);
}

template <class Grid>
scg::ScalarCutCensus Solver<Grid>::scalarCutCensus() {
  ensureScalarCutGeometry();
  return scg_.census;
}

// ================================================================================================
// WO-3: the single-phase cut-cell operator, the Krylov solve, steady + transient diffusion.
// ================================================================================================

template <class Grid>
bool Solver<Grid>::isCutcellScalar(const std::string& name) const {
  for (const auto& sc : scalars_)
    if (sc.name == name)
      return sc.cutcell;
  return false;
}

template <class Grid>
ScalarField& Solver<Grid>::cutcellScalar(const std::string& name, const char* who) {
  for (auto& sc : scalars_)
    if (sc.name == name) {
      if (!sc.cutcell)
        throw std::invalid_argument(std::string(who) + ": '" + name +
                                    "' is not a cut-cell scalar (add_scalar(..., cutcell=True))");
      return sc;
    }
  throw std::invalid_argument(std::string(who) + ": no scalar named '" + name + "'");
}

template <class Grid>
int Solver<Grid>::scalarNumBodies() const {
  return (hasScene_ && nInst_ > 0) ? nInst_ : 1;
}

template <class Grid>
void Solver<Grid>::setScalarWall(const std::string& name, int type, double value,
                                 double coefficient, int instance) {
  ScalarCutState& st = *cutcellScalar(name, "set_scalar_wall").cut;
  if (type < 0 || type > 2)
    throw std::invalid_argument("set_scalar_wall: type must be 'neumann', 'dirichlet' or 'robin'");
  if (!std::isfinite(value))
    throw std::invalid_argument("set_scalar_wall: value must be finite");
  if (type == 2 && !(coefficient >= 0.0))
    throw std::invalid_argument("set_scalar_wall: the robin coefficient k must be >= 0");
  const ScalarWallSpec w{type, value, type == 2 ? coefficient : 0.0};
  if (instance < 0) {  // every body: the default, and no override survives
    st.wallDefault = w;
    st.wallInstance.clear();
    return;
  }
  if (!hasScene_)
    throw std::invalid_argument(
        "set_scalar_wall: instance= needs a scene (set_scene + set_solid_from_scene); raw-SDF "
        "geometry has one body, set with instance=None");
  if (instance >= nInst_)
    throw std::invalid_argument("set_scalar_wall: instance " + std::to_string(instance) +
                                " out of range (the scene has " + std::to_string(nInst_) + ")");
  for (auto it = st.wallInstance.begin(); it != st.wallInstance.end(); ++it)
    if (it->first == instance) {
      st.wallInstance.erase(it);
      break;
    }
  st.wallInstance.emplace_back(instance, w);
}

template <class Grid>
void Solver<Grid>::setScalarSolid(const std::string& name, double D, double capacity,
                                  double partition, double contactResistance, int instance) {
  ScalarField& sc = cutcellScalar(name, "set_scalar_solid");
  ScalarCutState& st = *sc.cut;
  if (!std::isfinite(D) || !(D >= 0.0))
    throw std::invalid_argument("set_scalar_solid: diffusivity must be finite and >= 0");
  if (!std::isfinite(capacity) || !(capacity > 0.0))
    throw std::invalid_argument("set_scalar_solid: capacity must be finite and > 0");
  if (!std::isfinite(partition) || !(partition > 0.0))
    throw std::invalid_argument("set_scalar_solid: partition must be finite and > 0");
  if (!std::isfinite(contactResistance) || !(contactResistance >= 0.0))
    throw std::invalid_argument("set_scalar_solid: contact_resistance must be finite and >= 0");
  if (instance >= 0 && !hasScene_)
    throw std::invalid_argument(
        "set_scalar_solid: instance= needs a scene (set_scene + set_solid_from_scene); raw-SDF "
        "geometry has one body, set with instance=None");
  if (instance >= 0 && instance >= nInst_)
    throw std::invalid_argument("set_scalar_solid: instance " + std::to_string(instance) +
                                " out of range (the scene has " + std::to_string(nInst_) + ")");
  ScalarWallSpec w;
  w.type = 3;
  w.solidD = D;
  w.solidC = capacity;
  w.solidK = partition;
  w.solidRc = contactResistance;
  if (st.solid.extent(0) != n_)  // §1.3: the solid field, registered, on the first call
    st.solid = addField(name + "_solid");
  if (instance < 0) {
    st.wallDefault = w;
    st.wallInstance.clear();
    return;
  }
  for (auto it = st.wallInstance.begin(); it != st.wallInstance.end(); ++it)
    if (it->first == instance) {
      st.wallInstance.erase(it);
      break;
    }
  st.wallInstance.emplace_back(instance, w);
}

template <class Grid>
sco::MaterialTable Solver<Grid>::scalarMaterialTable(ScalarField& sc, std::vector<char>& conj) {
  ScalarCutState& st = *sc.cut;
  const int nb = scalarNumBodies();
  std::vector<ScalarWallSpec> spec((std::size_t)nb, st.wallDefault);
  for (const auto& [inst, w] : st.wallInstance)
    if (inst >= 0 && inst < nb)
      spec[(std::size_t)inst] = w;
  conj.assign((std::size_t)nb, 0);
  st.mtLam.assign((std::size_t)nb, 0.0);
  st.mtCK.assign((std::size_t)nb, 1.0);
  st.mtK.assign((std::size_t)nb, 1.0);
  st.mtRc.assign((std::size_t)nb, 0.0);
  st.maxSolidD = 0.0;
  const double dI = u_.diffToInt(), rI = u_.resistToInt();
  for (int b = 0; b < nb; ++b) {
    const ScalarWallSpec& w = spec[(std::size_t)b];
    if (w.type != 3)
      continue;
    conj[(std::size_t)b] = 1;
    // psi form (§1.1): Lam_s = C_s D_s K, capacity C_s K; internal by §1.2 at use time
    st.mtLam[(std::size_t)b] = (w.solidC * w.solidD * w.solidK) * dI;
    st.mtCK[(std::size_t)b] = w.solidC * w.solidK;
    st.mtK[(std::size_t)b] = w.solidK;
    st.mtRc[(std::size_t)b] = w.solidRc * rI;
    st.maxSolidD = std::fmax(st.maxSolidD, w.solidD * dI);
  }
  if (st.mtConjV.extent(0) != (std::size_t)nb) {  // persistent, refilled below (finding 7)
    st.mtConjV = Kokkos::View<int*, CCMem>("peclet::flow::sco_mt_conj", nb);
    st.mtLamV = Kokkos::View<double*, CCMem>("peclet::flow::sco_mt_lam", nb);
    st.mtCKV = Kokkos::View<double*, CCMem>("peclet::flow::sco_mt_ck", nb);
    st.mtKV = Kokkos::View<double*, CCMem>("peclet::flow::sco_mt_k", nb);
    st.mtRcV = Kokkos::View<double*, CCMem>("peclet::flow::sco_mt_rc", nb);
  }
  sco::MaterialTable mt;
  mt.nb = nb;
  mt.conj = st.mtConjV;
  mt.lam = st.mtLamV;
  mt.ck = st.mtCKV;
  mt.kp = st.mtKV;
  mt.rc = st.mtRcV;
  auto hc = Kokkos::create_mirror_view(mt.conj);
  auto hl = Kokkos::create_mirror_view(mt.lam);
  auto hk = Kokkos::create_mirror_view(mt.ck);
  auto hp = Kokkos::create_mirror_view(mt.kp);
  auto hr = Kokkos::create_mirror_view(mt.rc);
  for (int b = 0; b < nb; ++b) {
    hc(b) = conj[(std::size_t)b];
    hl(b) = st.mtLam[(std::size_t)b];
    hk(b) = st.mtCK[(std::size_t)b];
    hp(b) = st.mtK[(std::size_t)b];
    hr(b) = st.mtRc[(std::size_t)b];
  }
  Kokkos::deep_copy(mt.conj, hc);
  Kokkos::deep_copy(mt.lam, hl);
  Kokkos::deep_copy(mt.ck, hk);
  Kokkos::deep_copy(mt.kp, hp);
  Kokkos::deep_copy(mt.rc, hr);
  return mt;
}

template <class Grid>
void Solver<Grid>::ensureScalarSolidRecord(ScalarField& sc, const std::vector<char>& conj) {
  ensureScalarCutGeometry();
  ScalarCutState& st = *sc.cut;
  if (st.solidVersion == scg_.version && st.solidKey == conj && st.mat.extent(0) == n_)
    return;
  const scg::ScalarCutGeometry& gm = scg_;
  const auto& fo = gm.fac;
  if (st.mat.extent(0) != n_) {
    st.mat = CCField(sc.name + "_cc_mat", n_);
    st.sunk = CCField(sc.name + "_cc_sunk", n_);
  }
  // the material table needs only the conjugate flags here (§2.7)
  sco::MaterialTable mt;
  const int nb = (int)conj.size();
  mt.nb = nb;
  mt.conj = Kokkos::View<int*, CCMem>("peclet::flow::sco_rec_conj", nb);
  {
    auto hc = Kokkos::create_mirror_view(mt.conj);
    for (int b = 0; b < nb; ++b)
      hc(b) = conj[(std::size_t)b];
    Kokkos::deep_copy(mt.conj, hc);
  }
  const std::size_t nInner = (std::size_t)nx_ * ny_ * nz_;
  // The body of an uncut solid cell is the scene's owner at its centre, queried here with the map
  // of setSolidFromScene (the same bits). Never cutOwner_: redistribute() leaves that map behind,
  // with the old block's size or, worse, with the right size and another block's owners.
  const bool hasOwner = hasScene_ && sceneQ_;
  Kokkos::View<int*, CCMem> owner;
  if (hasOwner) {
    owner = Kokkos::View<int*, CCMem>("peclet::flow::sco_owner", nInner);
    const auto q = sceneQ_->view();
    const SceneMap sm = sceneMap();
    const C3 og = og_;
    const int nx = nx_, ny = ny_;
    CCExec space;
    Kokkos::parallel_for(
        "peclet::flow::sco_scene_owner", MDRange3<CCExec>(space, {0, 0, 0}, {nx_, ny_, nz_}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const peclet::core::Vec3<double> p{sm.a[0] + sm.b[0] * (double)(x + og.x),
                                             sm.a[1] + sm.b[1] * (double)(y + og.y),
                                             sm.a[2] + sm.b[2] * (double)(z + og.z)};
          int oi = -1;
          (void)q.evalOwner(p, oi);
          owner((std::size_t)x + (std::size_t)y * nx + (std::size_t)z * (std::size_t)nx * ny) = oi;
        });
    space.fence();
  }
  double svol[2] = {0.0, 0.0};
  sco::buildSolidMaterial(st.mat, st.sunk, CCConst(gm.kappa), CCConst(gm.sax), CCConst(gm.say),
                          CCConst(gm.saz), fo, Kokkos::View<const int*, CCMem>(owner), hasOwner, mt,
                          e_, G, svol);
  fillGhosts(st.mat);
  fillGhosts(st.sunk);
  for (int face = 0; face < 6; ++face)
    if (bc_[face] != 0 && touchesGlobalFace(face))
      scg::zeroGhostSlab(st.sunk, e_, G, face);
  // the facets of conjugate bodies, and their solid probes (§3.4)
  st.conjF = Kokkos::View<std::uint8_t*, CCMem>(sc.name + "_cc_conjF", fo.n);
  st.sS = Kokkos::View<double*, CCMem>(sc.name + "_cc_sS", fo.n);
  st.offS = decltype(st.offS)(sc.name + "_cc_offS", fo.n);
  st.wS = decltype(st.wS)(sc.name + "_cc_wS", fo.n);
  st.rungS = Kokkos::View<std::uint8_t*, CCMem>(sc.name + "_cc_rungS", fo.n);
  {
    auto cf = st.conjF;
    auto fbody = fo.body;
    auto cj = mt.conj;
    CCExec space;
    Kokkos::parallel_for(
        "peclet::flow::sco_conj_facets", Kokkos::RangePolicy<CCExec>(space, 0, fo.n),
        KOKKOS_LAMBDA(const long f) {
          cf(f) = cj(sco::bodyIndex((double)fbody(f), nb)) != 0 ? 1 : 0;
        });
    space.fence();
  }
  sco::buildSolidProbes(st.sS, st.offS, st.wS, st.rungS,
                        Kokkos::View<const std::uint8_t*, CCMem>(st.conjF), fo, CCConst(sdf_),
                        CCConst(st.sunk), e_, u_.hp);
  // census: solid unknowns (inner) and the solid rungs (conjugate facets)
  long cnt[5] = {0, 0, 0, 0, 0};
  {
    CCConst su(st.sunk);
    const C3 e = e_;
    const int g = G;
    double nsu = 0.0;
    ccReduce3(
        "peclet::flow::sco_count_solid", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
        KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
          acc += su((long)x + (long)y * e.x + (long)z * (long)e.x * e.y) > 0.5 ? 1.0 : 0.0;
        },
        nsu);
    cnt[0] = (long)nsu;
    auto rs = st.rungS;
    auto cf = st.conjF;
    for (int k = 0; k < 4; ++k) {
      long c = 0;
      Kokkos::parallel_reduce(
          "peclet::flow::sco_solid_rungs", Kokkos::RangePolicy<CCExec>(0, fo.n),
          KOKKOS_LAMBDA(const long f, long& acc) {
            acc += (cf(f) != 0 && (int)rs(f) == k) ? 1 : 0;
          },
          c);
      cnt[1 + k] = c;
    }
  }
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    long o[5];
    MPI_Allreduce(cnt, o, 5, MPI_LONG, MPI_SUM, comm_);
    for (int k = 0; k < 5; ++k)
      cnt[k] = o[k];
    double ov[2];
    MPI_Allreduce(svol, ov, 2, MPI_DOUBLE, MPI_SUM, comm_);
    svol[0] = ov[0];
    svol[1] = ov[1];
  }
#endif
  const double lv = u_.lenToPhys();  // D-WO7-1: the census's sealed solid volume, physical
  st.solidVolume = svol[0] * u_.vol * lv * lv * lv;
  st.sealedSolidVolume = svol[1] * u_.vol * lv * lv * lv;
  st.numSolidUnknowns = cnt[0];
  for (int k = 0; k < 4; ++k)
    st.solidRungs[k] = cnt[1 + k];
  st.solidVersion = gm.version;
  st.solidKey = conj;
}

template <class Grid>
bool Solver<Grid>::scalarOperatorReadable(const ScalarCutState& st, const char* what) const {
  if (st.built && st.opVersion != scgVersion_)
    throw std::runtime_error(std::string(what) +
                             ": the geometry or the partition changed since the last advance or "
                             "steady solve of this scalar -- advance or solve it first");
  return st.built;
}

template <class Grid>
std::vector<double> Solver<Grid>::getScalarSolid(const std::string& name) {
  ScalarField& sc = cutcellScalar(name, "get_scalar_solid");
  ScalarCutState& st = *sc.cut;
  const std::size_t nInner = (std::size_t)nx_ * ny_ * nz_;
  std::vector<double> out(nInner, std::numeric_limits<double>::quiet_NaN());
  if (!scalarOperatorReadable(st, "get_scalar_solid") || !st.conj || st.solid.extent(0) != n_ ||
      st.sunk.extent(0) != n_)
    return out;
  const auto ps = gatherInner(st.solid);
  const auto su = gatherInner(st.sunk);
  const auto mt = gatherInner(st.mat);
  const int nb = (int)st.mtK.size();
  for (std::size_t i = 0; i < nInner; ++i) {
    if (!(su[i] > 0.5))
      continue;
    int b = (int)mt[i];
    if (b < 0 || b >= nb)
      b = 0;
    out[i] = st.mtK[(std::size_t)b] * ps[i];
  }
  return out;
}

template <class Grid>
std::vector<double> Solver<Grid>::scalarSolidGeometryField(const std::string& name, int which) {
  ScalarField& sc = cutcellScalar(name, "scalar_geometry");
  ScalarCutState& st = *sc.cut;
  std::vector<char> conj;
  (void)scalarMaterialTable(sc, conj);
  ensureScalarSolidRecord(sc, conj);
  if (which == 1)
    return gatherInner(st.sunk);
  std::vector<double> k = gatherInner(scg_.kappa);
  for (auto& v : k)
    v = 1.0 - v;
  return k;
}

template <class Grid>
void Solver<Grid>::setScalarSource(const std::string& name, double S) {
  ScalarCutState& st = *cutcellScalar(name, "set_scalar_source").cut;
  if (!std::isfinite(S))
    throw std::invalid_argument("set_scalar_source: the source must be finite");
  st.sourceConst = S;
  st.sourceField = CCField();
  st.sourceIsField = false;
}

template <class Grid>
void Solver<Grid>::setScalarSourceField(const std::string& name, const std::vector<double>& S) {
  ScalarCutState& st = *cutcellScalar(name, "set_scalar_source").cut;
  if (S.size() != (std::size_t)nx_ * ny_ * nz_)
    throw std::invalid_argument(
        "set_scalar_source: the array must have this rank's (nx, ny, nz) "
        "shape");
  if (st.sourceField.extent(0) != n_)
    st.sourceField = CCField(name + "_cc_source", n_);
  scatterInner(st.sourceField, S);
  st.sourceConst = 0.0;
  st.sourceIsField = true;
}

template <class Grid>
void Solver<Grid>::setScalarResidualTolerance(const std::string& name, double rtol) {
  ScalarCutState& st = *cutcellScalar(name, "set_scalar_residual_tolerance").cut;
  if (!(rtol > 0.0) || !std::isfinite(rtol))
    throw std::invalid_argument("set_scalar_residual_tolerance: rtol must be finite and > 0");
  st.rtol = rtol;
}

template <class Grid>
void Solver<Grid>::setScalarMeanGradient(const std::string& name, const std::array<double, 3>& G) {
  ScalarCutState& st = *cutcellScalar(name, "set_scalar_mean_gradient").cut;
  for (double v : G)
    if (!std::isfinite(v))
      throw std::invalid_argument("set_scalar_mean_gradient: the gradient must be finite");
  for (int a = 0; a < 3; ++a)
    st.meanGrad[a] = G[(std::size_t)a];
}

template <class Grid>
sco::MeanGradPosition Solver<Grid>::scalarMeanGradPosition(const double Gphys[3]) const {
  sco::MeanGradPosition p;
  const int og[3] = {og_.x, og_.y, og_.z};
  for (int a = 0; a < 3; ++a) {
    p.G[a] = Gphys[a];
    p.org[a] = u_.org[a];
    p.h[a] = u_.h[a];
    p.base[a] = (long)og[a] - G;
  }
  p.sy = e_.x;
  p.sz = (long)e_.x * e_.y;
  return p;
}

template <class Grid>
std::array<double, 3> Solver<Grid>::scalarMeanFlux(const std::string& name) {
  ScalarField& sc = cutcellScalar(name, "scalar_mean_flux");
  ScalarCutState& st = *sc.cut;
  std::array<double, 3> out{0.0, 0.0, 0.0};
  if (!scalarOperatorReadable(st, "scalar_mean_flux"))
    return out;
  const scg::ScalarCutGeometry& gm = scg_;
  fillGhosts(sc.c);
  // the face flux of the last solve (read only when it advected; any field otherwise)
  const bool adv = st.advecting;
  double d[3], v[3];
  sco::meanFluxLocal(CCConst(sc.c), CCConst(gm.kappa), CCConst(gm.unknown), CCConst(gm.sax),
                     CCConst(gm.say), CCConst(gm.saz), CCConst(adv ? st.phi[0] : sc.c),
                     CCConst(adv ? st.phi[1] : sc.c), CCConst(adv ? st.phi[2] : sc.c), adv, st.lam,
                     st.gInt, u_.hp, st.ubar, e_, G, d, v);
  if (st.conj) {  // WO-7: the solid faces' diffusive flux (§8.1: "over both phases")
    double ds[3];
    fillGhosts(st.solid);
    sco::solidMeanFluxLocal(CCConst(st.solid), CCConst(st.sunk), CCConst(st.spx), CCConst(st.spy),
                            CCConst(st.spz), st.gInt, u_.hp, e_, G, ds);
    for (int a = 0; a < 3; ++a)
      d[a] += ds[a];
  }
  double s[6] = {d[0], d[1], d[2], v[0], v[1], v[2]};
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double o[6];
    MPI_Allreduce(s, o, 6, MPI_DOUBLE, MPI_SUM, comm_);
    for (int j = 0; j < 6; ++j)
      s[j] = o[j];
  }
#endif
  // the box average: per unit full-cell volume sums over the GLOBAL cell count, then physical
  const auto gc = globalCells();
  const double nBox = (double)gc[0] * (double)gc[1] * (double)gc[2];
  const double toPhys = 1.0 / u_.speedToInt();
  for (int a = 0; a < 3; ++a)
    out[(std::size_t)a] = (s[a] + s[3 + a]) / nBox * toPhys;
  return out;
}

template <class Grid>
void Solver<Grid>::setScalarMaxIterations(const std::string& name, int maxit) {
  ScalarCutState& st = *cutcellScalar(name, "set_scalar_max_iterations").cut;
  if (maxit < 1)
    throw std::invalid_argument("set_scalar_max_iterations: max_iter must be >= 1");
  st.maxit = maxit;
}

template <class Grid>
void Solver<Grid>::setScalarBcProfile(const std::string& name, int face,
                                      const std::vector<double>& prof, int n1, int n2) {
  ScalarField& sc = cutcellScalar(name, "set_scalar_bc");
  if (face < 0 || face > 5)
    throw std::invalid_argument("set_scalar_bc: face out of range");
  int t1, t2;
  sco::faceTangents(face / 2, t1, t2);
  const int n[3] = {nx_, ny_, nz_};
  if (n1 != n[t1] || n2 != n[t2] || prof.size() != (std::size_t)n1 * n2)
    throw std::invalid_argument("set_scalar_bc: a profile must have shape (N_t1, N_t2) = (" +
                                std::to_string(n[t1]) + ", " + std::to_string(n[t2]) +
                                ") -- this rank's face cells in the tangential axes in x, y, z "
                                "order");
  for (double v : prof)
    if (!std::isfinite(v))
      throw std::invalid_argument("set_scalar_bc: the profile must be finite");
  sc.bc[face] = 2;  // a profile is a Dirichlet value
  sc.bcVal[face] = 0.0;
  sc.cut->hasProfile[face] = true;
  sc.cut->profile[face] = prof;
  sc.cut->profileN[face][0] = n1;
  sc.cut->profileN[face][1] = n2;
}

template <class Grid>
void Solver<Grid>::scalarCutRefusals(const ScalarField& sc) const {
  const std::string who = "cut-cell scalar '" + sc.name + "': ";
  if (porous_)
    throw std::runtime_error(who + "porous (volume-averaged) continuity is not supported");
  if (hasMovingInstance())
    throw std::runtime_error(who + "moving scene instances are not supported (static geometry)");
  if (sc.dmask.extent(0) == n_)
    throw std::runtime_error(who + "the per-cell Dirichlet mask is not supported");
  // §13 Q13, decided by G9b (WO-5): the ghost projection's constraint is the binary-openness
  // divergence PLUS wall-anchored closure terms (gpDivergDelta), so no openness-weighted face flux
  // of its field is discretely divergence-free — a constant concentration drifted by 0.80 in 50
  // Stokes steps at bulk Courant 0.47 (staggered and every other collocated scheme: 0 exactly).
  // Covers the collocated 'ghost' scheme (the AUTO default) and the staggered verification path.
  if (ghostProjection_)
    throw std::runtime_error(
        who + "the ghost projection ('ghost' collocated scheme, or diagnostics." +
        "set_ghost_projection) leaves no discretely divergence-free face flux to advect with " +
        "(doc/scalar_ibm_design.md §6.1, gate G9b); the accepted projections are the collocated " +
        "schemes 'gauge-exact', 'plain' and 'embed' (set_collocated_scheme, before set_solid) "
        "and " +
        "the staggered Solver without set_ghost_projection");
  static const char* kFace[6] = {"-x", "+x", "-y", "+y", "-z", "+z"};
  // §1.5 / §8.1: theta is periodic along every axis the mean gradient has a component on
  for (int f = 0; f < 6; ++f)
    if (sc.cut->meanGrad[f / 2] != 0.0 && (bc_[f] != 0 || sc.bc[f] != 0))
      throw std::runtime_error(who + "the mean gradient has a component along " +
                               std::string(1, "xyz"[f / 2]) + " but the domain face " + kFace[f] +
                               " is not periodic (set_scalar_mean_gradient needs periodic faces "
                               "on every axis it has a component on)");
  for (int f = 0; f < 6; ++f) {
    const bool flowPeriodic = bc_[f] == 0, scalarPeriodic = sc.bc[f] == 0;
    if (flowPeriodic != scalarPeriodic)
      throw std::runtime_error(
          who + "face " + kFace[f] + " is " + (scalarPeriodic ? "periodic" : "non-periodic") +
          " for the scalar but " + (flowPeriodic ? "periodic" : "non-periodic") +
          " for the flow (set_scalar_bc / set_domain_bc must agree)");
    if (bc_[f] == 2 && sc.bc[f] != 2)
      throw std::runtime_error(who + "the inflow face " + kFace[f] +
                               " needs a scalar 'dirichlet' value (set_scalar_bc)");
    // WO-5b: refused on the collocated grid. The cause it was refused for -- the plain ghost fill
    // of uf_/vf_/wf_ wrapping the high-side open face plane from the opposite face (a constant
    // drifted by 0.48 in the outlet column in one step) -- is fixed: every in-place fill of a face
    // field now goes through fillFaceGhostsKeepBoundary (doc/uf_outlet_fix.md). Lifting the
    // refusal is a separate decision with its own gate; until then it stands.
    if constexpr (Grid::collocated)
      if (bc_[f] == 2 || bc_[f] == 3)
        throw std::runtime_error(
            who + "face " + kFace[f] + " is a flow " + (bc_[f] == 2 ? "inflow" : "outflow") +
            " face: on the collocated grid the projected face field does not keep the boundary "
            "flux the projection constrained, so open domain faces are not supported for a "
            "cut-cell scalar there yet -- use the staggered Solver (doc/scalar_ibm_design.md "
            "§6.5)");
  }
}

template <class Grid>
void Solver<Grid>::scalarCutMatvec(ScalarField& sc, CCField y, CCField x) {
  ScalarCutState& st = *sc.cut;
  fillGhosts(x);  // one G = 2 exchange covers the 7-point part and the +-2-reach probes
  applyCutcellOp(y, CCConst(x), sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, e_, G);
  sco::overlayApply(y, CCConst(x), scg_.fac, st.cw);
}

template <class Grid>
void Solver<Grid>::scalarCutMatvecTwo(ScalarField& sc, CCField yf, CCField ys, CCField xf,
                                      CCField xs) {
  ScalarCutState& st = *sc.cut;
  fillGhosts(xf);  // one G = 2 exchange per phase field (§4.1)
  fillGhosts(xs);
  applyCutcellOp(yf, CCConst(xf), sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, e_, G);
  applyCutcellOp(ys, CCConst(xs), st.ASC, st.ASW, st.ASE, st.ASS, st.ASN, st.ASB, st.AST, e_, G);
  sco::conjOverlayApply(yf, ys, CCConst(xf), CCConst(xs), scg_.fac, st.cw, st.cc, st.offS, st.wS);
}

template <class Grid>
typename Solver<Grid>::ScalarFaceFlux Solver<Grid>::scalarFaceFlux(int a) const {
  // §6.1 (D5): constant preservation needs sum_f F = 0 per cell, and only the projection's own
  // divergence kernel states which openness that sum carries: `divergOpen(f, oxb_)` (+ the
  // closure delta) in ghost-projection mode, `constraintDivergence` = `divergOpen(f, ox_)` in every
  // other non-porous branch of both grids (porous continuity is refused for a cut-cell scalar).
  const bool gp = ghostProjection_ && oxb_.extent(0) > 0;
  const CCField o[3] = {gp ? oxb_ : ox_, gp ? oyb_ : oy_, gp ? ozb_ : oz_};
  ScalarFaceFlux f;
  f.open = o[a];
  if constexpr (Grid::collocated)
    f.vel = a == 0 ? uf_ : (a == 1 ? vf_ : wf_);  // the projected MAC face field
  else
    f.vel = C[a].u;  // the stored staggered velocity IS the projected face velocity
  return f;
}

template <class Grid>
void Solver<Grid>::scalarCaptureOpenFaceFlux() {
  // WO-5b (§6.5, ruling D-WO5-3). Called right after the projection: the high-side boundary face
  // is the first GHOST index. A plain ghost fill used to wrap it from the opposite face; the
  // in-place fills (advanceScalars', the VoF bridge's, the steady solve's) now keep it
  // (fillFaceGhostsKeepBoundary, doc/uf_outlet_fix.md), and this copy of the flux the projection
  // constrained there is what the open-face fluxes read. The plane spans the full transverse
  // extent (its transverse ghost rows fed the locally computed ghost-layer small flags until
  // D-WOR-6 exchanged them; kept, a plane copy).
  if (!hasBc_)
    return;
  // Captured whether or not a cut-cell scalar exists yet (one plane copy per open face), so a
  // scalar added to a developed flow can be solved before the next step.
  bool anyOpen = false;
  for (int f = 0; f < 6; ++f)
    anyOpen = anyOpen || bc_[f] == 2 || bc_[f] == 3;
  if (!anyOpen)
    return;
  const int ext[3] = {e_.x, e_.y, e_.z};
  const long st[3] = {1, (long)e_.x, (long)e_.x * e_.y};
  for (int f = 0; f < 6; ++f) {
    if (!(bc_[f] == 2 || bc_[f] == 3) || !touchesGlobalFace(f))
      continue;
    const int a = f / 2, side = f % 2;
    int t1, t2;
    sco::faceTangents(a, t1, t2);
    const int m1 = ext[t1], m2 = ext[t2];
    if (scalarOpenFlux_[f].extent(0) != (std::size_t)m1 * m2)
      scalarOpenFlux_[f] = CCField("peclet::flow::scalar_open_flux", (std::size_t)m1 * m2);
    const ScalarFaceFlux ff = scalarFaceFlux(a);
    const CCConst open(ff.open), vel(ff.vel);
    CCField pl = scalarOpenFlux_[f];
    const long sa = st[a], s1 = st[t1], s2 = st[t2];
    const long bfa = side == 0 ? G : ext[a] - G;
    CCExec space;
    Kokkos::parallel_for(
        "peclet::flow::scalar_capture_open_flux", MDRange2<CCExec>(space, {0, 0}, {m1, m2}),
        KOKKOS_LAMBDA(int j1, int j2) {
          const long bf = bfa * sa + (long)j1 * s1 + (long)j2 * s2;
          pl((long)j1 + (long)j2 * m1) = open(bf) * vel(bf);
        });
    space.fence();
  }
  scalarOpenValid_ = true;
}

// ---- the phases of scalarCutAdvection and scalarCutAssembleSolve ------------------------------
// Free helpers, not members: the class declarations live in flow_ibm.hpp, so each phase takes the
// solver state it reads as arguments (the private state through `CutContext`, the public members
// through the solver itself).
namespace scd {

/// (Re)allocate a per-scalar cell field when the block size changed.
inline void ensureField(CCField& f, std::size_t n, const std::string& name, const char* tag) {
  if (f.extent(0) != n)
    f = CCField(name + tag, n);
}

/// The solver state the phases of one cut-cell solve read: the block, the operator's unknown and
/// kappa masks, and the communicator with the solve's all-rank reductions.
struct CutContext {
  C3 e{0, 0, 0};
  int g = 0;
  std::size_t n = 0;  ///< the block's cell count (with ghosts)
  CCConst unk, kap;
  bool distributed = false;
#ifdef PECLET_FLOW_MPI
  MPI_Comm comm = MPI_COMM_NULL;
#endif

  void allSum(double* v, int k) const {
#ifdef PECLET_FLOW_MPI
    if (distributed) {
      std::vector<double> o((std::size_t)k);
      MPI_Allreduce(v, o.data(), k, MPI_DOUBLE, MPI_SUM, comm);
      for (int j = 0; j < k; ++j)
        v[j] = o[(std::size_t)j];
    }
#endif
    (void)v;
    (void)k;
  }
  double allMax(double v) const {
#ifdef PECLET_FLOW_MPI
    if (distributed) {
      double o = 0.0;
      MPI_Allreduce(&v, &o, 1, MPI_DOUBLE, MPI_MAX, comm);
      return o;
    }
#endif
    return v;
  }
};

/// What the Krylov closures of one solve read beyond `cx`: the state, and the singular projection's
/// solid unknown mask (two-field only) and unknown count. It lives in solveSingle / solveTwo, which
/// outlive the closures; capturing it by reference keeps every closure within std::function's
/// in-place storage (two references), as the [&] closures it replaces were.
struct KrylovContext {
  ScalarCutState& st;
  const CutContext& cx;
  CCConst sunk;       ///< two-field: the solid phase's unknown mask
  double nUnk = 0.0;  ///< the unknowns the mean is removed over (two-field: both phases)
};

/// The context of one cut-cell solve on this rank's block; in MPI builds the caller sets `comm`.
inline CutContext cutContext(C3 e, int g, std::size_t n, const scg::ScalarCutGeometry& gm,
                             bool distributed) {
  CutContext cx;
  cx.e = e;
  cx.g = g;
  cx.n = n;
  cx.unk = CCConst(gm.unknown);
  cx.kap = CCConst(gm.kappa);
  cx.distributed = distributed;
  return cx;
}

/// What the face-flux pass counted: the faces carrying flux, those the guard zeroed, and the
/// largest face speed of the projection.
struct FaceFluxCounts {
  long flux = 0, guarded = 0;
  double guardedFlux = 0.0;  ///< sum of |open * vel| over the guarded faces
  double vmax = 0.0;
};

/// The face flux of the projection in force, guarded (sco::faceFluxes); the open (inflow/outflow)
/// global faces this rank touches take the captured boundary-face flux `openFlux[f]`, written over
/// the guard's 0 (WO-5b, §6.5). A steady solve fills the face velocity's ghosts itself.
template <class Grid>
inline FaceFluxCounts faceFluxPass(Solver<Grid>& s, ScalarField& sc, bool steady,
                                   const bool openHere[6], const CCField openFlux[6],
                                   const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  const CCConst unk = cx.unk;
  const C3 e = cx.e;
  const int g = cx.g;
  FaceFluxCounts fc;
  for (int a = 0; a < 3; ++a) {
    const typename Solver<Grid>::ScalarFaceFlux ff = s.scalarFaceFlux(a);
    if (steady)  // IN PLACE on C[a].u / uf_: keep the high-side face (doc/uf_outlet_fix.md)
      s.fillFaceGhostsKeepBoundary(ff.vel, a);
    fc.vmax = std::fmax(fc.vmax, sco::maxabsLocal(CCConst(ff.vel), e, g));
    sco::faceFluxes(st.phi[a], CCConst(ff.vel), CCConst(ff.open), unk, a, e);
    for (int side = 0; side < 2; ++side)
      if (openHere[2 * a + side])
        sco::openFaceFluxes(st.phi[a], CCConst(openFlux[2 * a + side]), unk, a, side, e, g);
    long n1 = 0, n2 = 0;
    double f2 = 0.0;
    sco::faceFluxCountsLocal(CCConst(st.phi[a]), CCConst(ff.vel), CCConst(ff.open), a, e, g, n1, n2,
                             f2);
    fc.flux += n1;
    fc.guarded += n2;
    fc.guardedFlux += f2;
  }
  return fc;
}

/// The all-rank maxima of the face flux: max |phi|, the face speed, A2's census max_cell_peclet
/// (max |phi_a| / (Lam' w_a) over interior faces) and the collocated CELL speed `vcell`.
template <class Units>
inline void advectionMaxima(const ScalarCutState& st, double vmax, double vcell,
                            const CutContext& cx, const Units& u, double mx[4]) {
  const C3 e = cx.e;
  const int g = cx.g;
  mx[0] = sco::maxAbsFluxLocal(CCConst(st.phi[0]), CCConst(st.phi[1]), CCConst(st.phi[2]), e, g);
  mx[1] = vmax;
  mx[2] = sco::maxCellPecletLocal(CCConst(st.phi[0]), CCConst(st.phi[1]), CCConst(st.phi[2]),
                                  cx.unk, st.lam, u.w, e, g);
  mx[3] = vcell;
#ifdef PECLET_FLOW_MPI
  if (cx.distributed) {
    double o[4] = {0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(mx, o, 4, MPI_DOUBLE, MPI_MAX, cx.comm);
    for (int k = 0; k < 4; ++k)
      mx[k] = o[k];
  }
#endif
}

/// The moving fluids the cut-cell scalar cannot advect, refused rather than silently ignored:
/// `noFaceField` (collocated, the projected face field never built), `noProjection` (no cut-cell
/// pressure operator), `noOpenFlux` (an open face whose flux no projection has supplied yet).
inline void refuseUnadvectable(const std::string& name, const double mx[4], bool noFaceField,
                               bool noProjection, bool noOpenFlux) {
  // Review finding 1 (ruling D-WOR-1): on the collocated grid the advecting field is the projected
  // MAC face field uf_/vf_/wf_. set_solid zeroes it and a raw set_field('u', ...) does not seed it,
  // so before the first projection a moving fluid would read max|uf| = 0 and be silently left
  // unadvected (the trap advect_vof closed for VoF, ISSUES sweep item 5). Refused, as there.
  if (noFaceField && mx[3] > 0.0)
    throw std::runtime_error(
        "cut-cell scalar '" + name +
        "': SolverColocated advects with the projected MAC FACE field uf_/vf_/wf_ (the only "
        "discretely divergence-free field on this grid), and it has never been built since the "
        "geometry was set -- it is all zeros, so the moving fluid would be silently ignored. "
        "Call step() first (doc/scalar_ibm_design.md §6.1); set_state and set_velocity give face "
        "velocities too, but averages of the cells, which are not divergence-free: a uniform "
        "scalar would not stay uniform");
  // WO-5 (open, reported): without the cut-cell pressure operator no projection runs and no
  // openness exists (set_solid(..., cutcell_pressure=False)), so there is no discretely
  // divergence-free face flux to advect with (§6.1); a moving fluid is refused rather than left
  // silently unadvected. A fluid at rest (diffusion only, WO-3/WO-4) is unaffected.
  if (noProjection && mx[1] > 0.0)
    throw std::runtime_error("cut-cell scalar '" + name +
                             "': the fluid moves but no cut-cell projection exists to advect "
                             "with -- use set_solid(..., cutcell_pressure=True) or "
                             "set_pressure_geometry (doc/scalar_ibm_design.md §6.1)");
  // WO-5b: the flux of an open domain face is the one the projection constrained, captured by
  // step(); before the first projection there is none to advect with.
  if (noOpenFlux && mx[1] > 0.0)
    throw std::runtime_error("cut-cell scalar '" + name +
                             "': the fluid moves and the domain has an inflow/outflow face, but no "
                             "projection has supplied that face's flux yet -- advance with step() "
                             "(doc/scalar_ibm_design.md §6.5)");
}

/// The advection census of the last advance, zeroed before it is counted.
inline void resetAdvectionCensus(ScalarCutState& st) {
  st.numSmall = 0;
  st.numImplicitFaces = 0;
  st.bulkCourant = 0.0;
  st.numFluxFaces = 0;
  st.numGuardedFaces = 0;
  st.guardedFlux = 0.0;
  st.numBackflowFaces = 0;
}

/// No face carries flux: only the guarded faces are counted (all ranks).
inline void countGuardedOnly(ScalarCutState& st, long nGuard, const CutContext& cx) {
  long cnt[1] = {nGuard};
#ifdef PECLET_FLOW_MPI
  if (cx.distributed) {
    long o[1];
    MPI_Allreduce(cnt, o, 1, MPI_LONG, MPI_SUM, cx.comm);
    cnt[0] = o[0];
  }
#endif
  (void)cx;
  st.numGuardedFaces = cnt[0];
}

/// §6.3, transient: C_bulk = the global MAX over full cells of dt Out / V, then the per-cell
/// small-cell flags, their ghosts the owner's.
template <class Grid>
inline void classifySmallCells(Solver<Grid>& s, ScalarField& sc, const scg::ScalarCutGeometry& gm,
                               double dt, const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  const CCConst unk = cx.unk, kap = cx.kap;
  const C3 e = cx.e;
  const int g = cx.g;
  const CCConst px(st.phi[0]), py(st.phi[1]), pz(st.phi[2]);
  double cb = sco::bulkCourantLocal(px, py, pz, kap, unk, CCConst(gm.sax), CCConst(gm.say),
                                    CCConst(gm.saz), dt, e, g);
#ifdef PECLET_FLOW_MPI
  if (cx.distributed) {
    double o = 0.0;
    MPI_Allreduce(&cb, &o, 1, MPI_DOUBLE, MPI_MAX, cx.comm);
    cb = o;
  }
#endif
  st.bulkCourant = cb;
  // Review finding 7 (D-WO5-1): koren with forward Euler is TVD only to bulk Courant 1/2 (min
  // -21 at C = 0.9 with no solid); legacy-identical, so said once rather than refused.
  if (sc.scheme == 1 && cb > 0.5 && !st.warnedKoren) {
    st.warnedKoren = true;
    if (s.scalarRootRank())
      std::fprintf(stderr,
                   "peclet.flow: cut-cell scalar '%s': scheme 'koren' at bulk Courant %.3f > 1/2 "
                   "-- the explicit limiter is bounded only to 1/2 and overshoots above it; "
                   "reduce dt or use scheme='fou' (diagnostics.scalar_census 'bulk_courant', "
                   "printed once)\n",
                   sc.name.c_str(), cb);
  }
  sco::smallCells(st.small, px, py, pz, kap, unk, dt, std::fmax(0.5, cb), e, g);
  // Review finding 6 (ruling D-WOR-6): the ghost flags are the OWNER's, by one exchange per
  // advance, so a face's implicit/explicit split agrees across ranks whatever the ghost fluxes
  // (formerly ghost layer 1 was recomputed locally, which agreed only through flow's
  // outflow-correction and ghost-fill ranges). The periodic wrap beyond a non-periodic face is
  // then cleared with the unknown flags, as the local computation had it.
  s.fillGhosts(st.small);
  sco::zeroNonUnknown(st.small, unk, e, 0);
}

/// The advection census (all ranks): small cells, implicit faces, faces carrying flux, guarded
/// faces and outflow-face backflow rows; it also marks the open-face rows built.
inline void countAdvection(ScalarField& sc, bool steady, const bool openHere[6],
                           const FaceFluxCounts& fc, const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  const CCConst unk = cx.unk;
  const C3 e = cx.e;
  const int g = cx.g;
  long cnt[5] = {sco::countSmallLocal(CCConst(st.small), e, g), 0, fc.flux, fc.guarded, 0};
  for (int a = 0; a < 3; ++a)
    cnt[1] += sco::countImplicitLocal(CCConst(st.phi[a]), CCConst(st.small), unk, a, steady, e, g);
  for (int f = 0; f < 6; ++f) {
    st.openFace[f] = openHere[f];
    if (!openHere[f])
      continue;
    long n1 = 0, n2 = 0, n3 = 0;
    sco::openFaceCountsLocal(CCConst(st.phi[f / 2]), CCConst(st.small), unk, st.openInflow[f],
                             f / 2, f % 2, steady, e, g, n1, n2, n3);
    cnt[2] += n1;
    cnt[1] += n2;
    cnt[4] += n3;
  }
#ifdef PECLET_FLOW_MPI
  if (cx.distributed) {
    long o[5];
    MPI_Allreduce(cnt, o, 5, MPI_LONG, MPI_SUM, cx.comm);
    for (int k = 0; k < 5; ++k)
      cnt[k] = o[k];
  }
#endif
  st.numSmall = cnt[0];
  st.numImplicitFaces = cnt[1];
  st.numFluxFaces = cnt[2];
  st.numGuardedFaces = cnt[3];
  st.numBackflowFaces = cnt[4];
}

/// The size of the flux the guard dropped, relative to the largest face flux `phiMax` (all ranks),
/// and one warning above 1e-6: the flow then enters cells that are no fluid unknown, so a uniform
/// field does not stay uniform there (Amendment A4: a solid one cell thick).
template <class Grid>
inline void measureGuardedFlux(const Solver<Grid>& s, ScalarField& sc, double dropped,
                               double phiMax, const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
#ifdef PECLET_FLOW_MPI
  if (cx.distributed) {
    double o = 0.0;
    MPI_Allreduce(&dropped, &o, 1, MPI_DOUBLE, MPI_SUM, cx.comm);
    dropped = o;
  }
#endif
  (void)cx;
  st.guardedFlux = dropped / phiMax;
  if (st.guardedFlux > 1e-6 && !st.warnedGuarded) {
    st.warnedGuarded = true;
    if (s.scalarRootRank())
      std::fprintf(
          stderr,
          "peclet.flow: cut-cell scalar '%s': the flow carries %.2e of the largest face "
          "flux into %ld face(s) of cells the scalar treats as solid; the scalar drops it, "
          "so concentrations next to them are wrong (total mass is kept). Usual cause: a "
          "solid one cell thick, through which the flow leaks; resolve it with two cells "
          "or more (diagnostics.scalar_census 'guarded_flux', printed once)\n",
          sc.name.c_str(), st.guardedFlux, st.numGuardedFaces);
  }
}

/// Review finding 2a (ruling D-WOR-2a): A2 requires an implicit backflow row to be reported. Such
/// a row is AC += F_out < 0 (inflow at the zero-gradient value c_i); it costs the column its
/// dominance (no M-matrix there), and A2's coarse mass omega_open is clamped at 0 on it.
template <class Grid>
inline void warnBackflow(const Solver<Grid>& s, ScalarField& sc, bool steady) {
  ScalarCutState& st = *sc.cut;
  if (steady && st.numBackflowFaces > 0 && !st.warnedBackflow) {
    st.warnedBackflow = true;
    if (s.scalarRootRank())
      std::fprintf(stderr,
                   "peclet.flow: cut-cell scalar '%s': %ld outflow-face row(s) carry BACKFLOW in "
                   "the steady solve (flow entering through an 'outflow' face). Their inflow "
                   "takes the zero-gradient value c_i, which is not a well-posed inflow condition "
                   "(doc/scalar_ibm_design.md §6.5): the matrix loses column dominance there, and "
                   "the advective preconditioner's coarse mass omega_open is clamped at 0 on those "
                   "rows (A2). Prefer an 'inflow' face where fluid enters "
                   "(diagnostics.scalar_census 'num_backflow_faces', printed once)\n",
                   sc.name.c_str(), st.numBackflowFaces);
  }
}

/// The surrogate diagonal, the Krylov scratch and the per-facet coefficients, sized to the block.
inline void allocateWork(ScalarField& sc, std::size_t n, long numFacets) {
  ScalarCutState& st = *sc.cut;
  ensureField(st.SAC, n, sc.name, "_cc_sac");
  ensureField(st.kr, n, sc.name, "_cc_r");
  ensureField(st.krh, n, sc.name, "_cc_rh");
  ensureField(st.kp, n, sc.name, "_cc_p");
  ensureField(st.kv, n, sc.name, "_cc_v");
  ensureField(st.kt, n, sc.name, "_cc_t");
  ensureField(st.kz, n, sc.name, "_cc_z");
  ensureField(st.kz2, n, sc.name, "_cc_z2");
  if (st.cw.extent(0) != (std::size_t)numFacets) {
    st.cw = Kokkos::View<double*, CCMem>(sc.name + "_cc_cw", numFacets);
    st.rw = Kokkos::View<double*, CCMem>(sc.name + "_cc_rw", numFacets);
  }
}

/// The operator's internal coefficients from the stored physical values (§1.2, at advance time)
/// and the mean-gradient mode (§1.5).
template <class Units>
inline void operatorScalars(ScalarCutState& st, bool steady, double dt, double D, const Units& u,
                            long numUnknowns) {
  const double lam = D * u.diffToInt();
  const double idt = steady ? 0.0 : 1.0 / dt;
  const double srcFactor = u.divToInt();
  st.lam = lam;
  st.idt = idt;
  st.dt = steady ? 0.0 : dt;
  st.srcFactor = srcFactor;
  st.steady = steady;
  st.numUnknowns = numUnknowns;
  // mean-gradient mode (§1.5): G' = G hRef; every G term below is skipped when G = 0
  st.meanGradOn = st.meanGrad[0] != 0.0 || st.meanGrad[1] != 0.0 || st.meanGrad[2] != 0.0;
  for (int a = 0; a < 3; ++a) {
    st.gPhys[a] = st.meanGrad[a];
    st.gInt[a] = st.meanGrad[a] * u.lenToPhys();
    st.ubar[a] = 0.0;
  }
}

/// The per-body wall table, resolved and converted (§4.2), and its persistent device copy.
template <class Units>
inline sco::WallTable wallTable(ScalarCutState& st, int nb, const Units& u) {
  st.wtType.assign(nb, st.wallDefault.type);
  st.wtK.assign(nb, st.wallDefault.coefficient);
  st.wtG.assign(nb, st.wallDefault.value);
  st.wtQ.assign(nb, st.wallDefault.value);
  for (const auto& [inst, w] : st.wallInstance)
    if (inst >= 0 && inst < nb) {
      st.wtType[inst] = w.type;
      st.wtK[inst] = w.coefficient;
      st.wtG[inst] = w.value;
      st.wtQ[inst] = w.value;
    }
  const double sp = u.speedToInt();
  for (int b = 0; b < nb; ++b) {
    st.wtK[b] = st.wtType[b] == 2 ? st.wtK[b] * sp : 0.0;
    st.wtQ[b] = st.wtType[b] == 0 ? st.wtQ[b] * sp : 0.0;
    st.wtG[b] = st.wtType[b] == 0 ? 0.0 : st.wtG[b];
  }
  if (st.wtTypeV.extent(0) != (std::size_t)nb) {  // persistent, refilled below (finding 7)
    st.wtTypeV = Kokkos::View<int*, CCMem>("peclet::flow::sco_wt_type", nb);
    st.wtKV = Kokkos::View<double*, CCMem>("peclet::flow::sco_wt_k", nb);
    st.wtGV = Kokkos::View<double*, CCMem>("peclet::flow::sco_wt_g", nb);
    st.wtQV = Kokkos::View<double*, CCMem>("peclet::flow::sco_wt_q", nb);
  }
  sco::WallTable wt;
  wt.nb = nb;
  wt.type = st.wtTypeV;
  wt.k = st.wtKV;
  wt.gval = st.wtGV;
  wt.q = st.wtQV;
  {
    auto ht = Kokkos::create_mirror_view(wt.type);
    auto hk = Kokkos::create_mirror_view(wt.k);
    auto hg = Kokkos::create_mirror_view(wt.gval);
    auto hq = Kokkos::create_mirror_view(wt.q);
    for (int b = 0; b < nb; ++b) {
      ht(b) = st.wtType[b];
      hk(b) = st.wtK[b];
      hg(b) = st.wtG[b];
      hq(b) = st.wtQ[b];
    }
    Kokkos::deep_copy(wt.type, ht);
    Kokkos::deep_copy(wt.k, hk);
    Kokkos::deep_copy(wt.gval, hg);
    Kokkos::deep_copy(wt.q, hq);
  }
  return wt;
}

/// The right-hand side: kappa (idt c^n + S') + the walls' rw.
inline void rightHandSide(ScalarField& sc, const scg::ScalarCutGeometry& gm, const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  if (st.sourceIsField && st.sourceField.extent(0) != cx.n)
    throw std::runtime_error("cut-cell scalar '" + sc.name +
                             "': the per-cell source no longer matches this rank's block "
                             "(redistributed?) -- call set_scalar_source again");
  const bool useField = st.sourceIsField;
  sco::buildRhs(sc.b, CCConst(sc.cOld), cx.kap, cx.unk, st.idt, st.sourceConst,
                CCConst(useField ? st.sourceField : sc.cOld), useField, st.srcFactor, cx.e, cx.g);
  sco::overlayRhs(sc.b, gm.fac, st.rw);
}

/// The Dirichlet value per face cell of domain face f (§1.4), in the persistent `gFace[f]`: the
/// profile or the uniform value, in mean-gradient mode theta_bf = g - G.x_bf (§1.5).
template <class Units>
inline Kokkos::View<double*, CCMem> dirichletFaceValues(ScalarField& sc, int f, const int n[3],
                                                        C3 origin, const Units& u) {
  ScalarCutState& st = *sc.cut;
  const int a = f / 2, side = f % 2;
  int t1, t2;
  sco::faceTangents(a, t1, t2);
  const long nf = (long)n[t1] * n[t2];
  if (st.gFace[f].extent(0) != (std::size_t)nf)  // persistent, refilled below (finding 7)
    st.gFace[f] = Kokkos::View<double*, CCMem>(sc.name + "_cc_gface", nf);
  Kokkos::View<double*, CCMem> gv = st.gFace[f];
  if (st.hasProfile[f] && (st.profileN[f][0] != n[t1] || st.profileN[f][1] != n[t2]))
    throw std::runtime_error("cut-cell scalar '" + sc.name +
                             "': the domain-face profile no longer matches this rank's block");
  if (st.hasProfile[f] || st.meanGradOn) {
    // §1.5: in mean-gradient mode the face holds theta_bf = g - G.x_bf (x_bf the boundary face
    // centre; G_a = 0 on this non-periodic axis by the refusals)
    const int og[3] = {origin.x, origin.y, origin.z};
    const double xa = u.org[a] + (double)(og[a] + (side == 0 ? 0 : n[a])) * u.h[a];
    auto hv = Kokkos::create_mirror_view(gv);
    for (int j2 = 0; j2 < n[t2]; ++j2)
      for (int j1 = 0; j1 < n[t1]; ++j1) {
        const long k = (long)j1 + (long)j2 * n[t1];
        double v = st.hasProfile[f] ? st.profile[f][(std::size_t)k] : sc.bcVal[f];
        if (st.meanGradOn) {
          double p[3];
          p[a] = xa;
          p[t1] = u.org[t1] + ((double)(og[t1] + j1) + 0.5) * u.h[t1];
          p[t2] = u.org[t2] + ((double)(og[t2] + j2) + 0.5) * u.h[t2];
          v -= (st.gPhys[0] * p[0] + st.gPhys[1] * p[1]) + st.gPhys[2] * p[2];
        }
        hv(k) = v;
      }
    Kokkos::deep_copy(gv, hv);
  } else {
    Kokkos::deep_copy(gv, sc.bcVal[f]);
  }
  return gv;
}

/// The advection operator (WO-5, §6) once some face carries flux: the implicit FOU bands (their
/// outflow lumps into the surrogate diagonal through AC), the explicit faces' net outflow at c^n
/// on the rhs, the open domain faces' rows and the mean-gradient source.
template <class Grid, class Units>
inline void advectionOperator(Solver<Grid>& s, ScalarField& sc, bool steady, const CutContext& cx,
                              const Units& u) {
  ScalarCutState& st = *sc.cut;
  const CCConst unk = cx.unk, kap = cx.kap;
  const C3 e = cx.e;
  const int g = cx.g;
  const CCConst px(st.phi[0]), py(st.phi[1]), pz(st.phi[2]);
  sco::advectionBands(sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, st.outflow, px, py, pz,
                      CCConst(st.small), unk, steady, e, g);
  if (!steady) {
    s.fillGhosts(sc.cOld);  // c^n's ghosts: the reconstruction reaches two cells past the face
    for (int a = 0; a < 3; ++a) {
      if (st.Phi[a].extent(0) != cx.n)
        st.Phi[a] = CCField(sc.name + "_cc_Phi", cx.n);
      sco::explicitFaceFluxes(st.Phi[a], CCConst(st.phi[a]), CCConst(sc.cOld), unk,
                              CCConst(st.small), a, sc.scheme, false, e, g);
    }
    sco::explicitAdvectionRhs(sc.b, CCConst(st.Phi[0]), CCConst(st.Phi[1]), CCConst(st.Phi[2]), unk,
                              e, g);
  }
  // WO-5b: the open domain faces' rows (§1.4): inflow F_in g on the rhs, outflow F_out c_i.
  // A2: a steady solve also collects their implicit outflow in omega_open (the advective
  // surrogate's coarse mass), clamped at 0.
  if (steady) {
    if (st.omegaOpen.extent(0) != cx.n)
      st.omegaOpen = CCField(sc.name + "_cc_omega_open", cx.n);
    Kokkos::deep_copy(CCExec(), st.omegaOpen, 0.0);
  }
  for (int f = 0; f < 6; ++f)
    if (st.openFace[f])
      sco::openFaceAdvection(sc.AC, sc.b, st.outflow, CCConst(sc.cOld), CCConst(st.phi[f / 2]),
                             CCConst(st.small), unk, st.gFace[f], st.openInflow[f], f / 2, f % 2,
                             steady, e, g, st.omegaOpen, steady);
  if (steady)
    sco::clampNonNegative(st.omegaOpen, e, g);
  if (st.meanGradOn) {
    // §1.5 advection: theta is advected; the linear part enters exactly as the source
    // -G'.(U'_i/V - kappa_i U'bar), U'bar = sum U'_i / sum kappa_i V (the moving frame)
    const double hh[3] = {0.5 * u.hp[0], 0.5 * u.hp[1], 0.5 * u.hp[2]};
    double m[4];
    sco::cellVelocitySumLocal(px, py, pz, unk, hh, e, g, m);
    double kc = 0.0;
    sco::kappaMomentsLocal(CCConst(sc.c), kap, unk, e, g, kc, m[3]);
#ifdef PECLET_FLOW_MPI
    if (cx.distributed) {
      double o[4];
      MPI_Allreduce(m, o, 4, MPI_DOUBLE, MPI_SUM, cx.comm);
      for (int j = 0; j < 4; ++j)
        m[j] = o[j];
    }
#endif
    for (int a = 0; a < 3; ++a)
      st.ubar[a] = m[3] > 0.0 ? m[a] / m[3] : 0.0;
    sco::meanGradientAdvectionRhs(sc.b, px, py, pz, kap, unk, st.gInt, hh, st.ubar, e, g);
  }
}

/// WO-7: the solid phase's operator (§1.4 solid row, §4.1): psi_s^n, the face products, the mass
/// C_s K kappa_s idt, the 7 bands, the rhs; the per-facet interface coupling cc; the mean-gradient
/// terms of §1.5 on the solid faces and the conjugate facets; the two-field level-0 surrogate.
template <class Units>
inline void conjugateOperator(ScalarField& sc, const scg::ScalarCutGeometry& gm,
                              const sco::MaterialTable& mt, const sco::MeanGradPosition& mgPos,
                              const CutContext& cx, const Units& u) {
  ScalarCutState& st = *sc.cut;
  const CCConst unk = cx.unk, kap = cx.kap;
  const C3 e = cx.e;
  const int g = cx.g;
  const double lam = st.lam, idt = st.idt;
  const CCConst sunk(st.sunk), matv(st.mat);
  ensureField(st.spx, cx.n, sc.name, "_cc_spx");
  ensureField(st.spy, cx.n, sc.name, "_cc_spy");
  ensureField(st.spz, cx.n, sc.name, "_cc_spz");
  ensureField(st.ms, cx.n, sc.name, "_cc_ms");
  ensureField(st.ASC, cx.n, sc.name, "_cc_asc");
  ensureField(st.ASW, cx.n, sc.name, "_cc_asw");
  ensureField(st.ASE, cx.n, sc.name, "_cc_ase");
  ensureField(st.ASS, cx.n, sc.name, "_cc_ass");
  ensureField(st.ASN, cx.n, sc.name, "_cc_asn");
  ensureField(st.ASB, cx.n, sc.name, "_cc_asb");
  ensureField(st.AST, cx.n, sc.name, "_cc_ast");
  ensureField(st.bS, cx.n, sc.name, "_cc_bs");
  ensureField(st.sOld, cx.n, sc.name, "_cc_sold");
  ensureField(st.SACs, cx.n, sc.name, "_cc_sacs");
  ensureField(st.W0, cx.n, sc.name, "_cc_w0");
  if (st.cc.extent(0) != (std::size_t)gm.fac.n)
    st.cc = Kokkos::View<double*, CCMem>(sc.name + "_cc_cc", gm.fac.n);
  sco::zeroNonUnknown(st.solid, sunk, e, g);
  Kokkos::deep_copy(CCExec(), st.sOld, st.solid);
  sco::solidFaceProducts(st.spx, st.spy, st.spz, sunk, matv, CCConst(gm.sax), CCConst(gm.say),
                         CCConst(gm.saz), mt, e);
  sco::solidMass(st.ms, kap, sunk, matv, mt, idt, e, g);
  sco::solidBands(st.ASC, st.ASW, st.ASE, st.ASS, st.ASN, st.ASB, st.AST, CCConst(st.ms), sunk,
                  CCConst(st.spx), CCConst(st.spy), CCConst(st.spz), u.w, e, g);
  sco::solidRhs(st.bS, CCConst(st.ms), CCConst(st.sOld), e, g);
  sco::conjugateCoefficients(st.cc, gm.fac, Kokkos::View<const std::uint8_t*, CCMem>(st.conjF),
                             Kokkos::View<const double*, CCMem>(st.sS), unk, sunk, mt, lam);
  if (st.meanGradOn) {
    double gs[3];
    for (int a = 0; a < 3; ++a)
      gs[a] = u.w[a] * u.hp[a] * st.gInt[a];
    sco::solidMeanGradientFaceRhs(st.bS, sunk, CCConst(st.spx), CCConst(st.spy), CCConst(st.spz),
                                  gs, e, g);
    sco::conjMeanGradientShift(sc.b, st.bS, gm.fac, st.cc, st.offS, st.wS, mgPos);
  }
  // the two-field level-0 surrogate (§4.3)
  sco::conjSurrogate(st.SAC, st.SACs, st.W0, CCConst(sc.AC), CCConst(st.ASC), gm.fac, st.cw, st.cc);
}

/// The singular case (§5.1): steady, no facet with G > 0, no Dirichlet domain face anywhere.
inline bool singularSolve(const ScalarCutState& st, bool steady, bool anyDir, const int bc[6],
                          const CutContext& cx) {
  double sing[2] = {sco::maxFacetLocal(st.cw), anyDir ? 1.0 : 0.0};
#ifdef PECLET_FLOW_MPI
  if (cx.distributed) {
    double gs[2];
    MPI_Allreduce(sing, gs, 2, MPI_DOUBLE, MPI_MAX, cx.comm);
    sing[0] = gs[0];
    sing[1] = gs[1];
  }
#endif
  (void)cx;
  // Review finding 2b (ruling D-WOR-2b): an open domain face carrying flux takes the problem out
  // of the uniform-mean case. An outflow face's column sums to its F_out, not 0, so 1 is not a
  // left null vector and the uniform-mean projection and gauge below are not the compatibility
  // conditions; they are never applied there. (An inflow face needs a scalar Dirichlet value, so
  // that case was never singular.) With open faces but no inflow face, continuity forces backflow
  // and the operator stays singular (A 1 = 0 up to the projection's divergence) with a NON-uniform
  // left null vector: the solve converges for a compatible right-hand side (no source, insulating
  // walls) and otherwise reports non-convergence; the backflow warning above names the cause.
  // `bc_` is global and `st.advecting` a global MAX, so every rank agrees. Without flux an open
  // face is a plain Neumann/Dirichlet scalar face, and the diffusion-only rule stands.
  bool anyOpenFlux = false;
  for (int f = 0; f < 6; ++f)
    anyOpenFlux = anyOpenFlux || bc[f] == 2 || bc[f] == 3;
  anyOpenFlux = anyOpenFlux && st.advecting;
  return steady && !(sing[0] > 0.0) && !(sing[1] > 0.0) && !anyOpenFlux;
}

/// Everything ScalarMG's build reads from this operator (§5.2; ruling D-WO3-3).
template <class Units>
inline ScalarMG::Inputs mgInputs(ScalarField& sc, const scg::ScalarCutGeometry& gm, bool steady,
                                 const CutContext& cx, const Units& u) {
  ScalarCutState& st = *sc.cut;
  const double lam = st.lam;
  ScalarMG::Inputs in;
  in.lam = lam;
  in.idt = st.idt;
  // the level rule: transient with kappa_A = 1 + 4 dt' D' sum_a w_a < ScalarMG::kFullTableKappa
  // -> level 0 alone (WO-7: max(D', D_s') over the conjugate materials, D_s = Lam_s/(C_s K))
  const double kA = 1.0 + 4.0 * st.dt * (st.conj ? std::fmax(lam, st.maxSolidD) : lam) *
                              ((u.w[0] + u.w[1]) + u.w[2]);
  in.fullTable = steady || !(kA < ScalarMG::kFullTableKappa);
  in.singular = st.singular;
  in.SAC = st.SAC;
  in.kappa = cx.kap;
  in.unknown = cx.unk;
  in.sax = CCConst(gm.sax);
  in.say = CCConst(gm.say);
  in.saz = CCConst(gm.saz);
  in.fac = &gm.fac;
  in.facetW = st.cw;
  for (int f = 0; f < 6; ++f)
    in.dirFace[f] = st.dirFace[f];
  if (steady && st.advecting) {
    // A2 (§6.7): the advective surrogate — the operator's bands (SAC the diagonal), the face
    // flux for the coarse advection, omega_open on the coarse mass. `st.advecting` is an
    // all-rank MAX, so every rank takes this path.
    in.advective = true;
    in.AW = sc.AW;
    in.AE = sc.AE;
    in.AS = sc.AS;
    in.AN = sc.AN;
    in.AB = sc.AB;
    in.AT = sc.AT;
    for (int a = 0; a < 3; ++a)
      in.phi[a] = CCConst(st.phi[a]);
    in.omegaOpen = CCConst(st.omegaOpen);
  } else if (st.advecting) {  // the lumped implicit outflow onto the coarse levels (§5.2)
    in.outflow = CCConst(st.outflow);
    in.hasOutflow = true;
  }
  if (st.conj) {  // WO-7: the coupled two-field levels (§5.2)
    in.twoPhase = true;
    in.SACs = st.SACs;
    in.W0 = st.W0;
    in.sunk = CCConst(st.sunk);
    in.spx = CCConst(st.spx);
    in.spy = CCConst(st.spy);
    in.spz = CCConst(st.spz);
    in.ms0 = CCConst(st.ms);
    in.facetC = st.cc;
  }
  return in;
}

/// Review finding 4 (ruling D-WOR-4): the full table's bottom is a fixed number of smoothing
/// sweeps on whatever level the table stops at -- there is no agglomerated exact coarse solve
/// (CutcellMG's 'auto' bottom). An axis that cannot halve (odd, 2-poor, or an odd MPI block or
/// origin) stops the table on a large grid, and the iterations then grow with it. Warned once
/// per scalar, against the pressure's own bottom extent (set_pressure_bottom_extent).
template <class Grid>
inline void warnShallowBottom(const Solver<Grid>& s, ScalarField& sc, bool fullTable) {
  ScalarCutState& st = *sc.cut;
  if (fullTable && !st.warnedBottom) {
    const auto& lc = st.mg->level(st.mg->levelsUsed() - 1);
    const int be = s.pressureBottomExtent();
    if (lc.gdim.x > be || lc.gdim.y > be || lc.gdim.z > be) {
      st.warnedBottom = true;
      if (s.scalarRootRank())
        std::fprintf(stderr,
                     "peclet.flow: cut-cell scalar '%s': the ScalarMG level table stops at %d x "
                     "%d x %d cells (%d levels), larger than the pressure's bottom extent %d on "
                     "some axis -- an axis that cannot halve (odd or 2-poor size, or an odd MPI "
                     "block). Its bottom is smoothing only, not an exact solve, so the iteration "
                     "count grows with the grid (78 iterations at n = 77 against 6 at n = 80). "
                     "Size the grid and the blocks with factors of two (printed once)\n",
                     sc.name.c_str(), lc.gdim.x, lc.gdim.y, lc.gdim.z, st.mg->levelsUsed(), be);
    }
  }
}

/// Subtract the unknowns' mean from a fluid field (the singular projection, §5.1).
inline void removeMean(const CutContext& cx, CCField a, double nUnk) {
  double s[2];
  sco::sumUnknownLocal(CCConst(a), cx.unk, cx.e, cx.g, s[0], s[1]);
  cx.allSum(s, 1);
  if (nUnk > 0.0)
    sco::addOnUnknown(a, cx.unk, -s[0] / nUnk, cx.e, cx.g);
}

/// The same over both phases' unknowns (the null vector is constant in psi).
inline void removeMeanTwo(const CutContext& cx, CCField a, CCField as, const CCConst& sunk,
                          double nTot) {
  double sf[2], ss[2];
  sco::sumUnknownLocal(CCConst(a), cx.unk, cx.e, cx.g, sf[0], sf[1]);
  sco::sumUnknownLocal(CCConst(as), sunk, cx.e, cx.g, ss[0], ss[1]);
  double v[1] = {sf[0] + ss[0]};
  cx.allSum(v, 1);
  if (nTot > 0.0) {
    sco::addOnUnknown(a, cx.unk, -v[0] / nTot, cx.e, cx.g);
    sco::addOnUnknown(as, sunk, -v[0] / nTot, cx.e, cx.g);
  }
}

/// The right-hand side the single-field Krylov sees: b, or (singular) its projection onto the
/// range, with the incompatibility |sum b| / sum |b| recorded.
inline CCField projectedRhs(ScalarField& sc, const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  const double nUnk = (double)st.numUnknowns;
  CCField bK = sc.b;
  st.incompatibility = 0.0;
  if (st.singular) {
    ensureField(st.kb, cx.n, sc.name, "_cc_bproj");
    ensureField(st.kq, cx.n, sc.name, "_cc_q");
    Kokkos::deep_copy(CCExec(), st.kb, sc.b);
    double s[2];
    sco::sumUnknownLocal(CCConst(st.kb), cx.unk, cx.e, cx.g, s[0], s[1]);
    cx.allSum(s, 2);
    st.incompatibility = s[1] > 0.0 ? std::fabs(s[0]) / s[1] : 0.0;
    if (nUnk > 0.0)
      sco::addOnUnknown(st.kb, cx.unk, -s[0] / nUnk, cx.e, cx.g);
    bK = st.kb;
  }
  return bK;
}

/// The single-field Krylov operations: the operator, one ScalarMG V-cycle on the surrogate (§5.2;
/// level 0 alone under the transient level rule), the all-rank dots and maxima; single rank, the
/// device-resident pass (WO-9b, scalar_krylov.hpp). The closures hold references to `s`, `sc`,
/// `k` and `k.cx`, all owned by the caller of the solve and alive until it returns.
template <class Grid>
inline ScalarKrylovOps singleFieldOps(Solver<Grid>& s, ScalarField& sc, const KrylovContext& k) {
  const CutContext& cx = k.cx;
  ScalarKrylovOps ops;
  ops.e = cx.e;
  ops.g = cx.g;
  ops.matvec = [&s, &sc](const ScalarVec& y, const ScalarVec& x) {
    s.scalarCutMatvec(sc, y.f, x.f);
  };
  ops.precond = [&k](const ScalarVec& z, const ScalarVec& r) {
    ScalarCutState& st = k.st;
    CCField rr = r.f;
    if (st.singular) {
      Kokkos::deep_copy(CCExec(), st.kq, r.f);
      removeMean(k.cx, st.kq, k.nUnk);
      rr = st.kq;
    }
    st.mg->apply(z.f, rr);
    if (st.singular)
      removeMean(k.cx, z.f, k.nUnk);
  };
  ops.dot = [&cx](const ScalarVec& a, const ScalarVec& b) {
    double s = sco::dotLocal(CCConst(a.f), CCConst(b.f), cx.e, cx.g);
    cx.allSum(&s, 1);
    return s;
  };
  ops.dot2 = [&cx](const ScalarVec& a, const ScalarVec& b, const ScalarVec& c, double& ab,
                   double& cc) {
    double s[2];
    sco::dot2Local(CCConst(a.f), CCConst(b.f), CCConst(c.f), cx.e, cx.g, s[0], s[1]);
    cx.allSum(s, 2);
    ab = s[0];
    cc = s[1];
  };
  ops.maxabs = [&cx](const ScalarVec& a) {
    return cx.allMax(sco::maxabsLocal(CCConst(a.f), cx.e, cx.g));
  };
  ops.removeMean = [&k](const ScalarVec& a) { removeMean(k.cx, a.f, k.nUnk); };
  if (!cx.distributed) {  // WO-9b: the device-resident pass (scalar_krylov.hpp), single rank
    residentKrylov(k.st, ops);
    ops.dotTo = [&cx](const ScalarVec& a, const ScalarVec& b, skr::Slot s) {
      sco::dotReduce(CCConst(a.f), CCConst(b.f), cx.e, cx.g, s);
    };
    ops.dot2To = [&cx](const ScalarVec& a, const ScalarVec& b, const ScalarVec& c, skr::Slot s1,
                       skr::Slot s2) {
      sco::dot2Reduce(CCConst(a.f), CCConst(b.f), CCConst(c.f), cx.e, cx.g, s1, s2);
    };
    ops.maxabsTo = [&cx](const ScalarVec& a, skr::Slot sf, skr::Slot) {
      sco::maxabsReduce(CCConst(a.f), cx.e, cx.g, Kokkos::Max<double, CCMem>(sf));
    };
  }
  return ops;
}

inline ScalarVec fieldVec(CCField f) {
  ScalarVec v;
  v.f = f;
  return v;
}

inline ScalarVec fieldVecTwo(CCField f, CCField s2) {
  ScalarVec v;
  v.f = f;
  v.s = s2;
  v.solid = true;
  return v;
}

/// Review finding 5 (ruling D-WOR-5): the gauge shift delta adds delta A 1 = delta div to the
/// residual, so the reported residual and flag are re-measured after it -- the Krylov's own
/// true-residual definition (the projected rhs, mean removed), its reference and its 10 rtol.
inline void remeasureAfterGauge(ScalarKrylovResult& kr, const ScalarKrylovOps& ops,
                                const ScalarVec& t, const ScalarVec& x, const ScalarVec& b,
                                const ScalarCutState& st, const CutContext& cx) {
  if (kr.ref > 0.0) {
    ops.matvec(t, x);
    skr::residualFrom(t, b, cx.e, cx.g);
    ops.removeMean(t);
    kr.trueRes = ops.maxabs(t);
    kr.converged = kr.trueRes <= 10.0 * (st.rtol * kr.ref);
  }
}

/// The single-field solve: BiCGStab on c, and for the singular case the gauge sum kappa V c kept
/// at its pre-solve value (§5.1; 0 in mean-gradient mode).
template <class Grid>
inline ScalarKrylovResult solveSingle(Solver<Grid>& s, ScalarField& sc, const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  const CCField bK = projectedRhs(sc, cx);
  // gauge of the singular solve: sum kappa V c is kept at its pre-solve value (§5.1)
  // (in mean-gradient mode the target is 0: sum kappa V theta = 0, §5.1)
  double kc0 = 0.0, k0 = 0.0;
  if (st.singular) {
    double m[2];
    sco::kappaMomentsLocal(CCConst(sc.c), cx.kap, cx.unk, cx.e, cx.g, m[0], m[1]);
    cx.allSum(m, 2);
    kc0 = st.meanGradOn ? 0.0 : m[0];
    k0 = m[1];
  }
  const KrylovContext k{st, cx, CCConst(), (double)st.numUnknowns};
  ScalarKrylovOps ops = singleFieldOps(s, sc, k);
  ScalarKrylovResult kr =
      scalarBiCGStab(ops, fieldVec(bK), fieldVec(sc.c), fieldVec(st.kr), fieldVec(st.krh),
                     fieldVec(st.kp), fieldVec(st.kv), fieldVec(st.kt), fieldVec(st.kz),
                     fieldVec(st.kz2), st.maxit, st.rtol, st.singular);
  if (st.singular && k0 > 0.0) {
    double m[2];
    sco::kappaMomentsLocal(CCConst(sc.c), cx.kap, cx.unk, cx.e, cx.g, m[0], m[1]);
    cx.allSum(m, 2);
    sco::addOnUnknown(sc.c, cx.unk, (kc0 - m[0]) / k0, cx.e, cx.g);
    remeasureAfterGauge(kr, ops, fieldVec(st.kt), fieldVec(sc.c), fieldVec(bK), st, cx);
  }
  return kr;
}

/// The two-field right-hand side {b, b_s}, or (singular) its projection over both phases.
inline void projectedRhsTwo(ScalarField& sc, const CutContext& cx, CCField& bKf, CCField& bKs) {
  ScalarCutState& st = *sc.cut;
  const CCConst sunk(st.sunk);
  const double nTot = (double)st.numUnknowns + (double)st.numSolidUnknowns;
  bKf = sc.b;
  bKs = st.bS;
  st.incompatibility = 0.0;
  if (st.singular) {
    ensureField(st.kb, cx.n, sc.name, "_cc_bproj");
    ensureField(st.kq, cx.n, sc.name, "_cc_q");
    ensureField(st.kbS, cx.n, sc.name, "_cc_bprojs");
    ensureField(st.kqS, cx.n, sc.name, "_cc_qs");
    Kokkos::deep_copy(CCExec(), st.kb, sc.b);
    Kokkos::deep_copy(CCExec(), st.kbS, st.bS);
    double sf[2], ss[2];
    sco::sumUnknownLocal(CCConst(st.kb), cx.unk, cx.e, cx.g, sf[0], sf[1]);
    sco::sumUnknownLocal(CCConst(st.kbS), sunk, cx.e, cx.g, ss[0], ss[1]);
    double v[2] = {sf[0] + ss[0], sf[1] + ss[1]};
    cx.allSum(v, 2);
    st.incompatibility = v[1] > 0.0 ? std::fabs(v[0]) / v[1] : 0.0;
    if (nTot > 0.0) {
      sco::addOnUnknown(st.kb, cx.unk, -v[0] / nTot, cx.e, cx.g);
      sco::addOnUnknown(st.kbS, sunk, -v[0] / nTot, cx.e, cx.g);
    }
    bKf = st.kb;
    bKs = st.kbS;
  }
}

/// gauge (§5.1): sum kappa V c + sum C_s K kappa_s V psi_s over both phases, all ranks.
inline void twoFieldMoments(ScalarField& sc, const sco::MaterialTable& mt, const CutContext& cx,
                            double m[2]) {
  const ScalarCutState& st = *sc.cut;
  const CCConst sunk(st.sunk), matv(st.mat);
  double a[2], b2[2];
  sco::kappaMomentsLocal(CCConst(sc.c), cx.kap, cx.unk, cx.e, cx.g, a[0], a[1]);
  sco::solidMomentsLocal(CCConst(st.solid), cx.kap, sunk, matv, mt, cx.e, cx.g, b2[0], b2[1]);
  m[0] = a[0] + b2[0];
  m[1] = a[1] + b2[1];
  cx.allSum(m, 2);
}

/// The two-field Krylov operations: ScalarVec {c, psi_s}; dots and maxima over both fields; the
/// singular projection over both phases' unknowns (`k.sunk`, `k.nUnk` = both phases' count). The
/// closures hold references to `s`, `sc`, `k` and `k.cx`, all owned by the caller of the solve and
/// alive until it returns.
template <class Grid>
inline ScalarKrylovOps twoFieldOps(Solver<Grid>& s, ScalarField& sc, const KrylovContext& k) {
  const CutContext& cx = k.cx;
  ScalarKrylovOps ops;
  ops.e = cx.e;
  ops.g = cx.g;
  ops.matvec = [&s, &sc](const ScalarVec& y, const ScalarVec& x) {
    s.scalarCutMatvecTwo(sc, y.f, y.s, x.f, x.s);
  };
  ops.precond = [&k](const ScalarVec& z, const ScalarVec& r) {
    ScalarCutState& st = k.st;
    CCField rf = r.f, rs = r.s;
    if (st.singular) {
      Kokkos::deep_copy(CCExec(), st.kq, r.f);
      Kokkos::deep_copy(CCExec(), st.kqS, r.s);
      removeMeanTwo(k.cx, st.kq, st.kqS, k.sunk, k.nUnk);
      rf = st.kq;
      rs = st.kqS;
    }
    st.mg->applyTwo(z.f, z.s, rf, rs);
    if (st.singular)
      removeMeanTwo(k.cx, z.f, z.s, k.sunk, k.nUnk);
  };
  ops.dot = [&cx](const ScalarVec& a, const ScalarVec& b) {
    double v = sco::dotTwoLocal(CCConst(a.f), CCConst(b.f), CCConst(a.s), CCConst(b.s), cx.e, cx.g);
    cx.allSum(&v, 1);
    return v;
  };
  ops.dot2 = [&cx](const ScalarVec& a, const ScalarVec& b, const ScalarVec& c, double& ab,
                   double& cc) {
    double v[2];
    sco::dot2TwoLocal(CCConst(a.f), CCConst(b.f), CCConst(c.f), CCConst(a.s), CCConst(b.s),
                      CCConst(c.s), cx.e, cx.g, v[0], v[1]);
    cx.allSum(v, 2);
    ab = v[0];
    cc = v[1];
  };
  ops.maxabs = [&cx](const ScalarVec& a) {
    return cx.allMax(std::fmax(sco::maxabsLocal(CCConst(a.f), cx.e, cx.g),
                               sco::maxabsLocal(CCConst(a.s), cx.e, cx.g)));
  };
  ops.removeMean = [&k](const ScalarVec& a) { removeMeanTwo(k.cx, a.f, a.s, k.sunk, k.nUnk); };
  if (!cx.distributed) {  // WO-9b: the device-resident pass (scalar_krylov.hpp), single rank
    residentKrylov(k.st, ops);
    ops.dotTo = [&cx](const ScalarVec& a, const ScalarVec& b, skr::Slot s) {
      sco::dotTwoReduce(CCConst(a.f), CCConst(b.f), CCConst(a.s), CCConst(b.s), cx.e, cx.g, s);
    };
    ops.dot2To = [&cx](const ScalarVec& a, const ScalarVec& b, const ScalarVec& c, skr::Slot s1,
                       skr::Slot s2) {
      sco::dot2TwoReduce(CCConst(a.f), CCConst(b.f), CCConst(c.f), CCConst(a.s), CCConst(b.s),
                         CCConst(c.s), cx.e, cx.g, s1, s2);
    };
    ops.maxabsTo = [&cx](const ScalarVec& a, skr::Slot sf, skr::Slot ss) {
      sco::maxabsReduce(CCConst(a.f), cx.e, cx.g, Kokkos::Max<double, CCMem>(sf));
      sco::maxabsReduce(CCConst(a.s), cx.e, cx.g, Kokkos::Max<double, CCMem>(ss));
    };
  }
  return ops;
}

/// WO-7: the two-field solve (§5.1 on both phases): the same BiCGStab on {c, psi_s}, the gauge
/// weights kappa and C_s K kappa_s.
template <class Grid>
inline ScalarKrylovResult solveTwo(Solver<Grid>& s, ScalarField& sc, const sco::MaterialTable& mt,
                                   const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  const CCConst sunk(st.sunk);
  ensureField(st.krS, cx.n, sc.name, "_cc_rs");
  ensureField(st.krhS, cx.n, sc.name, "_cc_rhs");
  ensureField(st.kpS, cx.n, sc.name, "_cc_ps");
  ensureField(st.kvS, cx.n, sc.name, "_cc_vs");
  ensureField(st.ktS, cx.n, sc.name, "_cc_ts");
  ensureField(st.kzS, cx.n, sc.name, "_cc_zs");
  ensureField(st.kz2S, cx.n, sc.name, "_cc_z2s");
  CCField bKf, bKs;
  projectedRhsTwo(sc, cx, bKf, bKs);
  // gauge (§5.1): sum kappa V c + sum C_s K kappa_s V psi_s kept (0 in mean-gradient mode)
  double kc0 = 0.0, k0 = 0.0;
  if (st.singular) {
    double m[2];
    twoFieldMoments(sc, mt, cx, m);
    kc0 = st.meanGradOn ? 0.0 : m[0];
    k0 = m[1];
  }
  const KrylovContext k{st, cx, sunk, (double)st.numUnknowns + (double)st.numSolidUnknowns};
  ScalarKrylovOps ops = twoFieldOps(s, sc, k);
  ScalarKrylovResult kr = scalarBiCGStab(
      ops, fieldVecTwo(bKf, bKs), fieldVecTwo(sc.c, st.solid), fieldVecTwo(st.kr, st.krS),
      fieldVecTwo(st.krh, st.krhS), fieldVecTwo(st.kp, st.kpS), fieldVecTwo(st.kv, st.kvS),
      fieldVecTwo(st.kt, st.ktS), fieldVecTwo(st.kz, st.kzS), fieldVecTwo(st.kz2, st.kz2S),
      st.maxit, st.rtol, st.singular);
  if (st.singular && k0 > 0.0) {
    double m[2];
    twoFieldMoments(sc, mt, cx, m);
    const double d = (kc0 - m[0]) / k0;
    sco::addOnUnknown(sc.c, cx.unk, d, cx.e, cx.g);
    sco::addOnUnknown(st.solid, sunk, d, cx.e, cx.g);
    // review finding 5: the residual after the gauge shift, as in the single-field solve
    remeasureAfterGauge(kr, ops, fieldVecTwo(st.kt, st.ktS), fieldVecTwo(sc.c, st.solid),
                        fieldVecTwo(bKf, bKs), st, cx);
  }
  s.fillGhosts(st.solid);
  return kr;
}

/// The solve's statistics and the once-per-scalar non-convergence warning (rank 0).
inline void recordSolve(ScalarField& sc, const ScalarKrylovResult& kr, const CutContext& cx) {
  ScalarCutState& st = *sc.cut;
  st.iterations = kr.iterations;
  st.residual = kr.ref > 0.0 ? kr.trueRes / kr.ref : 0.0;
  st.converged = kr.converged;
  if (!kr.converged && !st.warnedNoConv) {
    st.warnedNoConv = true;
    bool root = true;
#ifdef PECLET_FLOW_MPI
    if (cx.distributed) {
      int r = 0;
      MPI_Comm_rank(cx.comm, &r);
      root = r == 0;
    }
#endif
    (void)cx;
    if (root)
      std::fprintf(stderr,
                   "peclet.flow: cut-cell scalar '%s': the solve did not converge in %d "
                   "iterations (residual %.3e of the reference, tolerance %.1e); the iterate is "
                   "kept -- see diagnostics.scalar_census (printed once)\n",
                   sc.name.c_str(), kr.iterations, st.residual, st.rtol);
  }
}

}  // namespace scd

template <class Grid>
void Solver<Grid>::scalarCutAdvection(ScalarField& sc, bool steady) {
  ScalarCutState& st = *sc.cut;
  const scg::ScalarCutGeometry& gm = scg_;
  scd::CutContext cx = scd::cutContext(e_, G, n_, gm, distributed_);
#ifdef PECLET_FLOW_MPI
  cx.comm = comm_;
#endif
  for (int a = 0; a < 3; ++a)
    scd::ensureField(st.phi[a], n_, sc.name, "_cc_phi");
  // the face flux of the projection in force, guarded (sco::faceFluxes). A steady solve is called
  // outside step(), so it fills the face velocity's ghosts itself (advanceScalars did for an
  // advance).
  // WO-5b (§6.5): the open (inflow/outflow) global faces this rank touches take the boundary-face
  // flux the last projection constrained (scalarCaptureOpenFaceFlux), written over the guard's 0.
  bool anyOpen = false, openHere[6];
  for (int f = 0; f < 6; ++f) {
    const bool o = bc_[f] == 2 || bc_[f] == 3;
    anyOpen = anyOpen || o;
    openHere[f] = o && scalarOpenValid_ && touchesGlobalFace(f);
    st.openFace[f] = false;
    st.openInflow[f] = bc_[f] == 2;
  }
  const scd::FaceFluxCounts fc =
      scd::faceFluxPass(*this, sc, steady, openHere, scalarOpenFlux_, cx);
  // (the fourth maximum, collocated only: the CELL velocity, which moves while the face field may
  // not exist)
  double vcell = 0.0;
  if constexpr (Grid::collocated)
    for (int a = 0; a < 3; ++a)
      vcell = std::fmax(vcell, sco::maxabsLocal(CCConst(C[a].u), e_, G));
  double mx[4];
  scd::advectionMaxima(st, fc.vmax, vcell, cx, u_, mx);
  st.maxCellPeclet = mx[2];
  scd::refuseUnadvectable(sc.name, mx, Grid::collocated && !faceFieldValid_, !cutcellPressure_,
                          anyOpen && !scalarOpenValid_);
  st.advecting = mx[0] > 0.0;
  scd::resetAdvectionCensus(st);
  if (!st.advecting) {
    scd::countGuardedOnly(st, fc.guarded, cx);
    return;
  }
  scd::ensureField(st.small, n_, sc.name, "_cc_small");
  scd::ensureField(st.outflow, n_, sc.name, "_cc_outflow");
  if (steady)  // §6.7: implicit FOU on every face; no classification
    Kokkos::deep_copy(CCExec(), st.small, 0.0);
  else
    scd::classifySmallCells(*this, sc, gm, dt_, cx);
  scd::countAdvection(sc, steady, openHere, fc, cx);
  scd::measureGuardedFlux(*this, sc, fc.guardedFlux, mx[0], cx);
  scd::warnBackflow(*this, sc, steady);
}

template <class Grid>
void Solver<Grid>::advanceScalarCutCell(ScalarField& sc) {
  scalarCutAssembleSolve(sc, false);
}

template <class Grid>
void Solver<Grid>::solveScalarSteady(const std::string& name) {
  ScalarField& sc = cutcellScalar(name, "solve_scalar_steady");
  refuseGhostFaceField("solve_scalar_steady");
  scalarCutAssembleSolve(sc, true);
}

template <class Grid>
void Solver<Grid>::scalarCutAssembleSolve(ScalarField& sc, bool steady) {
  scalarCutRefusals(sc);
  ensureScalarCutGeometry();
  ScalarCutState& st = *sc.cut;
  const scg::ScalarCutGeometry& gm = scg_;
  const CCConst unk(gm.unknown), kap(gm.kappa);
  scd::CutContext cx = scd::cutContext(e_, G, n_, gm, distributed_);
#ifdef PECLET_FLOW_MPI
  cx.comm = comm_;
#endif
  scd::allocateWork(sc, n_, gm.fac.n);
  scd::operatorScalars(st, steady, dt_, sc.Dphys, u_, gm.census.numUnknowns);
  const double lam = st.lam, idt = st.idt;
  const sco::MeanGradPosition mgPos = scalarMeanGradPosition(st.gPhys);
  // the field: identity-row cells hold exactly 0 (§1.3), the time base is c^n
  sco::zeroNonUnknown(sc.c, unk, e_, G);
  Kokkos::deep_copy(CCExec(), sc.cOld, sc.c);
  // bands
  sco::buildBands(sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, kap, unk, CCConst(gm.sax),
                  CCConst(gm.say), CCConst(gm.saz), lam, idt, u_.w, e_, G);
  const int nb = scalarNumBodies();
  const sco::WallTable wt = scd::wallTable(st, nb, u_);
  sco::facetCoefficients(st.cw, st.rw, gm.fac, unk, wt, lam);
  if (st.meanGradOn)  // §1.5: rw = alpha G_phi (g - sum_k w_k G.x_k) on Dirichlet/Robin facets
    sco::meanGradientProbeShift(st.rw, gm.fac, st.cw, mgPos);
  // WO-7: a conjugate body makes this a two-field solve (§1.1, D8); without one the single-phase
  // path below runs unchanged
  st.conj = false;
  for (int b = 0; b < nb; ++b)
    st.conj = st.conj || st.wtType[(std::size_t)b] == 3;
  st.conj = st.conj && st.solid.extent(0) == n_;
  sco::MaterialTable mt;
  if (st.conj) {
    std::vector<char> conjB;
    mt = scalarMaterialTable(sc, conjB);
    ensureScalarSolidRecord(sc, conjB);
  }
  countInactiveFacets(sc);
  scalarCutWarnings(sc);
  scd::rightHandSide(sc, gm, cx);
  // Dirichlet domain faces (§1.4): fold 2 Lam w_a a_bf into the diagonal and the rhs
  const CCField saAx[3] = {gm.sax, gm.say, gm.saz};
  const int nBlock[3] = {nx_, ny_, nz_};
  bool anyDir = false;
  for (int f = 0; f < 6; ++f) {
    st.dirFace[f] = false;
    if (sc.bc[f] != 2 || bc_[f] == 0 || !touchesGlobalFace(f))
      continue;
    const int a = f / 2, side = f % 2;
    const Kokkos::View<double*, CCMem> gv = scd::dirichletFaceValues(sc, f, nBlock, og_, u_);
    st.dirFace[f] = true;
    anyDir = true;
    sco::dirichletFaceFold(sc.AC, sc.b, unk, CCConst(saAx[a]), gv, lam * u_.w[a], a, side, e_, G);
  }
  if (st.meanGradOn) {  // §1.5 faces: the G.x part of every coupled face term on the rhs
    double gf[3];
    for (int a = 0; a < 3; ++a)
      gf[a] = lam * u_.w[a] * u_.hp[a] * st.gInt[a];
    sco::meanGradientFaceRhs(sc.b, unk, CCConst(gm.sax), CCConst(gm.say), CCConst(gm.saz), gf, e_,
                             G);
  }
  // advection (WO-5, §6): the face flux of the projection, the small-cell split, the implicit FOU
  // bands and the explicit faces. Skipped entirely when no face carries flux (the WO-4 operator).
  scalarCutAdvection(sc, steady);
  if (st.advecting)
    scd::advectionOperator(*this, sc, steady, cx, u_);
  if (st.conj)
    scd::conjugateOperator(sc, gm, mt, mgPos, cx, u_);
  else  // the level-0 surrogate diagonal (§4.3)
    sco::surrogateDiagonal(st.SAC, CCConst(sc.AC), gm.fac, st.cw);
  st.singular = scd::singularSolve(st, steady, anyDir, bc_, cx);
  st.built = true;
  st.opVersion = scgVersion_;
  // ScalarMG (§5.2): the level table once per geometry version and block (VelocityMG's rule), the
  // surrogate on every level rebuilt with the operator (ruling D-WO3-3)
  if (!st.mg || st.mgVersion != gm.version || st.mgN != n_) {
    st.mg = std::make_shared<ScalarMG>();
    st.mg->setMetric(u_.w, u_.hp);
    const bool per[3] = {bc_[0] == 0, bc_[2] == 0, bc_[4] == 0};
    st.mg->setPeriodic(per);
    ScalarMG::Fill fill0 = [this](CCField f) { fillGhosts(f); };
#ifdef PECLET_FLOW_MPI
    if (distributed_)
      st.mg->initMpi(*dec_, comm_, og_, fill0);
    else
#endif
    {
      st.mg->init(nx_, ny_, nz_, fill0);
      st.mg->setLevel0Wrap(true);  // single rank: fillGhosts = the periodic wrap of x, y, z
    }
    st.mgVersion = gm.version;
    st.mgN = n_;
  }
  {
    const ScalarMG::Inputs in = scd::mgInputs(sc, gm, steady, cx, u_);
    st.mg->build(in);
    st.mgLevels = st.mg->levelsUsed();
    scd::warnShallowBottom(*this, sc, in.fullTable);
  }
  const ScalarKrylovResult kr =
      st.conj ? scd::solveTwo(*this, sc, mt, cx) : scd::solveSingle(*this, sc, cx);
  fillGhosts(sc.c);
  scd::recordSolve(sc, kr, cx);
}

template <class Grid>
bool Solver<Grid>::scalarRootRank() const {
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    int r = 0;
    MPI_Comm_rank(comm_, &r);
    return r == 0;
  }
#endif
  return true;
}

template <class Grid>
void Solver<Grid>::countInactiveFacets(ScalarField& sc) {
  ScalarCutState& st = *sc.cut;
  const std::vector<char> key = st.conj ? st.solidKey : std::vector<char>();
  if (st.inactiveVersion == scg_.version && st.inactiveKey == key)
    return;
  double a[2] = {0.0, 0.0};  // the dropped facets, all facets
  a[0] = sco::inactiveFacetAlphaLocal(scg_.fac, CCConst(scg_.unknown), st.conj,
                                      Kokkos::View<const std::uint8_t*, CCMem>(st.conjF),
                                      CCConst(st.sunk), a[1]);
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double o[2] = {0.0, 0.0};
    MPI_Allreduce(a, o, 2, MPI_DOUBLE, MPI_SUM, comm_);
    a[0] = o[0];
    a[1] = o[1];
  }
#endif
  st.inactiveFacetArea = a[0] * u_.vol * u_.areaToPhys();
  st.inactiveFacetShare = a[1] > 0.0 ? a[0] / a[1] : 0.0;
  st.inactiveVersion = scg_.version;
  st.inactiveKey = key;
}

template <class Grid>
void Solver<Grid>::scalarCutWarnings(ScalarField& sc) {
  ScalarCutState& st = *sc.cut;
  if (st.warnedGeometryVersion == scg_.version)
    return;
  st.warnedGeometryVersion = scg_.version;
  bool root = true;
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    int r = 0;
    MPI_Comm_rank(comm_, &r);
    root = r == 0;
  }
#endif
  if (!root)
    return;
  const scg::ScalarCutCensus& c = scg_.census;
  const char* nm = sc.name.c_str();
  if (c.numThinSolid > 0)
    std::fprintf(
        stderr,
        "peclet.flow: cut-cell scalar '%s': %ld thin-solid cell(s) -- a solid thinner than "
        "about a cell, so one fluid unknown spans both of its sides and the scalar passes "
        "through it (a resolution warning; diagnostics.scalar_census 'num_thin_solid', "
        "printed once)\n",
        nm, c.numThinSolid);
  const auto r2Warn = [&](const char* side, long r2, long total) {
    if (total > 0 && 100 * r2 > total)
      std::fprintf(stderr,
                   "peclet.flow: cut-cell scalar '%s': %ld of %ld %s probes (%.2f %%, more than "
                   "1 %%) fell back to the first-order last rung R2 -- contacts, thin gaps or "
                   "corners under-resolved (diagnostics.scalar_census 'probe_rungs', printed "
                   "once)\n",
                   nm, r2, total, side, 100.0 * (double)r2 / (double)total);
  };
  r2Warn("fluid", c.rungs[3], c.rungs[0] + c.rungs[1] + c.rungs[2] + c.rungs[3]);
  if (st.conj)
    r2Warn("solid", st.solidRungs[3],
           st.solidRungs[0] + st.solidRungs[1] + st.solidRungs[2] + st.solidRungs[3]);
  if (c.numSealed > 0 && c.sealedVolume > 1e-6 * c.fluidVolume)
    std::fprintf(stderr,
                 "peclet.flow: cut-cell scalar '%s': %ld sealed cell(s) (fluid behind closed "
                 "faces, not unknowns) hold %.2e of the fluid volume, more than 1e-6 "
                 "(diagnostics.scalar_census 'num_sealed' / 'sealed_volume', printed once)\n",
                 nm, c.numSealed, c.fluidVolume > 0.0 ? c.sealedVolume / c.fluidVolume : 0.0);
  // slivers at contacts drop about 1e-7 of the wall; a lost wall is far above this
  if (st.inactiveFacetShare > 1e-6)
    std::fprintf(stderr,
                 "peclet.flow: cut-cell scalar '%s': immersed wall of area %.3e (%.1e of the wall) "
                 "carries no flux: its cells are not unknowns of both sides "
                 "(diagnostics.scalar_census 'inactive_facet_area', printed once)\n",
                 nm, st.inactiveFacetArea, st.inactiveFacetShare);
}

template <class Grid>
std::vector<double> Solver<Grid>::scalarWallFlux(const std::string& name) {
  ScalarField& sc = cutcellScalar(name, "scalar_wall_flux");
  ScalarCutState& st = *sc.cut;
  const int nb = scalarNumBodies();
  std::vector<double> out((std::size_t)nb, 0.0);
  if (!scalarOperatorReadable(st, "scalar_wall_flux"))
    return out;
  const auto& fo = scg_.fac;
  Kokkos::View<double*, CCMem> up("peclet::flow::sco_up", fo.n), qin("peclet::flow::sco_qin", fo.n);
  fillGhosts(sc.c);
  if (st.conj) {  // WO-7: a conjugate body's flux into the fluid is its interface flux cc (u_ps -
                  // u_pf)
    Kokkos::View<double*, CCMem> us("peclet::flow::sco_us", fo.n);
    fillGhosts(st.solid);
    sco::conjFacetFlux(up, us, qin, CCConst(sc.c), CCConst(st.solid), fo, st.cw, st.rw, st.cc,
                       st.offS, st.wS, scalarMeanGradPosition(st.gPhys), st.meanGradOn);
  } else {
    sco::facetFlux(up, qin, CCConst(sc.c), fo, st.cw, st.rw);
  }
  auto hq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), qin);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.body);
  for (long f = 0; f < fo.n; ++f) {  // facet order: deterministic
    int b = hb(f);
    if (b < 0 || b >= nb)
      b = 0;
    out[(std::size_t)b] += u_.vol * hq(f);
  }
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    std::vector<double> o(out.size());
    MPI_Allreduce(out.data(), o.data(), nb, MPI_DOUBLE, MPI_SUM, comm_);
    out = o;
  }
#endif
  const double toPhys = u_.volToPhys() * u_.divToPhys();
  for (auto& v : out)
    v *= toPhys;
  return out;
}

template <class Grid>
typename Solver<Grid>::ScalarCutBudget Solver<Grid>::scalarBudget(const std::string& name) {
  ScalarField& sc = cutcellScalar(name, "scalar_budget");
  ScalarCutState& st = *sc.cut;
  ScalarCutBudget out;
  if (!scalarOperatorReadable(st, "scalar_budget"))
    return out;
  const scg::ScalarCutGeometry& gm = scg_;
  const CCConst unk(gm.unknown), kap(gm.kappa);
  const double V = u_.vol;
  // the residual of the stored system at the stored solution, r = b - A c, in flux form
  // (sco::residualFluxForm: the same r in exact arithmetic, round-off at the scale of the fluxes)
  fillGhosts(sc.c);
  sco::residualFluxForm(st.kt, CCConst(sc.c), CCConst(sc.b), kap, unk, CCConst(gm.sax),
                        CCConst(gm.say), CCConst(gm.saz), st.lam, st.idt, u_.w, e_, G);
  if (st.conj) {  // WO-7: the solid rows (flux form) and the two-field overlay, both subtracted
    fillGhosts(st.solid);
    sco::solidResidualFluxForm(st.ktS, CCConst(st.solid), CCConst(st.bS), CCConst(st.ms),
                               CCConst(st.sunk), CCConst(st.spx), CCConst(st.spy), CCConst(st.spz),
                               u_.w, e_, G);
    sco::conjOverlayApply(st.kt, st.ktS, CCConst(sc.c), CCConst(st.solid), gm.fac, st.cw, st.cc,
                          st.offS, st.wS, /*subtract=*/true);
  } else {
    sco::overlayApply(st.kt, CCConst(sc.c), gm.fac, st.cw, /*subtract=*/true);
  }
  if (st.advecting)  // the implicit faces' outflow (the explicit faces' sits in b)
    sco::advectionResidual(st.kt, CCConst(sc.c), CCConst(st.phi[0]), CCConst(st.phi[1]),
                           CCConst(st.phi[2]), CCConst(st.small), unk, st.steady, e_, G);
  if (st.advecting)  // WO-5b: the open faces' implicit outflow
    for (int f = 0; f < 6; ++f)
      if (st.openFace[f])
        sco::openFaceResidual(st.kt, CCConst(sc.c), CCConst(st.phi[f / 2]), CCConst(st.small), unk,
                              st.openInflow[f], f / 2, f % 2, st.steady, e_, G);
  {
    const CCField saAx[3] = {gm.sax, gm.say, gm.saz};
    for (int f = 0; f < 6; ++f)
      if (st.dirFace[f])
        sco::dirichletFaceResidual(st.kt, CCConst(sc.c), unk, CCConst(saAx[f / 2]),
                                   st.lam * u_.w[f / 2], f / 2, f % 2, e_, G);
  }
  double v[6] = {0, 0, 0, 0, 0, 0};  // sum r, kappa c, kappa c^n, wall, boundary, source
  {
    double sumAbs = 0.0, kc = 0.0, k = 0.0;
    sco::sumUnknownLocal(CCConst(st.kt), unk, e_, G, v[0], sumAbs);  // identity rows: r = 0
    sco::kappaMomentsLocal(CCConst(sc.c), kap, unk, e_, G, kc, k);
    v[1] = kc;
    sco::kappaMomentsLocal(CCConst(sc.cOld), kap, unk, e_, G, kc, k);
    v[2] = kc;
  }
  {
    const auto& fo = gm.fac;
    Kokkos::View<double*, CCMem> up("peclet::flow::sco_up", fo.n),
        qin("peclet::flow::sco_qin", fo.n);
    sco::facetFlux(up, qin, CCConst(sc.c), fo, st.cw, st.rw);
    auto hq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), qin);
    double w = 0.0;
    for (long f = 0; f < fo.n; ++f)
      w += hq(f);
    v[3] = w;
  }
  {
    const CCField saAx[3] = {gm.sax, gm.say, gm.saz};
    double bsum = 0.0;
    for (int f = 0; f < 6; ++f)
      if (st.dirFace[f])
        bsum += sco::dirichletFaceInflux(CCConst(sc.c), unk, CCConst(saAx[f / 2]), st.gFace[f],
                                         st.lam * u_.w[f / 2], 1.0, f / 2, f % 2, e_, G);
    if (st.advecting)  // WO-5b: the advective flux through the open faces
      for (int f = 0; f < 6; ++f)
        if (st.openFace[f])
          bsum += sco::openFaceInflux(CCConst(sc.c), CCConst(sc.cOld), CCConst(st.phi[f / 2]),
                                      CCConst(st.small), unk, st.gFace[f], st.openInflow[f], 1.0,
                                      f / 2, f % 2, st.steady, e_, G);
    v[4] = bsum;
  }
  {
    const bool useField = st.sourceField.extent(0) == n_;
    v[5] = sco::sourceSumLocal(kap, unk, st.sourceConst, CCConst(useField ? st.sourceField : sc.c),
                               useField, st.srcFactor, e_, G);
  }
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double o[6];
    MPI_Allreduce(v, o, 6, MPI_DOUBLE, MPI_SUM, comm_);
    for (int j = 0; j < 6; ++j)
      v[j] = o[j];
  }
#endif
  // internal: per unit V sums times V
  double sumR = V * v[0];
  const double mass = V * v[1], massOld = V * v[2], wall = V * v[3], bnd = V * v[4], src = V * v[5];
  // WO-7: the solid rows' residual and the solid mass sum C_s K kappa_s V psi_s (now and at the
  // time base). The conjugate facets' flux is internal (it enters both rows), so `wall_in` keeps
  // the wall facets alone and `d_mass` is the change of the TOTAL (fluid + solid) mass.
  double massS = 0.0, massSOld = 0.0;
  if (st.conj) {
    sco::MaterialTable mt;
    std::vector<char> conjB;
    mt = scalarMaterialTable(sc, conjB);
    double vs[3] = {0.0, 0.0, 0.0}, sAbs = 0.0, w = 0.0;
    sco::sumUnknownLocal(CCConst(st.ktS), CCConst(st.sunk), e_, G, vs[0], sAbs);
    sco::solidMomentsLocal(CCConst(st.solid), kap, CCConst(st.sunk), CCConst(st.mat), mt, e_, G,
                           vs[1], w);
    sco::solidMomentsLocal(CCConst(st.sOld), kap, CCConst(st.sunk), CCConst(st.mat), mt, e_, G,
                           vs[2], w);
#ifdef PECLET_FLOW_MPI
    if (distributed_) {
      double o[3];
      MPI_Allreduce(vs, o, 3, MPI_DOUBLE, MPI_SUM, comm_);
      for (int j = 0; j < 3; ++j)
        vs[j] = o[j];
    }
#endif
    sumR = V * (v[0] + vs[0]);
    massS = V * vs[1];
    massSOld = V * vs[2];
  }
  const double toMass = u_.volToPhys(), toRate = u_.volToPhys() * u_.divToPhys();
  out.mass = mass * toMass;
  out.massSolid = massS * toMass;
  out.wallIn = wall * toRate;
  out.boundaryIn = bnd * toRate;
  out.sourceIn = src * toRate;
  if (st.steady) {  // a rate balance: no storage term, the defect is sum V r per unit time
    out.dMass = 0.0;
    out.defect = sumR * toRate;
    out.identityError = (-(wall + bnd + src) + sumR) * toRate;
  } else {
    const double dm = st.conj ? (mass + massS) - (massOld + massSOld) : mass - massOld;
    out.dMass = dm * toMass;
    out.defect = st.dt * sumR * toMass;
    out.identityError = (dm - st.dt * (wall + bnd + src) + st.dt * sumR) * toMass;
  }
  return out;
}

template <class Grid>
typename Solver<Grid>::ScalarCutFacets Solver<Grid>::scalarFacets(const std::string& name) {
  ScalarField& sc = cutcellScalar(name, "scalar_facets");
  ScalarCutState& st = *sc.cut;
  ensureScalarCutGeometry();
  const auto& fo = scg_.fac;
  ScalarCutFacets out;
  const long n = fo.n;
  out.centroid.assign((std::size_t)n * 3, 0.0);
  out.normal.assign((std::size_t)n * 3, 0.0);
  out.area.assign((std::size_t)n, 0.0);
  out.wallValue.assign((std::size_t)n, std::numeric_limits<double>::quiet_NaN());
  out.flux.assign((std::size_t)n, 0.0);
  out.instance.assign((std::size_t)n, 0);
  out.rung.assign((std::size_t)n, 0);
  auto hcell = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.cell);
  auto halpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.alpha);
  auto hn = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.normal);
  auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.centroid);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.body);
  auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.sF);
  auto hr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.rungF);
  auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), scg_.unknown);
  Kokkos::View<double*, CCMem> up("peclet::flow::sco_up", n), qin("peclet::flow::sco_qin", n);
  Kokkos::View<double*, CCMem> usv("peclet::flow::sco_us", n);
  // the geometry columns stay available after a geometry or partition change; the solution columns
  // (wall value, flux) do not: NaN until the next advance, never values of the old facets
  const bool have = st.built && st.opVersion == scgVersion_ && st.cw.extent(0) == (std::size_t)n;
  if (st.built && st.opVersion != scgVersion_)
    out.flux.assign((std::size_t)n, std::numeric_limits<double>::quiet_NaN());
  const bool conj = have && st.conj && st.cc.extent(0) == (std::size_t)n;
  if (have) {
    fillGhosts(sc.c);
    if (conj) {
      fillGhosts(st.solid);
      sco::conjFacetFlux(up, usv, qin, CCConst(sc.c), CCConst(st.solid), fo, st.cw, st.rw, st.cc,
                         st.offS, st.wS, scalarMeanGradPosition(st.gPhys), st.meanGradOn);
    } else {
      sco::facetFlux(up, qin, CCConst(sc.c), fo, st.cw, st.rw);
    }
  }
  auto hup = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), up);
  auto hq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), qin);
  // mean-gradient mode (§1.5): the probe value of c is that of theta plus sum_k w_k G.x_k
  const bool mgOn = have && st.meanGradOn;
  const sco::MeanGradPosition mgPos = scalarMeanGradPosition(st.gPhys);
  auto hoff = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.offF);
  auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fo.wF);
  const int og[3] = {og_.x, og_.y, og_.z};
  const double l = u_.lenToPhys();
  const int nb = scalarNumBodies();
  for (long f = 0; f < n; ++f) {
    const long i = hcell(f);
    const long xyz[3] = {i % e_.x, (i / e_.x) % e_.y, i / ((long)e_.x * e_.y)};
    for (int d = 0; d < 3; ++d) {
      out.centroid[(std::size_t)(3 * f + d)] =
          u_.org[d] + ((double)(xyz[d] - G + og[d]) + 0.5) * u_.h[d] + hc(f, d) * l;
      out.normal[(std::size_t)(3 * f + d)] = hn(f, d);
    }
    out.area[(std::size_t)f] = halpha(f) * u_.vol * u_.areaToPhys();
    out.instance[(std::size_t)f] = hb(f);
    out.rung[(std::size_t)f] = (int)hr(f);
    if (!have || !(hu(i) > 0.5))
      continue;
    int b = hb(f);
    if (b < 0 || b >= nb)
      b = 0;
    double u = hup(f);
    if (mgOn)
      for (int k = 0; k < 8; ++k)
        u += hw(f, k) * mgPos(i + (long)hoff(f, k));
    const double a = halpha(f), s = hs(f), lam = st.lam;
    const int t = st.wtType[(std::size_t)b];
    double cG;
    if (t == 3) {  // WO-7, conjugate: psi_Gamma,f = u_pf + q s_f / Lam_f, q = flux into the fluid
      const double q = a > 0.0 ? hq(f) / a : 0.0;
      cG = lam > 0.0 ? u + q * s / lam : u;
    } else if (t == 1)
      cG = st.wtG[(std::size_t)b];
    else if (t == 2) {
      const double k = st.wtK[(std::size_t)b];
      cG = (lam + k * s) > 0.0 ? (lam * u + k * s * st.wtG[(std::size_t)b]) / (lam + k * s) : u;
    } else
      cG = lam > 0.0 ? u + st.wtQ[(std::size_t)b] * s / lam : u;
    out.wallValue[(std::size_t)f] = cG;
    out.flux[(std::size_t)f] = a > 0.0 ? hq(f) / a / u_.speedToInt() : 0.0;
  }
  return out;
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_SCALARS_CUTCELL_HPP
