/// @file
/// @brief flow — IbmSolver transported scalars: addScalar/setScalarBc/advanceScalars and their BC
/// application.
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_SCALARS_HPP
#define PECLET_FLOW_FLOW_IBM_SCALARS_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::addScalar(const std::string& name, double D, int scheme, int iters,
                             bool cutcell) {
  ScalarField sc;
  sc.name = name;
  sc.c = addField(name);  // registered, zero-initialised, on the G=2 block
  sc.cOld = CCField(name + "_old", n_);
  sc.b = CCField(name + "_b", n_);
  sc.AC = CCField(name + "_AC", n_);
  sc.AW = CCField(name + "_AW", n_);
  sc.AE = CCField(name + "_AE", n_);
  sc.AS = CCField(name + "_AS", n_);
  sc.AN = CCField(name + "_AN", n_);
  sc.AB = CCField(name + "_AB", n_);
  sc.AT = CCField(name + "_AT", n_);
  // PHYSICAL diffusivity in (L^2/T), kept verbatim; the operator takes the cell Fourier number
  // D' = D tRef/hRef^2, re-derived by `refreshUnitDerived` if tRef is pinned after this call
  // (exactly D in cell units). The per-axis Laplacian weight w_a is applied where the stencil
  // is built, as for mu.
  sc.Dphys = D;
  sc.D = D * u_.diffToInt();
  sc.scheme = scheme;
  sc.iters = iters < 1 ? 1 : iters;
  if (cutcell) {  // doc/scalar_ibm_design.md: the operator state lives beside the legacy bands
    sc.cutcell = true;
    sc.cut = std::make_shared<ScalarCutState>();
  }
  scalars_.push_back(sc);
}

template <class Grid>
bool Solver<Grid>::hasScalar(const std::string& name) const {
  for (const auto& sc : scalars_)
    if (sc.name == name)
      return true;
  return false;
}

template <class Grid>
void Solver<Grid>::setScalarBc(const std::string& name, int face, int type, double value) {
  for (auto& sc : scalars_)
    if (sc.name == name) {
      sc.bc[face] = type;
      sc.bcVal[face] = value;
      if (sc.cutcell)  // a constant value replaces an earlier per-face profile
        sc.cut->hasProfile[face] = false;
      return;
    }
  throw std::runtime_error("set_scalar_bc: no scalar named '" + name + "'");
}

template <class Grid>
bool Solver<Grid>::ghostFaceFluxOpen() const {
  return ghostProjection_ && cutcellPressure_ && hasSolid_;
}

template <class Grid>
bool Solver<Grid>::hasPlainScalar() const {
  for (const auto& sc : scalars_)
    if (!sc.cutcell)
      return true;
  return false;
}

template <class Grid>
bool Solver<Grid>::ghostScalarUnsupported() const {
  return ghostFaceFluxOpen() && hasPlainScalar();
}

template <class Grid>
double Solver<Grid>::stepMotion() const {
  // What the step starts from (velocity, pressure) and what drives it.
  const bool forced = hasCellForce_ || csfActive() || f_[0] != 0.0 || f_[1] != 0.0 || f_[2] != 0.0;
  const bool driven = forced || superficialAxis_ >= 0 || pcEnabled_ || pcHasUser_;
  double motion = std::max(driven ? 1.0 : 0.0, maxAbsInner(CCConst(P_), e_, G));
  for (int c = 0; c < 3; ++c)
    motion = std::max(motion, maxAbsInner(CCConst(C[c].u), e_, G));
  return motion;
}

template <class Grid>
void Solver<Grid>::ghostTransportPrecheck() {
  const bool vof = vofEnabled_ && ghostFaceFluxOpen(), scalar = ghostScalarUnsupported();
  if (!vof && !scalar)
    return;
  const double motion = stepMotion();
  if (vof)
    refuseGhostVof("step", motion);
  if (scalar)
    refuseGhostScalar("step", motion);
}

template <class Grid>
void Solver<Grid>::refuseGhostVof(const char* who, double motion) {
  if (!vofEnabled_ || !ghostFaceFluxOpen())
    return;
  requireVofGeometry(who);  // SolverColocated has no VoF beside a solid with any scheme
  if (maxOverRanks(motion) == 0.0)
    return;
  throw std::invalid_argument(
      std::string(who) +
      ": the ghost projection (diagnostics.set_ghost_projection) does not support VoF beside a "
      "solid in a moving fluid: its face velocities are free of divergence only together with its "
      "closure terms, which the liquid flux does not hold. Call "
      "diagnostics.set_ghost_projection(False), then step()");
}

template <class Grid>
void Solver<Grid>::requireScalarOpenness(const char* who) const {
  if (cutcellPressure_ || !hasPlainScalar())
    return;
  throw std::runtime_error(
      std::string(who) +
      ": a scalar is registered, but the open fraction of the cell faces is not known, and without "
      "it nothing is transported, not even by diffusion. Call set_solid(..., "
      "cutcell_pressure=True), or set_pressure_geometry in a box without a solid; for a field that "
      "is "
      "only stored, such as a temperature for the viscosity, use add_field instead of add_scalar");
}

template <class Grid>
void Solver<Grid>::requireScalarFaceField(const char* who) const {
  if constexpr (Grid::collocated) {
    if (faceFieldValid_ || !hasPlainScalar())
      return;
    if (maxOverRanks(faceMotion()) == 0.0)
      return;
    throw std::runtime_error(
        std::string(who) +
        ": SolverColocated advects a scalar with the face velocities of its last projection, and "
        "there has been none since the geometry was set: the moving fluid would not carry the "
        "scalar. Call step() first");
  }
}

template <class Grid>
void Solver<Grid>::refuseGhostScalar(const char* who, double motion) const {
  if (maxOverRanks(motion) == 0.0)
    return;
  throw std::invalid_argument(
      std::string(who) +
      ": the ghost projection (the default scheme of SolverColocated in a periodic box, or "
      "diagnostics.set_ghost_projection) does not support a scalar without cutcell=True beside a "
      "solid in a moving fluid: a uniform scalar would not stay uniform. Call "
      "set_collocated_scheme('gauge-exact'), then step(), or use Solver, the staggered grid, "
      "without "
      "set_ghost_projection");
}

template <class Grid>
double Solver<Grid>::faceMotion() const {
  double motion = 0.0;
  for (int c = 0; c < 3; ++c) {
    motion = std::max(motion, maxAbsInner(CCConst(C[c].u), e_, G));
    if constexpr (Grid::collocated)
      motion = std::max(motion, maxAbsInner(advFaceView(c), e_, G));
  }
  return motion;
}

template <class Grid>
void Solver<Grid>::refuseGhostFaceField(const char* who, const char* project) const {
  if (!ghostFaceField_ || ghostProjection_)
    return;
  if (maxOverRanks(faceMotion()) == 0.0)
    return;
  throw std::invalid_argument(
      std::string(who) +
      ": the face velocities are still those of the ghost projection, which was switched off after "
      "the last step(). They are not free of divergence under the scheme selected now: a uniform "
      "scalar or volume fraction would not stay uniform. " +
      project +
      ", which projects the velocity with that scheme; set_velocity and set_state do not");
}

template <class Grid>
std::array<CCField, 3> Solver<Grid>::scalarFaceVelocities() {
  refuseGhostFaceField("advance_scalars");
  requireScalarFaceField("advance_scalars");
  std::array<CCField, 3> f;
  if constexpr (Grid::collocated)
    f = {uf_, vf_, wf_};
  else
    f = {C[0].u, C[1].u, C[2].u};
  if (ghostScalarUnsupported()) {  // step() has checked this already, before it changed a field
    double motion = 0.0;
    for (const CCField& u : f)
      motion = std::max(motion, maxAbsInner(CCConst(u), e_, G));
    refuseGhostScalar("advance_scalars", motion);
  }
  // Face velocities need the ±2 advection reach -- and the high-side boundary face must survive
  // the fill: a plain fillGhosts hands the outlet the INLET plane on both grids, and on the
  // staggered one it overwrote the projection-corrected C[0].u in place (doc/uf_outlet_fix.md).
  for (int a = 0; a < 3; ++a)
    fillFaceGhostsKeepBoundary(f[a], a);
  return f;
}

template <class Grid>
void Solver<Grid>::scalarSmooth(ScalarField& sc) {
  // red-black Gauss-Seidel with a ghost fill before each color sweep
  for (int it = 0; it < sc.iters; ++it)
    for (int color = 0; color < 2; ++color) {
      scalarFillGhosts(sc);
      cutcellSmoothColor(sc.c, CCConst(sc.b), sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, e_,
                         og_, G, color);
    }
  scalarFillGhosts(sc);
}

template <class Grid>
void Solver<Grid>::advanceScalars() {
  if (scalars_.empty())
    return;
  requireTimeStep("advance_scalars");
  requireFaceBlocks("advance_scalars", false);
  requireScalarOpenness("advance_scalars");
  const double idt = 1.0 / dt_;
  const std::array<CCField, 3> uFace = scalarFaceVelocities();
  // Phase 3 (V5.4): the cell metric the scalar/energy GFM rows pull back through. The per-axis
  // Laplacian weights are `u_.w[a]` — Phase 2's, passed at each call site in its own spelling.
  const vof::VofMetric gmS = u_.vofMetric();
  for (auto& sc : scalars_) {
    if (sc.cutcell) {  // doc/scalar_ibm_design.md §5.5: the cut-cell path, legacy untouched
      advanceScalarCutCell(sc);
      continue;
    }
    // WO-P23: the CONSISTENT-ENERGY branch — per-cell k(C) in the bands, a rho c_p(C) time term,
    // and NO advective term (the transport was already done geometrically with the colour's own
    // fluxes in advectVof). Taken OUTSIDE the kernels, so a scalar without `energy` executes the
    // validated constant-D bodies verbatim.
    const bool energy = sc.energy && sc.kcell.extent(0) == n_;
    const bool hasMask = sc.dmask.extent(0) == n_;
    if (energy) {
      scalarBuildDiffusionVarK(sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, CCConst(ox_),
                               CCConst(oy_), CCConst(oz_), CCConst(sc.kcell), CCConst(sc.rcp),
                               CCConst(sc.dmask), idt, e_, G, u_.w[0], u_.w[1], u_.w[2]);
      applyScalarBcStencilVar(sc);
    } else {
      scalarBuildDiffusionOpen(sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, CCConst(ox_),
                               CCConst(oy_), CCConst(oz_), sc.D, idt, e_, G, u_.w[0], u_.w[1],
                               u_.w[2]);
      applyScalarBcStencil(sc);  // re-open Dirichlet domain faces (set_domain_bc closes openness)
    }
    // WO-P23: the PLANE-ANCHORED (ghost-fluid) form of that Dirichlet set — the pure cells'
    // rows carry the condition at the PLIC plane and never read the interfacial cell's value.
    const bool gfm = hasMask && pcPlaneDir_ && sc.gfmB.extent(0) == n_ && pcGphi_.extent(0) == n_;
    // WO-P3g items 2 + 3: the second-order (Gibou-Fedkiw) row and/or the curvature-consistent
    // `theta`. The branch is OUTSIDE the kernel, so the shipped configuration executes the
    // validated `scalarMaskGfm` body verbatim.
    const bool gfm2 = gfm && (pcGfmOrder_ >= 2 || (pcCurvDist_ && pcKappa_.extent(0) == n_));
    if (gfm2)
      scalarMaskGfm2(sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, sc.gfmB, CCConst(ox_),
                     CCConst(oy_), CCConst(oz_), CCConst(sc.dmask), CCConst(pcTgam_),
                     CCConst(pcGn_[0]), CCConst(pcGn_[1]), CCConst(pcGn_[2]), CCConst(pcGphi_),
                     CCConst(pcCurvDist_ && pcKappa_.extent(0) == n_ ? pcKappa_ : pcGphi_),
                     CCConst(sc.kcell), sc.D, energy, pcGfmThMin_, pcGfmThMax_, pcGfmOrder_,
                     pcCurvDist_ && pcKappa_.extent(0) == n_, e_, G, u_.w[0], u_.w[1], u_.w[2],
                     gmS);
    else if (gfm)
      scalarMaskGfm(sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, sc.gfmB, CCConst(ox_),
                    CCConst(oy_), CCConst(oz_), CCConst(sc.dmask), CCConst(pcTgam_),
                    CCConst(pcGn_[0]), CCConst(pcGn_[1]), CCConst(pcGn_[2]), CCConst(pcGphi_),
                    CCConst(sc.kcell), sc.D, energy, pcGfmThMin_, pcGfmThMax_, e_, G, u_.w[0],
                    u_.w[1], u_.w[2], gmS);
    // WO-P01: the optional PER-CELL Dirichlet set (interfacial cells at T_sat). Inert — and the
    // operator therefore bit-identical — until a caller allocates the mask.
    if (hasMask)
      scalarMaskStencil(sc.AC, sc.AW, sc.AE, sc.AS, sc.AN, sc.AB, sc.AT, CCConst(sc.dmask), e_, G);
    // c^n's ghosts must be valid BEFORE they are frozen into cOld, which the explicit advection
    // reads at +-2: set_field, the coupling drivers and the VoF energy transport write inner
    // cells only, and the one fill used to come after the copy, acting on c, not on cOld -- so the
    // first step after any such write upwinded the inflow from a band of stale values (zeros on a
    // fresh scalar: c = 1 at a Dirichlet-1 inlet fell to 0.5 in one step). The pcBuildInterface
    // fix (WO-P23) is the same defect on the phase-change side. doc/uf_outlet_fix.md section B.
    // It is the step's only fill of c before the smoother, which refills before every sweep: the
    // calls up to scalarInflowGhosts write cOld only, so a second fill after them is redundant.
    scalarFillGhosts(sc);
    Kokkos::deep_copy(sc.cOld, sc.c);
    // WO-P3f: add the enthalpy the interfacial cells' overwrite gave back (option, inert off).
    if (hasMask && pcCarryConserve_ && pcCarrySrc_.extent(0) == n_)
      pcCarryApply(sc);
    scalarInflowGhosts(sc);  // cOld's inflow ghosts = the prescribed state (for upwinding)
    if (energy)
      scalarBuildRhsHeat(sc.b, CCConst(sc.cOld), CCConst(sc.rcp), idt, e_, G);
    else
      scalarBuildRhs(sc.b, CCConst(sc.cOld), CCConst(uFace[0]), CCConst(uFace[1]),
                     CCConst(uFace[2]), CCConst(ox_), CCConst(oy_), CCConst(oz_), idt, sc.scheme,
                     e_, G);
    if (gfm)
      scalarAddGfmRhs(sc.b, CCConst(sc.gfmB), CCConst(sc.dmask), e_, G);
    // WO-P3f: the energy budget's PRE snapshot — taken here because `scalarMaskRhs` on the
    // next line is where a newly interfacial cell's transported temperature is discarded.
    // Inert (no kernel, no allocation) unless `set_phase_change_budget(true)` ran.
    if (hasMask && pcBudgetOn_ && pcClsPrev_.extent(0) == n_)
      pcBudgetPre(sc);
    if (hasMask)
      scalarMaskRhs(sc.b, sc.c, CCConst(sc.dmask), CCConst(sc.dval), e_, G);
    scalarSmooth(sc);
    if (hasMask && pcBudgetOn_ && pcClsPrev_.extent(0) == n_)
      pcBudgetPost(sc);  // WO-P3f, inert when the instrument is off
  }
}

template <class Grid>
ScalarField& Solver<Grid>::scalarField(const std::string& name) {
  for (auto& sc : scalars_)
    if (sc.name == name)
      return sc;
  throw std::runtime_error("no scalar named '" + name + "'");
}

template <class Grid>
void Solver<Grid>::scalarDirichletMask(const std::string& name) {
  ScalarField& sc = scalarField(name);
  if (sc.cutcell)
    throw std::invalid_argument(
        "the per-cell Dirichlet mask is not available on the cut-cell "
        "scalar '" +
        name + "' (doc/scalar_ibm_design.md §8.1)");
  if (sc.dmask.extent(0) != n_) {
    sc.dmask = CCField(name + "_dmask", n_);
    sc.dval = CCField(name + "_dval", n_);
    sc.gfmB = CCField(name + "_gfmb", n_);
  }
  if (pcGphi_.extent(0) != n_) {
    pcTgam_ = CCField("pc_tgam", n_);
    pcGn_[0] = CCField("pc_gnx", n_);
    pcGn_[1] = CCField("pc_gny", n_);
    pcGn_[2] = CCField("pc_gnz", n_);
    pcGphi_ = CCField("pc_gphi", n_);
  }
}

template <class Grid>
void Solver<Grid>::scalarFillGhosts(ScalarField& sc) {
  fillGhosts(sc.c);
  applyScalarBc(sc);
}

template <class Grid>
void Solver<Grid>::applyScalarBc(ScalarField& sc) {
  for (int f = 0; f < 6; ++f)
    if (sc.bc[f] != 0 && touchesGlobalFace(f))
      applyScalarBcFace(sc.c, f / 2, f % 2, sc.bc[f], sc.bcVal[f]);
}

template <class Grid>
void Solver<Grid>::scalarInflowGhosts(ScalarField& sc) {
  for (int f = 0; f < 6; ++f) {
    const int a = f / 2;
    const bool inflow =
        bc_[f] == 2 && (bcProf_[f].extent(0) > 0 || std::fabs(bcVel_[f][a]) > 1e-12);
    if (sc.bc[f] == 2 && inflow && touchesGlobalFace(f))
      applyScalarBcFace(sc.cOld, a, f % 2, 3, sc.bcVal[f]);
  }
}

template <class Grid>
bool Solver<Grid>::touchesGlobalFace(int f) const {
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    const int a = f / 2;
    const int o = (a == 0) ? og_.x : (a == 1) ? og_.y : og_.z;
    const int n = (a == 0) ? nx_ : (a == 1) ? ny_ : nz_;
    const int gn = (a == 0) ? gnx_ : (a == 1) ? gny_ : gnz_;
    return (f % 2 == 0) ? (o == 0) : (o + n == gn);
  }
#endif
  (void)f;
  return true;
}

template <class Grid>
void Solver<Grid>::applyScalarBcStencilVar(ScalarField& sc) {
  for (int f = 0; f < 6; ++f) {
    if (sc.bc[f] != 2 || !touchesGlobalFace(f))
      continue;
    const int a = f / 2, side = f % 2;
    CCField band = (a == 0)   ? (side == 0 ? sc.AW : sc.AE)
                   : (a == 1) ? (side == 0 ? sc.AS : sc.AN)
                              : (side == 0 ? sc.AB : sc.AT);
    patchScalarDirichletFaceVar(sc.AC, band, sc.kcell, a, side);
  }
}

template <class Grid>
void Solver<Grid>::applyScalarBcStencil(ScalarField& sc) {
  for (int f = 0; f < 6; ++f) {
    if (sc.bc[f] != 2 || !touchesGlobalFace(f))
      continue;  // only Dirichlet reopens; Neumann/periodic leave the (closed/interior) band
    const int a = f / 2, side = f % 2;
    CCField band = (a == 0)   ? (side == 0 ? sc.AW : sc.AE)
                   : (a == 1) ? (side == 0 ? sc.AS : sc.AN)
                              : (side == 0 ? sc.AB : sc.AT);
    patchScalarDirichletFace(sc.AC, band, sc.D, a, side);
  }
}

template <class Grid>
void Solver<Grid>::patchScalarDirichletFaceVar(CCField AC, CCField band, CCField kc, int a,
                                               int side) {
  const double wa = u_.w[a];  // V5.4: this axis's Laplacian weight (exactly 1.0 isotropic)
  const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
  const int nt1 = (t1 == 0) ? nx_ : (t1 == 1) ? ny_ : nz_;
  const int nt2 = (t2 == 0) ? nx_ : (t2 == 1) ? ny_ : nz_;
  const int na = (a == 0) ? nx_ : (a == 1) ? ny_ : nz_;
  const long sx = 1, sy = e_.x, sz = (long)e_.x * e_.y;
  const long sa = (a == 0) ? sx : (a == 1) ? sy : sz;
  const long st1 = (t1 == 0) ? sx : (t1 == 1) ? sy : sz;
  const long st2 = (t2 == 0) ? sx : (t2 == 1) ? sy : sz;
  const int aInner = (side == 0) ? G : (G + na - 1);
  CCExec space;
  Kokkos::parallel_for(
      "peclet::flow::scalar_bc_stencil_var", MDRange2<CCExec>(space, {G, G}, {G + nt1, G + nt2}),
      KOKKOS_LAMBDA(int j1, int j2) {
        const long i = (long)aInner * sa + (long)j1 * st1 + (long)j2 * st2;
        const double D = kc(i) * wa;  // V5.4: this axis's Laplacian weight (1.0 isotropic)
        AC(i) += D + band(i);
        band(i) = -D;
      });
}

template <class Grid>
void Solver<Grid>::patchScalarDirichletFace(CCField AC, CCField band, double Din, int a, int side) {
  const double D = Din * u_.w[a];  // V5.4: this axis's Laplacian weight (exactly 1.0 isotropic)
  const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
  const int nt1 = (t1 == 0) ? nx_ : (t1 == 1) ? ny_ : nz_;
  const int nt2 = (t2 == 0) ? nx_ : (t2 == 1) ? ny_ : nz_;
  const int na = (a == 0) ? nx_ : (a == 1) ? ny_ : nz_;
  const long sx = 1, sy = e_.x, sz = (long)e_.x * e_.y;
  const long sa = (a == 0) ? sx : (a == 1) ? sy : sz;
  const long st1 = (t1 == 0) ? sx : (t1 == 1) ? sy : sz;
  const long st2 = (t2 == 0) ? sx : (t2 == 1) ? sy : sz;
  const int aInner = (side == 0) ? G : (G + na - 1);
  CCExec space;
  Kokkos::parallel_for(
      "peclet::flow::scalar_bc_stencil", MDRange2<CCExec>(space, {G, G}, {G + nt1, G + nt2}),
      KOKKOS_LAMBDA(int j1, int j2) {
        const long i = (long)aInner * sa + (long)j1 * st1 + (long)j2 * st2;
        // base build put band(i) = -D*open_face and A_C += D*open_face; force the face fully open
        // (band -> -D, A_C gains D*(1-open)) without double-counting when it was already open.
        AC(i) += D + band(i);
        band(i) = -D;
      });
}

template <class Grid>
void Solver<Grid>::applyScalarBcFace(CCField c, int a, int side, int type, double val, bool edges) {
  const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
  const int nt1 = (t1 == 0) ? nx_ : (t1 == 1) ? ny_ : nz_;
  const int nt2 = (t2 == 0) ? nx_ : (t2 == 1) ? ny_ : nz_;
  const int na = (a == 0) ? nx_ : (a == 1) ? ny_ : nz_;
  const long sx = 1, sy = e_.x, sz = (long)e_.x * e_.y;
  const long sa = (a == 0) ? sx : (a == 1) ? sy : sz;
  const long st1 = (t1 == 0) ? sx : (t1 == 1) ? sy : sz;
  const long st2 = (t2 == 0) ? sx : (t2 == 1) ? sy : sz;
  const int aInner = (side == 0) ? G : (G + na - 1);  // inner boundary cell a-index
  const int dir = (side == 0) ? -1 : +1;              // toward the ghost
  // edges: also the tangential ghost rows (their inner-normal values are the periodic/halo fill),
  // so the edge and corner ghosts at this face carry the BC too, not a wrap from the far side.
  const int t0 = edges ? 0 : G, t1e = edges ? nt1 + 2 * G : G + nt1,
            t2e = edges ? nt2 + 2 * G : G + nt2;
  CCExec space;
  Kokkos::parallel_for(
      "peclet::flow::scalar_bc_face", MDRange2<CCExec>(space, {t0, t0}, {t1e, t2e}),
      KOKKOS_LAMBDA(int j1, int j2) {
        const long base = (long)aInner * sa + (long)j1 * st1 + (long)j2 * st2;
        for (int L = 1; L <= 2; ++L) {
          const long gcell = base + (long)dir * L * sa;
          const long icell = base - (long)dir * (L - 1) * sa;
          // type 2 Dirichlet reflection, 3 the constant inflow state (scalarInflowGhosts), else
          // the Neumann copy
          c(gcell) = (type == 2) ? (2.0 * val - c(icell)) : (type == 3) ? val : c(icell);
        }
      });
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_SCALARS_HPP
