/// @file
/// @brief flow — IbmSolver Volume-of-Fluid, advection: kinematic advection, the VoF step limits and
/// stepAdaptive, advectVof, and momentum-consistent transport (enable_vof_momentum).
///
/// Out-of-line member definitions of peclet::flow::Solver, one part of the VoF domain header
/// flow_ibm_vof.hpp (declarations, docstrings and the class state live in flow_ibm.hpp), which
/// includes this file at its bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_VOF_ADVECT_HPP
#define PECLET_FLOW_FLOW_IBM_VOF_ADVECT_HPP

namespace peclet::flow {

template <class Grid>
const vof::WyAdvector& Solver<Grid>::vofAdvector() const {
  return vofAdv_;
}

template <class Grid>
void Solver<Grid>::setVofStepParity(long n) {
  vofStep_ = n;
  if (vofBlocks_)
    vofBlocks_->setStep(n);
}

template <class Grid>
long Solver<Grid>::vofStepParity() const {
  return vofStep_;
}

template <class Grid>
void Solver<Grid>::advectVofKinematic(double dtPhysArg) {
  const double dt = dtPhysArg * u_.timeToInt();
  if (!vofEnabled_)
    throw std::runtime_error("advect_vof: VoF is not enabled (call enable_vof / set_vof first)");
  requireVofGeometry("advect_vof");
  requireFaceBlocks("advect_vof", false);
  refuseGhostFaceField("advect_vof");
  refuseGhostVof("advect_vof", faceMotion());
  refuseDynamicAngleOnDomainWall("advect_vof");
  // ISSUES sweep item 5: on the collocated grid the advecting field is the MAC FACE field, and
  // a face field that was never built is all zeros — which the divergence guard below happily
  // certifies as solenoidal, so the whole advection became a silent no-op. `set_state` /
  // `set_velocity` now seed it (seedFaceFieldFromCells) and a projection builds it; refuse the
  // one remaining way to reach the trap.
  if constexpr (Grid::collocated) {
    if (!faceFieldValid_)
      throw std::runtime_error(
          "advect_vof: SolverColocated advects the colour with the MAC FACE field uf_/vf_/wf_ "
          "(the only discretely divergence-free field on this grid), and it has never been "
          "built — it is all zeros, which the divergence guard would certify as solenoidal and "
          "the advection would be a silent no-op. Call set_state()/set_velocity() (which now "
          "seed the face field through the same centerToFace map project() uses) or step() "
          "first.");
  }
  // WO-R2 item 4a (found by the E1 gallery page): the divergence guard below was INERT on a bare
  // box. `maxOpenDivergence()` returns 0.0 when there is no cut-cell pressure operator, so a
  // cell-centre-sampled analytic field — LeVeque, whose true max|div(open u)| is 0.612 — sailed
  // through the check and lost 4.93 % of the liquid in 50 steps with no diagnostic at all.
  // Refuse the configuration instead of measuring nothing.
  if (!cutcellPressure_)
    throw std::runtime_error(
        "advect_vof: no cut-cell pressure operator, so the divergence guard cannot measure "
        "anything (max_open_divergence() would return 0 whatever the field is). Build one with "
        "set_pressure_geometry(sdf) on an all-fluid box, or set_solid(sdf, "
        "cutcell_pressure=True) — Weymouth-Yue conservation is conditional on "
        "sum_f o_f u_f = 0 per cell and a cell-centre-sampled analytic field does NOT satisfy "
        "it (measured on LeVeque: max|div| 0.612, 4.93 % of the liquid lost in 50 steps).");
  // and measure the field the caller actually has: max_open_divergence() re-imposes the
  // zero-gradient outflow face before measuring, i.e. it MUTATES u and reports a field the
  // advector will not be handed (WO-R). The projected sibling does neither.
  const double div = maxOpenDivergenceProjectedInternal();  // the 1e-10 gate is index-unit
  if (!(div <= 1e-10)) {
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "advect_vof: the current face velocity is not discretely divergence-free "
                  "(max|div(open*u)| = %.6g > 1e-10). Weymouth-Yue conservation is conditional "
                  "on it; project the field first (step() / project()).",
                  div);
    throw std::runtime_error(msg);
  }
  bridgeVelocityToVof();
  bridgeColourToVof();
  if (pcEnergy_) {  // WO-P23: the temperature rides the same sweeps here too
    ScalarField& sc = scalarField(pcTName_);
    copyInner(vofEnergy_.temperature(), e3_, kVofG, CCConst(sc.c), e_, G);
    vofEnergy_.advect(vofAdv_, dt, vofStep_++);
    copyInner(sc.c, e_, G, CCConst(vofEnergy_.temperature()), e3_, kVofG);
    scalarFillGhosts(sc);
  } else {
    vofAdv_.advect(dt, vofStep_++);
  }
  copyInner(cField_, e_, G, CCConst(vofAdv_.colour()), e3_, kVofG);
  zeroSolidColour();
  fillPropGhosts(cField_);
  pcUpdateEnergyProps();
}

template <class Grid>
vof::WyCourant Solver<Grid>::vofCellsPerTime() {
  // The bridge to the colour block writes the boundary values into the velocity, in the unit of
  // time in force. The first set_dt changes that unit under an extent, so they are taken out again.
  CCField keep[3];
  for (int c = 0; c < 3; ++c) {
    keep[c] = CCField("vofKeepVelocity", n_);
    Kokkos::deep_copy(keep[c], C[c].u);
  }
  const vof::WyCourant cells = vofCourantOver(1.0);
  for (int c = 0; c < 3; ++c)
    Kokkos::deep_copy(C[c].u, keep[c]);
  return cells;
}

template <class Grid>
typename Solver<Grid>::VofStepLimits Solver<Grid>::vofStepLimits() {
  VofStepLimits L;
  // A limit on dt = bound * h / max|uf| holds no time step. With one it is taken from the Courant
  // numbers of that step; without one from the velocity in its own unit, cells per internal time.
  const vof::WyCourant cfl = dtSet_ ? vofCourantOver(dt_) : vofCellsPerTime();
  const double time = dtSet_ ? dtPhys_ : u_.timeToPhys();
  if (dtSet_) {
    L.courant = cfl.face;
    L.courantSum = cfl.sum;
  }
  const auto limitDt = [time](double bound, double courant) {
    return (courant > 0.0) ? time * bound / courant : std::numeric_limits<double>::infinity();
  };
  L.cflDt = limitDt(vofCflLimit_, cfl.face);
  L.cflSumDt = limitDt(vof::kWyCourantSumMax, cfl.sum);
  L.capillaryDt = capillaryDt();
  const double cap = capillaryCfl_ * L.capillaryDt;
  const double cflBoth = std::fmin(L.cflDt, L.cflSumDt);
  L.capillaryBinds = cap < cflBoth;
  L.binding = L.capillaryBinds ? cap : cflBoth;
  return L;
}

template <class Grid>
double Solver<Grid>::phaseDensitySum() {
  double lo = 0.0, hi = 0.0;
  phaseDensityRange(lo, hi);
  return lo + hi;
}

template <class Grid>
void Solver<Grid>::phaseDensityRange(double& rlo, double& rhi) {
  if (vofMomEnabled_) {
    rlo = std::fmin(vofRhoG_, vofRhoL_);
    rhi = std::fmax(vofRhoG_, vofRhoL_);
    return;
  }
  if (!effVarRho()) {
    rlo = rho_;
    rhi = rho_;
    return;
  }
  CCExec space;
  C3 e = e_;
  double lo = 1e300, hi = -1e300;
  using MD = MDRange3<CCExec>;
  // A closure-driven rho field is produced by updateProperties() at the head of the step, so
  // before the FIRST step it is still all zeros and a naive min+max would report 0 — and this is
  // a diagnostic users call while choosing dt, i.e. exactly then. Refresh and retry once in that
  // case; the step's own call site runs after updateProperties() and never takes the branch.
  for (int pass = 0; pass < 2; ++pass) {
    CCConst f = CCConst(effRhoField());
    lo = 1e300;
    hi = -1e300;
    Kokkos::parallel_reduce(
        "rho_minmax", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
        KOKKOS_LAMBDA(int x, int y, int z, double& mn, double& mx) {
          const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
          mn = Kokkos::fmin(mn, f(i));
          mx = Kokkos::fmax(mx, f(i));
        },
        Kokkos::Min<double>(lo), Kokkos::Max<double>(hi));
    if (hi > 0.0 || pass == 1)
      break;
    updateProperties();
  }
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g[2] = {lo, -hi}, r[2];
    MPI_Allreduce(g, r, 2, MPI_DOUBLE, MPI_MIN, comm_);
    lo = r[0];
    hi = -r[1];
  }
#endif
  rlo = lo;
  rhi = hi;
}

template <class Grid>
double Solver<Grid>::stepAdaptive(double cflTarget, double capillaryCflTarget, double dtMax,
                                  double maxGrowth) {
  if (!vofEnabled_)
    throw std::runtime_error(
        "step_adaptive: needs enable_vof() (it picks dt from the two "
        "explicit two-phase limits vof_step_limits() reports)");
  refuseDynamicAngleOnDomainWall("step_adaptive");  // before it sets dt
  if (!(cflTarget > 0.0) || !(capillaryCflTarget > 0.0) || !(dtMax > 0.0))
    throw std::runtime_error("step_adaptive: cfl_target, capillary_cfl and dt_max must be > 0");
  if (!(maxGrowth > 1.0))
    throw std::invalid_argument("step_adaptive: max_growth must be > 1");
  const bool first = !dtSet_;  // the setDt below then pins the unit of the boundary velocities
  const VofStepLimits L = vofStepLimits();
  const double before = dtGrowthBase_;
  const double grown = before > 0.0 ? maxGrowth * before : std::numeric_limits<double>::infinity();
  // The axis-sum limit gets a fixed margin, not `cflTarget`: at the default cap and target the
  // face limit gives S <= 0.3, so this binds only when a caller raises one of the two.
  const double dt = std::min({cflTarget * L.cflDt, capillaryCflTarget * L.capillaryDt,
                              kVofSumDtMargin * L.cflSumDt, dtMax, grown});
  if (!(dt > 0.0) || !std::isfinite(dt))
    throw std::runtime_error("step_adaptive: no finite dt (cfl_dt = " + std::to_string(L.cflDt) +
                             ", capillary_dt = " + std::to_string(L.capillaryDt) +
                             ") - pass a finite dt_max when neither limit is active");
  setDt(dt);
  dtGrowthBase_ = before;  // until step() has made the step: a refused one does not count
  // The limits were just evaluated on this exact state, so `step()`'s own head-of-step
  // pre-check (item 1) would repeat the interface-local reduction and the g=3 fill for nothing --
  // but for the first dt, after which the boundary velocities are filled in the new unit.
  vofPrecheckDone_ = !first;
  step();
  return dt;
}

template <class Grid>
void Solver<Grid>::vofStepPrecheck() {
  const bool skip = vofPrecheckDone_;
  vofPrecheckDone_ = false;
  refuseDynamicAngleOnDomainWall("step");
  if (!vofEnabled_ || skip)
    return;
  if (csfActive()) {
    const double cap = capillaryCfl_ * capillaryDtInternal();
    if (!(dt_ <= cap))
      throw std::runtime_error(capillaryThrowMessage(cap));
  }
  // The block container carries one advector per marker with its own colour support; the union
  // field on `vofAdv_` is a derived quantity there, so the cap is left to the blocks themselves.
  if (vofBlocks_)
    return;
  const vof::WyCourant cfl = vofCourantOver(dt_);
  const char* const atHead =
      ". Rejected at the HEAD of step(): no field has been advanced, so a retry "
      "at a smaller dt is exact (see set_vof_cfl_limit / step_adaptive).";
  if (!(cfl.face <= vofCflLimit_))
    throw std::runtime_error(
        "peclet::flow::vof::WyAdvector: CFL = max|uf| dt/h = " + std::to_string(cfl.face) +
        " exceeds the Weymouth-Yue boundedness cap " + std::to_string(vofCflLimit_) + " (dt = " +
        std::to_string(dt_) + ", h = " + std::to_string(vofAdv_.h()) + ") - reduce dt" + atHead);
  if (!(cfl.sum <= vof::kWyCourantSumMax))
    throw std::runtime_error(vof::WyAdvector::courantSumMessage(cfl.sum, dtPhys_) + atHead);
}

template <class Grid>
std::string Solver<Grid>::capillaryThrowMessage(double cap) const {
  const std::string rho = (vofOverlap_.active && vofBlockCsf())
                              ? "2 rho_min [block markers overlap: the phantom gas-gas interface, "
                                "vof_overlap_design 5.6]"
                              : "rho_1+rho_2";
  return "surface tension: dt = " + std::to_string(dt_) + " exceeds the capillary limit " +
         std::to_string(cap) + " (Brackbill sqrt((" + rho + ") h^3/(4 pi sigma)) = " +
         std::to_string(cap / (capillaryCfl_ > 0.0 ? capillaryCfl_ : 1.0)) + " x safety factor " +
         std::to_string(capillaryCfl_) +
         "). Surface tension is EXPLICIT: this is a hard stability boundary (Denner & van "
         "Wachem 2015), not a margin. Reduce dt, or raise set_capillary_cfl deliberately.";
}

template <class Grid>
void Solver<Grid>::advectVof() {
  if (!vofEnabled_)
    return;
  if (ghostFaceFluxOpen())  // step() has checked this already, before it changed a field
    refuseGhostVof("step", faceMotion());
  // Rung W2: with the block container on, the colour is the BLOCKS' state and the registered
  // "C" is the union derived from it — so the step's colour stage is the block advection, in
  // exactly this slot and for exactly the same reason (the face field has just been projected).
  // `vofBlocks_` is null unless `enable_vof_blocks` ran, so every other path is unchanged.
  if (vofBlocks_) {
    advectVofBlocksInternal(dt_, /*requireSolenoidal=*/false);  // dt_ is internal
    return;
  }
  requireVofGeometry("enable_vof");
  const double _tv0 = vofTick();  // WO-V9: the whole colour stage
  double _tb = 0.0;               // ... of which the G=2 <-> g=3 bridges
  const double _tb0 = vofTick();
  bridgeVelocityToVof();
  bridgeColourToVof();
  vofAdd(_tb, _tb0);
  vofAdv_.resetBcFaceVolume();  // WO-R: the per-step boundary liquid ledger
  if (pcEnergy_) {
    // WO-P23: the CONSISTENT rho c_p T transport. The temperature rides the SAME sweeps, planes
    // and fluxes as the colour (`vof/energy_advect.hpp`), so it has to be bridged onto the g=3
    // block first and taken off it after; the scalar module then does diffusion ONLY (its
    // `energy` flag switches off the Koren advective term and the constant-D operator).
    ScalarField& sc = scalarField(pcTName_);
    copyInner(vofEnergy_.temperature(), e3_, kVofG, CCConst(sc.c), e_, G);
    vofEnergy_.advect(vofAdv_, dt_, vofStep_++);
    copyInner(sc.c, e_, G, CCConst(vofEnergy_.temperature()), e3_, kVofG);
    scalarFillGhosts(sc);
  } else {
    vofAdv_.advect(dt_, vofStep_++);
  }
  vofHarvestBcVolumes();
  // Back to the G=2 registry mirror, then ITS ghost policy: the closures write inner cells only,
  // but the property face means (rho_f in the momentum diagonal, the projection coefficient, the
  // face body force) read the ghost ring, so C's ghosts must be filled with the SAME policy rho
  // uses or the derived rho ghost is inconsistent with the interior at a boundary.
  const double _tb1 = vofTick();
  copyInner(cField_, e_, G, CCConst(vofAdv_.colour()), e3_, kVofG);
  zeroSolidColour();  // rung V5a: the canonical field carries 0 in solid cells, not the fill
  fillPropGhosts(cField_);
  vofAdd(_tb, _tb1);
  vofAdd(vt_.advect, _tv0);
  vt_.bridge += _tb;
}

template <class Grid>
void Solver<Grid>::enableVofMomentum(double rhoGasPhys, double rhoLiquidPhys) {
  const double rhoGas = rhoGasPhys * u_.rhoToInt(), rhoLiquid = rhoLiquidPhys * u_.rhoToInt();
  if constexpr (Grid::collocated)
    throw std::runtime_error(
        "enable_vof_momentum: momentum-consistent VoF transport is STAGGERED-ONLY (rung V2b); the "
        "collocated construction is Favre-averaged face states, rung V8.");
  enableVof();
  if (porous_)
    throw std::runtime_error(
        "enable_vof_momentum: the volume-averaged porous momentum and the momentum-consistent VoF "
        "transport both own the momentum time term; they are not composable at this rung.");
  if (!(rhoGas > 0.0) || !(rhoLiquid > 0.0))
    throw std::runtime_error("enable_vof_momentum: both phase densities must be > 0");
  if (vofBlocks_)
    throw std::runtime_error(kVofMomBlocksMsg);
  if (pcEnabled_)
    throw std::runtime_error(kVofMomPhaseChangeMsg);
  // The pair is (rho at C = 0, rho at C = 1) and must be what the density closure produces there:
  // the momentum flux is rho(C=0)*(a-F) + rho(C=1)*F. A swapped pair is not caught by anything
  // downstream — it transports the momentum at the other phase's density, silently (Q6).
  double rho0Phys = 0.0, rho1Phys = 0.0;
  if (vofRhoClosureEnds(rho0Phys, rho1Phys)) {
    auto differs = [](double a, double b) {
      return std::fabs(a - b) > 1e-9 * std::fmax(std::fabs(a), std::fabs(b));
    };
    if (differs(rhoGasPhys, rho0Phys) || differs(rhoLiquidPhys, rho1Phys)) {
      char msg[640];
      std::snprintf(
          msg, sizeof(msg),
          "enable_vof_momentum(rho_c0=%.10g, rho_c1=%.10g): the pair must be the density at "
          "C = 0, then the density at C = 1, whichever phase each is. The 'rho' closure gives "
          "rho(C=0) = %.10g, "
          "rho(C=1) = %.10g%s",
          rhoGasPhys, rhoLiquidPhys, rho0Phys, rho1Phys,
          (!differs(rhoGasPhys, rho1Phys) && !differs(rhoLiquidPhys, rho0Phys))
              ? " -- the pair is SWAPPED."
              : ".");
      throw std::runtime_error(msg);
    }
  }
  vofRhoG_ = rhoGas;
  vofRhoL_ = rhoLiquid;
  vofMomEnabled_ = true;
  for (int c = 0; c < 3; ++c)
    if (uAdv_[c].extent(0) != n_)
      uAdv_[c] = CCField("uAdv", n_);
  vofMom_.init(vofAdv_, vofRhoG_, vofRhoL_);
}

template <class Grid>
bool Solver<Grid>::vofRhoClosureEnds(double& rho0Phys, double& rho1Phys) const {
  // The LAST closure writing "rho" is the one in force (closures apply in registration order).
  const Closure* cl = nullptr;
  for (const auto& c : closures_)
    if (c.outName == "rho")
      cl = &c;
  if (!cl || cl->in0Name != "C" || !cl->in1Name.empty())
    return false;
  if (cl->kind == ClosureKind::LinearMix) {
    rho0Phys = cl->pPhys[0];
    rho1Phys = cl->pPhys[0] + cl->pPhys[1];
    return true;
  }
  if (cl->kind != ClosureKind::Table1D || cl->nTab <= 0)
    return false;
  // Clamped piecewise-linear, as applyClosure evaluates it, on the caller's (physical) ys.
  auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cl->tabX);
  const auto& ys = cl->tabYPhys;
  auto at = [&](double s) {
    const int n = cl->nTab;
    if (s <= hx(0))
      return ys[0];
    if (s >= hx(n - 1))
      return ys[n - 1];
    int lo = 0;
    while (lo + 1 < n - 1 && hx(lo + 1) <= s)
      ++lo;
    return ys[lo] + (s - hx(lo)) / (hx(lo + 1) - hx(lo)) * (ys[lo + 1] - ys[lo]);
  };
  rho0Phys = at(0.0);
  rho1Phys = at(1.0);
  return true;
}

template <class Grid>
bool Solver<Grid>::vofMomentumEnabled() const {
  return vofMomEnabled_;
}

template <class Grid>
void Solver<Grid>::setVofRhoFloorFrac(double f) {
  vofMom_.rhoFloorFrac = f;
}

template <class Grid>
double Solver<Grid>::vofRhoFloorFrac() const {
  return vofMom_.rhoFloorFrac;
}

template <class Grid>
double Solver<Grid>::vofRhoFloor() const {
  return vofMom_.lastRhoFloor();
}

template <class Grid>
void Solver<Grid>::setVofMomentumScheme(const std::string& name) {
  using MS = vof::MomentumScheme;
  if (name == "upwind")
    vofMom_.momentumScheme = MS::Upwind;
  else if (name == "muscl_mixed")
    vofMom_.momentumScheme = MS::MusclMixed;
  else if (name == "muscl_mixed_capped")
    vofMom_.momentumScheme = MS::MusclMixedCapped;
  else if (name == "muscl_phase")
    vofMom_.momentumScheme = MS::MusclPhase;
  else
    throw std::invalid_argument("set_vof_momentum_scheme: unknown scheme '" + name +
                                "' (expected 'upwind', 'muscl_mixed', 'muscl_mixed_capped' or "
                                "'muscl_phase')");
}

template <class Grid>
std::string Solver<Grid>::vofMomentumScheme() const {
  switch (vofMom_.momentumScheme) {
    case vof::MomentumScheme::Upwind:
      return "upwind";
    case vof::MomentumScheme::MusclMixed:
      return "muscl_mixed";
    case vof::MomentumScheme::MusclMixedCapped:
      return "muscl_mixed_capped";
    case vof::MomentumScheme::MusclPhase:
      return "muscl_phase";
  }
  return "upwind";
}

template <class Grid>
void Solver<Grid>::setVofMomentumMuscl(bool on) {
  vofMom_.momentumScheme = on ? vof::MomentumScheme::MusclMixed : vof::MomentumScheme::Upwind;
}

template <class Grid>
void Solver<Grid>::setVofMomentumCellFlag(bool on) {
  vofMom_.useCellDilationFlag = on;
}

template <class Grid>
void Solver<Grid>::setVofFluxClamp(bool on) {
  vofMom_.clampFluxes = on;
}

template <class Grid>
vof::MomentumConsistentAdvector::Diagnostics Solver<Grid>::vofMomentumDiagnostics() {
  if (!vofMomEnabled_)
    throw std::runtime_error("vof_momentum_diagnostics: enable_vof_momentum was never called");
  return vofMom_.diagnostics();
}

template <class Grid>
std::vector<double> Solver<Grid>::getVofAdvectedVelocity(int c) {
  if (!vofMomEnabled_)
    throw std::runtime_error("vof_advected_velocity: enable_vof_momentum was never called");
  return gatherInner(uAdv_[c]);
}

template <class Grid>
void Solver<Grid>::advectVofMomentum() {
  if (!vofMomEnabled_)
    return;
  requireVofGeometry("enable_vof_momentum");
  // No implicit-advection guard: advectsMomentum() is false under VoF momentum, so implicitAdv()
  // is too -- the VoF fluxes carry the momentum advection, the solver's own operator never runs.
  if (!effVarRho())
    throw std::runtime_error(
        "enable_vof_momentum requires the variable-density momentum/projection path: register a "
        "density closure on C (set_property_model('rho','linear','C',[rho_g, rho_l-rho_g])) or "
        "call set_density_mode('variable').");
  if (vofMom_.phaseRhoG() != vofRhoG_ || vofMom_.phaseRhoL() != vofRhoL_)
    vofMom_.setPhaseDensities(vofRhoG_, vofRhoL_);
  const double _tv0 = vofTick();  // WO-V9: the whole colour + momentum stage
  double _tb = 0.0;
  const double _tb0 = vofTick();
  bridgeVelocityToVof();
  bridgeColourToVof();
  vofAdd(_tb, _tb0);
  vofAdv_.resetBcFaceVolume();  // WO-R: the per-step boundary liquid ledger
  vofMom_.advect(vofAdv_, dt_, vofStep_++);
  vofHarvestBcVolumes();
  // Colour back to the G=2 registry mirror (same contract as advectVof), and the advected
  // velocity back onto the solver's velocity index convention.
  const double _tb1 = vofTick();
  copyInner(cField_, e_, G, CCConst(vofAdv_.colour()), e3_, kVofG);
  zeroSolidColour();
  fillPropGhosts(cField_);
  // A plain inner-to-inner copy: the momentum control volumes are indexed in the solver's own
  // low-face convention (vof/momentum_advect.hpp "Indexing"), so CV_c(i) IS the solver's u_c(i)
  // and there is no shift here to get wrong.
  for (int c = 0; c < 3; ++c)
    copyInner(uAdv_[c], e_, G, CCConst(vofMom_.advectedVelocity(c)), e3_, kVofG);
  vofAdd(_tb, _tb1);
  vofAdd(vt_.momAdvect, _tv0);
  vt_.momBridge += _tb;
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_VOF_ADVECT_HPP
