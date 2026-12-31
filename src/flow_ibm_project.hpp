/// @file
/// @brief flow — IbmSolver pressure projection: step(), the project() stages, the buildRhs family,
/// and the collocated variable-density (rung V8) predictor and cell correction.
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_PROJECT_HPP
#define PECLET_FLOW_FLOW_IBM_PROJECT_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::step() {
  requireTimeStep("step");
  // The step*() phases are contiguous blocks of this function, called in their original order
  // (WO-HO): launches, fences, halo/MPI calls and the refusals keep their order inside them.
  stepPrechecks();

  // The momentum-solver choice, for a configuration that never calls set_solid. set_solid is the
  // other (and historically the only) place it is made; a domain-BC case with no immersed solid
  // never reaches it, which is why enabling the velocity MG there used to build no hierarchy and
  // segfault. Deciding at the head of the first step is if anything more correct than deciding in
  // set_solid: every flag the eligibility test reads (advection scheme, variable properties,
  // drag, porous) is final by now, whereas at set_solid time it need not be.
  if (!vmgDecided_) {
    setSolidVelocityMgAuto();
    initVelocityMg();
    vmgDecided_ = true;
  } else if (velocityMgCoarseOption()) {
    initVelocityMg();  // the number of levels follows dt, mu and rho
  }
  stepVelocityMgNotice();
  const double ts0 = phaseTick();
  tPredictor_ = tMomentum_ = tProjection_ = 0.0;
  lastMomentumSweeps_ = 0;
  lastMomentumResid_ = -1.0;
  mg_.resetAllreduceCounters();
  const bool hoisted = stepHeadFields();
  stepStencils();
  const bool fullStress = stepTimeBase();
  stepPressureGhosts();
  stepBalancedForce(hoisted);
  lastOuterIters_ = 0;
  for (int outer = 0; outer < outerIters_; ++outer) {
    const double tp0 = phaseTick();
    lastOuterIters_ = outer + 1;
    if (outerTol_ > 0)
      for (int c = 0; c < 3; ++c)
        Kokkos::deep_copy(prev_[c], C[c].u);
    if (outer > 0)
      fillPressureGhosts();  // the projection of the iteration before moved P
    stepPredictorInputs();
    // The operator BEFORE its right-hand side: the moving-wall term of that side (inhom) is built
    // with the stencil and, with implicit advection, contains the upwind part of its cut links.
    stepPredictorOperator();
    const bool coloFF = stepPredictorRhs();
    stepPredictorForces(coloFF, fullStress);
    stepPredictorCoarseAdvection();
    const double tp1 = phaseTick();
    tPredictor_ += tp1 - tp0;
    stepMomentumSolve();
    const double tp2 = phaseTick();
    tMomentum_ += tp2 - tp1;
    stepProjection();
    tProjection_ += phaseTick() - tp2;
    stepPostProjection();
    if (outerTol_ > 0 && outerLoopDone())
      break;
  }
  // eps^{n+1} -> eps^n for the next step's d(eps)/dt, after the last projection of this one.
  syncPorousPrev();
  stepTransport();
  stepBackflowWarning();
  dtGrowthBase_ = dtPhys_;
  tStep_ = phaseTick() - ts0;
  if (vofTiming_) {  // WO-V9: the coarse phases, summed over the profiled window
    tStepSum_ += tStep_;
    tPredSum_ += tPredictor_;
    tMomSum_ += tMomentum_;
    tProjSum_ += tProjection_;
    ++vt_.steps;
  }
}

template <class Grid>
void Solver<Grid>::embedStokesPrecheck() const {
  const bool embed = Grid::collocated && faceInterp_ >= 5 && faceInterp_ <= 7;
  if (embed && advectsMomentum())
    throw std::invalid_argument(
        "step: the collocated 'embed' scheme (and set_face_interp 5 | 6) solves Stokes flow only: "
        "its momentum balance has no advection term. Call set_advection(False) for Stokes flow, or "
        "set_collocated_scheme('ghost' | 'gauge-exact') to solve with advection");
}

template <class Grid>
bool Solver<Grid>::outerLoopDone() {
  double corr = 0.0;
  for (int c = 0; c < 3; ++c)
    corr = Kokkos::fmax(corr, maxAbsDiffInner(CCConst(C[c].u), CCConst(prev_[c])));
  corr = maxOverRanks(corr);
  if (!std::isfinite(corr)) {
    if (!std::exchange(outerNonFiniteWarned_, true))
      warnOuterNonFinite();
    return true;
  }
  const bool converged = corr < outerTol_;
  if (!converged && lastOuterIters_ == outerIters_ && !std::exchange(outerCapWarned_, true))
    warnOuterCap(corr);
  return converged;
}

template <class Grid>
void Solver<Grid>::warnOuterNonFinite() {
  char msg[400];
  std::snprintf(msg, sizeof msg,
                "the velocity became NaN or infinite in outer iteration %ld of a step "
                "(diagnostics.set_outer_tolerance): the step ended there and did not converge. A "
                "smaller time step or implicit advection (set_implicit_advection(True)) may keep "
                "it finite. This message appears once per solver.",
                lastOuterIters_);
  addWarning(msg);
}

template <class Grid>
void Solver<Grid>::warnOuterCap(double change) {
  char msg[700];
  std::snprintf(msg, sizeof msg,
                "a step used up its outer iterations (%d, diagnostics.set_outer_iterations) before "
                "they converged: the last one changed the velocity by %.3g where "
                "diagnostics.set_outer_tolerance asked for %.3g (cells per internal time unit). "
                "The step can be off from the implicit one by many times that change. More "
                "iterations or a larger tolerance end this message, which appears once per solver; "
                "diagnostics.last_outer_iterations() reads the last step.",
                outerIters_, change, outerTol_);
  addWarning(msg);
}

template <class Grid>
void Solver<Grid>::stepPrechecks() {
  requireFaceBlocks("step", advectsMomentum());
  // ISSUES sweep item 1 (VOF_PLAN section 13 item 9): make `step()` ATOMIC across the two
  // explicit two-phase stability throws. Both used to fire AFTER the momentum half had already
  // advanced by the rejected dt -- the Weymouth-Yue boundedness cap from inside `advectVof`
  // (which runs at the TAIL of the step without momentum consistency) and the Brackbill
  // capillary cap from `updateVofCurvature` (which runs after `advectVofMomentum`). So the
  // obvious driver pattern -- catch, halve dt, retry -- gave the momentum equation one extra
  // over-long step the colour never saw, i.e. it DESYNCHRONISED the two fields instead of
  // retrying. Both checks are now evaluated here, at the head of `step()` and before the first
  // mutator, so a throw leaves every field bitwise as it was on entry. No-op unless VoF is on.
  vofStepPrecheck();
  superficialVelocityPrecheck();  // its scope, before the first mutator (same reason)
  embedStokesPrecheck();
  ghostScalarPrecheck();
  if (vofMomEnabled_)  // it advects with the face velocities of the step before
    refuseGhostFaceField("step",
                         "Call step() before enable_vof_momentum (or set_solid again, which sets "
                         "the velocity to zero)");
  // The configuration refusals of rung V8 (S0: all-fluid, no ghost projection, no harmonic rho_f,
  // incremental pressure) and of the balanced-force projection (§4.6.4), HERE beside the VoF
  // pre-check -- before advectVofMomentum, phaseChangeStep and updateProperties -- so a refused
  // step also leaves every field bitwise as it was. Inert (no check at all) off those paths.
  if (colocatedFaceForce())
    requireCollocatedFaceForceScope("step");
  if (balancedForceActive())
    requireBalancedForceScope("step", true);
  // The viscous stress form: AUTO (the default, WO-7) resolves here -- no refusal, laplacian plus a
  // one-time notice off the full stress's scope; an explicit "full" gets the §5.6 refusals
  // (constant mu: inert either way).
  if (viscousStressAuto_)
    resolveViscousStressAuto();
  else if (fullStress_ && varProps_)
    requireFullStressScope("step");
  resolveSharpViscous();  // the sharp interface (inert unless requested; refusals here)
  if (velocityMgCoarseOption()) {
    const std::string reason = velocityMgCoarseRefusal();
    if (!reason.empty())
      throw std::invalid_argument(std::string("set_velocity_mg_coarse(") +
                                  (vmgCutCell_ ? "'cut_cell'" : "'staircase', recombine=True") +
                                  ") does not support " + reason);
  }
}

template <class Grid>
bool Solver<Grid>::stepHeadFields() {
  // Momentum-consistent geometric VoF (rung V2b, WO-K): the colour field and rho^c u_c are
  // advanced TOGETHER, by the same fluxes, at the head of the step — the momentum advection has
  // to precede the predictor that consumes it. The advecting field is u^n, the previous step's
  // projected (discretely divergence-free) output. No-op unless enable_vof_momentum ran; when it
  // has NOT, the colour advection keeps WO-J's slot at the bottom of the step and this path is
  // byte-identical to V2a. See enableVofMomentum().
  advectVofMomentum();
  // Phase change (rungs P0/P1, WO-P01): mdot + the PLIC areas/normals from (C^n, T^n), the
  // divergence source deposit read by project(), and the interface regression applied to the
  // SAME C^n the planes came from. No-op (byte-identical) unless enable_phase_change ran.
  {
    const double _t0 = vofTick();  // WO-V9
    phaseChangeStep();
    vofAdd(vt_.phaseChange, _t0);
  }
  // Multiphysics: refresh material properties / body forces from the current fields (frozen over
  // the step). No-op (byte-identical) when no closure is registered.
  updateProperties();
  // X (doc/vof_gpu_coarse_tail_design.md §5.6): the variable-rho operator of this step, and its
  // bottom factor on a side instance, NOW -- nothing below writes rho, rho1_, the openness bridge
  // or the MG level-0 coefficients before project(), and nothing reads them but project() (the
  // audit in the WO-X commit). project() then skips its build (coeffBuiltThisStep_).
  const bool hoisted = prefactorHoistEligible();
  if (hoisted) {
    projectBuildCoefficients();
    mg_.prefactorBottom();
  }
  // WO-G: give the per-cell body force the ghost ring its consumer assumes. This is the ONE point
  // in the step that is after BOTH writers (the closures just above; an external CFD-DEM
  // field_view/exchange_field_add deposit, which happens before step()) and before every consumer
  // (buildRhsVar in the Picard loop). Inert when no force field is registered.
  fillCellForceGhosts();
  // WO-I: and the same for the per-cell drag coefficient, for the same reason one phase earlier.
  // Same call site, same justification: after BOTH writers, before the FIRST consumer (the
  // momentum stencil builds just below). See fillDragBetaGhosts().
  fillDragBetaGhosts();
  // Rung V4 (WO-P): the interface curvature of the colour field this step will run with, and the
  // explicit capillary stability check. No-op (byte-identical) unless set_surface_tension ran.
  {
    const double _t0 = vofTick();  // WO-V9
    updateVofCurvature();
    vofAdd(vt_.curvature, _t0);
  }
  // eps-conservative porous momentum: the volume-averaged time term is (eps_f rho/dt) u, i.e.
  // the variable-density machinery with the effective density rho_eff = eps*rho, refreshed from
  // the just-deposited eps every step (eps ghosts are already filled by the coupling driver, so
  // the whole-block product has valid ghosts). Without this weight the plain-u momentum lets the
  // projection drag gas along with the moving porosity at zero inertia cost — a spurious energy
  // source that pumps the particles through the drag (measured in the HCS benchmark).
  if (porous_ && porousCons_)
    updateEpsRho();
  return hoisted;
}

template <class Grid>
void Solver<Grid>::stepStencils() {
  // The sharp viscous interface: planes + band classes of this step's colour, before the bands.
  if (sharpActive_)
    sharpViscousGeometry();
  // Variable properties / implicit drag: rebuild the diffusion stencil from the current mu/rho
  // and drag_beta fields (the implicit-FOU path rebuilds it per Picard in buildAdvStencil*, so
  // only the non-advective path needs this). The first step after such a mode, or implicit
  // advection, went off rebuilds too: the stored stencil is still that mode's.
  if (((varProps_ || varRho_ || hasDrag_ || (porous_ && porousCons_)) || dtDirty_ ||
       momStencilNonConst_) &&
      !implicitAdv())
    rebuildStencils();
  // The wall fold of the constant-coefficient domain-BC operator bakes mu (not rho/dt).
  if (dtDirty_ && geometryBuilt_ && hasBc_ && !Grid::collocated && bcFoldMu_ != mu_)
    setupBcDiffusion();
  dtDirty_ = false;  // implicit-FOU rebuilds per Picard below (reads dt_ live) — clear either way
}

template <class Grid>
bool Solver<Grid>::stepTimeBase() {
  // u^n time base, fixed for the whole step (Picard lags the advecting velocity at u^k, not the
  // base).
  for (int c = 0; c < 3; ++c)
    Kokkos::deep_copy(CCExec(), old_[c], C[c].u);  // S4: instance-ordered, no global fence
  // Full viscous stress (doc/full_viscous_stress.md §4.3): the once-per-step prelude -- mu
  // uniformity test, u^n ghosts incl. edges, regular-node masks. Inert unless requested.
  const bool fullStress = fullStressActive();
  if (fullStress)
    fullStressPrelude();
  if (sharpActive_ && fullStress)
    sharpViscousFit();
  // Review F6: a globally uniform mu skips the transpose (and the fit), so the sharp cell link's
  // WO-5b split -- 2 mu implicit, 0 explicit -- would leave mu d_cc u_c too much. Only reachable
  // with interfacial cells everywhere at one colour (a uniform "mixture" C): the interface is
  // inert this step and the bands built above are rebuilt without it (the implicit-FOU path
  // builds them per Picard below, after this).
  if (sharpActive_ && fullStress && muUniform_) {
    sharpActive_ = false;
    if (!implicitAdv())
      rebuildStencils();
  }
  return fullStress;
}

template <class Grid>
void Solver<Grid>::fillPressureGhosts() {
  if (!cutcellPressure_ || !incremental_)
    return;
  fillGhosts(P_);
  if (hasBc_)
    pressureBcGhost();
}

template <class Grid>
void Solver<Grid>::stepPressureGhosts() {
  fillPressureGhosts();  // grad(P^n) for the incremental predictor
  // Rung V8 (doc/collocated_varrho_forces.md §4.2; its scope was checked at the step head).
  if (colocatedFaceForce()) {
    // The density ghosts under the PROPERTY ghost policy (Neumann copy at walls) — the same values
    // the Poisson coefficient reads in projectBuildCoefficients (§4.9 L4: the operator's rho_f,
    // the predictor's rho_f and Pi_rho's mass weights see the same cell rho). A bare halo fill
    // wraps a wall's ghost periodically, and Pi_rho would then carry the near-wall velocity onto
    // the closed wall face (a spurious transport flux; the constraint itself ignores that face).
    if (effVarRho())
      fillPropGhosts(effRhoField());
  }
}

template <class Grid>
void Solver<Grid>::stepBalancedForce(bool hoisted) {
  // (B) The balanced-force projection (doc/collocated_varrho_forces.md §4.6.2): once per step,
  // before the Picard loop. Byte-identical (not even a flag read beyond this) when it is off.
  coeffBuiltThisStep_ = hoisted;  // X: the reset must not undo the hoist
  if (pWritten_ || pbWritten_) {  // a restart restored the pressure: is Pb its split?
    pbValid_ = pWritten_ && pbWritten_;
    pWritten_ = pbWritten_ = false;
  }
  if (balancedForceActive()) {
    applyBalancedForceProjection();
  } else {
    pbValid_ = false;  // this step moves P without Pb: the next ON step re-splits
    if (!bfpSet_ && !bfpOpenNotice_ && colocatedFaceForce() && hasOpenDomainFace()) {
      // The V8 default resolved OFF because of an open face: say so once, as the AUTO-scheme
      // fallback does.
      bfpOpenNotice_ = true;
      int r = 0;
#ifdef PECLET_FLOW_MPI
      if (distributed_)
        MPI_Comm_rank(comm_, &r);
#endif
      if (r == 0)
        std::fprintf(stderr,
                     "peclet::flow SolverColocated: the balanced-force projection (default ON on "
                     "variable density / surface tension) is OFF: it does not support "
                     "inflow/outflow domain faces (v1). Call set_balanced_force_projection(False) "
                     "to silence this notice.\n");
    }
  }
}

template <class Grid>
void Solver<Grid>::stepPredictorInputs() {
  if (advectsMomentum() || hasBc_ || (Grid::collocated && faceInterp_ >= 5 && faceInterp_ <= 7))
    for (int c = 0; c < 3; ++c)
      fillVelGhosts(c, 0);  // explicit ghosts (periodic + BC) for advect / embed defect matvec
  // A0 (advective cut-wall flux): build the advection's wall-aware velocity inputs. AFTER the
  // ghost exchange, over the extended block, so ghost solid rows carry the wall velocity too.
  // No-op -- and no allocation -- unless a scene instance is moving; static scenes keep reading
  // C[*].u byte for byte. See buildAdvInputs().
  buildAdvInputs();
  // Porous advection-form compensation: the Koren/SOU/FOU advection operators are CONSERVATIVE
  // (flux form, ∇·(u u)), which equals the true advective transport u·∇u only for a solenoidal
  // advecting field. Under the volume-averaged continuity div(eps u)=0 the plain divergence
  // div(u) = -(1/eps) u·grad(eps) != 0, and the flux form silently adds the spurious force
  // +u(div u) — largest where grad(eps) is large (clusters), where it pumps particle kinetic
  // energy through the drag with no physical source (measured: HCS variance rising ~x30 past
  // the clustering plateau). Compensate by subtracting u_f·div(u)_f from the advection in the
  // RHS (the exact identity u·∇u = ∇·(uu) − u∇·u; div(u) at the face = mean of the two cell
  // divergences). Gated on porous_ so every other path is byte-identical.
  if (porous_ && advectsMomentum())
    computeDivAdv();
}

template <class Grid>
bool Solver<Grid>::stepPredictorRhs() {
  // Rung V8: on the collocated grid with variable density and/or surface tension the pressure
  // and every force go INSIDE this implicit predictor through the mass-adjoint face integral —
  // WHY, and why never as a face acceleration after the viscous solve: see buildRhsColoVar.
  // `colocatedFaceForce()` is false on the staggered path and on every constant-density
  // collocated path without CSF, so this dispatch is inert there.
  const bool coloFF = colocatedFaceForce();
  for (int c = 0; c < 3; ++c)  // RHS from u^n base + advection lagged at u^k
    coloFF ? buildRhsColoVar(c)
           : (vofMomEnabled_ ? buildRhsVarMom(c)
                             : (effVarRho() ? buildRhsVar(c)
                                            : (hasCellForce_ ? buildRhsForced(c) : buildRhs(c))));
  return coloFF;
}

template <class Grid>
void Solver<Grid>::stepPredictorForces(bool coloFF, bool fullStress) {
  // Rung V4 (WO-P): the balanced-force CSF, ADDED to whichever RHS the configuration built --
  // at the same place, and with the same face difference, as the incremental -grad(P^n) just
  // above it. Independent of the time term and the advection form, hence additive rather than a
  // fifth RHS kernel. Gated: byte-identical when surface tension is off.
  if (csfActive() && !coloFF) {
    const double _t0 = vofTick();  // WO-V9
    for (int c = 0; c < 3; ++c)
      vofBlockCsf()
          ? addCsfRhsBlocks(c)
          : (csfMode_ == 0 ? addCsfRhs(c, C[c].b, true) : addCsfRhsCellInterp(c, C[c].b, true));
    vofAdd(vt_.csf, _t0);
  }
  // Full viscous stress: rs_c * T_c(u^n), explicit on the time base and constant across Picard
  // iterations; additive like the CSF, independent of which RHS kernel ran (§4.2-§4.3). Skipped
  // entirely when mu is globally uniform (§4.4).
  if (fullStress && !muUniform_)
    for (int c = 0; c < 3; ++c)
      addFullStressRhsComp(c);
}

template <class Grid>
void Solver<Grid>::stepPredictorOperator() {
  // Implicit-FOU: rebuild the IBM velocity stencil = backward-Euler diffusion + rho*FOU(u^k),
  // then re-apply the cut-cell bake. Per Picard iteration (advecting velocity changes). Applies
  // to the IBM (periodic/porous) path when the user opts in, AND ALWAYS to the domain-BC
  // stencil path (inflow/outflow) -- implicitAdv() -> fully-implicit upwind advection (stable
  // at large dt). That path includes a solid with the velocity MG selected: the mixed MG, and the
  // red-black sweeps it gives way to under drag or variable density. The staggered all-fluid
  // velocity-MG BC path (foldedVelocityMg) does not read this stencil.
  if (implicitAdv() && (!hasBc_ || bcStencilPath()))
    for (int c = 0; c < 3; ++c)
      (varProps_ || effVarRho()) ? buildAdvStencilVar(c) : buildAdvStencil(c);
  // Outflow backflow stabilization: dissipate reverse flow at the outlet in the momentum
  // operator used by the domain-BC stencil smoother (prevents backflow divergence). Inert
  // without reversal. It is ADDED to the stored diagonal, so the stencil must hold no earlier
  // term: implicit advection rebuilt it just above; otherwise the next Picard iteration rebuilds
  // it here and the next step in stepStencils (momStencilNonConst_).
  if (bcStencilPath() && backflowBeta_ > 0.0 && hasOutflow_) {
    if (lastOuterIters_ > 1 && !implicitAdv())
      rebuildStencils();
    for (int c = 0; c < 3; ++c)
      applyBackflowStab(c);
    momStencilNonConst_ = true;
  }
}

template <class Grid>
void Solver<Grid>::stepPredictorCoarseAdvection() {
  // upwind-convective velocity-MG: restrict the (frozen u^k) advecting velocity to the coarse
  // levels ONCE, before the per-component solves update it (shared across the 3 momentum
  // components).
  if (useVelocityMg_ && advectsMomentum() &&
      ((implicitFou_ && !hasBc_) || (mixedVelocityMg() && implicitAdv())))
    vmg_.restrictAdvVelocities(  // A0: same inputs as the fine operator -- including the
                                 // collocated projected face field, so the coarse FOU
                                 // preconditioner stays consistent with the fine one
                                 // (levels >= 1 only; level 0 IS buildAdvStencil's operator)
        ufAdvVelocity() ? openFaceView(0) : advVelView(0),
        ufAdvVelocity() ? openFaceView(1) : advVelView(1),
        ufAdvVelocity() ? openFaceView(2) : advVelView(2));
}

template <class Grid>
void Solver<Grid>::stepMomentumSolve() {
  for (int c = 0; c < 3; ++c) {
    momentumStall_ = -1.0;
    momentumCapped_ = false;
    smoothComp(c);  // per-component IBM implicit-diffusion solve
    checkMomentumCap(c);
    checkMomentumExit(c);
  }
  // Route (b): stash u* for the reaction-force budget. Every Picard iteration overwrites, so
  // what survives is the LAST momentum solve -- the one whose viscous fluxes, together with
  // the last projection, actually produced u^{n+1} (the time base is u^n for every iteration,
  // so earlier iterations leave no trace in the final state except through P_). A pure
  // deep_copy: no numerical effect on any solve.
  if constexpr (!Grid::collocated) {
    if (hasScene_) {
      for (int c = 0; c < 3; ++c) {
        if (uStar_[c].extent(0) != n_)
          uStar_[c] = CCField("uStar", n_);
        Kokkos::deep_copy(uStar_[c], C[c].u);
      }
      haveUStar_ = true;
    }
  }
}

template <class Grid>
void Solver<Grid>::stepProjection() {
  // The porous (volume-averaged) projection lives entirely on the cut-cell operator rails
  // (divergOpenEps + buildPorousCoeff* into CutcellMG). Without set_solid /
  // set_pressure_geometry there is NO projection at all — the gas would never accelerate to
  // the interstitial velocity in a bed and the drag comes out ~5x too weak (a fluidized bed
  // quietly refuses to fluidize). Fail loudly instead of silently dropping the constraint.
  if (porous_ && !cutcellPressure_)
    throw std::runtime_error(
        "set_porous_continuity(True) requires the cut-cell pressure operator: call "
        "set_solid(...) or set_pressure_geometry(all-fluid SDF) before stepping (a "
        "domain-BC-only box otherwise runs with NO continuity constraint at all)");
  if (cutcellPressure_)
    project();  // cut-cell projection -> incompressible
}

template <class Grid>
void Solver<Grid>::stepPostProjection() {
  if (hasBc_)
    applyVelocityBcAll(0, false);  // re-impose domain BCs (keep outflow), components 0, 1, 2
  // WO-5b: a cut-cell scalar's open-face flux is the one this projection constrained; keep it
  // before any ghost fill wraps the high-side plane (no-op without one; the last iteration wins).
  if (cutcellPressure_)
    scalarCaptureOpenFaceFlux();
}

template <class Grid>
void Solver<Grid>::stepTransport() {
  // Geometric VoF (rung V2a): advance the colour field with the just-projected, discretely
  // divergence-free face velocities — the SAME slot, and the same justification, as
  // advanceScalars() below (Weymouth-Yue's exact conservation is conditioned on the advecting
  // field's discrete divergence; see advectVof()). No-op (byte-identical) when VoF is off.
  // Under momentum consistency (V2b) the colour was already advanced at the head of the step,
  // together with the momentum it shares its fluxes with — see advectVofMomentum().
  if (!vofMomEnabled_)
    advectVof();
  // WO-P23: refresh k(C) / (rho c_p)(C) from the colour the energy solve is about to see. No-op
  // unless the consistent-energy transport is on.
  pcUpdateEnergyProps();
  // WO-P01: refresh the energy scalar's per-cell Dirichlet set from the colour the energy solve
  // is about to see. No-op unless the thermal mass flux is on.
  pcUpdateThermalMask();
  // Segregated multiphysics: advance any transported scalars with the just-projected
  // divergence-free velocity (properties frozen over the step). No-op (byte-identical) when no
  // scalar is registered.
  advanceScalars();
  // set_superficial_velocity: the uniform shift of one velocity component, LAST, so the next step
  // starts from the constrained field exactly as a driver shifting it between steps would. No-op
  // when off.
  applySuperficialVelocity();
}

template <class Grid>
void Solver<Grid>::stepBackflowWarning() {
  // The UNSTABLE outflow regime, detected rather than guessed (peclet-examples ISSUES.md
  // "Inflow/outflow diverges to NaN"): reversed flow on an outflow face with the backflow
  // stabilization switched OFF. Checked only in that configuration (beta <= 0 is not the
  // default), once per solver; see outflowBackflow() for the mechanism.
  if (hasOutflow_ && backflowBeta_ <= 0.0 && !backflowWarned_) {
    const OutflowBackflow ob = outflowBackflow();
    if (ob.reversed > 0) {
      backflowWarned_ = true;
      int r = 0;
#ifdef PECLET_FLOW_MPI
      if (distributed_)
        MPI_Comm_rank(comm_, &r);
#endif
      if (r == 0)
        std::fprintf(stderr,
                     "peclet::flow WARNING: reversed flow on an OUTFLOW face (max u.n = -%.3e, "
                     "%.1f%% of the outlet area, kinetic-energy influx %.3e) with the backflow "
                     "stabilization OFF. The zero-gradient outflow is only conditionally "
                     "energy-stable under reversal (the re-entering flux carries the boundary "
                     "cell's own velocity back in with no sink); this is the configuration in "
                     "which the literature's backflow divergence occurs. Call "
                     "set_backflow_stabilization(beta) (default 0.2; beta >= 0.5 is the "
                     "unconditional bound), or lengthen the domain so the recirculation closes "
                     "before the outlet. Monitor with outflow_backflow().\n",
                     ob.maxReverse, 100.0 * ob.fraction, ob.energyInflux);
    }
  }
}

template <class Grid>
void Solver<Grid>::superficialVelocityPrecheck() const {
  if (superficialAxis_ < 0)
    return;
  const int a = superficialAxis_;
  if (bc_[2 * a] != 0 || bc_[2 * a + 1] != 0)
    throw std::runtime_error(
        "set_superficial_velocity: the axis carries a domain boundary condition; a uniform "
        "shift of the normal velocity is divergence-free only on a PERIODIC axis");
  if (hasSolid_)
    throw std::runtime_error(
        "set_superficial_velocity: an immersed solid is present; a uniform shift would move fluid "
        "through the cut faces (all-fluid domains only)");
}

template <class Grid>
void Solver<Grid>::applySuperficialVelocity() {
  if (superficialAxis_ < 0)
    return;
  const int a = superficialAxis_;
  CCExec space;
  const C3 e = e_;
  CCField f = C[a].u;
  long ncell = static_cast<long>(nx_) * ny_ * nz_;
#ifdef PECLET_FLOW_MPI
  if (distributed_)
    ncell = static_cast<long>(gnx_) * gny_ * gnz_;
#endif
  const double target = superficialVelPhys_ * u_.velToInt(a), dn = static_cast<double>(ncell);
  Kokkos::View<double, CCMem> shift = superficialShift_;
  const auto inner = MDRange3<CCExec>(space, {G, G, G}, {e.x - G, e.y - G, e.z - G});
  // The inner sum into the device scalar (asynchronous: the result never visits the host).
  Kokkos::parallel_reduce(
      "superficial_velocity_sum", inner,
      KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
        acc += f((long)x + (long)y * e.x + (long)z * (long)e.x * e.y);
      },
      Kokkos::Sum<double, CCMem>(shift));
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    // The global sum needs the host (MPI on host buffers): one scalar each way per step.
    double loc = 0.0, glob = 0.0;
    Kokkos::deep_copy(loc, shift);
    MPI_Allreduce(&loc, &glob, 1, MPI_DOUBLE, MPI_SUM, comm_);
    Kokkos::deep_copy(shift, glob);
  }
#endif
  Kokkos::parallel_for(
      "superficial_velocity_to_shift", Kokkos::RangePolicy<CCExec>(space, 0, 1),
      KOKKOS_LAMBDA(int) { shift() = target - shift() / dn; });
  Kokkos::parallel_for(
      "superficial_velocity_shift", inner, KOKKOS_LAMBDA(int x, int y, int z) {
        f((long)x + (long)y * e.x + (long)z * (long)e.x * e.y) += shift();
      });
  // The ghost ring follows its (shifted) owners: periodic images, and the domain BCs of the
  // other axes re-imposed on the new tangential values.
  fillVelGhosts(a, 0);
}

template <class Grid>
bool Solver<Grid>::colocatedFaceForce() const {
  return Grid::collocated && (varRho_ || csfActive());
}

template <class Grid>
void Solver<Grid>::collocatedV8AutoFallback(const char* why) {
  if constexpr (Grid::collocated) {
    if (colSchemeAuto_ && ghostProjection_) {
      dropGhostProjection();
      faceInterp_ = 9;
      colAutoFellBack_ = true;
      fprintf(stderr,
              "peclet::flow SolverColocated: AUTO scheme fell back to gauge-exact (%s is rung V8 "
              "and the ghost projection v1 does not support it). Select explicitly with "
              "set_collocated_scheme to silence this notice.\n",
              why);
    }
  }
}

template <class Grid>
void Solver<Grid>::ensureFaceAcc() {
  for (int c = 0; c < 3; ++c)
    if (faceAcc_[c].extent(0) != n_)
      faceAcc_[c] = CCField("faceAcc", n_);
}

template <class Grid>
void Solver<Grid>::requireCollocatedFaceForceScope(const char* who) {
  if (!colocatedFaceForce())
    return;
  std::string m(who);
  if (hasSolid_)
    throw std::runtime_error(
        m +
        ": variable density / surface tension on SolverColocated is rung V8 and is ALL-FLUID "
        "only (set_pressure_geometry). Immersed solids on this path are the next package "
        "(doc/collocated_multiphase_solids_plan.md) — not this rung.");
  if (ghostProjection_)
    throw std::runtime_error(
        m +
        ": the ghost projection (v1) does not support variable density; select "
        "set_collocated_scheme(\"gauge-exact\") (the AUTO fallback already does).");
  if (rhoFaceHarmonic_)
    throw std::runtime_error(
        m +
        ": set_rho_face_harmonic is not wired into the collocated variable-density pair (the "
        "pressure force and the face coefficient would use different rho_f). Staggered only.");
  if (!incremental_)
    throw std::runtime_error(
        m +
        ": variable density / surface tension on SolverColocated needs the incremental pressure "
        "(diagnostics.set_incremental_pressure(True)): the pressure force lives inside the "
        "implicit predictor, and the non-incremental (Chorin) step has none, so its steady state "
        "would depend on dt.");
}

template <class Grid>
void Solver<Grid>::setBalancedForceProjection(bool enabled) {
  if (enabled)
    requireBalancedForceScope("set_balanced_force_projection", false);
  bfpSet_ = true;
  bfpOn_ = enabled;
  registerBalancedForceState();
}

template <class Grid>
void Solver<Grid>::registerBalancedForceState() {
  if (balancedForceActive() && Pb_.extent(0) != n_)
    Pb_ = addField("p_balanced");  // zero-initialised: with P = 0 that is a valid split
}

template <class Grid>
bool Solver<Grid>::balancedForceProjection() const {
  return balancedForceActive();
}

template <class Grid>
long Solver<Grid>::lastBalancedForceIterations() const {
  return lastBalancedForceIters_;
}

template <class Grid>
bool Solver<Grid>::lastBalancedForceFailed() const {
  return lastBalancedForceFailed_;
}

template <class Grid>
long Solver<Grid>::balancedForceFailures() const {
  return balancedForceFailures_;
}

template <class Grid>
bool Solver<Grid>::balancedForceActive() const {
  // U2 (doc/collocated_varrho_forces.md §0): an explicit setting wins; the DEFAULT is ON on the
  // collocated variable-density / CSF path (V8), where the settled constant-kappa CSF balance
  // needs it, and OFF everywhere else (staggered and constant-density collocated stay
  // byte-identical). With an inflow/outflow domain face the V8 default resolves OFF (the option
  // does not support open faces, §4.6.4 / Q7; step() says so once): only an EXPLICIT ON throws.
  if (bfpSet_)
    return bfpOn_;
  return colocatedFaceForce() && !hasOpenDomainFace();
}

template <class Grid>
bool Solver<Grid>::hasOpenDomainFace() const {
  for (int f = 0; f < 6; ++f)
    if (bc_[f] == 2 || bc_[f] == 3)
      return true;
  return false;
}

template <class Grid>
void Solver<Grid>::requireBalancedForceScope(const char* who, bool atStep) const {
  const std::string m = std::string(who) + ": the balanced-force projection ";
  if (porous_)
    throw std::runtime_error(m +
                             "does not support the porous (volume-averaged) continuity: the "
                             "VANS operator carries eps and the drag relaxation (CFD-DEM is out "
                             "of scope). Call set_balanced_force_projection(False).");
  bool autoGhost = false;
  if constexpr (Grid::collocated)
    autoGhost = colSchemeAuto_;  // an AUTO 'ghost' may still fall back; final at the step
  if (ghostProjection_ && (atStep || !autoGhost))
    throw std::runtime_error(m +
                             "does not support the ghost projection (its overlay does not reach "
                             "the balanced face force yet). Call set_balanced_force_projection"
                             "(False).");
  if (fluidOnlyMode_ == 2)
    throw std::runtime_error(m + "does not support set_fluid_only_constraint(2).");
  if (vofBlockCsf())
    throw std::runtime_error(m + "does not support the block CSF (enable_vof_block_csf).");
  for (int f = 0; f < 6; ++f)
    if (bc_[f] == 2 || bc_[f] == 3)
      throw std::runtime_error(
          m +
          "does not support inflow/outflow domain faces (v1: the operator-vs-flux openness rule "
          "at inflow and the outflow planes are not wired). Call "
          "set_balanced_force_projection(False).");
  if (!incremental_)
    throw std::runtime_error(m + "needs the incremental pressure (it re-splits P).");
  if (atStep) {
    if (!cutcellPressure_)
      throw std::runtime_error(
          m + "needs the cut-cell pressure operator (set_solid or set_pressure_geometry).");
    if constexpr (Grid::collocated)
      if (!colocatedFaceForce())
        throw std::runtime_error(
            m +
            "has nothing to balance on the constant-density collocated path without surface "
            "tension (its pressure force is the gauge-exact cell gradient, not the face "
            "integral). It applies to variable density / surface tension on SolverColocated "
            "and to every Solver configuration. Call set_balanced_force_projection(False).");
  }
}

template <class Grid>
void Solver<Grid>::buildBalancedFaceForce(int c) {
  // beta = f_const + ½(f(j) + f(j-s)) (+ CSF below) on the face range [G, e-G]: the predictor's
  // own face force. The face mean is the staggered Grid::atVelocity expression on BOTH grids (on
  // the collocated grid the cell value is the predictor's placement, and the face mean is what the
  // pressure must carry for rho g to balance: rho_c R(½(rho_L+rho_R) g/rho_f) = W rho_c g).
  CCExec space;
  const double fc = f_[c];
  const long s = strideOf(c);
  const bool haveFb = hasCellForce_;
  CCConst fb = CCConst(haveFb ? cellForce_[c] : C[c].rscale);
  CCField af = faceAcc_[c];
  C3 e = e_;
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "peclet::flow::bfp_face_force", MD(space, {G, G, G}, {e.x - G + 1, e.y - G + 1, e.z - G + 1}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        af(i) = fc + (haveFb ? 0.5 * ((double)fb(i) + (double)fb(i - s)) : 0.0);
      });
  // CSF from the SAME code the predictor uses (row scale off, face range): the V4 face form on the
  // collocated V8 path (which always uses it), and the csf mode's kernel on the staggered grid.
  if (csfActive()) {
    if (Grid::collocated || csfMode_ == 0)
      addCsfRhs(c, af, /*rowScaled=*/false, /*faceRange=*/true);
    else
      addCsfRhsCellInterp(c, af, /*rowScaled=*/false, /*faceRange=*/true);
  }
  // times c = rho0/rho_f^op, the operator's own face mean (buildRhoCoeff / buildRhoCoeffHarm).
  if (varRho_) {
    CCConst rho = CCConst(rhoField_);
    const double rho0 = rho_;
    const bool harm = rhoFaceHarmonic_;
    Kokkos::parallel_for(
        "peclet::flow::bfp_face_coeff",
        MD(space, {G, G, G}, {e.x - G + 1, e.y - G + 1, e.z - G + 1}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
          const double cf = harm ? rho0 * (rho(i) + rho(i - s)) / (2.0 * rho(i) * rho(i - s))
                                 : rho0 / (0.5 * (rho(i) + rho(i - s)));
          af(i) *= cf;
        });
  }
}

template <class Grid>
bool Solver<Grid>::prefactorHoistEligible() const {
  return prefactorHoist_ && varRho_ && !porous_ && outerIters_ == 1 && !balancedForceActive() &&
         !useChebyshev_ && !ghostProjection_ && mg_.directPrefactorEligible();
}

template <class Grid>
void Solver<Grid>::applyBalancedForceProjection() {
  // (scope: checked at the step head, beside vofStepPrecheck)
  // (B1) the variable-rho operator, once for the step (project() then skips its rebuild).
  if (varRho_) {
    projectBuildCoefficients();
    coeffBuiltThisStep_ = true;
    if (prefactorHoist_ && !useChebyshev_ && !ghostProjection_)
      mg_.prefactorBottom();             // X: the factor on the side instance from the early build
  } else if (pressureOperatorStale()) {  // variable density went off: not its last operator
    buildGeometricPressureOperator();
  }
  registerBalancedForceState();  // normally already registered by the setter that enabled it
  if (pb1_.extent(0) != n1_)
    pb1_ = CCField("pb1", n1_);
  // (B2) the face force c*beta, (B3) its constraint divergence (div_ is scratch here: project()
  // recomputes it before anything reads it).
  ensureFaceAcc();
  for (int c = 0; c < 3; ++c)
    buildBalancedFaceForce(c);
  constraintDivergence(CCConst(faceAcc_[0]), CCConst(faceAcc_[1]), CCConst(faceAcc_[2]), div_);
  // (B4) the INCREMENT solve (WO-P5): A dP_b = D(O c beta) - A P_b^{n-1}, stopped RELATIVE TO THE
  // FULL right-hand side, |r| <= rtol * max|D(O c beta)| -- run as the projection's own driver
  // started from x = P_b^{n-1} with a full-RHS stop reference (the driver's first residual
  // b - A P_b^{n-1} IS the increment's right-hand side, and x - P_b^{n-1} the increment), and
  // skipped outright (zero iterations) when that initial residual already meets the test: a
  // static interface costs no iterations. A force with no divergence needs no pressure at all.
  long iters = 0;
  bool failed = false;
  double bmax = maxAbsInner(CCConst(div_), e_, G);
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g = 0.0;
    MPI_Allreduce(&bmax, &g, 1, MPI_DOUBLE, MPI_MAX, comm_);
    bmax = g;
  }
#endif
  if (bmax == 0.0) {
    Kokkos::deep_copy(pb1_, 0.0);
  } else {
    copyInner(rhs1_, e1_, 1, CCConst(div_), e_, G);
    {
      CCExec space;
      CCField r = rhs1_;
      Kokkos::parallel_for(
          "peclet::flow::bfp_negdiv", Kokkos::RangePolicy<CCExec>(space, 0, n1_),
          KOKKOS_LAMBDA(std::size_t i) { r(i) = -r(i); });
    }
    copyInner(pb1_, e1_, 1, CCConst(Pb_), e_, G);
    const double rtol = useChebyshev_ ? chebRtol_ : pcgRtol_;
    const double bref = std::max(mg_.rhsNorm(rhs1_, r_), 1e-300);
    const double r0 = mg_.residualNorm(rhs1_, pb1_, r_, Ap_);
    if (r0 > rtol * bref) {
      iters = solveBalancedForceSystem(bref, r0);
      // Captured right after the solve (ISSUES sweep item 6: a breakdown reports the cap and
      // raises the flag); a non-finite X fails too. Agreed across ranks.
      int bad = mg_.lastSolveFailed() ? 1 : 0;
      {
        CCExec space;
        CCConst x1 = CCConst(pb1_);
        const C3 e1 = e1_;
        long nf = 0;  // a COUNT (sum reduction, identity 0) of the non-finite inner values
        Kokkos::parallel_reduce(
            "peclet::flow::bfp_nonfinite",
            MDRange3<CCExec>(space, {1, 1, 1}, {e1.x - 1, e1.y - 1, e1.z - 1}),
            KOKKOS_LAMBDA(int x, int y, int z, long& acc) {
              const long i = (long)x + (long)y * e1.x + (long)z * (long)e1.x * e1.y;
              if (!Kokkos::isfinite(x1(i)))
                acc += 1;
            },
            nf);
        bad = (bad || nf > 0) ? 1 : 0;
      }
#ifdef PECLET_FLOW_MPI
      if (distributed_) {
        int g = 0;
        MPI_Allreduce(&bad, &g, 1, MPI_INT, MPI_MAX, comm_);
        bad = g;
      }
#endif
      failed = bad != 0;
    }
  }
  lastBalancedForceIters_ = iters;
  lastBalancedForceFailed_ = failed;
  if (failed) {
    // Keep the previous split: P and P_b unchanged (their ghosts were filled at the step head),
    // so this step's predictor sees the forces exactly as with the option off. Counted, and the
    // first one warns.
    ++balancedForceFailures_;
    if (!bfpFailWarned_) {
      bfpFailWarned_ = true;
      int r = 0;
#ifdef PECLET_FLOW_MPI
      if (distributed_)
        MPI_Comm_rank(comm_, &r);
#endif
      if (r == 0)
        std::fprintf(stderr,
                     "peclet::flow WARNING: the balanced-force pre-projection solve failed (driver "
                     "breakdown or a non-finite result, %ld iterations); P and p_balanced were "
                     "kept for this step. Further failures are counted silently in "
                     "diagnostics.balanced_force_failures().\n",
                     iters);
    }
    return;
  }
  // (B5) P += X - P_b; P_b = X (one fused kernel over the inner cells), then the P ghosts the
  // predictor reads. When P_b is NOT a valid split of the current P (pbValid_: steps with the
  // option off moved P, or a restart restored "p" without "p_balanced"), P already holds the
  // balanced pressure, and P += X - P_b would add it a second time: RE-SPLIT instead, P_b = X
  // with P unchanged (doc/collocated_varrho_forces.md §4.6.2).
  {
    CCExec space;
    CCField P = P_, pb = Pb_;
    CCConst x1 = CCConst(pb1_);
    const C3 e1 = e1_, e2 = e_;
    const bool resplit = !pbValid_;
    Kokkos::parallel_for(
        "peclet::flow::bfp_split", MDRange3<CCExec>(space, {0, 0, 0}, {nx_, ny_, nz_}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i1 = (long)(x + 1) + (long)(y + 1) * e1.x + (long)(z + 1) * (long)e1.x * e1.y;
          const long i2 = (long)(x + G) + (long)(y + G) * e2.x + (long)(z + G) * (long)e2.x * e2.y;
          const double xv = x1(i1);
          if (!resplit)
            P(i2) += xv - pb(i2);
          pb(i2) = xv;
        });
  }
  pbValid_ = true;
  fillGhosts(P_);
  if (hasBc_)
    pressureBcGhost();
}

template <class Grid>
long Solver<Grid>::solveBalancedForceSystem(double bref, double r0) {
  // The balanced-force projection's own call path: the same operator and driver as the main
  // projection, but the stop is relative to the full right-hand side (setStopReference, reset on
  // every exit) and a Chebyshev solve uses bounds of its OWN (bfpChebA_/B_), never the main
  // projection's (doc §11 Q9: the main bounds are estimated on the main right-hand side, and the
  // per-step variable-rho refresh invalidates them every step). The own bounds are estimated once
  // on this solve's right-hand side and kept across steps; they are re-estimated after a
  // structural operator change (bfpChebSet_ cleared) or when the iteration DIVERGES: it ran to
  // the cap and its residual ended above r0. Then the solve restarts from P_b^{n-1} with fresh
  // bounds.
  struct StopRefGuard {
    CutcellMG& mg;
    ~StopRefGuard() { mg.setStopReference(-1.0); }
  } guard{mg_};
  mg_.setStopReference(bref);
  if (useChebyshev_) {
    if (!bfpChebSet_) {  // from scratch (a structural change): no ratchet floor
      mg_.estimateEigenvalues(CCConst(rhs1_), bfpChebA_, bfpChebB_, 15, 2, 2, 12);
      bfpLmaxFloor_ = 0.0;
      bfpChebSet_ = true;
    }
    // The bounds are always a cold estimate: the growth guard (as solvePressureSystem's) runs.
    long it = mg_.solveChebyshev(rhs1_, pb1_, chebMaxit_, chebRtol_, 2, 2, 12, bfpChebA_, bfpChebB_,
                                 false, true);
    if (mg_.chebyshevGuardTripped()) {  // the residual grew: lambda_max underestimated
      noteChebyshevGrowthTrip(it);
      mg_.estimateEigenvalues(CCConst(rhs1_), bfpChebA_, bfpChebB_, 15, 2, 2, 12,
                              CutcellMG::EigenStart::Cold, CutcellMG::kChebBracket);
      if (bfpChebB_ < bfpLmaxFloor_)
        bfpChebB_ = bfpLmaxFloor_;
      bfpLmaxFloor_ = bfpChebB_;  // the bracketed bounds persist ((b))
      copyInner(pb1_, e1_, 1, CCConst(Pb_), e_, G);
      it += mg_.solveChebyshev(rhs1_, pb1_, chebMaxit_, chebRtol_, 2, 2, 12, bfpChebA_, bfpChebB_);
    } else if (it >= chebMaxit_) {  // never met the stop: slow, or diverging on bounds gone stale?
      const double rfin = mg_.residualNorm(rhs1_, pb1_, r_, Ap_);
      if (!(rfin <= r0)) {  // residual growth (or non-finite): re-estimate and restart once
        mg_.estimateEigenvalues(CCConst(rhs1_), bfpChebA_, bfpChebB_, 15, 2, 2, 12);
        if (bfpChebB_ < bfpLmaxFloor_)  // the ratchet ((b))
          bfpChebB_ = bfpLmaxFloor_;
        copyInner(pb1_, e1_, 1, CCConst(Pb_), e_, G);
        it +=
            mg_.solveChebyshev(rhs1_, pb1_, chebMaxit_, chebRtol_, 2, 2, 12, bfpChebA_, bfpChebB_);
      }
    }
    return it;
  }
  long it;
  if (useFcg_) {
    if (zp1_.extent(0) != n1_)
      zp1_ = CCField("zp1", n1_);
    it = mg_.solveFCG(rhs1_, pb1_, r_, pp_, z_, zp1_, Ap_, pcgMaxit_, pcgRtol_, 2, 2, 12, nullptr,
                      0, C3{nx_, ny_, nz_});
  } else {
    it = mg_.solvePCG(rhs1_, pb1_, r_, pp_, z_, Ap_, pcgMaxit_, pcgRtol_, 2, 2, 12, nullptr, 0,
                      C3{nx_, ny_, nz_});
  }
  checkCgExit(rhs1_, pb1_, it, useFcg_ ? "balanced-force flexible-CG" : "balanced-force MG-PCG",
              nullptr);
  return it;
}

template <class Grid>
void Solver<Grid>::buildRhs(int c) {
  CCExec space;
  const double idiag = rho_ / dt_, fc = f_[c], rho = rho_, wc = u_.w[c];
  C3 e = e_;
  CCField bb = C[c].b, rs = C[c].rscale, P = P_, brhs = bcBrhs_[c], inh = C[c].inhom;
  // A0: U/V/W (the advecting velocities) and aP (the advected field) come from the wall-aware
  // advection inputs -- identical to C[*].u unless an instance is moving. `uu` stays the live
  // field: its only other consumer is the porous advection-form compensation.
  // COLLOCATED (`ufa`): the advecting velocities are instead the PROJECTED divergence-free MAC
  // face field of the last projection (the advected field aP stays the CELL field) -- see
  // ufAdvVelocity(). advWallInputs() is staggered-only, so the two never overlap.
  const bool ufa = ufAdvVelocity();
  CCConst U = ufa ? openFaceView(0) : advVelView(0), V = ufa ? openFaceView(1) : advVelView(1),
          W = ufa ? openFaceView(2) : advVelView(2), aP = advVelView(c), uu = CCConst(C[c].u),
          un = CCConst(old_[c]);
  const long strd = (c == 0) ? 1 : (c == 1) ? e_.x : (long)e_.x * e_.y;
  // Pure implicit FOU (no deferred correction): 1st-order upwind carried entirely by the
  // operator, no explicit high-order term in the RHS -- maximally dissipative/stable (diffuses
  // sharp shear layers). Only meaningful on an implicit-advection path.
  const bool pureFou = implicitAdv() && !deferredCorr_;
  const bool incr = cutcellPressure_ && incremental_, adv = advectsMomentum() && !pureFou,
             bc = hasBc_ && !bcStencilPath();  // fold RHS only on the const-coeff domain-BC path;
  // on the stencil path (solid and/or implicit advection) the walls enter via reflection ghosts
  // (smoothComp) and the RHS carries the IBM inhom (=0 for no-slip) + the deferred correction.
  // incr predictor carries -grad(P^n).
  const bool ifou = implicitAdv() &&
                    deferredCorr_;  // deferred correction: keep (HO - FOU) explicit in the RHS
                                    // (implicit on the domain-BC path by default, opt-in elsewhere)
  const int sch = advScheme_;       // 0 = SOU (default), 1 = Koren TVD
  // R0: stash the explicit advective term for the reaction-force budget (staggered scenes only).
  // The LAST Picard iteration overwrites, matching uStar_'s convention -- that is the RHS the
  // final momentum solve actually saw.
  const bool sa = ensureAdvStash(c, adv);
  CCField ar = advRhs_[c];
  // Embed rung 5: wall-aware pressure force (collocated): -grad(P) = the TRANSPOSE of the
  // wall-aware cell->face constraint interpolation, precomputed per component (the plain path's
  // central difference is the transpose of the plain 1/2-1/2 average, so this keeps the
  // momentum/constraint operators an adjoint pair on both paths).
  const bool tg = Grid::collocated && faceInterp_ == 5 && incr;
  // embed 6/7: openness-weighted -grad(P^n) predictor, matching the fs-weighted correction
  const bool wg = Grid::collocated && (faceInterp_ == 6 || faceInterp_ == 7) && incr;
  // ghost mode and the gauge-exact scheme: directional gpCenterGrad predictor — the mode-0
  // central difference reads the decoupled P=0 at solid-centered cells, a gauge-dependent O(1)
  // gradient error at every cut cell (measured O(1/h) in physical units,
  // ghost_collocated_apriori.py [C2]).
  const bool gg = Grid::collocated && (ghostProjection_ || faceInterp_ == 9) && incr;
  if constexpr (Grid::collocated) {
    // Phase 2 C2: each gradient kernel carries the metric weight w_c of ITS OWN axis on its
    // output (doc/anisotropic_metric.md §3), which is why the `gpw(i)` branch of the RHS below
    // is not scaled again.
    if (gg) {
      gpCenterGrad(tgp_, CCConst(P_), CCConst(ghostProjection_ ? sdfGp_ : sdf_), c, e_, G, u_.w[c]);
    } else if (tg) {
      CCField xcs[3] = {xcx_, xcy_, xcz_};
      CCField oax[3] = {ox_, oy_, oz_};
      transposeGradWallAware(tgp_, CCConst(P_), CCConst(sdf_), CCConst(oax[c]), CCConst(xcs[c]),
                             true, c, e_, G, u_.w[c]);
    } else if (wg) {
      CCField oax[3] = {ox_, oy_, oz_};
      centerGradOpen(tgp_, CCConst(P_), CCConst(oax[c]), c, e_, G, u_.w[c]);
    }
  }
  CCConst gpw = CCConst(tgp_);  // empty view on the staggered path (tg/wg/gg false there)
  // Embed (5/6/7) FV momentum via DEFECT CORRECTION: solve M·u^{k+1} = M·u^k − rs·L_FV(u^k) +
  // rs·b_FV so the fixed point satisfies the second-order finite-volume balance L_FV·u* = b_FV
  // exactly, with the (stable, small-cell-safe) IBM matrix M only as preconditioner. fvM_ = M·u^k
  // (stencilMatvec), fvL_ = L_FV(u^k) (embedViscousApply: o_f faces + cs time + true-normal
  // wall drag). Interior cells: M = L_FV → the defect vanishes → byte-identical to mode 0.
  // Stokes only (advection folds into the IBM matrix, not yet into L_FV).
  // Porous advection-form compensation (+rho*u_f*div(u)_f): see the step() comment. Off (and the
  // view untouched) on every non-porous path.
  const bool pc = porous_ && advectsMomentum();
  CCConst dv = CCConst(divAdv_);
  const bool wd = Grid::collocated && faceInterp_ >= 5 && faceInterp_ <= 7;
  if constexpr (Grid::collocated)
    if (wd) {
      stencilMatvec(fvM_, CCConst(C[c].u), FPC(C[c].AC), FPC(C[c].AW), FPC(C[c].AE), FPC(C[c].AS),
                    FPC(C[c].AN), FPC(C[c].AB), FPC(C[c].AT), e_, G);
      embedViscousApply(fvL_, CCConst(C[c].u), CCConst(sdf_), CCConst(cs_), CCConst(ox_),
                        CCConst(oy_), CCConst(oz_), mu_, rho_ / dt_, e_, G, u_.w[0], u_.w[1],
                        u_.w[2], u_.hp[0], u_.hp[1], u_.hp[2]);
    }
  CCConst fvM = CCConst(fvM_), fvL = CCConst(fvL_), cs = CCConst(cs_);
  // b = descale*(idiag*u^n - rho*Koren(u^k) + rho*FOU(u^k) + f - grad P^n) - inhom  (+ BC fold
  // brhs). The time base is u^n (Picard); the advecting velocity & advected field are the current
  // iterate u^k.
  ccFor3(
      "rhs", C3{G, G, G}, C3{e.x - G, e.y - G, e.z - G}, KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        double aK = 0.0, aF = 0.0;
        if (adv) {
          sadv::ViewAcc Ua{U, e.x, e.y}, Va{V, e.x, e.y}, Wa{W, e.x, e.y}, Fa{aP, e.x, e.y};
          aK = (sch == 0) ? Grid::advect_sou(c, x, y, z, Ua, Va, Wa, Fa, ufa)
                          : Grid::advect(c, x, y, z, Ua, Va, Wa, Fa, ufa);
          if (ifou)
            aF = Grid::advect_fou(c, x, y, z, Ua, Va, Wa, Fa, ufa);
        }
        if (sa)
          ar(i) = rho * (aF - aK);
        // incremental predictor's -grad(P^n): central-difference cell gradient on the collocated
        // grid (or the wall-aware transpose gradient, mode 2), one-sided face gradient (P at the
        // high cell of the staggered face) on the staggered grid.
        // The pressure gradient of component c carries the metric weight w_c
        // (doc/anisotropic_metric.md §1.2/§2); wc == 1.0 exactly on the isotropic path.  The
        // gpw() kernels carry their own weight (§3), so they are not scaled again here.
        const double gp =
            !incr ? 0.0
            : Grid::collocated
                ? ((tg || wg || gg) ? gpw(i) : wc * (0.5 * (P((long)i + strd) - P((long)i - strd))))
                : wc * (P(i) - P((long)i - strd));
        if (wd) {  // FV defect-correction RHS  M·u − rs·(L_FV·u − b_FV),  b_FV = idt·cs·u^n +
                   // cs·(f − grad P); the fixed point L_FV·u* = b_FV.
          const double bfv = idiag * cs(i) * un(i) + cs(i) * (fc - gp);
          bb(i) = fvM(i) - rs(i) * (fvL(i) - bfv);
        } else {
          const double comp = pc ? rho * uu(i) * 0.5 * (dv(i) + dv((long)i - strd)) : 0.0;
          bb(i) = rs(i) * (idiag * un(i) + fc - rho * aK + rho * aF + comp - gp) +
                  (bc ? brhs(i) : -inh(i));
        }
      });  // BC fold (brhs) on the domain-BC path; -inhom on the IBM path (=0 for no-slip)
}

template <class Grid>
void Solver<Grid>::buildRhsForced(int c) {
  CCExec space;
  const double idiag = rho_ / dt_, fc = f_[c], rho = rho_, wc = u_.w[c];
  C3 e = e_;
  CCField bb = C[c].b, rs = C[c].rscale, P = P_, brhs = bcBrhs_[c], inh = C[c].inhom;
  CCConst fb = CCConst(cellForce_[c]);
  // A0: U/V/W (the advecting velocities) and aP (the advected field) come from the wall-aware
  // advection inputs -- identical to C[*].u unless an instance is moving. `uu` stays the live
  // field: its only other consumer is the porous advection-form compensation.
  // COLLOCATED (`ufa`): the advecting velocities are instead the PROJECTED divergence-free MAC
  // face field of the last projection (the advected field aP stays the CELL field) -- see
  // ufAdvVelocity(). advWallInputs() is staggered-only, so the two never overlap.
  const bool ufa = ufAdvVelocity();
  CCConst U = ufa ? openFaceView(0) : advVelView(0), V = ufa ? openFaceView(1) : advVelView(1),
          W = ufa ? openFaceView(2) : advVelView(2), aP = advVelView(c), uu = CCConst(C[c].u),
          un = CCConst(old_[c]);
  const long strd = (c == 0) ? 1 : (c == 1) ? e_.x : (long)e_.x * e_.y;
  const bool pureFou = implicitAdv() && !deferredCorr_;
  const bool incr = cutcellPressure_ && incremental_, adv = advectsMomentum() && !pureFou,
             bc = hasBc_ && !bcStencilPath();
  const bool ifou = implicitAdv() && deferredCorr_;
  const int sch = advScheme_;
  const bool sa = ensureAdvStash(c, adv);  // R0: see buildRhs
  CCField ar = advRhs_[c];
  // Porous advection-form compensation (+rho*u_f*div(u)_f): see the step() comment.
  const bool pc = porous_ && advectsMomentum();
  CCConst dv = CCConst(divAdv_);
  const bool tg = Grid::collocated && faceInterp_ == 5 && incr;  // wall-aware -grad(P)
  const bool gg = Grid::collocated && (ghostProjection_ || faceInterp_ == 9) &&
                  incr;  // directional ghost -grad(P)
  if constexpr (Grid::collocated) {
    if (gg) {
      gpCenterGrad(tgp_, CCConst(P_), CCConst(ghostProjection_ ? sdfGp_ : sdf_), c, e_, G, u_.w[c]);
    } else if (tg) {
      CCField xcs[3] = {xcx_, xcy_, xcz_};
      CCField oax[3] = {ox_, oy_, oz_};
      transposeGradWallAware(tgp_, CCConst(P_), CCConst(sdf_), CCConst(oax[c]), CCConst(xcs[c]),
                             true, c, e_, G, u_.w[c]);
    }
  }
  CCConst gpw = CCConst(tgp_);
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "rhs_forced", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        double aK = 0.0, aF = 0.0;
        if (adv) {
          sadv::ViewAcc Ua{U, e.x, e.y}, Va{V, e.x, e.y}, Wa{W, e.x, e.y}, Fa{aP, e.x, e.y};
          aK = (sch == 0) ? Grid::advect_sou(c, x, y, z, Ua, Va, Wa, Fa, ufa)
                          : Grid::advect(c, x, y, z, Ua, Va, Wa, Fa, ufa);
          if (ifou)
            aF = Grid::advect_fou(c, x, y, z, Ua, Va, Wa, Fa, ufa);
        }
        if (sa)
          ar(i) = rho * (aF - aK);
        const double gp =
            !incr ? 0.0
            : Grid::collocated
                ? ((tg || gg) ? gpw(i) : wc * (0.5 * (P((long)i + strd) - P((long)i - strd))))
                : wc * (P(i) - P((long)i - strd));
        const double comp = pc ? rho * uu(i) * 0.5 * (dv(i) + dv((long)i - strd)) : 0.0;
        // The cell force is VOLUMETRIC: placed where the unknown lives (face mean on the MAC grid,
        // cell value collocated) -- Grid::atVelocity, shared with buildRhsVar / addDragDiagonal.
        const double fbU = Grid::atVelocity(fb, i, strd);
        bb(i) = rs(i) * (idiag * un(i) + fc + fbU - rho * aK + rho * aF + comp - gp) +
                (bc ? brhs(i) : -inh(i));
      });
}

template <class Grid>
void Solver<Grid>::buildRhsVar(int c) {
  const double idt = 1.0 / dt_, fc = f_[c], wc = u_.w[c];
  C3 e = e_;
  CCField bb = C[c].b, rs = C[c].rscale, P = P_, brhs = bcBrhs_[c], inh = C[c].inhom;
  CCConst fb = CCConst(cellForce_[c]);
  CCConst rf = CCConst(effRhoField());
  // A0: U/V/W (the advecting velocities) and aP (the advected field) come from the wall-aware
  // advection inputs -- identical to C[*].u unless an instance is moving. `uu` stays the live
  // field: its only other consumer is the porous advection-form compensation.
  // COLLOCATED (`ufa`): the advecting velocities are instead the PROJECTED divergence-free MAC
  // face field of the last projection (the advected field aP stays the CELL field) -- see
  // ufAdvVelocity(). advWallInputs() is staggered-only, so the two never overlap.
  const bool ufa = ufAdvVelocity();
  CCConst U = ufa ? openFaceView(0) : advVelView(0), V = ufa ? openFaceView(1) : advVelView(1),
          W = ufa ? openFaceView(2) : advVelView(2), aP = advVelView(c), uu = CCConst(C[c].u),
          un = CCConst(old_[c]);
  const long strd = strideOf(c);
  const bool pureFou = implicitAdv() && !deferredCorr_;
  const bool incr = cutcellPressure_ && incremental_, adv = advectsMomentum() && !pureFou,
             bc = hasBc_ && !bcStencilPath();
  const bool ifou = implicitAdv() && deferredCorr_;
  const int sch = advScheme_;
  // Porous advective-form compensation, weighted by the face density (rho_eff = eps*rho): the
  // eps-weighted ADVECTIVE form eps*rho*(du/dt + u.grad u) IS the conservative volume-averaged
  // momentum given the enforced continuity (the u*[d(eps)/dt + div(eps u)] bracket vanishes).
  const bool pc = porous_ && advectsMomentum();
  CCConst dv = CCConst(divAdv_);
  // rule H (§4.5; §14 H-3c): host pencil, device MDRange; the body is verbatim. Each cell writes
  // only bb(i), which nothing in the body reads (ccFor3's simd contract).
  ccFor3(
      "rhs_var", C3{G, G, G}, C3{e.x - G, e.y - G, e.z - G}, KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const double rhoF = 0.5 * (rf(i) + rf(i - strd));  // face density of the velocity unknown
        double aK = 0.0, aF = 0.0;
        if (adv) {
          sadv::ViewAcc Ua{U, e.x, e.y}, Va{V, e.x, e.y}, Wa{W, e.x, e.y}, Fa{aP, e.x, e.y};
          aK = (sch == 0) ? Grid::advect_sou(c, x, y, z, Ua, Va, Wa, Fa, ufa)
                          : Grid::advect(c, x, y, z, Ua, Va, Wa, Fa, ufa);
          if (ifou)
            aF = Grid::advect_fou(c, x, y, z, Ua, Va, Wa, Fa, ufa);
        }
        const double gp = !incr              ? 0.0
                          : Grid::collocated ? wc * (0.5 * (P((long)i + strd) - P((long)i - strd)))
                                             : wc * (P(i) - P((long)i - strd));
        const double fbF = Grid::atVelocity(fb, i, strd);
        const double comp = pc ? rhoF * uu(i) * 0.5 * (dv(i) + dv((long)i - strd)) : 0.0;
        bb(i) = rs(i) * (rhoF * idt * un(i) + fc + fbF - rhoF * aK + rhoF * aF + comp - gp) +
                (bc ? brhs(i) : -inh(i));
      });
}

template <class Grid>
void Solver<Grid>::buildRhsVarMom(int c) {
  CCExec space;
  const double idt = 1.0 / dt_, fc = f_[c], wc = u_.w[c];
  C3 e = e_;
  CCField bb = C[c].b, rs = C[c].rscale, P = P_, brhs = bcBrhs_[c], inh = C[c].inhom;
  CCConst fb = CCConst(cellForce_[c]);
  CCConst rf = CCConst(effRhoField());
  CCConst ua = CCConst(uAdv_[c]);
  const long strd = strideOf(c);
  const bool incr = cutcellPressure_ && incremental_;
  const bool bc = hasBc_ && !bcStencilPath();
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "rhs_var_mom", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const double rhoF = 0.5 * (rf(i) + rf(i - strd));
        const double gp = !incr              ? 0.0
                          : Grid::collocated ? wc * (0.5 * (P((long)i + strd) - P((long)i - strd)))
                                             : wc * (P(i) - P((long)i - strd));
        const double fbF = Grid::atVelocity(fb, i, strd);
        bb(i) = rs(i) * (rhoF * idt * ua(i) + fc + fbF - gp) + (bc ? brhs(i) : -inh(i));
      });
}

// WHY the pressure and every force are HERE, inside the implicit predictor, and never a face
// acceleration added after the viscous solve (the Basilisk centered.h "kick" that rung V8/WO-T
// used until 2026-09-25): added after A^{-1}, the lagged pressure -dt*G P^n/rho_f lies exactly in
// the range the projection removes, so P^n never reaches u (the step is non-incremental Chorin:
// steady state scaled by (1 + dt*mu*Lambda)), and the rotational term -kappa*div then acts on it
// as an explicit diffusion, P^{n+1} = -4*kappa*dt*S*P^n/rho (-12.0000 measured at (pi,pi,pi)).
// Balance at a density jump comes from the operators, not the placement: the pressure force is
// rho_c * avg_faces(G_f P / rho_f) (FV face integral, acceleration-continuous face pressure), and
// the constraint reads the momentum-weighted face velocity, so M*Gamma = -C^T. Gates:
// tests/python/test_collocated_stability_guard.py. Design: doc/collocated_varrho_forces.md.
template <class Grid>
void Solver<Grid>::buildRhsColoVar(int c) {
  // (S5) the face accelerations Phi_c = (f_const + CSF - w (P(j) - P(j-s))) / rho_f on the face
  // range [G, e-G], WITHOUT the openness (the reconstruction below applies it once). Reads the
  // live P_ (the incremental predictor's P^n; later Picard iterations see the updated P).
  ensureFaceAcc();
  const bool haveRho = effVarRho();
  const bool incr = cutcellPressure_ && incremental_;
  const long sc = strideOf(c);
  // Unread placeholder when the density is constant (a Kokkos View must still be a live handle).
  CCConst rf = CCConst(haveRho ? effRhoField() : C[c].rscale);
  buildFaceAccelVar(faceAcc_[c], CCConst(P_), rf, CCConst(C[c].rscale), /*haveFb=*/false, haveRho,
                    rho_, f_[c], incr, /*scale=*/1.0, sc, e_, G, u_.w[c]);
  if (csfActive())
    addFaceAccelCsf(faceAcc_[c], CCConst(cField_), CCConst(kappaField_), CCConst(kappaBranch_), rf,
                    haveRho, rho_, sigmaCsf_, 1.0 / u_.w[c], /*scale=*/1.0, sc, e_, G);
  // (S6) the RHS: b = rs [ (rho_c/dt) u^n - rho_c aK + rho_c aF + W f_c + rho_c R(Phi) ] + bc/inh,
  // R(Phi) = cellFromFaces(Phi(i), Phi(i+s), o(i), o(i+s)), W = weightSum(o(i), o(i+s)) — the SAME
  // two openness reads, so the per-cell force balances the reconstructed pressure force exactly.
  CCExec space;
  const double idt = 1.0 / dt_, rhoIdtC = rho_ / dt_, rhoK = rho_;
  C3 e = e_;
  CCField bb = C[c].b, rs = C[c].rscale, brhs = bcBrhs_[c], inh = C[c].inhom;
  CCField oax[3] = {ox_, oy_, oz_};
  CCConst o = CCConst(oax[c]), phiF = CCConst(faceAcc_[c]);
  const bool haveFb = hasCellForce_;
  CCConst fb = CCConst(haveFb ? cellForce_[c] : C[c].rscale);
  const bool ufa = ufAdvVelocity();
  CCConst U = ufa ? openFaceView(0) : advVelView(0), V = ufa ? openFaceView(1) : advVelView(1),
          W = ufa ? openFaceView(2) : advVelView(2), aP = advVelView(c), un = CCConst(old_[c]);
  const bool pureFou = implicitAdv() && !deferredCorr_;
  const bool adv = advectsMomentum() && !pureFou, bc = hasBc_ && !bcStencilPath();
  const bool ifou = implicitAdv() && deferredCorr_;
  const int sch = advScheme_;
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "rhs_colo_var", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const double rhoC = haveRho ? rf(i) : rhoK;
        const double dg = haveRho ? rhoC * idt : rhoIdtC;
        double aK = 0.0, aF = 0.0;
        if (adv) {
          sadv::ViewAcc Ua{U, e.x, e.y}, Va{V, e.x, e.y}, Wa{W, e.x, e.y}, Fa{aP, e.x, e.y};
          aK = (sch == 0) ? Grid::advect_sou(c, x, y, z, Ua, Va, Wa, Fa, ufa)
                          : Grid::advect(c, x, y, z, Ua, Va, Wa, Fa, ufa);
          if (ifou)
            aF = Grid::advect_fou(c, x, y, z, Ua, Va, Wa, Fa, ufa);
        }
        const long j = i + (long)((c == 0) ? 1 : (c == 1) ? e.x : (long)e.x * e.y);
        const double oLo = o(i), oHi = o(j);
        const double wsum = varrho::weightSum(oLo, oHi);
        const double fcell = haveFb ? wsum * fb(i) : 0.0;
        const double pf = rhoC * varrho::cellFromFaces(phiF(i), phiF(j), oLo, oHi);
        bb(i) =
            rs(i) * (dg * un(i) - rhoC * aK + rhoC * aF + fcell + pf) + (bc ? brhs(i) : -inh(i));
      });
}

template <class Grid>
void Solver<Grid>::filterCellField(CCField f, int axis) {
  CCExec space;
  Kokkos::deep_copy(tgp_, f);
  fillGhosts(tgp_);
  CCConst src = CCConst(tgp_);
  CCConst sd = CCConst(sdf_);
  const double eps = rotFilterEps_;
  C3 e = e_;
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "peclet::flow::rot_filter", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        const long sa = (axis == 0) ? 1 : (axis == 1) ? sy : sz;
        if (sd(i) < 0.0)
          return;
        const bool am = sd(i - sa) >= 0.0, ap = sd(i + sa) >= 0.0;
        double sm;
        if (am && ap)
          sm = 0.25 * (src(i - sa) + 2.0 * src(i) + src(i + sa));
        else if (ap)
          sm = 0.5 * (src(i) + src(i + sa));
        else if (am)
          sm = 0.5 * (src(i) + src(i - sa));
        else
          sm = src(i);
        // eps-floor blend: S' = eps*I + (1-eps)*S. A pure S has an exact checkerboard null
        // space, which at dt -> infinity (where the (rho/dt)*phi term vanishes) degenerates the
        // fixed point into a frozen-checkerboard family; the floor keeps S' > 0 so
        // (rho/dt + mu S'A) phi = 0 forces phi = 0 at EVERY dt, while still cutting the
        // dangerous mode's feedback gain by ~1/eps.
        f(i) = eps * src(i) + (1.0 - eps) * sm;
      });
}

template <class Grid>
void Solver<Grid>::project() {
  requireTimeStep("project");
  projectAssembleDivergence();
  if (!coeffBuiltThisStep_)  // the balanced-force stage (B1) already built them this step
    projectBuildCoefficients();
  projectSolve();
  projectCorrectVelocities();
  projectPressureUpdate();
  ghostFaceField_ = ghostProjection_ && hasSolid_;
}

template <class Grid>
void Solver<Grid>::projectAssembleDivergence() {
  // ghosts incl. domain BCs (outflow zero-gradient) BEFORE the divergence -- matches CUDA
  // apply_velocity_bc before diverg_open, so div(u*) counts the outflow flux (else the rotational
  // pressure pumps the mis-counted outflow divergence and blows up the outflow-wall corner).
  if constexpr (Grid::collocated) {
    // Approximate (MAC) projection: average the cell velocities onto a face field, then project
    // THAT. Use the BC-aware ghost fill (periodic / cross-rank + domain BCs) so the averaged
    // inflow/outflow faces carry the right value -- at open boundaries the flux is counted
    // (closed walls are openness 0).
    for (int c = 0; c < 3; ++c)
      fillVelGhosts(c, 0);
    if (colocatedFaceForce()) {
      // Rung V8 (S8.1): the constraint's face field is the MOMENTUM-weighted map Pi_rho u*, the
      // adjoint partner of the predictor's pressure force (collocated_varrho.hpp; §4.3). No face
      // acceleration: every force already went through the implicit predictor.
      if (effVarRho())
        centerToFaceMassWeighted(uf_, vf_, wf_, CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u),
                                 CCConst(effRhoField()), e_, G);
      else
        centerToFace(uf_, vf_, wf_, CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), e_, G);
    } else if (faceInterp_ == 5 || faceInterp_ == 7)  // wall-aware flux map at solid (embed 5/7)
      centerToFaceWallAware(uf_, vf_, wf_, CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u),
                            CCConst(sdf_), CCConst(xcx_), CCConst(xcy_), CCConst(xcz_), true, e_,
                            G);
    else
      centerToFace(uf_, vf_, wf_, CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), e_, G);
    faceFieldValid_ = true;  // ISSUES sweep item 5
    if (ghostProjection_) {
      // Collocated ghost divergence: the SAME binary-openness + closure-delta pair as the
      // staggered path, applied to the 1/2-1/2 face-averaged field (the closures only ever read
      // faces whose two adjacent centers are fluid, so the masked solid-cell zeros never enter
      // except at EXPLICIT slivers — faithfully modelled in the a-priori study).
      if (gpNRows_ < 0)
        throw std::runtime_error("ghost projection: call set_solid after set_ghost_projection");
      if (porous_ || varRho_ || useChebyshev_)
        throw std::runtime_error(
            "ghost projection: porous/variable-rho/Chebyshev unsupported (v1)");
      divergOpen(CCConst(uf_), CCConst(vf_), CCConst(wf_), CCConst(oxb_), CCConst(oyb_),
                 CCConst(ozb_), div_, e_, G);
      gpDivergDelta(div_, CCConst(uf_), CCConst(vf_), CCConst(wf_), gpOv_, gpNRows_,
                    C3{nx_, ny_, nz_}, e_, G, distributed_);
    } else
      constraintDivergence(CCConst(uf_), CCConst(vf_), CCConst(wf_), div_);
  } else {
    for (int c = 0; c < 3; ++c)
      fillVelGhosts(c, 0);
    if (porous_) {            // volume-averaged continuity: div(open*eps*u*), constraint div(eps
                              // u)=-d(eps)/dt
      fillPorousEpsGhosts();  // BEFORE the divergence — one eps ghost policy for RHS,
                              // coefficients and residual (the deposit rewrites these ghosts
                              // every step)
      divergOpenEps(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), CCConst(ox_), CCConst(oy_),
                    CCConst(oz_), CCConst(epsField_), div_, e_, G);
    } else if (ghostProjection_) {
      // Directional ghost-cell divergence: binary-openness face differences (COUPLED faces)
      // plus the wall-anchored closures at ghost faces, row-rescaled — the SAME kernel pair
      // serves the RHS here and the diagnostic in maxOpenDivergence (diagnostic == residual).
      if (gpNRows_ < 0)
        throw std::runtime_error("ghost projection: call set_solid after set_ghost_projection");
      if (porous_ || varRho_ || useChebyshev_)
        throw std::runtime_error(
            "ghost projection: porous/variable-rho/Chebyshev unsupported (v1)");
      divergOpen(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), CCConst(oxb_), CCConst(oyb_),
                 CCConst(ozb_), div_, e_, G);
      gpDivergDelta(div_, CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), gpOv_, gpNRows_,
                    C3{nx_, ny_, nz_}, e_, G, distributed_);
    } else
      constraintDivergence(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), div_);
  }
  // MOVING GEOMETRY (rung 3): the wall's own volume flux. Inert without a moving instance.
  addWallFluxDivergence(div_);
  // WO-P01: the phase-change (and any prescribed) divergence source, so the deflated solve
  // delivers div(open u) = S instead of 0. Inert unless enable_phase_change /
  // set_divergence_source ran.
  pcApplyDivergenceSource(div_);
  // Porous continuity source: fold d(eps)/dt into the divergence so the Poisson solves for
  // div(eps u) = -d(eps)/dt (not 0). d(eps)/dt = (eps^{n+1}-eps^n)/dt from the deposited void
  // fraction; stored in depsdt_ (epsPrev_ is overwritten at step end, so the residual reuses
  // this).
  if (porous_) {
    CCExec space;
    C3 e = e_;  // local copy — a KOKKOS_LAMBDA capturing e_ would read this-> on the device
    CCField d = div_, dd = depsdt_, ep = epsField_, epp = epsPrev_;
    const double idt = 1.0 / dt_;
    const bool useDt = porousDepsDt_;
    using MD = MDRange3<CCExec>;
    Kokkos::parallel_for(
        "peclet::flow::deps_dt", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = (long)x + (long)y * e.x + (long)z * e.x * e.y;
          dd(i) = (ep(i) - epp(i)) * idt;
          if (useDt)
            d(i) += dd(i);  // off -> solve div(eps u)=0 (drop the noisy time-derivative source)
        });
  }
  // bridge -div(u*) (g=2 block) -> the MG rhs (g=1 block); keep div(u*) in div_ for the pressure
  // update
  copyInner(rhs1_, e1_, 1, CCConst(div_), e_, G);
  {
    CCExec space;
    CCField r = rhs1_;
    Kokkos::parallel_for(
        "negdiv", Kokkos::RangePolicy<CCExec>(space, 0, n1_),
        KOKKOS_LAMBDA(std::size_t i) { r(i) = -r(i); });
  }
  if (fluidOnlyMode_ == 2) {
    // Design B: solid rows carry no constraint -- mask their rhs (their operator rows are empty
    // in the filtered 7-point part; the star overlay never adds to them), so phi_s stays 0.
    if (useChebyshev_)
      throw std::runtime_error("set_fluid_only_constraint(2): Chebyshev unsupported (v1)");
    CCExec space;
    CCField r = rhs1_;
    CCConst sd = CCConst(sdf_);
    const C3 e1 = e1_, e2 = e_;
    Kokkos::parallel_for(
        "peclet::flow::star_mask_rhs", MDRange3<CCExec>(space, {0, 0, 0}, {nx_, ny_, nz_}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i2 = (long)(x + G) + (long)(y + G) * e2.x + (long)(z + G) * (long)e2.x * e2.y;
          if (sd(i2) < 0.0)
            r((long)(x + 1) + (long)(y + 1) * e1.x + (long)(z + 1) * (long)e1.x * e1.y) = 0.0;
        });
  }
}

template <class Grid>
void Solver<Grid>::projectBuildCoefficients() {
  if (varRho_ || porous_)
    presOpNonConst_ = true;
  else if (pressureOperatorStale())  // the first projection after both modes went off
    buildGeometricPressureOperator();
  // Variable density: rebuild the Poisson operator with the face coefficients
  // c_f = open_f * rho0/rho_f (rho0 = the scalar rho_, so uniform rho == rho_ reduces exactly to
  // the openness operator). The coefficient fields ride the openness rails: bridge rho to the g=1
  // block INCLUDING its ghost ring, form the coefficients on the inner cells, and hand them to
  // setOpenness, whose per-level ghost fill + boundary re-imposition + coarsening (rediscretized
  // averaging) treat them exactly like openness. Rebuilt every step (rho may be closure/transport
  // driven); Chebyshev bounds are invalidated (stale bounds under changing coefficients diverge
  // silently — PCG is the recommended/default driver here).
  // H-2a (doc/vof_projection_cost_design.md §8): on a single rank without an outflow face the
  // coefficients are built straight into the MG's level-0 fields (no staging copies); otherwise
  // into cx1_/cy1_/cz1_, which setOpenness copies, as before.
  const bool inPlace = !mg_.distributed() && !hasOutflow_;
  CCField cx = inPlace ? mg_.level0Coefficient(0) : cx1_;
  CCField cy = inPlace ? mg_.level0Coefficient(1) : cy1_;
  CCField cz = inPlace ? mg_.level0Coefficient(2) : cz1_;
  if (varRho_) {
    fillPropGhosts(rhoField_);
    copyBlockShifted(rho1_, e1_, CCConst(rhoField_), e_, G - 1);
    // Face mean of rho: ARITHMETIC by default (the hydrostatic-exactness + series-mobility
    // choice); the harmonic sibling is the opt-in WO-J knob and must be paired with the matching
    // correction in projectVelocities or the projection stops being exact (mac_pressure.hpp).
    if (rhoFaceHarmonic_)
      buildRhoCoeffHarm(cx, cy, cz, CCConst(ox1_), CCConst(oy1_), CCConst(oz1_), CCConst(rho1_),
                        rho_, e1_, 1);
    else
      buildRhoCoeff(cx, cy, cz, CCConst(ox1_), CCConst(oy1_), CCConst(oz1_), CCConst(rho1_), rho_,
                    e1_, 1);
    // WO-R2 item 1: buildRhoCoeff covers the LOW domain face of each axis (an inner index) but
    // not the HIGH one (a ghost index). Fill the high outflow planes here, and tell the MG to
    // carry the caller's coefficient at every Dirichlet domain face instead of re-imposing the
    // literal openness 1.0 (which used to overwrite `rho0/rho_f` with 1 on BOTH sides and made
    // the low-side outlet inconsistent with projectCorrectVar by the full density ratio).
    {
      CCField cc[3] = {cx, cy, cz};
      CCField oo[3] = {ox1_, oy1_, oz1_};
      for (int a = 0; a < 3; ++a)
        if (bc_[2 * a + 1] == 3 && touchesGlobalFace(2 * a + 1))
          buildRhoCoeffOutflowFace(cc[a], CCConst(oo[a]), CCConst(rho1_), rho_, e1_, 1, a,
                                   rhoFaceHarmonic_);
    }
    mg_.setBoundaryConditions(bc_);
    mg_.setOutflowCoefficient(hasOutflow_ && outflowOpCoeff_);
    mg_.setOpenness(CCConst(cx), CCConst(cy), CCConst(cz), u_.w[0], u_.w[1], u_.w[2]);
    mg_.setOutflowCoefficient(false);
    // The spectrum changed with the coefficients: re-estimated by the solve, warm-started from
    // the previous estimate's iterates when the bounds being dropped were valid (D3, §5.13).
    chebWarmOk_ = chebWarmOk_ || chebBoundsSet_;
    chebBoundsSet_ = false;
  }
  // Porous continuity: the Poisson operator is eps-weighted (c_f = open_f * eps_f), same rails as
  // the density coefficient above. Rebuilt every step (eps moves with the particles). With
  // implicit CFD-DEM drag the coefficient AND the correction carry the drag-relaxation w_f =
  // idt/(idt+beta_f) (idt = rho/dt) so the pressure correction is consistent with the drag-loaded
  // momentum diagonal A_P = idt+beta (SIMPLE/PISO-with-implicit-drag; stiff drag -> w_f->0 -> the
  // drag holds the velocity, stable). beta==0 reduces exactly to the plain eps-weighted operator.
  if (porous_) {
    // eps ghosts were filled by fillPorousEpsGhosts() before the divergence above — the SAME
    // ghost values must feed the coefficient bridge (face eps == 1 at open domain faces), or the
    // operator and the RHS disagree at the boundary rows.
    copyBlockShifted(eps1_, e1_, CCConst(epsField_), e_, G - 1);
    if (hasDrag_) {
      fillPropGhosts(dragBeta_);
      copyBlockShifted(beta1_, e1_, CCConst(dragBeta_), e_, G - 1);
    } else if (porousCons_) {
      Kokkos::deep_copy(beta1_, 0.0);  // conservative kernels read beta unconditionally when used
    }
    if (porousCons_) {
      // eps-CONSERVATIVE pair: c_f = open * (eps_f rho idt)/(eps_f rho idt + beta_f), matching
      // the eps-weighted momentum diagonal; the eps of the flux cancels the eps of the inertia
      // (see mac_pressure.hpp). Correction: projectCorrectPorousCons below.
      buildPorousCoeffCons(cx, cy, cz, CCConst(ox1_), CCConst(oy1_), CCConst(oz1_), CCConst(eps1_),
                           CCConst(beta1_), hasDrag_, rho_ / dt_, e1_, 1);
    } else if (hasDrag_) {
      buildPorousCoeffDrag(cx, cy, cz, CCConst(ox1_), CCConst(oy1_), CCConst(oz1_), CCConst(eps1_),
                           CCConst(beta1_), rho_ / dt_, e1_, 1);
    } else {
      buildPorousCoeff(cx, cy, cz, CCConst(ox1_), CCConst(oy1_), CCConst(oz1_), CCConst(eps1_), e1_,
                       1);
    }
    mg_.setBoundaryConditions(bc_);
    // SCALING_ISSUES #3: the widened porous builders above wrote the HIGH Dirichlet face plane
    // too, so the outlet row carries open_f*eps_f (and w_f) exactly like every inner face,
    // instead of the literal openness 1.0.
    mg_.setOutflowCoefficient(hasOutflow_ && outflowOpCoeff_);
    mg_.setOpenness(CCConst(cx), CCConst(cy), CCConst(cz), u_.w[0], u_.w[1], u_.w[2]);
    mg_.setOutflowCoefficient(false);
    chebWarmOk_ = chebWarmOk_ || chebBoundsSet_;  // a coefficient rebuild, as above (D3)
    chebBoundsSet_ = false;
  }
}

template <class Grid>
void Solver<Grid>::projectSolve() {
  // geometric multigrid solve of the cut-cell pressure Poisson A phi = -div(u*) (CUDA
  // mac_multigrid): MG-PCG by default, or the communication-light Chebyshev driver (bounds
  // estimated once, then reused). Warm start (CUDA pwarm_): keep the previous step's phi1_ as the
  // initial guess instead of zeroing.
  // E (doc/vof_projection_cost_design.md §5.3, set_pressure_initial_guess): the projected guess
  // on an eligible solve ('auto' / 'projected'); 'zero' (the default) is the cold path below.
  bool guess = false;
  if (pguessMode_ != 1) {
    const char* why = projectedGuessIneligible();
    if (why && pguessMode_ == 2)
      throw std::runtime_error(
          std::string("set_pressure_initial_guess('projected'): not eligible here: ") + why);
    guess = why == nullptr;
  }
  if (!guess) {
    pguessCount_ = 0;  // the history holds consecutive projected-guess solves only
    if (!pwarm_)
      Kokkos::deep_copy(CCExec(), phi1_, 0.0);
    // H-2c: on the cold path phi1_ is +0, and the single-rank PCG skips its A x0 (scoped to this
    // one solve, exception-safe).
    {
      struct ZeroGuessScope {
        CutcellMG& mg;
        ~ZeroGuessScope() { mg.setZeroInitialGuess(false); }
      } zeroGuessScope{mg_};
      mg_.setZeroInitialGuess(!pwarm_);
      lastPressureIters_ = solvePressureSystem(rhs1_, phi1_);
    }
  } else {
    // Buffers: phi1_ holds phi^n, phiPrev1_ phi^{n-1} (history 2); the solve writes into
    // phiPrev1_, then the handles swap (no copies). History 0 is the cold solve, bitwise.
    const int driver = useFcg_ ? 2 : 1;
    if (phiPrev1_.extent(0) != n1_) {
      phiPrev1_ = CCField("phiPrev1", n1_);
      pguessCount_ = 0;
    }
    if (driver != pguessDriver_)
      pguessCount_ = 0;  // a driver change
    pguessDriver_ = driver;
    const int hist = std::min(pguessCount_, pguessHistMax_);
    struct GuessScope {
      CutcellMG& mg;
      ~GuessScope() {
        mg.setZeroInitialGuess(false);
        mg.clearProjectedGuess();
      }
    } guessScope{mg_};
    if (hist == 0) {
      Kokkos::deep_copy(phiPrev1_, 0.0);
      mg_.setZeroInitialGuess(true);
    }
    mg_.setProjectedGuess(phi1_, hist);
    lastPressureIters_ = solvePressureSystem(rhs1_, phiPrev1_);
    std::swap(phi1_, phiPrev1_);
    pguessCount_ = std::min(pguessCount_ + 1, pguessHistMax_);
    if (mg_.lastSolveFailed() || lastPressureIters_ >= pcgMaxit_)
      pguessCount_ = 0;  // a failed or capped solve
  }
  // ISSUES sweep item 6: a solve that gave up on a non-finite recurrence scalar reports the
  // iteration CAP (see CutcellMG::solvePCG) and raises this flag, so `pressure_solve_failed()`
  // and the usual rule-3b "no capped solve" check both catch it. It used to print one line to
  // stdout, silently zero the correction and report 0 iterations.
  lastPressureFailed_ = mg_.lastSolveFailed();
  if (fluidOnlyMode_ == 2) {
    // Pin phi at solid-centered cells to 0 (their rows are unconstrained; the smoother must not
    // leave garbage there -- projectCorrect reads phi_s at fluid|solid faces and the
    // starCorrectFaces fix-up assumes the applied value was exactly 0).
    CCExec space;
    CCField ph = phi1_;
    CCConst sd = CCConst(sdf_);
    const C3 e1 = e1_, e2 = e_;
    Kokkos::parallel_for(
        "peclet::flow::star_pin_solid", MDRange3<CCExec>(space, {0, 0, 0}, {nx_, ny_, nz_}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i2 = (long)(x + G) + (long)(y + G) * e2.x + (long)(z + G) * (long)e2.x * e2.y;
          if (sd(i2) < 0.0)
            ph((long)(x + 1) + (long)(y + 1) * e1.x + (long)(z + 1) * (long)e1.x * e1.y) = 0.0;
        });
  }
  copyInner(phi_, e_, G, CCConst(phi1_), e1_, 1);  // bridge phi back g=1 -> g=2
  fillGhosts(phi_);
  if (hasOutflow_) {  // hold phi=0 at the outflow ghost so grad(phi) drives the outflow face
                      // (Dirichlet p=0)
    B3 e{e_.x, e_.y, e_.z};
    for (int a = 0; a < 3; ++a)
      for (int s = 0; s < 2; ++s)
        if (bc_[2 * a + s] == 3 && touchesGlobalFace(2 * a + s))
          bcZeroPressureGhost(phi_, e, G, a, s);
  }
}

template <class Grid>
void Solver<Grid>::noteChebyshevGrowthTrip(long iters) {
  ++chebGrowthTrips_;
  if (chebGrowthWarned_)
    return;
  chebGrowthWarned_ = true;
  int r = 0;
#ifdef PECLET_FLOW_MPI
  if (distributed_)
    MPI_Comm_rank(comm_, &r);
#endif
  if (r == 0)
    std::fprintf(stderr,
                 "peclet::flow notice: a Chebyshev pressure solve on cold spectral bounds saw its "
                 "residual grow (iteration %ld): lambda_max was underestimated; the bounds were "
                 "re-estimated with a bracketing margin and the solve redone. Further cases are "
                 "counted silently in diagnostics.num_pressure_chebyshev_growth_trips.\n",
                 iters);
}

template <class Grid>
long Solver<Grid>::solvePressureSystem(CCField rhs1, CCField x1) {
  long iters = 0;
  if (useChebyshev_) {
    // D3 (doc/vof_step_performance_design.md §5.13): after a coefficient rebuild the bounds are
    // re-estimated from the previous estimate's last v_max / v_min iterates with 5 + 5 power
    // iterations instead of 15 + 15 from the right-hand side. Guard: a solve on such bounds that
    // reaches the cap, or whose residual after 3 iterations exceeds r0, is redone from its
    // starting iterate on cold bounds (counted in chebColdRestarts_). Every other estimate --
    // the first, and the one after a structural change (a driver/density/porous setter, a
    // hierarchy rebuild) -- is the cold one, unchanged.
    using ES = typename CutcellMG::EigenStart;
    // The bounds ratchet ((b), chebLmaxFloor_): lambda_max never drops below a growth trip's
    // bracketed value. Bitwise inert while no trip has happened (floor 0).
    auto ratchet = [&]() {
      if (chebB_ < chebLmaxFloor_)
        chebB_ = chebLmaxFloor_;
    };
    bool warm = false;
    if (!chebBoundsSet_) {
      if (!chebWarmOk_)  // a structural invalidation (or the first estimate): no floor
        chebLmaxFloor_ = 0.0;
      warm = chebWarmOk_ && mg_.eigenWarmReady();
      mg_.estimateEigenvalues(CCConst(rhs1), chebA_, chebB_, warm ? 5 : 15, 2, 2, 12,
                              warm ? ES::Warm : ES::ColdKeep);
      if (warm && !mg_.eigenWarmReady()) {  // the warm estimate came out degenerate: cold one
        warm = false;
        mg_.estimateEigenvalues(CCConst(rhs1), chebA_, chebB_, 15, 2, 2, 12, ES::ColdKeep);
      }
      ratchet();
      chebBoundsSet_ = true;
    }
    // Under the pressure warm start the starting iterate is the previous phi: kept for a redo
    // (otherwise it is zero).
    auto keepStart = [&]() {
      if (pwarm_) {
        if (chebX0_.extent(0) != x1.extent(0))
          chebX0_ = CCField("chebX0", x1.extent(0));
        Kokkos::deep_copy(CCExec(), chebX0_, x1);
      }
    };
    auto restoreStart = [&]() {
      if (pwarm_)
        Kokkos::deep_copy(CCExec(), x1, chebX0_);
      else
        Kokkos::deep_copy(CCExec(), x1, 0.0);
    };
    // A solve on COLD-estimated bounds runs the growth guard (doc/mg_depth_policy_log.md
    // 2026-10-30): a residual above r0 at any iteration means lambda_max was underestimated
    // (the top lies above 0.95 lmin + 1.05 lmax); the bounds are re-estimated cold with the
    // bracketing margin and the solve is redone once from its starting iterate. Inert unless
    // it trips.
    auto coldSolve = [&]() {
      keepStart();
      long it = mg_.solveChebyshev(rhs1, x1, chebMaxit_, chebRtol_, 2, 2, 12, chebA_, chebB_, false,
                                   true);
      if (mg_.chebyshevGuardTripped()) {
        noteChebyshevGrowthTrip(it);
        mg_.estimateEigenvalues(CCConst(rhs1), chebA_, chebB_, 15, 2, 2, 12, ES::ColdKeep,
                                CutcellMG::kChebBracket);
        ratchet();
        chebLmaxFloor_ = chebB_;  // the bracketed bounds persist ((b))
        restoreStart();
        it += mg_.solveChebyshev(rhs1, x1, chebMaxit_, chebRtol_, 2, 2, 12, chebA_, chebB_);
      }
      return it;
    };
    if (!warm) {
      iters = coldSolve();
    } else {
      keepStart();
      iters = mg_.solveChebyshev(rhs1, x1, chebMaxit_, chebRtol_, 2, 2, 12, chebA_, chebB_, true);
      if (iters >= chebMaxit_ || mg_.chebyshevGuardTripped()) {
        ++chebColdRestarts_;
        mg_.estimateEigenvalues(CCConst(rhs1), chebA_, chebB_, 15, 2, 2, 12, ES::ColdKeep);
        ratchet();
        restoreStart();
        iters += coldSolve();
      }
    }
  } else if (ghostProjection_) {
    // Nonsymmetric ghost-projection operator (both grids — the phi matrix is identical):
    // BiCGStab, preconditioned by the symmetric binary-openness V-cycle (the hierarchy set up
    // in setSolid); the overlay delta enters the fine-level matvec only. Distributed, the
    // matvec stages the iterate on this solver's g=2 block (gpX2_) whose halo carries the
    // overlay's +/-2 reach.
#ifdef PECLET_FLOW_MPI
    if (distributed_)
      iters =
          mg_.solveBiCGStab(rhs1, x1, r_, gpRh_, pp_, Ap_, gpT_, z_, gpZ2_, pcgMaxit_, pcgRtol_, 2,
                            2, 12, gpOv_, gpNRows_, C3{nx_, ny_, nz_}, gpX2_, velDev_.get(), e_);
    else
#endif
      iters = mg_.solveBiCGStab(rhs1, x1, r_, gpRh_, pp_, Ap_, gpT_, z_, gpZ2_, pcgMaxit_, pcgRtol_,
                                2, 2, 12, gpOv_, gpNRows_, C3{nx_, ny_, nz_});
    // Pin the FREE variables of the binary-openness operator to their design value phi = 0:
    // solid-centered (sdfGp < 0) cells and fully-BC_ONLY overlay rows have a zero row AND zero
    // rhs, so the Krylov iteration leaves an arbitrary (V-cycle-prolongation, iteration-path,
    // and decomposition dependent) value there — invisible to the gp residual (the closures
    // never read those faces) but INJECTED into real near-wall fluid velocities by the plain
    // projectCorrect face gradient. The doc contract of ghost_projection.hpp is "decoupled
    // rows hold phi = 0"; enforce it (measured: without this, np=2 runs differ from the
    // reference by ~1e-2 relative u at sphere-surface faces while agreeing 1e-13 elsewhere).
    {
      CCExec space;
      CCField ph = x1;
      CCConst sg = CCConst(sdfGp_);
      auto idMap = gpIdMap_;
      auto ov = gpOv_;
      const C3 e1 = e1_, e2 = e_;
      const int lnx = nx_, lny = ny_;
      Kokkos::parallel_for(
          "peclet::flow::gp_pin_decoupled", MDRange3<CCExec>(space, {0, 0, 0}, {nx_, ny_, nz_}),
          KOKKOS_LAMBDA(int x, int y, int z) {
            const long i1 =
                (long)(x + 1) + (long)(y + 1) * e1.x + (long)(z + 1) * (long)e1.x * e1.y;
            const long i2 =
                (long)(x + G) + (long)(y + G) * e2.x + (long)(z + G) * (long)e2.x * e2.y;
            bool dec = sg(i2) < 0.0;
            if (!dec) {
              const int s = idMap((long)x + (long)y * lnx + (long)z * (long)lnx * lny);
              if (s >= 0 && ov.coupled(s) == 0)
                dec = true;
            }
            if (dec)
              ph(i1) = 0.0;
          });
    }
  } else if (useFcg_) {
    // Flexible CG (set_pressure_fcg): identical to the MG-PCG branch below but for the
    // Polak-Ribiere beta, which tolerates a V-cycle preconditioner that is not symmetric w.r.t.
    // the fine operator. Its one extra vector is allocated on first use, so an unselected FCG
    // costs nothing (not even memory).
    if (zp1_.extent(0) != n1_)
      zp1_ = CCField("zp1", n1_);
    iters = mg_.solveFCG(rhs1, x1, r_, pp_, z_, zp1_, Ap_, pcgMaxit_, pcgRtol_, 2, 2, 12,
                         fluidOnlyMode_ == 2 ? &starOv_ : nullptr, nStar_, C3{nx_, ny_, nz_});
    checkCgExit(rhs1, x1, iters, "flexible-CG", fluidOnlyMode_ == 2 ? &starOv_ : nullptr);
  } else {
    iters = mg_.solvePCG(rhs1, x1, r_, pp_, z_, Ap_, pcgMaxit_, pcgRtol_, 2, 2, 12,
                         fluidOnlyMode_ == 2 ? &starOv_ : nullptr, nStar_, C3{nx_, ny_, nz_});
    checkCgExit(rhs1, x1, iters, "MG-PCG", fluidOnlyMode_ == 2 ? &starOv_ : nullptr);
  }
  return iters;
}

template <class Grid>
void Solver<Grid>::checkCgExit(CCField rhs1, CCField x1, long iters, const char* which,
                               const StarOverlay* star) {
  // Q18 (a). Everything read here is global -- the iteration count, the breakdown flag and the
  // allreduced residual ratio -- so every rank takes the same decision and keeps the same count.
  // `star` is the overlay the driver's fine matvec carried (mode B's main solve only).
  noteCgContrast();
  const bool failed = mg_.lastSolveFailed();
  lastPressureTrueResidual_ =
      mg_.cgTrueResidual(rhs1, x1, r_, Ap_, star, star ? nStar_ : 0, C3{nx_, ny_, nz_});
  const bool capped = iters >= pcgMaxit_ || failed;
  const double limit = std::max(kCgGuardFactor, kCgGuardFloor / pcgRtol_);
  if (!capped && lastPressureTrueResidual_ <= limit)  // NaN-safe: a NaN ratio reports
    return;
  ++numPressureUnconvergedSolves_;
  if (numPressureUnconvergedSolves_ < cgGuardNextReport_)
    return;
  cgGuardNextReport_ *= 10;
  int r = 0;
#ifdef PECLET_FLOW_MPI
  if (distributed_)
    MPI_Comm_rank(comm_, &r);
#endif
  if (r == 0)
    std::fprintf(
        stderr,
        "peclet::flow: the %s pressure solve did not converge (%s; true residual "
        "max|b - A x| = %.3g x the stop tolerance rtol*r0, limit %.3g, rtol %.1e) -- the "
        "field it returned is not a projection. %ld such solve%s so far "
        "(diagnostics.num_pressure_unconverged_solves; next report at %ld). Chebyshev, the "
        "variable-density default, is healthy at high density contrast "
        "(set_pressure_chebyshev).\n",
        which,
        failed               ? "broke down"
        : iters >= pcgMaxit_ ? "capped"
                             : "stopped on its recurrence residual",
        lastPressureTrueResidual_, limit, pcgRtol_, numPressureUnconvergedSolves_,
        numPressureUnconvergedSolves_ == 1 ? "" : "s", cgGuardNextReport_);
}

template <class Grid>
void Solver<Grid>::noteCgContrast() {
  // Q18 (b): once per explicit set_pressure_pcg/_fcg selection, at its first solve under
  // variable density, name Chebyshev if the density contrast is in the regime where both CG
  // drivers fail: above ~1e3 under the trilinear V-cycle (set_pressure_vcycle_symmetric(False)).
  // The default SPD V-cycle (A3) keeps them healthy there, so it stays silent. One min/max
  // reduction, at most once per selection.
  if (!cgContrastPending_ || !varRho_ || rhoField_.extent(0) == 0 || mg_.symmetricVcycle())
    return;
  cgContrastPending_ = false;
  CCConst f = CCConst(rhoField_);
  const C3 e = e_;
  double ext[2] = {-1e300, -1e300};  // {max rho, max -rho}: two single reducers, no combined one
  for (int k = 0; k < 2; ++k) {
    const double sg = k == 0 ? 1.0 : -1.0;
    Kokkos::parallel_reduce(
        "peclet::flow::cg_rho_extrema",
        MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
        KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
          const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
          acc = Kokkos::fmax(acc, sg * f(i));
        },
        Kokkos::Max<double>(ext[k]));
  }
  double mx = ext[0], mn = -ext[1];
  int r = 0;
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g[2] = {-mn, mx}, o[2];
    MPI_Allreduce(g, o, 2, MPI_DOUBLE, MPI_MAX, comm_);
    mn = -o[0];
    mx = o[1];
    MPI_Comm_rank(comm_, &r);
  }
#endif
  if (r == 0 && mn > 0.0 && mx >= 1e3 * mn)
    std::fprintf(
        stderr,
        "peclet::flow: set_pressure_%s selected under variable density with "
        "rho_max/rho_min = %.3g and the trilinear V-cycle (set_pressure_vcycle_symmetric(False)). "
        "Both CG drivers fail above a density ratio of ~1e3 with that V-cycle (the "
        "preconditioner turns indefinite); Chebyshev, the variable-density "
        "default, is healthy there (set_pressure_chebyshev). Unconverged CG solves are "
        "reported and counted (diagnostics.num_pressure_unconverged_solves).\n",
        useFcg_ ? "fcg" : "pcg", mx / mn);
}

template <class Grid>
void Solver<Grid>::constraintDivergence(CCConst fx, CCConst fy, CCConst fz, CCField out) {
  divergOpen(fx, fy, fz, CCConst(ox_), CCConst(oy_), CCConst(oz_), out, e_, G);
}

template <class Grid>
void Solver<Grid>::projectCorrectVelocities() {
  if constexpr (Grid::collocated) {
    projectPhiWallGhosts();
    projectCorrectFaceField();
    projectCorrectFaceFieldOutflow();
    // The face field is now final for this step. Derive the OPEN-boundary view the next
    // predictor's advection and the divergence diagnostic read (buildOpenFaceField explains why
    // the outflow face cannot be the mass-balance closure there); a no-op without an outflow.
    buildOpenFaceField();
    projectCorrectCellField();
  } else {
    projectCorrectStaggered();
    projectCorrectStaggeredOutflow();
  }
  // the grad(phi) correction also touches solid faces; re-impose no-slip there so the decoupled
  // solid velocity cannot accumulate (matches the CUDA apply_mask/mask_k after correct_k ->
  // stability).
  for (int c = 0; c < 3; ++c)
    maskVelocity(c);
}

template <class Grid>
void Solver<Grid>::projectPhiWallGhosts() {
  // phi: zero-gradient (Neumann) at non-periodic walls so the cell-centered central-difference
  // correction carries no spurious normal acceleration through the wall (the periodic fill
  // wrapped the opposite boundary's phi). Outflow (Dirichlet p=0) is handled by hasOutflow_
  // above (phase 5b).
  if (hasBc_) {
    B3 e{e_.x, e_.y, e_.z};
    for (int a = 0; a < 3; ++a)
      for (int s = 0; s < 2; ++s) {
        const int t = bc_[2 * a + s];
        if (t != 0 && t != 3 && touchesGlobalFace(2 * a + s))
          bcNeumannGhost(phi_, e, G, a, s);
      }
  }
}

template <class Grid>
void Solver<Grid>::projectCorrectFaceField() {
  // Correct the face field (-> discretely divergence-free; transient this step) and the cell
  // field (central-difference cell gradient).
  // rung V8: per-face 1/rho_f on the gradient, matching the operator coefficient
  // c_f = o_f*rho0/rho_f — the SAME exact-adjoint face correction the staggered path uses.
  // Phase 2 C2 (doc/anisotropic_metric.md §3): the per-axis weight w_a multiplies the whole
  // existing correction, matching the w_a on the operator row of that axis.  1.0 isotropic.
  if (varRho_)
    projectCorrectVar(uf_, vf_, wf_, CCConst(phi_), CCConst(rhoField_), rho_, e_, G, u_.w[0],
                      u_.w[1], u_.w[2]);
  else {
    // A closed face is not in the pressure operator, and the phi of a cell with closed faces only
    // is whatever the solve left there: no correction, or momentum advection (which reads these
    // faces unweighted) takes that value for a velocity.
    const bool gp = ghostProjection_;
    projectCorrectOpen(uf_, CCConst(phi_), CCConst(gp ? oxb_ : ox_), 1, u_.w[0], e_, G);
    projectCorrectOpen(vf_, CCConst(phi_), CCConst(gp ? oyb_ : oy_), strideOf(1), u_.w[1], e_, G);
    projectCorrectOpen(wf_, CCConst(phi_), CCConst(gp ? ozb_ : oz_), strideOf(2), u_.w[2], e_, G);
  }
  if (fluidOnlyMode_ == 2)  // Design B: replace the solid side's phi=0 by phibar_s at
    starCorrectFaces(uf_, vf_, wf_, CCConst(phi_), starOv_, nStar_,  // fluid|solid faces
                     C3{nx_, ny_, nz_}, e_, G, e_, G, exactResidual_, u_.w[0], u_.w[1], u_.w[2]);
  // Complete the face field's ghosts, KEEPING each high-side boundary face: a plain fillGhosts
  // wraps the inlet plane onto the outlet, so bcCorrectOutflow below would correct the wrong
  // value (doc/uf_outlet_fix.md). Momentum never saw it (openFaceView), the scalars and the
  // backflow census did.
  fillFaceGhostsKeepBoundary(uf_, 0);
  fillFaceGhostsKeepBoundary(vf_, 1);
  fillFaceGhostsKeepBoundary(wf_, 2);
}

template <class Grid>
void Solver<Grid>::projectCorrectFaceFieldOutflow() {
  if (hasOutflow_) {  // correct the high-side outflow face on the face field so mass leaves
                      // (phi=0 there)
    B3 e{e_.x, e_.y, e_.z};
    CCField fa[3] = {uf_, vf_, wf_};
    const bool gp = ghostProjection_;  // the operator's openness, as in projectCorrectFaceField
    const CCField open[3] = {gp ? oxb_ : ox_, gp ? oyb_ : oy_, gp ? ozb_ : oz_};
    // WO-R2 item 1: same rule as the staggered path below — with the operator's outflow row
    // carrying rho0/rho_f (setOutflowCoefficient) the consistent correction carries it too.
    const bool var = varRho_ && !porous_ && outflowRhoCorr_;
    for (int a = 0; a < 3; ++a)
      if (bc_[2 * a + 1] == 3 && touchesGlobalFace(2 * a + 1)) {
        if (var)
          bcCorrectOutflowVar(fa[a], phi_, rhoField_, rho_, e, G, a, rhoFaceHarmonic_, u_.w[a]);
        else
          bcCorrectOutflow(fa[a], phi_, e, G, a, u_.w[a], open[a]);
      }
  }
}

template <class Grid>
void Solver<Grid>::projectCorrectCellField() {
  if (colocatedFaceForce()) {
    // Rung V8 (S8.5): the cell correction is the predictor's face-to-cell reconstruction applied
    // to the face corrections k(j) = w (rho0/rho_f)(phi(j) - phi(j-s)) — the transpose of the
    // constraint, so the pair stays adjoint (collocated_varrho.hpp). Replaces the whole
    // constant-density cell-correction chain below.
    CCField oax[3] = {ox_, oy_, oz_};
    for (int cc = 0; cc < 3; ++cc)
      correctCellFaceAverageVar(C[cc].u, CCConst(phi_), CCConst(varRho_ ? rhoField_ : C[cc].rscale),
                                CCConst(oax[cc]), varRho_, rho_, strideOf(cc), e_, G, u_.w[cc]);
  } else if (ghostProjection_ || faceInterp_ == 9) {
    // Ghost cell correction (also the gauge-exact scheme): the directional gpCenterGrad
    // gradient of phi — 2nd-order one-sided at cut cells, never reads a decoupled
    // (solid/pocket) phi. The same operator supplies the momentum's -grad(P^n) predictor
    // (buildRhs), so the pressure force the momentum feels and the correction stay one
    // operator family.
    for (int cc = 0; cc < 3; ++cc) {
      gpCenterGrad(tgp_, CCConst(phi_), CCConst(ghostProjection_ ? sdfGp_ : sdf_), cc, e_, G,
                   u_.w[cc]);
      subtractField(C[cc].u, CCConst(tgp_), e_, G);
    }
  } else if (faceInterp_ == 5) {  // embed 5: cell correction = the TRANSPOSE of the
    // wall-aware map, keeping (T, Tᵀ) an adjoint pair (transposeGradWallAware)
    CCField xcs[3] = {xcx_, xcy_, xcz_};
    CCField oax[3] = {ox_, oy_, oz_};
    for (int cc = 0; cc < 3; ++cc) {
      transposeGradWallAware(tgp_, CCConst(phi_), CCConst(sdf_), CCConst(oax[cc]), CCConst(xcs[cc]),
                             true, cc, e_, G, u_.w[cc]);
      subtractField(C[cc].u, CCConst(tgp_), e_, G);
    }
  } else if (faceInterp_ == 6 || faceInterp_ == 7) {  // embed: openness-WEIGHTED cell correction
    // (full open-face pressure force at cut cells) — Basilisk centered_grad
    projectCorrectCenterOpen(C[0].u, C[1].u, C[2].u, CCConst(phi_), CCConst(ox_), CCConst(oy_),
                             CCConst(oz_), e_, G, u_.w[0], u_.w[1], u_.w[2]);
  } else {
    projectCorrectCenter(C[0].u, C[1].u, C[2].u, CCConst(phi_), CCConst(ox_), CCConst(oy_),
                         CCConst(oz_), e_, G, u_.w[0], u_.w[1], u_.w[2]);
  }
}

template <class Grid>
void Solver<Grid>::projectCorrectStaggered() {
  if (porous_ && porousCons_)  // eps-conservative gradient rho*idt/(eps_f rho idt + beta_f),
                               // matching buildPorousCoeffCons (see mac_pressure.hpp)
    projectCorrectPorousCons(C[0].u, C[1].u, C[2].u, CCConst(phi_), CCConst(epsField_),
                             CCConst(dragBeta_), hasDrag_, rho_ / dt_, e_, G, u_.w[0], u_.w[1],
                             u_.w[2]);
  else if (porous_ &&
           hasDrag_)  // drag-relaxed gradient w_f=idt/(idt+beta_f), matching buildPorousCoeffDrag
    projectCorrectPorousDrag(C[0].u, C[1].u, C[2].u, CCConst(phi_), CCConst(dragBeta_), rho_ / dt_,
                             e_, G, u_.w[0], u_.w[1], u_.w[2]);
  else if (varRho_ && rhoFaceHarmonic_)  // the WO-J harmonic knob: coefficient AND correction
    projectCorrectVarHarm(C[0].u, C[1].u, C[2].u, CCConst(phi_), CCConst(rhoField_), rho_, e_, G,
                          u_.w[0], u_.w[1], u_.w[2]);
  else if (varRho_)  // per-face 1/rho on the gradient, matching the operator coefficient
    projectCorrectVar(C[0].u, C[1].u, C[2].u, CCConst(phi_), CCConst(rhoField_), rho_, e_, G,
                      u_.w[0], u_.w[1], u_.w[2]);
  else
    projectCorrect(C[0].u, C[1].u, C[2].u, CCConst(phi_), e_, G, u_.w[0], u_.w[1], u_.w[2]);
}

template <class Grid>
void Solver<Grid>::projectCorrectStaggeredOutflow() {
  if (hasOutflow_) {  // correct the high-side outflow normal face that projectCorrect misses
                      // (mass leaves)
    B3 e{e_.x, e_.y, e_.z};
    // WO-R item 4: with variable density every OTHER corrected face carries the mobility
    // factor rho0/rho_f (projectCorrectVar) and this one did not — a ratio-sized error on the
    // outflow face, invisible at constant density (rho_f == rho0) which is why the channel/BFS
    // validations never saw it. The porous branches keep the plain correction: their
    // coefficient is the drag/eps relaxation, not 1/rho, and a two-phase porous outlet is not
    // this rung. `!varRho_` is byte-identical.
    // `set_outflow_rho_correction(False)` drops the 1/rho_f
    // factor. DEFAULT ON since WO-R2 fixed the operator's outflow-face coefficient — see
    // setOutflowRhoCorrection for the before/after table and the mechanism.
    const bool var = varRho_ && !porous_ && outflowRhoCorr_;
    for (int a = 0; a < 3; ++a)
      if (bc_[2 * a + 1] == 3 && touchesGlobalFace(2 * a + 1)) {
        if (var)
          bcCorrectOutflowVar(C[a].u, phi_, rhoField_, rho_, e, G, a, rhoFaceHarmonic_, u_.w[a]);
        else
          bcCorrectOutflow(C[a].u, phi_, e, G, a, u_.w[a]);
      }
    outflowCorrValid_ = true;  // the outflow face now carries the mass that leaves
  }
}

template <class Grid>
void Solver<Grid>::projectPressureUpdate() {
  // Rotational incremental pressure (Timmermans), matching CUDA press_update_k: P += (rho/dt)*phi
  // - mu*div(u*). Classical non-incremental Chorin (!incremental_) skips the accumulation;
  // getPressure() derives p from phi.
  if (incremental_) {
    if (rotFilter_ && rotationalP_)
      for (int a = 0; a < 3; ++a)
        filterCellField(div_, a);  // S(div u*): see setRotationalFilter
    CCExec space;
    CCField P = P_, ph = phi_, d = div_;
    // Pressure under-relaxation (MFIX §10.1): accumulate only omega_p of the increment into the
    // physical pressure P (the velocity correction still uses the full phi to satisfy
    // continuity), so the next step's incremental predictor -grad(P^n) can't overshoot for a
    // stiff drag diagonal. omega_p=1 (default) is the current behaviour; <1 only stabilizes the
    // porous+drag path.
    const double ct = pressUnderRelax_ * rho_ / dt_, mu = rotationalP_ ? rotWeight_ * mu_ : 0.0;
    if (varProps_) {
      // Variable viscosity: the pointwise Timmermans term -mu(i)*div(u*) is inconsistent for
      // heterogeneous mu (see setVariableRotational). Default = constant coefficient chi*mu_min
      // (stable by domination, exact fallback to the uniform-mu scheme); "full" = pointwise
      // (mild contrast only); "off" = plain incremental.
      if (varRotMode_ == 1) {
        CCConst mf = CCConst(muField_);
        const double chi = varRotChi_;
        Kokkos::parallel_for(
            "press_var_full", Kokkos::RangePolicy<CCExec>(space, 0, n_),
            KOKKOS_LAMBDA(std::size_t i) { P(i) += ct * ph(i) - chi * mf(i) * d(i); });
      } else {
        const double muRot = (varRotMode_ == 2) ? 0.0 : varRotChi_ * minMuInner();
        Kokkos::parallel_for(
            "press_var_min", Kokkos::RangePolicy<CCExec>(space, 0, n_),
            KOKKOS_LAMBDA(std::size_t i) { P(i) += ct * ph(i) - muRot * d(i); });
      }
    } else if (rotWallW_ > 0.0 && rotationalP_) {
      // Frank's wall-banded blend (setRotationalWallWeight): at fluid cells with a solid
      // axis-neighbour (the rows whose one-sided gpCenterGrad makes the cell-centered
      // rotational update marginally unstable) use
      //   P += (rho/dt + w*mu/dx^2)*phi - (1-w)*mu*div(u*)
      // (dx = 1 in cell units): the (1-w) shrinks the destabilizing off-diagonal there and the
      // diagonal w*mu gain keeps those rows relaxing at dt -> infinity where rho/dt vanishes.
      // Bulk cells (w = 0) keep the full-speed rotational update. Outer-shell cells keep the
      // bulk formula (their P is ghost/overwritten).
      CCConst sd = CCConst(sdf_);
      const double w0 = rotWallW_, muF = rotWeight_ * mu_;
      C3 e = e_;
      Kokkos::parallel_for(
          "press_wallblend", Kokkos::RangePolicy<CCExec>(space, 0, n_),
          KOKKOS_LAMBDA(std::size_t i) {
            const long sy = e.x, sz = (long)e.x * e.y;
            const int x = (int)(i % e.x), y = (int)((i / e.x) % e.y), z = (int)(i / sz);
            double w = 0.0;
            if (x > 0 && y > 0 && z > 0 && x < e.x - 1 && y < e.y - 1 && z < e.z - 1 &&
                sd(i) >= 0.0 &&
                (sd(i - 1) < 0.0 || sd(i + 1) < 0.0 || sd(i - sy) < 0.0 || sd(i + sy) < 0.0 ||
                 sd(i - sz) < 0.0 || sd(i + sz) < 0.0))
              w = w0;
            P(i) += (ct + w * muF) * ph(i) - (1.0 - w) * muF * d(i);
          });
    } else {
      Kokkos::parallel_for(
          "press", Kokkos::RangePolicy<CCExec>(space, 0, n_),
          KOKKOS_LAMBDA(std::size_t i) { P(i) += ct * ph(i) - mu * d(i); });
    }
  }
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_PROJECT_HPP
