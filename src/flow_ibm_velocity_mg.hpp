/// @file
/// @brief flow — IbmSolver velocity multigrid: the coarse-level option (setVelocityMgCoarse) and
/// what it refuses, the table of levels, and the momentum solve of one component on each of the
/// three operators (periodic, domain walls, solid between domain walls).
///
/// The hierarchy itself is VelocityMG (mac_velocity_mg.hpp); the design of the option is
/// doc/velocity_mg_sw_design.md.
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_VELOCITY_MG_HPP
#define PECLET_FLOW_FLOW_IBM_VELOCITY_MG_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::setVelocityMgCoarse(bool cutCell, int maxLevels, bool keepMask, bool recombine) {
  if ((cutCell || recombine) && maxLevels != 0 && maxLevels < 2)
    throw std::invalid_argument(
        "set_velocity_mg_coarse: max_levels must be 0 (chosen from the time step) or at least 2");
  vmgCutCell_ = cutCell;
  vmgRecombine_ = recombine;
  vmgMaxLevels_ = maxLevels;
  vmgKeepMask_ = keepMask;
  vmgDecided_ = false;  // the next step() builds the hierarchy at the depth this needs
}

template <class Grid>
std::string Solver<Grid>::velocityMgCoarseRefusal() const {
  if (Grid::collocated)
    return "SolverColocated";
  if (hasBc_)
    if (const std::string reason = velocityMgCoarseRefusalBc(); !reason.empty())
      return reason;
  // One row per refusal, in the order they are tested; the first that holds is named.
  struct Refusal {
    bool holds;
    const char* what;
  };
  const Refusal refusals[] = {
      {u_.aniso && !vmgCutCell_, "unequal cell sizes with the staircase; 'cut_cell' does"},
      // with a solid and domain BCs the first-order part is always implicit
      {implicitAdv(),
       "implicit advection (set_implicit_advection): around a sphere at a cell Reynolds number of "
       "10 the momentum solve does not reach its tolerance in 20 cycles"},
      {varProps_, "a variable viscosity"},
      {varRho_, "a variable density"},
      {hasDrag_, "implicit drag (enable_drag)"},
      {porous_, "the porous continuity (set_porous_continuity)"},
      {wallSlip_, "a wall slip length"},
      {vmgCheb_, "the Chebyshev smoother (set_velocity_mg_smoother)"}};
  for (const Refusal& r : refusals)
    if (r.holds)
      return r.what;
  return "";
}

// The domain faces that the option does not support, or "".
template <class Grid>
std::string Solver<Grid>::velocityMgCoarseRefusalBc() const {
  if (!vmgCutCell_)
    return "domain boundary conditions (set_domain_bc) with the staircase; 'cut_cell' does";
  if (!hasSolid_)
    return "domain boundary conditions (set_domain_bc) without a solid";
  for (int a = 0; a < 3; ++a)
    if (bc_[2 * a] == 3)
      return "an outflow on the low side of an axis: the momentum solve of this release does not "
             "reach its tolerance there, with any coarse operator. Put the outflow on the high "
             "side";
  return "";
}

// The smallest number of levels >= 2 whose coarsest one is dominated by the time term: mu w_a /
// cfac_a^2 <= rho/dt on every axis, with the axes coarsened as the hierarchy does it on stretched
// cells (doc/velocity_mg_sw_design.md §3.5). A function of the time step and the metric alone; the
// grid may allow fewer.
template <class Grid>
int Solver<Grid>::velocityMgLevelsFromDiffusion() const {
  const double idiag = rho_ / dt_;
  const bool all[3] = {true, true, true};
  double cfac[3] = {1.0, 1.0, 1.0}, largest = 0.0;
  int n = 1;
  do {
    const double H[3] = {u_.hp[0] * cfac[0], u_.hp[1] * cfac[1], u_.hp[2] * cfac[2]};
    const C3 ratio = CutcellMG::mgChooseRatio(H, all, u_.aniso, aspectTheta_);
    cfac[0] *= ratio.x;
    cfac[1] *= ratio.y;
    cfac[2] *= ratio.z;
    largest = 0.0;
    for (int a = 0; a < 3; ++a)
      largest = std::max(largest, mu_ * u_.w[a] / (cfac[a] * cfac[a]));
    ++n;
  } while (largest > idiag && n < 32);
  return n;
}

// The table of levels the present settings ask for. With setVelocityMgCoarse: the first levels of
// the full table, their number from the time step; three or fewer -> the table of the release (its
// last level may keep 2 or 3 points).
template <class Grid>
typename Solver<Grid>::VelocityMgTable Solver<Grid>::velocityMgTable() const {
  constexpr int kFullTable = 32;  // more than a grid of int size can be halved
  const VelocityMG::CoarsestSize release{2, 1}, full{4, 2};
  if (!velocityMgCoarseOption())
    return {vmgLevels_, 0, release};
  const int wanted = velocityMgLevelsFromDiffusion();
  if (wanted <= 3)
    return {3, 0, release};
  return {kFullTable, vmgMaxLevels_ > 0 ? std::min(vmgMaxLevels_, wanted) : wanted, full};
}

template <class Grid>
void Solver<Grid>::initVelocityMg() {
  // Nothing here needs the solid: the hierarchy is a property of the grid, the metric and the
  // boundary conditions. It lived under set_solid only because that was the one caller, which is
  // why enabling the velocity MG on a configuration WITHOUT an immersed solid used to build no
  // levels and segfault on the first solve (pre-existing; fixed 2026-09-15).
  if (!useVelocityMg_)
    return;
  const VelocityMgTable table = velocityMgTable();
  vmgDeep_ = table.active > 0;
  // Velocity-MG hierarchy: IBM (staircase/upwind), domain-BC (const-coeff) or mixed (staircase +
  // folds) mode. Kept across a geometry rebuild (a moving body rebuilds every step); built anew for
  // another block or decomposition (vmgBuiltLevels_ = 0) or another depth.
  if (vmgBuiltLevels_ != table.depth || vmgBuiltMinPoints_ != table.coarsest.points)
    buildVelocityMg(table);
  vmg_.setActiveLevels(table.active);
  if ((!hasBc_ || hasSolid_) &&
      vmgTheta_.extent(0) != n_) {  // the staircase (IBM / mixed) paths classify by volume fraction
    vmgTheta_ = CCField("vmgTheta", n_);
    vmgClean_ = CCField("vmgClean", n_);
  }
}

template <class Grid>
void Solver<Grid>::buildVelocityMg(const VelocityMgTable& table) {
  // The per-axis metric BEFORE the hierarchy is built (doc/anisotropic_metric.md trap 5):
  // every level's b_a^L = mu' * w_a / cfac_a^2, and C3's aspect-ratio level rule reads it too.
  vmg_.setMetric(u_.w, u_.hp);
#ifdef PECLET_FLOW_MPI
  // Distributed: level 0 on the solver's own decomposition (the g=2 velocity block), coarse
  // levels coarsened in place with the even-block gate (no telescoping here yet -- measured
  // first, see docs/SCALING_ISSUES.md issue 5).
  if (distributed_)
    vmg_.initMpi(*dec_, table.depth, comm_, /*inPlace=*/true, table.coarsest);
  else
#endif
    vmg_.init(nx_, ny_, nz_, table.depth, table.coarsest);
  if (hasBc_)
    vmg_.setBC(bc_);
  vmgBuiltLevels_ = table.depth;
  vmgBuiltMinPoints_ = table.coarsest.points;
}

// CUT-CELL coarse op of component c: level 0 exactly as with the staircase (same pin, same mask).
template <class Grid>
void Solver<Grid>::setCutCellCoarse(int c) {
  const Off3 off = Grid::offset(c);
  if (vmgKeepMask_)
    ibmCleanFluidMask(vmgClean_, CCConst(sdf_), e_, off);
  else
    thresholdMask(vmgClean_, CCConst(C[c].mask), 0.5);  // 1 - pin: the cut points take part
  if (vmg_.coarseDistanceStale(c))
    vmg_.setCoarseDistance(c, CCConst(sdf_), off);
  vmg_.setCutCell(c, CCConst(C[c].mask), CCConst(vmgClean_), mu_, rho_ / dt_);
  vmg_.recombineCycles(vmgRecombine_);
}

// Level 0's fields of the staircase for component c: the fluid fraction, which classifies the
// coarse cells, and the clean-fluid mask, which keeps the cut cells out of the transfers.
template <class Grid>
void Solver<Grid>::classifyStaircase(int c) {
  const Off3 off = Grid::offset(c);  // staggered: -1/2 on the own axis; collocated: 0
  ibmVolfrac(vmgTheta_, CCConst(sdf_), e_, off, u_.aniso, u_.hp[0], u_.hp[1], u_.hp[2], u_.w[0],
             u_.w[1], u_.w[2]);
  ibmCleanFluidMask(vmgClean_, CCConst(sdf_), e_, off);
}

// Coarse op of component c with an immersed solid and domain BCs: staircase Helmholtz (+ FOU from
// the restricted advecting velocity when the fine stencil carries implicit advection) + domain-face
// folds.
template <class Grid>
void Solver<Grid>::setStaircaseCoarseBc(int c) {
  classifyStaircase(c);
  vmg_.setStaircaseBc(c, CCConst(vmgTheta_), CCConst(C[c].mask), CCConst(vmgClean_), mu_,
                      rho_ / dt_, 0.5, /*upwind=*/implicitAdv(), rho_);
}

template <class Grid>
void Solver<Grid>::solveVelocityMg(int c) {
  vmg_.lendIdleArrays({r_, z_, pp_, Ap_});  // scratch of one pressure solve, written before read
  lastMomentumSweeps_ += vmg_.solve(CCConst(C[c].b), C[c].u, vmgVcycles_, 2, 2, 8, velTol_,
                                    vmgComm(), velocityResidualTolerance());
  vmg_.lendIdleArrays({});
  lastMomentumResid_ = std::max(lastMomentumResid_, vmg_.lastResidualRatio());
  momentumStall_ = vmg_.lastStallResidual();
  momentumCapped_ = vmg_.lastSolveCapped();
  momentumStallRatio_ = vmg_.lastResidualRatio();
  vmgLevelsUsed_[c] = vmg_.activeLevels();
}

// MIXED: immersed solid + domain BCs (the packed bed with an inlet/outlet). Fine = the sharp
// cut-cell stencil, solid pin, clean-fluid exclude + held-face exclude; coarse = staircase
// Helmholtz + domain-face folds (VelocityMG::setStaircaseBc), or the cut-cell rows. The BC hook
// re-imposes the level-0 velocity BC after every ghost fill, exactly as the RB-GS path's
// fillVelGhosts(c,1).
template <class Grid>
void Solver<Grid>::smoothMixedVelocityMg(int c) {
  vmg_.setFineStencil(FPC(C[c].AC), FPC(C[c].AW), FPC(C[c].AE), FPC(C[c].AS), FPC(C[c].AN),
                      FPC(C[c].AB), FPC(C[c].AT));
  if (vmgCutCell_ && vmgDeep_)
    setCutCellCoarse(c);
  else
    setStaircaseCoarseBc(c);
  // fold=0: level 0 is the UNFOLDED cut-cell stencil, so its wall ghosts are reflections
  // (exactly the bcStencilPath RB-GS convention); the folded coarse levels hold theirs at 0.
  fillVelGhosts(c, 0);
  vmg_.setBcApplyL0([this, c](CCField x) { applyVelocityBcCompTo(x, c, 0, true); });
  solveVelocityMg(c);
  maskVelocity(c);
}

// Domain BCs without a solid: const-coeff aniso op + no-slip/inflow/outflow boundary fold on every
// level (CUDA setDiffusionConstAllLevels + setDiffusionBoundaryFold).
template <class Grid>
void Solver<Grid>::smoothWallsVelocityMg(int c) {
  vmg_.setDomainBcOp(c, mu_, rho_ / dt_);  // per component (the fold is component-dependent)
  fillVelGhosts(
      c, 1);  // set the level-0 boundary ghosts (wall fold=0, inflow value, outflow zero-grad)
  // Re-impose the velocity BC on the vel-MG's level-0 iterate each colour/residual (the
  // const-coeff smoother updates the held Dirichlet faces) -> the vel-MG converges to the RB-GS
  // fixed point (not the ~2% drift CUDA's vmg leaves at the boundary corners).
  // (the hook applies the BC only: VelocityMG::fill owns the periodic wrap / halo exchange)
  vmg_.setBcApplyL0([this, c](CCField x) { applyVelocityBcCompTo(x, c, 1, true); });
  solveVelocityMg(c);
}

// Periodic, with or without a solid: fine = the sharp cut-cell stencil; the coarse op depends on
// the regime.
template <class Grid>
void Solver<Grid>::smoothIbmVelocityMg(int c) {
  vmg_.setFineStencil(FPC(C[c].AC), FPC(C[c].AW), FPC(C[c].AE), FPC(C[c].AS), FPC(C[c].AN),
                      FPC(C[c].AB), FPC(C[c].AT));
  if (implicitFou_ && advectsMomentum()) {
    // UPWIND-CONVECTIVE coarse op (advection-dominated): aniso const-coeff diffusion + dt*FOU
    // from the restricted advecting velocity (restrictAdvVelocities ran once in step()). No pin
    // / no exclude mask.
    vmg_.buildUpwindCoarse(c, mu_, rho_ / dt_, rho_);
  } else if (vmgCutCell_ && vmgDeep_) {
    setCutCellCoarse(c);
  } else {
    // STAIRCASE coarse op (diffusion-only): theta classification + clean-fluid exclude (exact
    // == RB-GS).
    classifyStaircase(c);
    vmg_.setStaircase(CCConst(vmgTheta_), CCConst(C[c].mask), CCConst(vmgClean_), mu_, rho_ / dt_,
                      0.5);
    vmg_.recombineCycles(vmgRecombine_ && vmgDeep_);
  }
  addCoarseDrag(c);
  solveVelocityMg(c);
  maskVelocity(c);  // re-impose no-slip at solid (the masked solve leaves them at the pin value)
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_VELOCITY_MG_HPP
