/// @file
/// @brief flow — IbmSolver steady operator: the residual r(z) = K z - b of the steady discrete
/// equations (diagnostics.steady_residual), its device form on the live fields, and the read-only
/// view bundle that peclet.flow.SteadyStokes builds its region solve on.
///
/// OWNERSHIP: A7-owned (study A7, route C, Amendment T). This file is carved out of the vof
/// keep-out glob `src/flow_ibm*.hpp` by vof's agreement of 2026-12-13; changes go through the A7
/// work orders. The steady equations themselves are the step's (its own kernels, nothing
/// re-implemented), so a change to the step's operator is not an A7 change.
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_STEADY_HPP
#define PECLET_FLOW_FLOW_IBM_STEADY_HPP

namespace peclet::flow {

// The device residual fields of steadyResidualLive: n_ each, on the G = 2 velocity block. Only the
// inner region is written (ghosts untouched). The caller allocates them.
template <class Grid>
struct Solver<Grid>::SteadyResidualOut {
  CCField mom[3];  // r_u, r_v, r_w: momentum rows on the faces (0 on a pinned face)
  CCField con;     // r_c: the projection's divergence on the cells
};

// Read-only views of what K is made of, for a solve outside the Solver (SteadyStokes). The views
// alias the Solver's own storage (no copy), so they see every later change to it, and redistribute
// reallocates that storage: take a fresh bundle after any change of geometry, properties, dt or
// partition. The scalars are copies taken at the call.
template <class Grid>
struct Solver<Grid>::SteadyAccess {
  struct Momentum {
    FPC AC, AW, AE, AS, AN, AB, AT;  // the implicit predictor's 7-point stencil (incl. rho/dt)
    CCConst rscale;                  // its row scaling (Robust-Scaled D_rescale at cut faces)
    CCConst mask;                    // the pin mask: > 0.5 = pinned (solid) face
  } mom[3];
  CCConst ox, oy, oz;                    // face openness (the projection's B = divergOpen weights)
  CCConst sdf;                           // the sampled SDF on the cells
  double rho = 0.0, mu = 0.0, dt = 0.0;  // INTERNAL (index-unit) values
  UnitScales units;                      // the metric (hp, w) and the reference scales
  std::array<int, 3> cells{};            // this rank's inner block (nx, ny, nz)
  std::array<int, 3> globalCells{};      // the global inner grid (== cells single-rank)
  std::array<int, 3> origin{};           // global index of this rank's first inner cell
  C3 e{0, 0, 0};                         // padded block extents (inner + 2 ghost)
  int ghost = G;                         // ghost width of the velocity block
#ifdef PECLET_FLOW_MPI
  std::shared_ptr<const peclet::core::decomp::BlockDecomposer<3>> decomposition;  // null: 1 rank
  MPI_Comm comm = MPI_COMM_NULL;
#endif
};

template <class Grid>
void Solver<Grid>::steadyRequireScope(const char* who) const {
  // Scope: the configurations whose steady equations are exactly "the predictor's residual at
  // u^n = u, plus the projection's divergence" with the RHS kernels buildRhs / buildRhsForced.
  // Everything else is refused by name rather than answered with a residual of other equations.
  // One row per refusal, in the order they are tested; the first that holds is named. Rows that
  // share a message refuse the same feature in its different forms.
  const char* const vof = "single phase only (VoF is not supported)";
  const char* const props = "constant density and viscosity only";
  const char* const porous = "porous continuity and implicit drag are not supported";
  const char* const plain =
      "the plain cut-cell projection only (ghost projection / fluid-only constraint)";
  const char* const source = "no phase change or divergence source";
  const struct {
    bool refused;
    const char* why;
  } rows[] = {
      {Grid::collocated, "the staggered Solver only (SolverColocated is not supported)"},
      {!cutcellPressure_,
       "needs the cut-cell pressure operator: call set_solid(...) or set_pressure_geometry(...)"},
      {advectsMomentum(), "Stokes only: call set_advection(False)"},
      {vofEnabled_, vof},
      {vofMomEnabled_, vof},
      {csfActive(), vof},
      {sharpActive_, vof},
      {varProps_, props},
      {varRho_, props},
      {effVarRho(), props},
      {porous_, porous},
      {hasDrag_, porous},
      {hasBc_, "a periodic box only (domain boundary conditions are not supported)"},
      {ghostProjection_, plain},
      {fluidOnlyMode_ != 0, plain},
      {!incremental_, "the incremental pressure scheme only"},
      {hasMovingInstance(), "static geometry only"},
      {pcEnabled_, source},
      {pcHasUser_, source},
      {superficialAxis_ >= 0, "not with set_superficial_velocity"},
  };
  for (const auto& row : rows)
    if (row.refused)
      throw std::runtime_error(std::string(who) + ": " + row.why);
}

template <class Grid>
std::array<std::vector<double>, 4> Solver<Grid>::steadyResidual(const std::vector<double>& u,
                                                                const std::vector<double>& v,
                                                                const std::vector<double>& w,
                                                                const std::vector<double>& p) {
  steadyRequireScope("diagnostics.steady_residual");
  const std::size_t ni = (std::size_t)nx_ * ny_ * nz_;
  for (const std::vector<double>* f : {&u, &v, &w, &p})
    if (f->size() != ni)
      throw std::runtime_error(
          "diagnostics.steady_residual: each field must be an (nx, ny, nz) array of this rank's "
          "block");

  // A set_rho/set_mu/set_dt since the momentum operator was built: fold it in exactly as the
  // head of the next step() would (identical operator, so the next step is unchanged).
  stepStencils();

  // Stash every field this evaluation writes; restored bitwise below.
  const auto stash = [](CCField f) {
    CCField s(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steadyResidualStash"), f.extent(0));
    Kokkos::deep_copy(s, f);
    return s;
  };
  CCField su[3], sn[3], sb[3], sf[3];
  for (int c = 0; c < 3; ++c) {
    su[c] = stash(C[c].u);
    sn[c] = stash(old_[c]);
    sb[c] = stash(C[c].b);
    if (hasCellForce_)
      sf[c] = stash(cellForce_[c]);
  }
  CCField sp = stash(P_);
  const bool haveAdv = haveAdvRhs_;

  // z -> the live fields; the residual itself is steadyResidualLive's.
  const std::vector<double>* in[3] = {&u, &v, &w};
  SteadyResidualOut r;
  for (int c = 0; c < 3; ++c) {
    scatterInner(C[c].u, *in[c]);
    r.mom[c] = CCField(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steadyResidual"), n_);
  }
  scatterInner(P_, p);
  r.con = CCField(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steadyResidual"), n_);
  steadyResidualLive(r);
  std::array<std::vector<double>, 4> out;
  for (int c = 0; c < 3; ++c)
    out[c] = gatherInner(r.mom[c]);
  out[3] = gatherInner(r.con);

  for (int c = 0; c < 3; ++c) {
    Kokkos::deep_copy(C[c].u, su[c]);
    Kokkos::deep_copy(old_[c], sn[c]);
    Kokkos::deep_copy(C[c].b, sb[c]);
    if (hasCellForce_)
      Kokkos::deep_copy(cellForce_[c], sf[c]);
  }
  Kokkos::deep_copy(P_, sp);
  haveAdvRhs_ = haveAdv;
  return out;
}

template <class Grid>
void Solver<Grid>::steadyResidualLive(const SteadyResidualOut& out) {
  steadyRequireScope("steadyResidualLive");
  if (dtDirty_)
    throw std::runtime_error(
        "steadyResidualLive: the momentum operator is stale (set_rho/set_mu/set_dt since it was "
        "built); call steadyResidual or step() first");
  for (const CCField& f : {out.mom[0], out.mom[1], out.mom[2], out.con})
    if (f.extent(0) != n_)
      throw std::runtime_error("steadyResidualLive: each output field must have n_ entries");

  // The step's own ghost fills, and u^n = u.
  for (int c = 0; c < 3; ++c) {
    fillVelGhostsTo(C[c].u, c, 0);
    Kokkos::deep_copy(old_[c], C[c].u);
  }
  stepPressureGhosts();
  fillCellForceGhosts();
  stepPredictorRhs();  // b = rs (rho/dt u + f + f_cell - grad P) - inhom

  // r_u = -(b - A u) = A u - b on the unpinned faces (the momentum solve's own residual, sign
  // flipped to K z - b); r_c = the projection's divergence.
  const C3 e = e_;
  for (int c = 0; c < 3; ++c) {
    CCField r = out.mom[c];
    residualVarPin(r, CCConst(C[c].u), CCConst(C[c].b), FPC(C[c].AC), FPC(C[c].AW), FPC(C[c].AE),
                   FPC(C[c].AS), FPC(C[c].AN), FPC(C[c].AB), FPC(C[c].AT), CCConst(C[c].mask), e_,
                   G);
    ccFor3(
        "peclet::flow::steady_negate", C3{G, G, G}, C3{e.x - G, e.y - G, e.z - G},
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = (long)x + (long)y * e.x + (long)z * e.x * e.y;
          r(i) = 0.0 - r(i);  // 0.0 - x: a pinned row stays +0.0
        });
  }
  constraintDivergence(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), out.con);
}

template <class Grid>
typename Solver<Grid>::SteadyAccess Solver<Grid>::steadyAccess() const {
  SteadyAccess a;
  for (int c = 0; c < 3; ++c) {
    const Comp& k = C[c];
    typename SteadyAccess::Momentum& m = a.mom[c];
    m.AC = FPC(k.AC);
    m.AW = FPC(k.AW);
    m.AE = FPC(k.AE);
    m.AS = FPC(k.AS);
    m.AN = FPC(k.AN);
    m.AB = FPC(k.AB);
    m.AT = FPC(k.AT);
    m.rscale = CCConst(k.rscale);
    m.mask = CCConst(k.mask);
  }
  a.ox = CCConst(ox_);
  a.oy = CCConst(oy_);
  a.oz = CCConst(oz_);
  a.sdf = CCConst(sdf_);
  a.rho = rho_;
  a.mu = mu_;
  a.dt = dt_;
  a.units = u_;
  a.cells = {nx_, ny_, nz_};
  a.globalCells = globalResolution();
  a.origin = blockOrigin();
  a.e = e_;
#ifdef PECLET_FLOW_MPI
  a.decomposition = dec_;
  a.comm = comm_;
#endif
  return a;
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_STEADY_HPP
