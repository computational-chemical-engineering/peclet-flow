/// @file
/// @brief flow — IbmSolver diagnostics: state getters, divergence probes, timers and the
/// outflow/backflow census.
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_DIAGNOSTICS_HPP
#define PECLET_FLOW_FLOW_IBM_DIAGNOSTICS_HPP

namespace peclet::flow {

template <class Grid>
typename Solver<Grid>::OutflowBackflow Solver<Grid>::outflowBackflow() {
  OutflowBackflow ob;
  if (!hasOutflow_)
    return ob;
  CCExec space;
  const C3 e = e_;
  const int dims[3] = {e.x, e.y, e.z};
  const long st[3] = {1, e.x, (long)e.x * e.y};
  // Phase 2 C2 (doc/anisotropic_metric.md §4.2, trap 10): `energyInflux` mixes three velocity
  // COMPONENTS, which on anisotropic cells carry three different velocity scales, so it cannot
  // be converted after the fact -- each component is taken to physical units inside the reduce
  // (k_a = velToPhys(a)) and the density with it.  `maxReverse` is scaled there too, i.e. before
  // the max over face planes whose axes have different velocity scales.  Phase 1 left this
  // diagnostic in index units and the Python binding converts nothing, so in cell units every
  // factor here is exactly 1.0 and the reported numbers do not move.
  const double rho = u_.rhoRef * rho_;
  for (int a = 0; a < 3; ++a)
    for (int s = 0; s < 2; ++s) {
      if (bc_[2 * a + s] != 3 || !touchesGlobalFace(2 * a + s))
        continue;
      const int b = (a + 1) % 3, c = (a + 2) % 3;
      const double ka = u_.velToPhys(a), kb = u_.velToPhys(b), kc = u_.velToPhys(c);
      const long sa = st[a], sb = st[b], sc = st[c];
      const int bf = (s == 0) ? G : (dims[a] - G);       // the boundary normal-velocity plane
      const int bic = (s == 0) ? G : (dims[a] - G - 1);  // the outlet-adjacent inner cell
      const double sgn = (s == 0) ? 1.0 : -1.0;          // u.n < 0 <-> sgn*u > 0
      CCConst un = Grid::collocated ? CCConst(a == 0 ? uf_ : a == 1 ? vf_ : wf_) : CCConst(C[a].u);
      CCConst ub = CCConst(C[b].u), uc = CCConst(C[c].u);
      using MD = MDRange2<CCExec>;
      double mx = 0.0, en = 0.0;
      long nrev = 0;
      Kokkos::parallel_reduce(
          "peclet::flow::backflow_census", MD(space, {G, G}, {dims[b] - G, dims[c] - G}),
          KOKKOS_LAMBDA(int p0, int p1, double& lmx, double& len, long& lnr) {
            const long base = (long)p0 * sb + (long)p1 * sc;
            const double back = sgn * un(base + (long)bf * sa);
            if (back > 0.0) {
              const long ic = base + (long)bic * sa;
              const double tb = kb * ub(ic), tc = kc * uc(ic);
              const double bp = ka * back;
              lmx = Kokkos::fmax(lmx, bp);
              len += rho * bp * 0.5 * (bp * bp + tb * tb + tc * tc);
              lnr += 1;
            }
          },
          Kokkos::Max<double>(mx), Kokkos::Sum<double>(en), Kokkos::Sum<long>(nrev));
      ob.maxReverse = std::max(ob.maxReverse, mx);
      ob.energyInflux += en;
      ob.reversed += nrev;
      ob.total += (long)(dims[b] - 2 * G) * (dims[c] - 2 * G);
    }
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double d[2] = {ob.energyInflux, 0.0}, dg[2];
    MPI_Allreduce(&ob.maxReverse, &d[1], 1, MPI_DOUBLE, MPI_MAX, comm_);
    MPI_Allreduce(&d[0], &dg[0], 1, MPI_DOUBLE, MPI_SUM, comm_);
    long l[2] = {ob.reversed, ob.total}, lg[2];
    MPI_Allreduce(l, lg, 2, MPI_LONG, MPI_SUM, comm_);
    ob.maxReverse = d[1];
    ob.energyInflux = dg[0];
    ob.reversed = lg[0];
    ob.total = lg[1];
  }
#endif
  ob.fraction = ob.total > 0 ? (double)ob.reversed / (double)ob.total : 0.0;
  return ob;
}

template <class Grid>
std::vector<double> Solver<Grid>::getVelocity(int c) {
  std::vector<double> out = gatherInner(C[c].u);
  const double k = u_.velToPhys(c);  // exactly 1.0 in cell units
  if (k != 1.0)
    for (double& x : out)
      x *= k;
  return out;
}

template <class Grid>
void Solver<Grid>::setVelocity(int c, const std::vector<double>& v) {
  pguessCount_ = 0;  // E: a state write (doc/vof_projection_cost_design.md §5.3)
  const double k = u_.velToInt(c);
  if (k != 1.0) {
    std::vector<double> vi(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      vi[i] = v[i] * k;
    scatterInner(C[c].u, vi);
  } else {
    scatterInner(C[c].u, v);
  }
  maskVelocity(c);
  seedFaceFieldFromCells();  // ISSUES sweep item 5 (collocated only; a no-op staggered)
}

template <class Grid>
std::vector<double> Solver<Grid>::getFaceVelocity(int c) {
  std::vector<double> out;
  if constexpr (Grid::collocated) {
    CCField fa[3] = {uf_, vf_, wf_};
    out = gatherInner(fa[c]);
  } else {
    out = gatherInner(C[c].u);
  }
  const double k = u_.velToPhys(c);  // exactly 1.0 in cell units
  if (k != 1.0)
    for (double& x : out)
      x *= k;
  return out;
}

template <class Grid>
std::vector<double> Solver<Grid>::getOpenness(int c) {
  CCField o[3] = {ox_, oy_, oz_};
  return gatherInner(o[c]);
}

template <class Grid>
std::vector<double> Solver<Grid>::getMomentumDiagonal(int c) {
  auto h = Kokkos::create_mirror_view(C[c].AC);
  Kokkos::deep_copy(h, C[c].AC);
  std::vector<double> out((std::size_t)nx_ * ny_ * nz_);
  for (int z = 0; z < nz_; ++z)
    for (int y = 0; y < ny_; ++y)
      for (int x = 0; x < nx_; ++x)
        out[(std::size_t)x + (std::size_t)y * nx_ + (std::size_t)z * (std::size_t)nx_ * ny_] =
            (double)h((long)(x + G) + (long)(y + G) * e_.x + (long)(z + G) * (long)e_.x * e_.y);
  return out;
}

template <class Grid>
std::vector<double> Solver<Grid>::getOpennessProj(int c) {
  const bool gp = ghostProjection_ && oxb_.extent(0) > 0;
  CCField o[3] = {gp ? oxb_ : ox_, gp ? oyb_ : oy_, gp ? ozb_ : oz_};
  return gatherInner(o[c]);
}

template <class Grid>
std::vector<double> Solver<Grid>::getPressure() {
  // Incremental scheme: P_ accumulates the physical pressure. Classical Chorin (!incremental_):
  // derive it on demand from the last projection potential, p = (rho/dt)*phi (CUDA
  // press_from_phi_k).
  std::vector<double> out = gatherInner(incremental_ ? P_ : phi_);
  // Internal pressure -> the caller's units; the Chorin branch first derives p' = (rho'/dt')*phi.
  const double ct = (incremental_ ? 1.0 : rho_ / dt_) * u_.pToPhys();
  if (ct != 1.0)
    for (double& x : out)
      x *= ct;
  return out;
}

template <class Grid>
double Solver<Grid>::maxOpenDivergenceProjected() {
  return maxOpenDivergenceProjectedInternal() * u_.divToPhys();
}

template <class Grid>
double Solver<Grid>::maxOpenDivergenceProjectedInternal() {
  if (!cutcellPressure_)
    return 0.0;
  if constexpr (Grid::collocated)
    return maxOpenDivergenceInternal();  // the collocated branch already measures the face
                                         // field
  // `doOutflow = false` keeps the mass-conserving outflow face the projection wrote -- that is the
  // whole point of this sibling, and distributed it is `fillVelGhostsTo` that has to defend the
  // plane against the halo's periodic wrap (SCALING_ISSUES #3/#8). Before that, this diagnostic
  // returned ~|U_inlet| under MPI on every bed, converged or not.
  for (int c = 0; c < 3; ++c)
    fillVelGhostsTo(C[c].u, c, 0, false);
  divergOpen(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), CCConst(ox_), CCConst(oy_),
             CCConst(oz_), div_, e_, G);
  addWallFluxDivergence(div_);
  double m = reduceMaxAbsInner(CCConst(div_));
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g = 0;
    MPI_Allreduce(&m, &g, 1, MPI_DOUBLE, MPI_MAX, comm_);
    return g;
  }
#endif
  return m;
}

template <class Grid>
double Solver<Grid>::maxOpenDivergence() {
  return maxOpenDivergenceInternal() * u_.divToPhys();
}

template <class Grid>
double Solver<Grid>::maxOpenDivergenceInternal() {
  if (!cutcellPressure_)
    return 0.0;
  if constexpr (Grid::collocated) {
    // Report the residual of the PROJECTED face field uf_ (made divergence-free by project(),
    // ghosts filled). Re-averaging the central-difference-corrected CELL field would instead show
    // the inherent O(h^2) approximate-projection cell divergence -- a property of the scheme, not
    // the solver residual. At an outflow, re-impose the zero-gradient face (matching the
    // staggered diagnostic, whose fillVelGhosts overwrites the mass-conserving outflow
    // correction): the operator zeroes the alpha-divergence, but the raw beta-divergence at the
    // open-boundary corner is otherwise spurious.
    // ...through `openFaceView`, the field `buildOpenFaceField` already prepared for exactly
    // this -- the advection reads the same one. This diagnostic used to apply the re-imposition
    // to `uf_` IN PLACE, which is live state between steps (the next predictor's advecting
    // velocity, and the flux the colour / scalar transport ride), so reading the diagnostic
    // would have changed the next step's answer for a caller who only asked to look.
    CCConst du = openFaceView(0), dv = openFaceView(1), dw = openFaceView(2);
    if (ghostProjection_ && gpNRows_ >= 0) {
      // Ghost mode: the closed point divergence of the projected face field (same kernel pair
      // as the RHS) — the mode's true residual.
      divergOpen(du, dv, dw, CCConst(oxb_), CCConst(oyb_), CCConst(ozb_), div_, e_, G);
      gpDivergDelta(div_, du, dv, dw, gpOv_, gpNRows_, C3{nx_, ny_, nz_}, e_, G, distributed_);
    } else
      divergOpen(du, dv, dw, CCConst(ox_), CCConst(oy_), CCConst(oz_), div_, e_, G);
  } else {
    for (int c = 0; c < 3; ++c)
      fillVelGhosts(c, 0);  // ghosts incl. outflow zero-gradient before the divergence
    if (ghostProjection_ && gpNRows_ >= 0) {
      // Ghost mode: the closed point divergence (same kernels as the RHS) IS the true residual
      // of the mode. (EXPLICIT sliver faces read the corrected stored value here vs u* in the
      // RHS — the only, and rare, departure from the exact identity.)
      divergOpen(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), CCConst(oxb_), CCConst(oyb_),
                 CCConst(ozb_), div_, e_, G);
      gpDivergDelta(div_, CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), gpOv_, gpNRows_,
                    C3{nx_, ny_, nz_}, e_, G, distributed_);
    } else
      divergOpen(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), CCConst(ox_), CCConst(oy_),
                 CCConst(oz_), div_, e_, G);
  }
  // The diagnostic must measure the residual of the constraint the projection actually
  // solved, so it carries the same wall-flux source (rung 3). Without this the moving case
  // would report a "divergence error" that is really the wall flux the solve balances.
  addWallFluxDivergence(div_);
  double m = reduceMaxAbsInner(CCConst(div_));
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g = 0;
    MPI_Allreduce(&m, &g, 1, MPI_DOUBLE, MPI_MAX, comm_);
    return g;
  }
#endif
  return m;
}

template <class Grid>
double Solver<Grid>::maxPorousResidual() {
  if (!porous_ || !cutcellPressure_)
    return 0.0;
  for (int c = 0; c < 3; ++c)
    fillVelGhosts(c, 0);
  fillPorousEpsGhosts();  // the SAME eps ghost policy the projection used (the coupling deposit
                          // rewrites the ghosts between project() and this diagnostic)
  divergOpenEps(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), CCConst(ox_), CCConst(oy_),
                CCConst(oz_), CCConst(epsField_), div_, e_, G);
  {  // add back the SAME d(eps)/dt source the projection used (depsdt_ from the last project())
    CCExec space;
    C3 e = e_;  // local copy — capturing e_ in the KOKKOS_LAMBDA would read this-> on the device
    CCField d = div_, dd = depsdt_;
    const bool useDt = porousDepsDt_;
    using MD = MDRange3<CCExec>;
    Kokkos::parallel_for(
        "peclet::flow::porous_resid", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = (long)x + (long)y * e.x + (long)z * e.x * e.y;
          if (useDt)
            d(i) += dd(i);  // residual of the SAME constraint the projection solved
        });
  }
  double m = reduceMaxAbsInner(CCConst(div_));
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g = 0;
    MPI_Allreduce(&m, &g, 1, MPI_DOUBLE, MPI_MAX, comm_);
    return g;
  }
#endif
  return m;
}

template <class Grid>
long Solver<Grid>::lastPressureIterations() const {
  return lastPressureIters_;
}

template <class Grid>
std::vector<std::array<int, 3>> Solver<Grid>::pressureMgLevelRatios() const {
  std::vector<std::array<int, 3>> out;
  for (const C3& r : mg_.levelRatios())
    out.push_back({r.x, r.y, r.z});
  return out;
}

template <class Grid>
bool Solver<Grid>::pressureSolveFailed() const {
  return lastPressureFailed_;
}

template <class Grid>
typename Solver<Grid>::MarchState Solver<Grid>::marchState() {
  using peclet::core::solver::AndersonRole;
  // doc/steady_acceleration.md §5.3: each refusal has its own message. Phase change is tested
  // before VoF because enable_phase_change turns VoF on itself, so in the note's order its own
  // message could never be reached; drag precedes the cell forces for the same reason (it
  // registers force_*).
  auto refuse = [](const std::string& why) {
    throw std::runtime_error("steady acceleration (march_to_steady / anderson_accelerator): " +
                             why + "; pass accelerate=False");
  };
  if constexpr (Grid::collocated) {
    if (!(ghostProjection_ && faceInterp_ == 0))
      refuse(
          "the collocated scheme is not the fluid-only 'ghost' projection -- for this scheme the "
          "fixed point is not unique / the march is unstable (select "
          "set_collocated_scheme('ghost') before the geometry)");
  }
  if (pcEnabled_)
    refuse("phase change (enable_phase_change) has no steady fixed point");
  if (vofEnabled_ || vofMomEnabled_ || vofBlocks_)
    refuse("VoF (enable_vof / enable_vof_momentum / VoF blocks) is time-accurate, not steady");
  if (!scalars_.empty())
    refuse("a transported scalar (add_scalar) is not in the march state");
  if (porous_)
    refuse("the porous (volume-averaged) continuity is not supported");
  bool propClosure = false;
  for (const auto& cl : closures_)
    propClosure = propClosure || cl.outName == "rho" || cl.outName == "mu";
  if (varRho_ || varProps_ || propClosure || hasField("rho") || hasField("mu"))
    refuse("variable density or viscosity (a property closure or a rho/mu field) is not supported");
  if (hasDrag_)
    refuse("a drag_beta field (implicit drag, CFD-DEM) is not supported");
  // Static cell force fields are allowed: buildRhsForced reads them as a constant RHS beside the
  // uniform f_, so the map keeps its fixed-point structure, and step() fills their ghosts after
  // every writer and before every consumer (fillCellForceGhosts), so they are valid at the first
  // step of a march too. A closure that rewrites one every step makes the force a function of
  // the state, which is not this map: refused by name.
  for (const auto& cl : closures_)
    if (cl.outName == "force_x" || cl.outName == "force_y" || cl.outName == "force_z")
      refuse("a closure (set_property_model / set_property_table) writes the cell force field '" +
             cl.outName + "' every step, so the force is not static");
  if (hasMotion_)
    refuse("moving scene instances have no steady fixed point");
  if (superficialAxis_ >= 0)
    refuse("set_superficial_velocity is not supported");
  if (pwarm_)
    refuse("the pressure warm start (set_pressure_warmstart(True)) diverges on the steady march");
  if (balancedForceActive())
    refuse("the balanced-force projection is not supported");

  MarchState ms;
  for (int c = 0; c < 3; ++c) {
    ms.fields.push_back(C[c].u);
    ms.roles.push_back(AndersonRole::Velocity);
  }
  ms.fields.push_back(P_);
  ms.roles.push_back(AndersonRole::Carried);
  if constexpr (Grid::collocated) {
    // §3.1 row 3, decided from the CONFIGURATION, not from faceFieldValid_.
    if (advectsMomentum() && ufAdvect_)
      for (CCField f : {uf_, vf_, wf_}) {
        ms.fields.push_back(f);
        ms.roles.push_back(AndersonRole::Carried);
      }
  }
  ms.e = e_;
  ms.G = G;
  ms.signature = {dt_,
                  rho_,
                  mu_,
                  f_[0],
                  f_[1],
                  f_[2],
                  advectsMomentum() ? 1.0 : 0.0,
                  static_cast<double>(advScheme_),
                  implicitFou_ ? 1.0 : 0.0};
  if (hasCellForce_) {
    // The force fields are part of the map but not of the signature's scalars: fingerprint their
    // inner cells (WO-F1). Each cell contributes a splitmix64 mix of its bit pattern and its
    // (component, index) slot; the wrapping sum is order-independent, so the value does not depend
    // on the reduction schedule or, under MPI, on the rank order. Outside step(): one blocking
    // reduction per component and accelerator call.
    std::uint64_t fp = 0;
    const C3 e = e_;
    for (int c = 0; c < 3; ++c) {
      CCConst f = CCConst(cellForce_[c]);
      const std::uint64_t salt = 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(c + 1);
      std::uint64_t part = 0;
      Kokkos::parallel_reduce(
          "peclet::flow::cell_force_fingerprint",
          MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
          KOKKOS_LAMBDA(int x, int y, int z, std::uint64_t& acc) {
            const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
            std::uint64_t h = Kokkos::bit_cast<std::uint64_t>(f(i)) ^
                              (salt + 0xBF58476D1CE4E5B9ull * static_cast<std::uint64_t>(i));
            h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;  // splitmix64 finalizer
            h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
            acc += h ^ (h >> 31);
          },
          Kokkos::Sum<std::uint64_t>(part));
      fp += part;
    }
#ifdef PECLET_FLOW_MPI
    if (distributed_) {
      std::uint64_t g = 0;
      MPI_Allreduce(&fp, &g, 1, MPI_UINT64_T, MPI_SUM, comm_);
      fp = g;
    }
#endif
    ms.forceFingerprint = fp;
  }
#ifdef PECLET_FLOW_MPI
  ms.comm = comm_;
  ms.distributed = distributed_;
#endif
  return ms;
}

template <class Grid>
double Solver<Grid>::lastStepSeconds() const {
  return tStep_;
}

template <class Grid>
double Solver<Grid>::lastPredictorSeconds() const {
  return tPredictor_;
}

template <class Grid>
double Solver<Grid>::lastMomentumSeconds() const {
  return tMomentum_;
}

template <class Grid>
double Solver<Grid>::lastProjectionSeconds() const {
  return tProjection_;
}

template <class Grid>
double Solver<Grid>::lastPressureAllreduceSeconds() const {
  return mg_.allreduceSeconds();
}

template <class Grid>
long Solver<Grid>::lastPressureAllreduceCount() const {
  return mg_.allreduceCount();
}

template <class Grid>
std::array<std::vector<double>, 4> Solver<Grid>::steadyResidual(const std::vector<double>& u,
                                                                const std::vector<double>& v,
                                                                const std::vector<double>& w,
                                                                const std::vector<double>& p) {
  // Scope: the configurations whose steady equations are exactly "the predictor's residual at
  // u^n = u, plus the projection's divergence" with the RHS kernels buildRhs / buildRhsForced.
  // Everything else is refused by name rather than answered with a residual of other equations.
  const auto refuse = [](const char* why) {
    throw std::runtime_error(std::string("diagnostics.steady_residual: ") + why);
  };
  if constexpr (Grid::collocated)
    refuse("the staggered Solver only (SolverColocated is not supported)");
  if (!cutcellPressure_)
    refuse(
        "needs the cut-cell pressure operator: call set_solid(...) or set_pressure_geometry(...)");
  if (advectsMomentum())
    refuse("Stokes only: call set_advection(False)");
  if (vofEnabled_ || vofMomEnabled_ || csfActive() || sharpActive_)
    refuse("single phase only (VoF is not supported)");
  if (varProps_ || varRho_ || effVarRho())
    refuse("constant density and viscosity only");
  if (porous_ || hasDrag_)
    refuse("porous continuity and implicit drag are not supported");
  if (hasBc_)
    refuse("a periodic box only (domain boundary conditions are not supported)");
  if (ghostProjection_ || fluidOnlyMode_ != 0)
    refuse("the plain cut-cell projection only (ghost projection / fluid-only constraint)");
  if (!incremental_)
    refuse("the incremental pressure scheme only");
  if (hasMovingInstance())
    refuse("static geometry only");
  if (pcEnabled_ || pcHasUser_)
    refuse("no phase change or divergence source");
  if (superficialAxis_ >= 0)
    refuse("not with set_superficial_velocity");
  const std::size_t ni = (std::size_t)nx_ * ny_ * nz_;
  if (u.size() != ni || v.size() != ni || w.size() != ni || p.size() != ni)
    refuse("each field must be an (nx, ny, nz) array of this rank's block");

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

  // z -> the live fields, with the step's own ghost fills, and u^n = u.
  const std::vector<double>* in[3] = {&u, &v, &w};
  for (int c = 0; c < 3; ++c) {
    scatterInner(C[c].u, *in[c]);
    fillVelGhostsTo(C[c].u, c, 0);
    Kokkos::deep_copy(old_[c], C[c].u);
  }
  scatterInner(P_, p);
  stepPressureGhosts();
  fillCellForceGhosts();
  stepPredictorRhs();  // b = rs (rho/dt u + f + f_cell - grad P) - inhom

  // r_u = A u - b on the unpinned faces (the momentum solve's own residual, sign flipped to
  // K z - b); r_c = the projection's divergence.
  std::array<std::vector<double>, 4> out;
  CCField r(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steadyResidual"), n_);
  for (int c = 0; c < 3; ++c) {
    residualVarPin(r, CCConst(C[c].u), CCConst(C[c].b), FPC(C[c].AC), FPC(C[c].AW), FPC(C[c].AE),
                   FPC(C[c].AS), FPC(C[c].AN), FPC(C[c].AB), FPC(C[c].AT), CCConst(C[c].mask), e_,
                   G);
    out[c] = gatherInner(r);
    for (double& x : out[c])
      x = 0.0 - x;  // 0.0 - x: a pinned row stays +0.0
  }
  constraintDivergence(CCConst(C[0].u), CCConst(C[1].u), CCConst(C[2].u), r);
  out[3] = gatherInner(r);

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

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_DIAGNOSTICS_HPP
