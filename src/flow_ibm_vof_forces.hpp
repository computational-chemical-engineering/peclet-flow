/// @file
/// @brief flow — IbmSolver Volume-of-Fluid, surface-tension forces: the CSF RHS (cell, cell-interp,
/// blocks), the curvature cascade, surface tension and the capillary time step.
///
/// Out-of-line member definitions of peclet::flow::Solver, one part of the VoF domain header
/// flow_ibm_vof.hpp (declarations, docstrings and the class state live in flow_ibm.hpp), which
/// includes this file at its bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_VOF_FORCES_HPP
#define PECLET_FLOW_FLOW_IBM_VOF_FORCES_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::addCsfRhs(int c, CCField dst, bool rowScaled, bool faceRange) {
  CCExec space;
  C3 e = e_;
  CCField bb = dst;
  const int hi = faceRange ? 1 : 0;
  CCConst rs = CCConst(C[c].rscale), cv = CCConst(cField_), kp = CCConst(kappaField_),
          kb = CCConst(kappaBranch_);
  const long strd = strideOf(c);
  // Phase 3 (V3.1): the CSF carries the PRESSURE-GRADIENT WEIGHT of this component's axis,
  // `w_a = 1/h_a'^2` — the same symbol Phase 2 puts on `-(P(i) - P(i - s_a))`. Exactly 1.0 on
  // every isotropic run, so `x / 1.0 == x` keeps this kernel bit-identical.
  const double sig = sigmaCsf_, h = 1.0 / u_.w[c];
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "csf_rhs", MD(space, {G, G, G}, {e.x - G + hi, e.y - G + hi, e.z - G + hi}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const double dC = cv(i) - cv(i - strd);
        if (dC == 0.0)
          return;  // no interface across this face -> no force, and no orphan either
        double kf = 0.0;
        vof::csfFaceCurvature(kp(i - strd), kb(i - strd), kp(i), kb(i), kf);
        if (rowScaled)
          bb(i) += rs(i) * vof::csfFaceForce(sig, kf, dC, h);
        else
          bb(i) += vof::csfFaceForce(sig, kf, dC, h);
      });
}

template <class Grid>
void Solver<Grid>::addCsfRhsCellInterp(int c, CCField dst, bool rowScaled, bool faceRange) {
  CCExec space;
  C3 e = e_;
  CCField bb = dst;
  const int hi = faceRange ? 1 : 0;
  CCConst rs = CCConst(C[c].rscale), cv = CCConst(cField_), kp = CCConst(kappaField_),
          kb = CCConst(kappaBranch_);
  const long strd = strideOf(c);
  const double sig = sigmaCsf_, h = 1.0 / u_.w[c];  // the ablation takes the same weight (V3.1)
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "csf_rhs_cellinterp", MD(space, {G, G, G}, {e.x - G + hi, e.y - G + hi, e.z - G + hi}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        double f[2] = {0.0, 0.0};
        for (int q = 0; q < 2; ++q) {  // q = 0 -> cell i-s_c, q = 1 -> cell i
          const long j = i - (1 - q) * strd;
          if (!vof::csfKappaDefined(kb(j)))
            continue;
          f[q] = sig * kp(j) * 0.5 * (cv(j + strd) - cv(j - strd)) / h;
        }
        if (rowScaled)
          bb(i) += rs(i) * 0.5 * (f[0] + f[1]);
        else
          bb(i) += 0.5 * (f[0] + f[1]);
      });
}

template <class Grid>
void Solver<Grid>::addCsfRhsBlocks(int c) {
  CCExec space;
  C3 e = e_;
  CCField bb = C[c].b;
  CCConst rs = CCConst(C[c].rscale), fb = CCConst(csfBlkF_[c]);
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_for(
      "csf_rhs_blocks", MD(space, {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        bb(i) += rs(i) * fb(i);
      });
}

template <class Grid>
typename Solver<Grid>::CsfDiagnostics Solver<Grid>::csfDiagnostics() {
  if (!vofEnabled_ || !kappaField_.extent(0))
    throw std::runtime_error(
        "csf_diagnostics: needs VoF + a curvature field (call set_surface_tension and step, or "
        "compute_vof_curvature)");
  CsfDiagnostics d;
  C3 e = e_;
  CCConst cv = CCConst(cField_), kp = CCConst(kappaField_), kb = CCConst(kappaBranch_);
  const double sig = sigmaCsf_, eps = csfInterfaceEps_;
  using MD = MDRange3<CCExec>;
  for (int c = 0; c < 3; ++c) {
    const double h = 1.0 / u_.w[c];  // the V3.1 per-axis gradient weight of this component
    const long strd = strideOf(c);
    double mx = 0.0;
    long orph = 0, forced = 0;
    Kokkos::parallel_reduce(
        "csf_diag", MD(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
        KOKKOS_LAMBDA(int x, int y, int z, double& m, long& o, long& f) {
          const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
          const double dC = cv(i) - cv(i - strd);
          if (dC == 0.0)
            return;
          double kf = 0.0;
          const bool ok = vof::csfFaceCurvature(kp(i - strd), kb(i - strd), kp(i), kb(i), kf);
          if (ok)
            ++f;
          else if (Kokkos::fabs(dC) > eps)
            ++o;
          m = Kokkos::fmax(m, Kokkos::fabs(vof::csfFaceForce(sig, kf, dC, h)));
        },
        Kokkos::Max<double>(mx), orph, forced);
    d.maxForce[c] = mx;
    d.orphanFaces[c] = orph;
    d.forcedFaces[c] = forced;
  }
  return d;
}

template <class Grid>
void Solver<Grid>::computeVofCurvature() {
  if (!vofEnabled_)
    throw std::runtime_error(
        "compute_vof_curvature: VoF is not enabled (call enable_vof / set_vof first)");
  refuseDynamicAngleOnDomainWall("compute_vof_curvature");
  if (!kappaField_.extent(0)) {
    kappaField_ = addField("kappa");
    kappaBranch_ = addField("kappa_branch");
  }
  bridgeColourToVof();
  // The cascade's purity test must agree with the one the colour field was ADVECTED under. Set
  // here, at the point of use, rather than at enable_vof: `set_vof_wisp_eps` and
  // `enable_phase_change` both move `wispEps` afterwards, and a stale copy degrades the height
  // function silently (see `vof::VofCurvature::pureEps` for the mechanism and the measurement).
  vofCurv_.pureEps = vofAdv_.wispEps;
  vofCurvStats_ = vofCurv_.compute(vofAdv_.colour());
  copyInner(kappaField_, e_, G, CCConst(vofCurv_.kappa()), e3_, kVofG);
  copyInner(kappaBranch_, e_, G, CCConst(vofCurv_.branch()), e3_, kVofG);
  // kappa is face-interpolated by the V4 surface-tension force exactly as the properties are, so
  // it gets the same rank-aware ghost policy they do (WO-G / WO-I).
  fillPropGhosts(kappaField_);
  fillPropGhosts(kappaBranch_);
}

template <class Grid>
vof::VofCurvature::Stats Solver<Grid>::vofCurvatureStats() const {
  return vofCurvStats_;
}

template <class Grid>
std::vector<double> Solver<Grid>::getVofCurvature() {
  if (!kappaField_.extent(0))
    throw std::runtime_error("vof_curvature: call compute_vof_curvature() first");
  std::vector<double> out = gatherInner(kappaField_);
  const double k = u_.curvToPhys();
  if (k != 1.0)
    for (double& x : out)
      x *= k;
  return out;
}

template <class Grid>
std::vector<double> Solver<Grid>::getVofCurvatureBranch() {
  if (!kappaBranch_.extent(0))
    throw std::runtime_error("vof_curvature_branch: call compute_vof_curvature() first");
  return gatherInner(kappaBranch_);
}

template <class Grid>
void Solver<Grid>::setVofCurvatureWeightWidth(double d) {
  vofCurv_.weightWidth = d;
}

template <class Grid>
double Solver<Grid>::vofCurvatureWeightWidth() const {
  return vofCurv_.weightWidth;
}

template <class Grid>
void Solver<Grid>::setVofCurvatureMixedHeightFit(bool on) {
  vofCurv_.useMixedHeightFit = on;
}

template <class Grid>
bool Solver<Grid>::vofCurvatureMixedHeightFit() const {
  return vofCurv_.useMixedHeightFit;
}

template <class Grid>
void Solver<Grid>::setSurfaceTension(double sigma) {
  if (!(sigma >= 0.0))
    throw std::runtime_error("set_surface_tension: sigma must be >= 0");
  if (sigma > 0.0) {
    enableVof();
    if (!kappaField_.extent(0)) {
      kappaField_ = addField("kappa");
      kappaBranch_ = addField("kappa_branch");
    }
    // Wisp guard on the curvature's interfacial predicate. NOT optional once the curvature feeds
    // a force: Weymouth-Yue leaves round-off colour residue (measured down to -3e-35) in every
    // cell its sweeps touch, those cells satisfy `0 < C < 1`, and the cascade returns |kappa| up
    // to 1e8 for them off a zero-area PLIC polygon. A face between one of them and a real
    // interfacial cell then carries a force eight orders too large. See
    // `vof::VofCurvature::interfaceEps` for the measurement; the V3 default (0) is unchanged for
    // anyone calling `compute_vof_curvature()` without surface tension.
    vofCurv_.interfaceEps = csfInterfaceEps_;
  }
  // sigma is PHYSICAL (force per unit length); internally sigma*tRef^2/(rhoRef*hRef^3), which is
  // what makes p' = sigma'*kappa' hold with kappa' = kappa*hRef.
  sigmaPhys_ = sigma;
  sigmaCsf_ = sigma * u_.sigmaToInt();
  registerBalancedForceState();  // V8 (collocated CSF) turns the balanced-force projection on
}

template <class Grid>
double Solver<Grid>::surfaceTension() const {
  return sigmaPhys_;
}

template <class Grid>
void Solver<Grid>::setVofInterfaceEps(double eps) {
  csfInterfaceEps_ = eps;
  if (sigmaCsf_ > 0.0)
    vofCurv_.interfaceEps = eps;
}

template <class Grid>
double Solver<Grid>::vofInterfaceEps() const {
  return csfInterfaceEps_;
}

template <class Grid>
void Solver<Grid>::setVofBlockKappaClip(bool enabled, double kappaMaxPhys) {
  double km = 0.0;  // off
  if (enabled) {
    if (kappaMaxPhys < 0.0)
      km = -1.0;  // the default 1/Delta_min, evaluated against the cascade's own metric
    else if (kappaMaxPhys > 0.0)
      km = kappaMaxPhys * u_.lenToPhys();  // kappa' = kappa * hRef (index units)
    else
      throw std::runtime_error(
          "set_vof_block_kappa_clip: kappa_max must be > 0 (or None for 1/Delta_min)");
  }
  vofBlockKappaMax_ = km;  // the single-field cascade (vofCurv_) never clips (§11)
  if (vofBlocks_)
    vofBlocks_->setKappaMax(km);
}

template <class Grid>
void Solver<Grid>::setCsfMode(int m) {
  csfMode_ = m;
}

template <class Grid>
int Solver<Grid>::csfMode() const {
  return csfMode_;
}

template <class Grid>
bool Solver<Grid>::vofBlockCsf() const {
  return static_cast<bool>(vofBlocks_) && vofBlocks_->csfEnabled;
}

template <class Grid>
bool Solver<Grid>::csfActive() const {
  return vofEnabled_ && sigmaCsf_ > 0.0 && (kappaField_.extent(0) != 0 || vofBlockCsf());
}

template <class Grid>
void Solver<Grid>::setVofKappaFrozen(bool on) {
  kappaFrozen_ = on;
}

template <class Grid>
bool Solver<Grid>::vofKappaFrozen() const {
  return kappaFrozen_;
}

template <class Grid>
void Solver<Grid>::setVofKappaConstant(double kappa) {
  enableVof();
  if (!kappaField_.extent(0)) {
    kappaField_ = addField("kappa");
    kappaBranch_ = addField("kappa_branch");
  }
  Kokkos::deep_copy(kappaField_, kappa / u_.curvToPhys());
  Kokkos::deep_copy(kappaBranch_, (double)vof::kCurvHf);
  kappaFrozen_ = true;
}

template <class Grid>
double Solver<Grid>::capillaryDt() {
  return capillaryDtInternal() * u_.timeToPhys();
}

template <class Grid>
double Solver<Grid>::capillaryDtInternal() {
  if (!(sigmaCsf_ > 0.0))
    return std::numeric_limits<double>::infinity();
  // Phase 3 (V3.2): the SMALLEST spacing sets the shortest resolvable capillary wave. `hpMin`
  // is exactly 1.0 on every isotropic run, so the number is unchanged.
  double hpMin = u_.hp[0];
  for (int a = 1; a < 3; ++a)
    hpMin = hpMin < u_.hp[a] ? hpMin : u_.hp[a];
  // vof_overlap_design §5.6: while two block markers overlap, the part of A's surface inside B
  // is an interface with rho_min on BOTH sides, so its Brackbill bound uses 2 rho_min.
  if (vofOverlap_.active && vofBlockCsf()) {
    double lo = 0.0, hi = 0.0;
    phaseDensityRange(lo, hi);
    return vof::capillaryDt(2.0 * lo, vofEnabled_ ? hpMin : 1.0, sigmaCsf_);
  }
  return vof::capillaryDt(phaseDensitySum(), vofEnabled_ ? hpMin : 1.0, sigmaCsf_);
}

template <class Grid>
void Solver<Grid>::setCapillaryCfl(double f) {
  capillaryCfl_ = f;
}

template <class Grid>
double Solver<Grid>::capillaryCfl() const {
  return capillaryCfl_;
}

template <class Grid>
void Solver<Grid>::updateVofCurvature() {
  if (!csfActive())
    return;
  if (vofBlockCsf())
    computeVofBlockCsf();  // rung W2: per-block cascade + the CSF face force, scattered SUM
  else if (!kappaFrozen_)
    computeVofCurvature();
  const double cap = capillaryCfl_ * capillaryDtInternal();
  if (!(dt_ <= cap))
    throw std::runtime_error(capillaryThrowMessage(cap));
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_VOF_FORCES_HPP
