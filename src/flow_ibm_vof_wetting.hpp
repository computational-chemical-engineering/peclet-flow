/// @file
/// @brief flow — IbmSolver Volume-of-Fluid, contact angle: static, field, dynamic (Cox-Voinov) and
/// hysteresis, wall slip, and the wetting-band application.
///
/// Out-of-line member definitions of peclet::flow::Solver, one part of the VoF domain header
/// flow_ibm_vof.hpp (declarations, docstrings and the class state live in flow_ibm.hpp), which
/// includes this file at its bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_VOF_WETTING_HPP
#define PECLET_FLOW_FLOW_IBM_VOF_WETTING_HPP

namespace peclet::flow {

/// The domain faces of a mask (bit f), for a message: "'-z', '+z'".
inline std::string faceNames(int mask) {
  static constexpr const char* kFace[6] = {"-x", "+x", "-y", "+y", "-z", "+z"};
  std::string names;
  for (int f = 0; f < 6; ++f)
    if (mask & (1 << f))
      names += std::string(names.empty() ? "'" : ", '") + kFace[f] + "'";
  return names;
}

template <class Grid>
void Solver<Grid>::setContactAngle(double thetaDeg) {
  if (!(thetaDeg >= 0.0 && thetaDeg <= 180.0))
    throw std::runtime_error("set_contact_angle: theta must be in [0, 180] degrees");
  refuseBlocksOnWettingWall("set_contact_angle", true, vofBlocksEnabled());
  contactAngleDeg_ = thetaDeg;
  contactAngleField_.clear();
  contactAngleSet_ = true;
  requireWettingWall();
  buildVofGeometry();  // item 3: a wetting DOMAIN wall changes the colour block's geometry
  applyContactAngle();
}

template <class Grid>
void Solver<Grid>::requireWettingWall() const {
  if (!vofEnabled_ || hasSolid_ || vofWetWallMask() != 0)
    return;
  throw std::runtime_error(
      "set_contact_angle: this solver has no wetting wall - no immersed SDF solid (set_solid) "
      "and no impermeable domain face (set_domain_bc(face, 'wall') no-slip or 'slip' "
      "free-slip). The angle would be imposed nowhere. (Inflow/outflow faces carry no contact "
      "line.)");
}

template <class Grid>
void Solver<Grid>::refuseDynamicAngleOnDomainWall(const char* who, const char* setting) const {
  const int walls = impermeableFaceMask();
  if (!vofEnabled_ || walls == 0)
    return;
  throw std::invalid_argument(
      std::string(who) + ": " + setting +
      " acts only on an immersed solid (set_solid). On a domain face that is a wall or free-slip "
      "(here " +
      faceNames(walls) + ") the static angle would be imposed instead. " +
      (Grid::collocated ? "Call "
                        : "Make the wall an immersed solid and its face periodic, or call ") +
      "set_contact_angle_dynamic(False), then set_contact_angle(theta) for a static angle");
}

template <class Grid>
void Solver<Grid>::refuseDynamicAngleOnDomainWall(const char* who) const {
  if (vofDyn_.active())
    refuseDynamicAngleOnDomainWall(
        who, vofDyn_.dynamic ? "set_contact_angle_dynamic" : "set_contact_angle_hysteresis");
}

template <class Grid>
void Solver<Grid>::refuseBlocksOnWettingWall(const char* who, bool angle, bool blocks) const {
  const int walls = impermeableFaceMask();
  if (!angle || !blocks || walls == 0)
    return;
  throw std::invalid_argument(
      std::string(who) +
      ": a contact angle has no effect with enable_vof_blocks. On a domain face that is a wall or "
      "free-slip (here " +
      faceNames(walls) +
      ") the interface of a block would meet the wall as if no angle were set. Leave the contact "
      "angle out, or call enable_vof_blocks(None) and use the color field of set_vof");
}

template <class Grid>
void Solver<Grid>::setContactAngleField(const std::vector<double>& thetaDeg) {
  if (thetaDeg.size() != (std::size_t)nx_ * ny_ * nz_)
    throw std::runtime_error("set_contact_angle_field: expected nx*ny*nz values");
  refuseBlocksOnWettingWall("set_contact_angle_field", true, vofBlocksEnabled());
  contactAngleField_ = thetaDeg;
  contactAngleSet_ = true;
  requireWettingWall();
  buildVofGeometry();  // item 3
  applyContactAngle();
}

template <class Grid>
bool Solver<Grid>::contactAngleSet() const {
  return contactAngleSet_;
}

template <class Grid>
double Solver<Grid>::contactAngle() const {
  return contactAngleDeg_;
}

template <class Grid>
void Solver<Grid>::setContactAnglePivot(int mode) {
  if (mode < 0 || mode > 3)
    throw std::runtime_error("set_contact_angle_pivot: mode must be 0..3");
  contactPivot_ = mode;
  vofAdv_.wettingPivot = mode;
}

template <class Grid>
int Solver<Grid>::contactAnglePivot() const {
  return contactPivot_;
}

template <class Grid>
void Solver<Grid>::setContactAngleDynamic(double thetaEDeg, double slipCells, double muLiquid,
                                          double sigma) {
  // `slipCells` is a LENGTH in the caller's units (cells when no physical domain is armed);
  // the model needs lambda/Delta, which is what the internal value is.
  const double slipInt = slipCells * u_.lenToInt();
  if (!(slipInt > 0.0 && slipInt < 1.0))
    throw std::runtime_error(
        "set_contact_angle_dynamic: the slip length must lie in (0, 1) cell (lambda < Delta)");
  if (!(muLiquid > 0.0))
    throw std::runtime_error("set_contact_angle_dynamic: mu_liquid must be positive");
  refuseDynamicAngleOnDomainWall("set_contact_angle_dynamic", "the dynamic angle");
  vofDyn_.dynamic = true;
  vofDyn_.slip = slipInt;
  contactMuPhys_ = muLiquid;
  vofDyn_.muLiquid = muLiquid * u_.muToInt();
  contactSigmaOverride_ = sigma;
  // ONE lambda across the two halves of Afkhami-Zaleski-Bussmann (WO-V6b): this call and
  // set_wall_slip_length write the SAME stored value, so the angle model's inner cut-off and
  // the momentum wall closure can never disagree (last call wins). Whether the MOMENTUM half is
  // active is a separate switch, set only by set_wall_slip_length -- so every result WO-V6
  // validated with the angle half alone stays exactly what it was.
  slipPhys_ = slipCells;
  slipLambda_ = slipInt;
  if (wallSlip_ && hasSolid_ && !Grid::collocated) {
    buildVelocityOverlays(/*resetU=*/false);
    rebuildStencils();
  }
  setContactAngle(thetaEDeg);  // sets the static base and (re)wires the theta field
}

template <class Grid>
void Solver<Grid>::setWallSlipLength(double lambdaCells) {
  if (!(lambdaCells >= 0.0))
    throw std::runtime_error("set_wall_slip_length: lambda must be >= 0");
  const double lambdaInt = lambdaCells * u_.lenToInt();
  if (lambdaCells > 0.0 && Grid::collocated)
    throw std::runtime_error(
        "set_wall_slip_length: the Navier wall closure is a staggered-grid feature (the "
        "collocated scheme carries its own wall treatment)");
  slipPhys_ = lambdaCells;
  slipLambda_ = lambdaInt;
  wallSlip_ = lambdaCells > 0.0;
  if (vofDyn_.dynamic && lambdaCells > 0.0)
    vofDyn_.slip = lambdaInt;
  if (hasSolid_) {
    buildVelocityOverlays(/*resetU=*/false);
    rebuildStencils();
  }
}

template <class Grid>
double Solver<Grid>::wallSlipLength() const {
  return wallSlip_ ? slipPhys_ : 0.0;
}

template <class Grid>
std::array<int, 3> Solver<Grid>::wallSlipSandwichCells() const {
  return slipSandwich_;
}

template <class Grid>
void Solver<Grid>::setContactAngleHysteresis(double thetaADeg, double thetaRDeg) {
  if (!(thetaADeg >= thetaRDeg))
    throw std::runtime_error("set_contact_angle_hysteresis: theta_a must be >= theta_r");
  if (!(thetaRDeg >= 0.0 && thetaADeg <= 180.0))
    throw std::runtime_error("set_contact_angle_hysteresis: angles must lie in [0, 180]");
  refuseDynamicAngleOnDomainWall("set_contact_angle_hysteresis", "the hysteresis");
  const double toRad = 3.14159265358979323846 / 180.0;
  vofDyn_.hysteresis = true;
  vofDyn_.thetaA = thetaADeg * toRad;
  vofDyn_.thetaR = thetaRDeg * toRad;
  if (!contactAngleSet_)
    setContactAngle(0.5 * (thetaADeg + thetaRDeg));  // a base is required; the mid angle
  else
    applyContactAngle();
}

template <class Grid>
void Solver<Grid>::setContactAngleDynamicOff() {
  vofDyn_.dynamic = false;
  vofDyn_.hysteresis = false;
  applyContactAngle();
}

template <class Grid>
bool Solver<Grid>::contactAngleDynamic() const {
  return vofDyn_.dynamic;
}

template <class Grid>
bool Solver<Grid>::contactAngleHysteresis() const {
  return vofDyn_.hysteresis;
}

template <class Grid>
double Solver<Grid>::contactAngleSlip() const {
  return vofDyn_.slip;
}

template <class Grid>
void Solver<Grid>::setContactAngleSmoothing(bool on) {
  vofDyn_.smooth = on;
}

template <class Grid>
void Solver<Grid>::setContactAngleClamp(double loDeg, double hiDeg) {
  if (!(loDeg > 0.0 && hiDeg < 180.0 && loDeg < hiDeg))
    throw std::runtime_error("set_contact_angle_clamp: need 0 < lo < hi < 180");
  const double toRad = 3.14159265358979323846 / 180.0;
  vofDyn_.thetaMin = loDeg * toRad;
  vofDyn_.thetaMax = hiDeg * toRad;
}

template <class Grid>
double Solver<Grid>::effectiveContactSigma() const {
  return contactSigmaOverride_ > 0.0 ? contactSigmaOverride_ * u_.sigmaToInt() : sigmaCsf_;
}

template <class Grid>
std::vector<double> Solver<Grid>::getVofDynamicField(int which) {
  if (!vofEnabled_ || !vofDyn_.active() || !vofDyn_.allocated())
    throw std::runtime_error(
        "vof_dynamic_field: no dynamic contact angle (call set_contact_angle_dynamic / "
        "set_contact_angle_hysteresis first)");
  bridgeColourToVof();  // regenerates the fill, hence the dynamic pass
  CCField t("vofDyn", n_);
  const double toDeg = 180.0 / 3.14159265358979323846;
  CCConst src;
  if (which == 0)
    src = CCConst(vofDyn_.imposed());
  else if (which == 1)
    src = CCConst(vofDyn_.apparent());
  else if (which == 2)
    src = CCConst(vofDyn_.speed());
  else if (which == 3)
    src = CCConst(vofDyn_.capillary());
  else
    src = CCConst(vofDyn_.stateField());
  copyInner(t, e_, G, src, e3_, kVofG);
  auto v = gatherInner(t);
  if (which <= 1)
    for (auto& q : v)
      q *= toDeg;
  return v;
}

template <class Grid>
typename Solver<Grid>::ContactAngleDiagnostics Solver<Grid>::contactAngleDiagnostics() {
  if (!vofEnabled_)
    throw std::runtime_error("contact_angle_diagnostics: VoF is not enabled");
  refuseDynamicAngleOnDomainWall("contact_angle_diagnostics");
  ContactAngleDiagnostics d;
  d.setAngle = contactAngleDeg_;
  if (!vofAdv_.hasWetting())
    return d;
  bridgeColourToVof();  // regenerates the fill, hence the census
  long counts[vof::kVofWetCount];
  long nApp = 0;
  // ISSUES sweep item 3: a wetting DOMAIN wall's band lives in the GHOST layers, so the
  // census has to reach them or `contact_cells` reads 0 -- the very symptom the item was
  // reported for. 0 (the inner region) when no domain wall is wetting.
  vofAdv_.wettingCensusGhost(counts, d.meanApparentAngle, nApp, vofWetWallMask() ? kVofG : 0);
  d.unfilledCells = counts[vof::kVofWetNone];
  d.contactCells = counts[vof::kVofWetTheta];
  d.neighbourCells = counts[vof::kVofWetNeighbour];
  d.pureCells = counts[vof::kVofWetPure];
  d.parallelCells = counts[vof::kVofWetParallel];
  d.neutralCells = counts[vof::kVofWetNeutral];
  if (vofDyn_.active() && vofDyn_.allocated()) {
    const auto cs = vofDyn_.census(vofAdv_);
    d.dynamicCells = cs.contactCells;
    d.pinnedCells = cs.cells[vof::kVofDynPinned];
    d.advancingCells = cs.cells[vof::kVofDynAdvancing];
    d.recedingCells = cs.cells[vof::kVofDynReceding];
    d.meanImposedTheta = cs.meanImposedDeg;
    d.meanApparentTheta = cs.meanApparentDeg;
    d.maxCaCl = cs.maxCa;
    d.maxContactSpeed = cs.maxSpeed;
  }
  return d;
}

template <class Grid>
void Solver<Grid>::applyContactAngle() {
  if (!contactAngleSet_ || !vofEnabled_ || !vofAdv_.hasGeometry())
    return;  // remembered; buildVofGeometry calls back once the geometry exists
  vofAdv_.enableWetting();
  vofAdv_.wettingPivot = contactPivot_;
  // (a) the SDF on the colour block: inner region from the solver's own sdf_, then the colour
  //     field's ghost policy, so the central-difference wall normal at ghost depth <= 2 is the
  //     OWNER's (the WO-Q finding-5 argument, applied to the wall normal).
  if (hasSolid_)
    copyInner(vofAdv_.wallSdf(), e3_, kVofG, CCConst(sdf_), e_, G);
  else
    Kokkos::deep_copy(vofAdv_.wallSdf(), 1e30);
  vofExchangeRaw(vofAdv_.wallSdf());
  // ISSUES sweep item 3: fold the wetting DOMAIN wall planes into the same field, on the WHOLE
  // block (the plane distance is a closed form of the global index, so no exchange is needed and
  // the out-of-domain band gets the value the clamp cannot produce). `min` is the SDF of the
  // union of the solids, so an SDF body and a domain wall compose; and the central difference
  // the theta pass takes of this field is exactly the inward face normal in the band.
  if (const int wet = vofWetWallMask()) {
    const I3 gs = vofGlobalSize(), org = vofOrigin();
    const C3 e = e3_;
    const int g = kVofG;
    CCField sd = vofAdv_.wallSdf();
    Kokkos::parallel_for(
        "peclet::flow::vof_wall_sdf_domain", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {e.x, e.y, e.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
          const double d = vofWallPlaneSdf(x - g + org.x, y - g + org.y, z - g + org.z, gs, wet);
          sd(i) = Kokkos::fmin(sd(i), d);
        });
    CCExec().fence();
  }
  // (b) theta, in radians.
  const double toRad = 3.14159265358979323846 / 180.0;
  if (contactAngleField_.empty()) {
    Kokkos::deep_copy(vofAdv_.contactAngle(), contactAngleDeg_ * toRad);
  } else {
    CCField t("thetaG2", n_);
    std::vector<double> rad(contactAngleField_.size());
    for (std::size_t i = 0; i < rad.size(); ++i)
      rad[i] = contactAngleField_[i] * toRad;
    scatterInner(t, rad);
    copyInner(vofAdv_.contactAngle(), e3_, kVofG, CCConst(t), e_, G);
    vofExchangeRaw(vofAdv_.contactAngle());
  }
  // (c) rung V6: the STATIC base the dynamic selector starts from. The V6 pass OVERWRITES
  //     `contactAngle()` every fill, so it must never read back its own previous output.
  if (vofDyn_.active()) {
    vofDyn_.allocate(vofAdv_.size());
    Kokkos::deep_copy(vofDyn_.base(), vofAdv_.contactAngle());
  }
}

template <class Grid>
void Solver<Grid>::buildVofCellVelocity() {
  if (!vofDyn_.allocated())
    return;
  if constexpr (Grid::collocated)
    throw std::runtime_error("set_contact_angle_dynamic: SolverColocated has no immersed solid");
  const long st[3] = {1, (long)e_.x, (long)e_.x * (long)e_.y};
  for (int c = 0; c < 3; ++c) {
    // The cell-centre mean reads the face ONE cell out on the component's own axis, so the
    // velocity ghost ring has to be valid. Same rule as `bridgeVelocityToVof`: keep the
    // projection's outflow-face correction when there is one, otherwise the full fill (the
    // kinematic path, where the zero-gradient rule is what supplies the boundary face at all).
    if (outflowCorrValid_)
      fillVelGhostsTo(C[c].u, c, 0, false);
    else
      fillVelGhosts(c, 0);
    if (vofDynVel_[c].extent(0) != n_)
      vofDynVel_[c] = CCField("vofDynVel", n_);
    CCField t = vofDynVel_[c];
    CCConst u = CCConst(C[c].u);
    const long sc = st[c];
    const int ex = e_.x, ey = e_.y, g = G;
    Kokkos::parallel_for(
        "peclet::flow::vof_dyn_cellvel", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {nx_, ny_, nz_}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = (long)(x + g) + (long)(y + g) * ex + (long)(z + g) * (long)ex * ey;
          t(i) = 0.5 * (u(i) + u(i + sc));
        });
    CCExec().fence();
    copyInner(vofDyn_.cellVel(c), e3_, kVofG, CCConst(t), e_, G);
    vofExchangeRaw(vofDyn_.cellVel(c));
  }
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_VOF_WETTING_HPP
