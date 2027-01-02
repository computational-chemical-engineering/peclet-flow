/// @file
/// @brief flow — IbmSolver Volume-of-Fluid, core: enable_vof, the colour-field accessors, cut-cell
/// VoF geometry, the colour ghosts and the VoF timing counters.
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own. The rest of the VoF domain lives in five
/// parts this file includes at its bottom: flow_ibm_vof_advect.hpp (kinematic advection,
/// stepAdaptive, advectVof, momentum-consistent transport), flow_ibm_vof_bc.hpp (open boundaries),
/// flow_ibm_vof_blocks.hpp (the per-bubble block container), flow_ibm_vof_forces.hpp (CSF,
/// curvature, surface tension, capillary dt) and flow_ibm_vof_wetting.hpp (contact angle).
#ifndef PECLET_FLOW_FLOW_IBM_VOF_HPP
#define PECLET_FLOW_FLOW_IBM_VOF_HPP

namespace peclet::flow {

/// enable_vof_momentum x enable_vof_blocks*: refused in EITHER call order. Momentum consistency
/// advects rho^c u with the fluxes of the ONE structured colour field (`vofAdv_`) at the head of
/// step() and then skips advectVof() -- which is the only slot that advects the block markers. The
/// combination would leave every marker frozen while the momentum rode the fluxes of a union field
/// that is not the markers' own.
inline constexpr const char* kVofMomBlocksMsg =
    "enable_vof_momentum and enable_vof_blocks* are not composable: momentum-consistent transport "
    "advects rho*u with the geometric fluxes of the ONE structured colour field (at the head of "
    "step()) and skips the colour stage that advects the block markers, so the markers would never "
    "move and the momentum fluxes would not be theirs. Use the structured colour field with "
    "enable_vof_momentum, or the block container without it.";

/// enable_vof_momentum x enable_phase_change: refused in EITHER call order, with this one message.
inline constexpr const char* kVofMomPhaseChangeMsg =
    "enable_phase_change is not composable with enable_vof_momentum at this rung: both own "
    "the head of the step, and momentum consistency would have to carry the interfacial mass "
    "transfer in its own fluxes.";

template <class Grid>
void Solver<Grid>::setVofTiming(bool on) {
  vofTiming_ = on;
  vofAdv_.timingOn = on;
  vofCurv_.timingOn = on;
  if (vofBlocks_)
    vofBlocks_->timingOn = on;
  resetVofTiming();
}

template <class Grid>
bool Solver<Grid>::vofTiming() const {
  return vofTiming_;
}

template <class Grid>
void Solver<Grid>::resetVofTiming() {
  vt_ = VofTiming();
  vofAdv_.resetTiming();
  vofCurv_.resetTiming();
  if (vofBlocks_) {
    vofBlocks_->debrisSeconds = 0.0;
    vofBlocks_->debrisCalls = 0;
  }
  tStepSum_ = tPredSum_ = tMomSum_ = tProjSum_ = 0.0;
}

template <class Grid>
const typename Solver<Grid>::VofTiming& Solver<Grid>::vofTimingReport() const {
  return vt_;
}

template <class Grid>
const vof::WyAdvector::Timing& Solver<Grid>::vofKernelTiming() const {
  return vofAdv_.timing();
}

template <class Grid>
const vof::VofCurvature::Timing& Solver<Grid>::vofCurvatureTiming() const {
  return vofCurv_.timing();
}

template <class Grid>
void Solver<Grid>::setVofCurvatureWorklist(bool on) {
  vofCurv_.useWorklist = on;
}

template <class Grid>
bool Solver<Grid>::vofCurvatureWorklist() const {
  return vofCurv_.useWorklist;
}

template <class Grid>
double Solver<Grid>::vofTimingStepSeconds() const {
  return tStepSum_;
}

template <class Grid>
double Solver<Grid>::vofTimingPredictorSeconds() const {
  return tPredSum_;
}

template <class Grid>
double Solver<Grid>::vofTimingMomentumSeconds() const {
  return tMomSum_;
}

template <class Grid>
double Solver<Grid>::vofTimingProjectionSeconds() const {
  return tProjSum_;
}

template <class Grid>
void Solver<Grid>::setVofWorklist(bool on) {
  vofAdv_.useWorklist = on;
}

template <class Grid>
bool Solver<Grid>::vofWorklist() const {
  return vofAdv_.useWorklist;
}

template <class Grid>
void Solver<Grid>::buildVofBlock() {
  vofAdv_.init(nx_, ny_, nz_, 1.0, kVofG);  // h = 1: flow works in cell units
  vofAdv_.cflLimit = vofCflLimit_;
  vofAdv_.interfaceLocalCfl = true;  // WO-J item 4 — see maxCourantInterface()
  const I3 e3 = vofAdv_.extent();
  e3_ = C3{e3.x, e3.y, e3.z};
  vofAdv_.exchange = [this](CCField f) { this->vofFillGhosts(f); };
  vofAdv_.globalMax = nullptr;
#ifdef PECLET_FLOW_MPI
  if (distributed_ && dec_) {
    int rank = 0;
    MPI_Comm_rank(comm_, &rank);
    // Periodic on all three axes, exactly like the velocity halo: the halo owns every interior
    // ghost and wraps the global boundary, and vofFillGhosts then overwrites the out-of-domain
    // ghosts of any non-periodic axis with the globally-clamped value.
    std::array<bool, 3> per{true, true, true};
    vofHalo_ = std::make_shared<GridHaloTopology<3>>();
    vofHalo_->buildTopology(*dec_, rank, kVofG, per, comm_);
    vofDev_ = std::make_shared<GridHalo<double>>();
    vofDev_->setLabel("vof g3");
    vofDev_->init(*vofHalo_);
    MPI_Comm cm = comm_;
    vofAdv_.globalMax = [cm](vof::WyCourant loc) {
      const double v[2] = {loc.face, loc.sum};
      double r[2];
      MPI_Allreduce(v, r, 2, MPI_DOUBLE, MPI_MAX, cm);
      return vof::WyCourant{r[0], r[1]};
    };
  }
#endif
  buildVofGeometry();  // rung V5a (WO-Q): openness + fluid fraction on the colour block
  // WO-R: the out-of-domain mask and the resampled boundary-colour profiles are properties of
  // THIS block, so they are (re)built with it — and the mask is only INSTALLED on the advector
  // when a VoF boundary colour has actually been set, which is what keeps the V1 flux path
  // bit-identical otherwise (gate G5).
  vofRebuildBcBlock();
  // The half-shifted momentum CVs live on this same block, so they are rebuilt with it.
  vofCurv_.init(nx_, ny_, nz_, kVofG);
  if (vofMomEnabled_) {
    vofMom_.init(vofAdv_, vofRhoG_, vofRhoL_);
    for (int c = 0; c < 3; ++c)
      if (uAdv_[c].extent(0) != n_)
        uAdv_[c] = CCField("uAdv", n_);
  }
  // The other drivers that live on THIS block and are initialised lazily: their own `ready()` /
  // `initialized()` predicates ask "has init run", not "is it the right size", so a
  // re-decomposition has to re-init them here or they keep the previous block's allocations
  // while every kernel indexes them with the new `e3_`.
  const std::size_t blockLen = (std::size_t)e3_.x * e3_.y * e3_.z;
  if (pcAreaC_.ready() && pcAreaC_.area().extent(0) != blockLen)
    pcAreaC_.init(nx_, ny_, nz_, kVofG);
  if (pcAreaMc_.ready() && pcAreaMc_.area().extent(0) != blockLen)
    pcAreaMc_.init(nx_, ny_, nz_, kVofG);
  if (vofEnergy_.initialized() && vofEnergy_.temperature().extent(0) != blockLen)
    vofEnergy_.init(vofAdv_, pcRcpG_, pcRcpL_);
  bindVofBlockPatch();  // rung W0: the block exchange's Views were just reallocated
}

template <class Grid>
int Solver<Grid>::vofWetWallMask() const {
  if (!vofEnabled_ || !contactAngleSet_)
    return 0;
  int m = 0;
  for (int f = 0; f < 6; ++f)
    if (bc_[f] == 1 || bc_[f] == 4)
      m |= (1 << f);
  return m;
}

template <class Grid>
KOKKOS_INLINE_FUNCTION double Solver<Grid>::vofWallPlaneSdf(int gx, int gy, int gz, I3 gs,
                                                            int mask) {
  const int gi[3] = {gx, gy, gz};
  const int q[3] = {gs.x, gs.y, gs.z};
  double d = 1e30;
  for (int a = 0; a < 3; ++a) {
    const double c = (double)gi[a] + 0.5;
    if (mask & (1 << (2 * a)))
      d = Kokkos::fmin(d, c);
    if (mask & (1 << (2 * a + 1)))
      d = Kokkos::fmin(d, (double)q[a] - c);
  }
  return d;
}

template <class Grid>
void Solver<Grid>::buildVofGeometry() {
  if (!vofEnabled_)
    return;
  const int wet = vofWetWallMask();
  if ((!hasSolid_ || !cutcellPressure_) && !wet) {
    vofAdv_.disableGeometry();  // all-fluid: the V1 kernels run byte-identically
    vofAdv_.disableWetting();
    vofSolidG2_ = CCField();
    return;
  }
  if (wet && !cutcellPressure_)
    throw std::runtime_error(
        "set_contact_angle: a wetting DOMAIN wall (bc type 1/4) needs a cut-cell pressure "
        "operator, because the colour transport weights its geometric fluxes with the face "
        "openness. Build one with set_pressure_geometry(all_fluid_sdf) (all-fluid) or "
        "set_solid(sdf, cutcell_pressure=True).");
  vofAdv_.enableGeometry();
  if (hasSolid_ && cutcellPressure_) {
    if (vofCs_.extent(0) != n_)
      vofCs_ = CCField("vofCs", n_);
    buildCellFraction(vofCs_, CCConst(sdf_), e_,
                      G);  // inner region; ghosts come from the exchange
    copyInner(vofAdv_.epsFraction(), e3_, kVofG, CCConst(vofCs_), e_, G);
    vofExchangeRaw(vofAdv_.epsFraction());
    CCField oa[3] = {ox_, oy_, oz_};
    for (int d = 0; d < 3; ++d) {
      vof::copyFaceVelocity(vofAdv_.faceOpenness(d), I3{e3_.x, e3_.y, e3_.z}, kVofG, oa[d],
                            I3{e_.x, e_.y, e_.z}, G, d);
      vofExchangeRaw(vofAdv_.faceOpenness(d));
    }
  } else {
    // Domain walls only: the trivial geometry (every cell whole, every face open) is exactly
    // what the uncut kernels compute, and `applyDomainWallGeometry` then closes the band.
    Kokkos::deep_copy(vofAdv_.epsFraction(), 1.0);
    for (int d = 0; d < 3; ++d)
      Kokkos::deep_copy(vofAdv_.faceOpenness(d), 1.0);
  }
  if (wet)
    applyDomainWallGeometry(wet);
  vofAdv_.classifyGeometry();
  vofExchangeRaw(vofAdv_.kindDouble());  // the owner's classification into every ghost layer
  // ISSUES sweep item 3: that exchange ends in `clampFill`, whose zero-gradient copy would set
  // the out-of-domain band back to the first INNER cell's classification (fluid) -- the band
  // is the one region with no owner, so it has to be re-imposed here. Without this the whole
  // domain-wall fill is silently inert (measured: contact census 0, equilibrium ~141 deg at
  // every prescribed angle, i.e. the perfectly non-wetting empty band).
  if (wet)
    imposeDomainWallKind(wet);
  vofAdv_.finalizeGeometry();
  // The G=2 mirror of the classification: the canonical "C" field reports EXACTLY 0 in solid
  // cells (gate G2), while the g=3 working block carries the neutral band fill that the MYC and
  // height-function stencils need. The fill is regenerated deterministically by every
  // `vofFillGhosts`, so nothing is lost by not persisting it.
  if (vofSolidG2_.extent(0) != n_)
    vofSolidG2_ = CCField("vofSolidG2", n_);
  copyInner(vofSolidG2_, e_, G, CCConst(vofAdv_.kindDouble()), e3_, kVofG);
  applyContactAngle();  // rung V5b (WO-S): re-wire the theta field / wall SDF onto the new block
  zeroSolidColour();
}

template <class Grid>
void Solver<Grid>::applyDomainWallGeometry(int mask) {
  const I3 gs = vofGlobalSize(), org = vofOrigin();
  const C3 e = e3_;
  const int g = kVofG, mk = mask;
  CCField ep = vofAdv_.epsFraction();
  CCField of[3] = {vofAdv_.faceOpenness(0), vofAdv_.faceOpenness(1), vofAdv_.faceOpenness(2)};
  CCField ofx = of[0], ofy = of[1], ofz = of[2];
  Kokkos::parallel_for(
      "peclet::flow::vof_domain_wall_geom", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {e.x, e.y, e.z}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const int gx = x - g + org.x, gy = y - g + org.y, gz = z - g + org.z;
        auto inside = [&](int ax, int ay, int az) {
          const int gi[3] = {ax, ay, az};
          const int q[3] = {gs.x, gs.y, gs.z};
          for (int a = 0; a < 3; ++a) {
            if ((mk & (1 << (2 * a))) && gi[a] < 0)
              return false;
            if ((mk & (1 << (2 * a + 1))) && gi[a] >= q[a])
              return false;
          }
          return true;
        };
        const bool in0 = inside(gx, gy, gz);
        if (!in0)
          ep(i) = 0.0;
        // the advector's HIGH-face convention: of[d](i) is the +d face of cell i
        if (!in0 || !inside(gx + 1, gy, gz))
          ofx(i) = 0.0;
        if (!in0 || !inside(gx, gy + 1, gz))
          ofy(i) = 0.0;
        if (!in0 || !inside(gx, gy, gz + 1))
          ofz(i) = 0.0;
      });
  CCExec().fence();
}

template <class Grid>
void Solver<Grid>::imposeDomainWallKind(int mask) {
  const I3 gs = vofGlobalSize(), org = vofOrigin();
  const C3 e = e3_;
  const int g = kVofG, mk = mask;
  CCField kd = vofAdv_.kindDouble();
  Kokkos::parallel_for(
      "peclet::flow::vof_domain_wall_kind", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {e.x, e.y, e.z}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const int gi[3] = {x - g + org.x, y - g + org.y, z - g + org.z};
        const int q[3] = {gs.x, gs.y, gs.z};
        for (int a = 0; a < 3; ++a) {
          if (((mk & (1 << (2 * a))) && gi[a] < 0) ||
              ((mk & (1 << (2 * a + 1))) && gi[a] >= q[a])) {
            kd(i) = 1.0;
            return;
          }
        }
      });
  CCExec().fence();
}

template <class Grid>
void Solver<Grid>::vofExtendWallBand(CCField f, int mask) {
  const I3 gs = vofGlobalSize(), org = vofOrigin();
  const C3 e = e3_;
  const int g = kVofG;
  for (int a = 0; a < 3; ++a)
    for (int sd = 0; sd < 2; ++sd) {
      if (!(mask & (1 << (2 * a + sd))))
        continue;
      const int q = (a == 0) ? gs.x : (a == 1) ? gs.y : gs.z;
      const int o = (a == 0) ? org.x : (a == 1) ? org.y : org.z;
      // block-local index of the depth-3 and depth-2 layers on this face
      const int i3 = (sd == 0) ? (-3 - o + g) : (q - o + g + 2);
      const int i2 = (sd == 0) ? (-2 - o + g) : (q - o + g + 1);
      const int dims[3] = {e.x, e.y, e.z};
      if (i3 < 0 || i3 >= dims[a] || i2 < 0 || i2 >= dims[a])
        continue;  // this rank's block does not own that face
      const long st[3] = {1, (long)e.x, (long)e.x * (long)e.y};
      const int b = (a + 1) % 3, c = (a + 2) % 3;
      const long sa = st[a], sb = st[b], sc = st[c];
      CCField ff = f;
      Kokkos::parallel_for(
          "peclet::flow::vof_extend_wall_band",
          MDRange2<CCExec>(CCExec(), {0, 0}, {dims[b], dims[c]}), KOKKOS_LAMBDA(int p0, int p1) {
            const long base = (long)p0 * sb + (long)p1 * sc;
            ff(base + (long)i3 * sa) = ff(base + (long)i2 * sa);
          });
    }
  CCExec().fence();
}

template <class Grid>
void Solver<Grid>::zeroSolidColour() {
  if (!vofEnabled_ || !vofAdv_.hasGeometry() || !vofSolidG2_.extent(0) || !vofSolidZero_)
    return;
  // `vofSolidG2_` lives on the EXTENDED G=2 block (copyInner wrote it at (x+G, y+G, z+G)), so it
  // is indexed exactly like cField_ — indexing it as an inner-sized array reads the wrong cells
  // and silently zeroes live fluid colour (measured: 0.5 % of the liquid volume lost per step).
  CCField c = cField_;
  CCConst sl = CCConst(vofSolidG2_);
  const int ex = e_.x, ey = e_.y, g = G;
  Kokkos::parallel_for(
      "peclet::flow::vof_zero_solid", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {nx_, ny_, nz_}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)(x + g) + (long)(y + g) * ex + (long)(z + g) * (long)ex * ey;
        if (sl(i) > 0.5)
          c(i) = 0.0;
      });
  CCExec().fence();
}

template <class Grid>
bool Solver<Grid>::vofAxisPeriodic(int a) const {
  return bc_[2 * a] == 0 && bc_[2 * a + 1] == 0;
}

template <class Grid>
void Solver<Grid>::vofFillGhosts(CCField f) {
  vofExchangeRaw(f);
  // Rung V5a (WO-Q): the neutral (90 deg) solid-band fill, for the COLOUR field only. It is a
  // stencil device, not transported data — the MYC 3^3 stencil and the V3 height-function
  // columns of a near-wall cell reach into the solid, and leaving those cells at 0 makes every
  // wall perfectly non-wetting. Three passes with a shrinking depth budget (`vof/cutcell.hpp`),
  // then a SECOND exchange so the outermost ghost layer holds its owner's filled value (the
  // passes only reach ghost depth 2, and the curvature cascade reads depth 3). With a contact angle
  // there is one more exchange inside the fill, after pass 1: a ghost cell cannot always compute
  // that pass itself.
  if (vofAdv_.hasGeometry() && f.data() == vofAdv_.colour().data()) {
    // Rung V5b (WO-S): the theta-consistent pass 1 reads the FLUID-ONLY Youngs normal of the
    // anchor fluid cell, which the pass may reach at ghost depth 3 — one deeper than a 3^3
    // stencil can be evaluated on this block. Build it on the INNER region and run it through
    // the block's own ghost policy, exactly as the geometry classification is: every read the
    // theta pass then makes is the OWNER's value, which is what keeps the inner fill
    // decomposition-independent.
    if (vofAdv_.hasWetting()) {
      vofAdv_.buildWettingNormals();
      for (int d = 0; d < 3; ++d)
        vofExchangeRaw(vofAdv_.wettingNormal(d));
      // Rung V6 (WO-V6): produce the theta FIELD the pass is about to read. Pass A measures the
      // apparent angle and the raw contact-line speed at ghost depth <= 2 from already-exchanged
      // data; both are then exchanged so the 3-point in-wall smoothing of pass B, which reaches
      // depth 3, reads the OWNER's values — the same argument that makes the V5b fill bitwise
      // across np. Five extra exchanges per fill (three velocity components + two measurements),
      // skipped entirely when no dynamic angle is configured.
      if (vofDyn_.active() && vofDyn_.allocated()) {
        buildVofCellVelocity();
        vofDyn_.sigma = effectiveContactSigma();
        if (!(vofDyn_.sigma > 0.0) && vofDyn_.dynamic && !contactSigmaWarned_) {
          contactSigmaWarned_ = true;
          std::fprintf(stderr,
                       "peclet.flow: set_contact_angle_dynamic is active but sigma is 0 "
                       "(no set_surface_tension and no explicit sigma) - Ca_cl is 0 and the "
                       "Cox-Voinov correction is inert.\n");
        }
        vofDyn_.measure(vofAdv_);
        vofExchangeRaw(vofDyn_.uclRaw());
        vofExchangeRaw(vofDyn_.valid());
        vofDyn_.impose(vofAdv_);
      }
    }
    vofAdv_.solidBandFill([this](CCField c) { vofExchangeOwned(c); });
    if (const int wet = vofWetWallMask())
      vofExtendWallBand(f, wet);  // ISSUES sweep item 3: the depth-3 layer no pass can write
    vofExchangeRaw(f);
  }
}

template <class Grid>
void Solver<Grid>::vofExchangeHalo(CCField f) {
#ifdef PECLET_FLOW_MPI
  if (distributed_ && vofDev_) {
    vofDev_->exchange(f);
    return;
  }
#endif
  vof::periodicFill(f, I3{e3_.x, e3_.y, e3_.z}, kVofG, vofAxisPeriodic(0), vofAxisPeriodic(1),
                    vofAxisPeriodic(2));
}

template <class Grid>
void Solver<Grid>::vofExchangeOwned(CCField f) {
  const bool px = vofAxisPeriodic(0), py = vofAxisPeriodic(1), pz = vofAxisPeriodic(2);
  if (px && py && pz) {
    vofExchangeHalo(f);
    return;
  }
  if (vofOutsideKeep_.extent(0) != f.extent(0))
    vofOutsideKeep_ = CCField("vofOutsideKeep", f.extent(0));
  CCField keep = vofOutsideKeep_;
  Kokkos::deep_copy(keep, f);
  vofExchangeHalo(f);
  const I3 e{e3_.x, e3_.y, e3_.z}, gs = vofGlobalSize(), org = vofOrigin();
  Kokkos::parallel_for(
      "peclet::flow::vof_keep_outside", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {e.x, e.y, e.z}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const int gx = x - kVofG + org.x, gy = y - kVofG + org.y, gz = z - kVofG + org.z;
        if ((!px && (gx < 0 || gx >= gs.x)) || (!py && (gy < 0 || gy >= gs.y)) ||
            (!pz && (gz < 0 || gz >= gs.z))) {
          const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
          f(i) = keep(i);
        }
      });
  CCExec().fence();
}

template <class Grid>
void Solver<Grid>::vofExchangeRaw(CCField f) {
  const bool px = vofAxisPeriodic(0), py = vofAxisPeriodic(1), pz = vofAxisPeriodic(2);
  vofExchangeHalo(f);
  if (px && py && pz)
    return;
  const I3 gs = vofGlobalSize(), org = vofOrigin();
  // ISSUES sweep item 3: the theta band of a wetting DOMAIN wall lives in exactly the ghost
  // cells `clampFill` would overwrite with the zero-gradient copy, so the colour field skips
  // the clamp there and `vofFillGhosts` owns that band instead. 0 for every other field and
  // for every configuration without a domain-wall contact angle -> byte-identical.
  const int skip = (f.data() == vofAdv_.colour().data()) ? vofWetWallMask() : 0;
  vof::clampFill(f, I3{e3_.x, e3_.y, e3_.z}, kVofG, org, gs, px, py, pz, skip);
  vofApplyColourBc(f);  // WO-R: inflow / inletOutlet backflow; a no-op unless one is set
}

template <class Grid>
I3 Solver<Grid>::vofGlobalSize() const {
#ifdef PECLET_FLOW_MPI
  if (distributed_)
    return I3{gnx_, gny_, gnz_};
#endif
  return I3{nx_, ny_, nz_};
}

template <class Grid>
I3 Solver<Grid>::vofOrigin() const {
  return I3{og_.x, og_.y, og_.z};
}

template <class Grid>
void Solver<Grid>::bridgeVelocityToVof() {
  // Rung V8 (WO-T): on the collocated grid the divergence-free field is the PROJECTED MAC face
  // field uf_/vf_/wf_, not the cell field — and it is in flow's own low-face convention
  // (`uf(i) = 1/2(U(i)+U(i-1))` sits at i-1/2, the -x face of cell i), the SAME convention
  // `getFaceVelocity` reports and `copyFaceVelocity` shifts. So the bridge is the identical call
  // on a different source view; the cell field never enters the colour transport.
  if constexpr (Grid::collocated) {
    CCField fa[3] = {uf_, vf_, wf_};
    for (int c = 0; c < 3; ++c) {
      // the face field's own ghost policy (project() does exactly this), keeping the high-side
      // boundary face: the fill is IN PLACE on uf_, and a plain wrap would undo the projection's
      // outlet face for every later reader -- the scalars, the census (doc/uf_outlet_fix.md)
      fillFaceGhostsKeepBoundary(fa[c], c);
      vof::copyFaceVelocity(vofAdv_.faceVel(c), I3{e3_.x, e3_.y, e3_.z}, kVofG, fa[c],
                            I3{e_.x, e_.y, e_.z}, G, c);
    }
    return;
  }
  for (int c = 0; c < 3; ++c) {
    // KEEP the projection's outflow-face correction when there IS one (see
    // fillVelGhostsKeepOutflow): the full fill would overwrite it with the zero-gradient copy
    // and hand the advector a field that is not divergence-free at the outlet. When no
    // projection has run since the last full fill — the KINEMATIC path, where the caller
    // prescribes the velocity on the inner cells and the boundary face has never been set —
    // the zero-gradient fill is exactly what supplies that face, so run the full one.
    // With no outflow face at all the two are identical.
    if (outflowCorrValid_)
      fillVelGhostsTo(C[c].u, c, 0, false);
    else
      fillVelGhosts(c, 0);
    // The uniform face-velocity seam (getFaceVelocity): staggered C[c].u already lives on the
    // faces. copyFaceVelocity carries the low-face -> high-face index shift; see
    // colour_field.hpp.
    vof::copyFaceVelocity(vofAdv_.faceVel(c), I3{e3_.x, e3_.y, e3_.z}, kVofG, C[c].u,
                          I3{e_.x, e_.y, e_.z}, G, c);
  }
}

template <class Grid>
void Solver<Grid>::bridgeColourToVof() {
  copyInner(vofAdv_.colour(), e3_, kVofG, CCConst(cField_), e_, G);
  vofFillGhosts(vofAdv_.colour());
}

template <class Grid>
void Solver<Grid>::enableVof() {
  // PHASE 3 LIFTED Phase 2's `requireIsotropic` refusal here (flow/doc/anisotropic_vof.md).
  // The colour transport itself needed nothing — a stretched cell IS the unit cube of the index
  // coordinates, so every volume fraction, PLIC plane<->volume relation, slab flux and
  // Weymouth-Yue sweep is metric-free (§3, decision V1). What took the metric is everything
  // that reads a DIRECTION, a LENGTH or an AREA: the height-function curvature over physical
  // column and transverse spacings, the two paraboloid fits in the physical frame (§4), the CSF
  // face force carrying THIS axis's pressure-gradient weight `w_a` so the balanced-force
  // identity survives (§5), the theta rotation of the wetting fill (§6), and the phase-change
  // layer's normals, areas, sample distances and `V_cell` (§7).

  if constexpr (Grid::collocated) {
    // Rung V8: allowed. The colour is advected by the PROJECTED face field uf_/vf_/wf_ — which is
    // what the ABC approximate projection makes exactly divergence-free, i.e. precisely the field
    // Weymouth-Yue's conservation proof needs — and the CSF enters the implicit predictor as the
    // mass-adjoint face integral (collocated_varrho.hpp). ALL-FLUID only at this rung.
    if (hasSolid_)
      throw std::runtime_error(
          "enable_vof: geometric VoF on SolverColocated (rung V8) is ALL-FLUID only — immersed "
          "solids on this path are the next package (doc/collocated_multiphase_solids_plan.md). "
          "Use the staggered Solver (rung V5a supports cut cells).");
    collocatedV8AutoFallback("geometric VoF on the collocated grid");
  }
  if (vofEnabled_)
    return;
  cField_ = addField("C");  // the G=2 registry mirror (closure input / IO / redistribute)
  vofEnabled_ = true;
  // WO-R2 item 3 — the EXACT (matrix-free, double, flux-form) level-0 residual/matvec becomes
  // the default the moment there is an interface. Measured on Hysing case 2 (WO-R item 6,
  // 64x128x4, adaptive dt): it removes 7.5 orders of the projected flux divergence
  // (1.85e-03 -> 5.15e-11) and moves NOTHING else — 116/600 pressure iterations, 1123 steps, the
  // dt-limit census and both published functionals identical to every printed digit. The defect
  // it removes is the float operator's broken row-sum identity A*1 = 0, and a two-phase
  // coefficient contrast is precisely what amplifies it. `set_pressure_exact_residual(False)`
  // after `enable_vof` is the ablation.
  setPressureExactResidual(true);
  // WO-R2 item 4 — the wisp tolerance. 0 is V1 verbatim (and stays the standalone advector's
  // default); an open-boundary domain that DRAINS reaches C ~ 1e-18 everywhere, where the MYC
  // normal is degenerate and plicAlpha divides by it (measured: sum C -> -inf -> NaN in three
  // steps). Same 1e-8 the curvature predicate uses under surface tension.
  vofAdv_.wispEps = vofWispEps_;
  buildVofBlock();
}

template <class Grid>
void Solver<Grid>::setVofWispEps(double eps) {
  if (!(eps >= 0.0) || eps >= 0.5)
    throw std::runtime_error("set_vof_wisp_eps: the threshold must be in [0, 0.5)");
  vofWispEps_ = eps;
  vofAdv_.wispEps = eps;
  if (vofBlocks_)
    vofBlocks_->setWispEps(eps);  // §12.1: one wisp guard for the global and the block advectors
}

template <class Grid>
double Solver<Grid>::vofWispEps() const {
  return vofWispEps_;
}

template <class Grid>
constexpr double Solver<Grid>::defaultVofWispEps() {
  return 1e-8;
}

template <class Grid>
bool Solver<Grid>::vofEnabled() const {
  return vofEnabled_;
}

template <class Grid>
void Solver<Grid>::setVof(const std::vector<double>& c) {
  enableVof();
  scatterInner(cField_, c);
  zeroSolidColour();  // rung V5a: solid cells carry no colour (the band fill is regenerated)
  fillPropGhosts(cField_);
  pcMaskFresh_ = false;  // WO-P3g: the Dirichlet/plane geometry no longer describes this colour
}

template <class Grid>
std::vector<double> Solver<Grid>::getVof() {
  return gatherInner(cField_);
}

template <class Grid>
vof::WyAdvector::Diagnostics Solver<Grid>::vofDiagnostics() {
  if (!vofEnabled_)
    throw std::runtime_error("vof_diagnostics: VoF is not enabled (call enable_vof/set_vof)");
  bridgeColourToVof();
  auto d = vofAdv_.diagnostics();
  // `solidSumC` is the census of the CANONICAL field: the working block's solid cells carry the
  // neutral band fill (reported as `solidFillSum`), while "C" itself is 0 there — that is the
  // quantity gate G2 of WO-Q asks for.
  d.solidSumC = vofSolidColourSum();
  return d;
}

template <class Grid>
double Solver<Grid>::vofSolidColourSum() {
  if (!vofEnabled_ || !vofAdv_.hasGeometry() || !vofSolidG2_.extent(0))
    return 0.0;
  CCConst c = CCConst(cField_), sl = CCConst(vofSolidG2_);
  const int ex = e_.x, ey = e_.y, g = G;
  double acc = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::vof_solid_sum", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {nx_, ny_, nz_}),
      KOKKOS_LAMBDA(int x, int y, int z, double& a) {
        const long i = (long)(x + g) + (long)(y + g) * ex + (long)(z + g) * (long)ex * ey;
        if (sl(i) > 0.5)
          a += c(i);
      },
      acc);
  Kokkos::fence();
  return acc;
}

template <class Grid>
vof::WyCourant Solver<Grid>::vofCourantOver(double dtInt) {
  if (!vofEnabled_)
    return {};
  bridgeVelocityToVof();
  bridgeColourToVof();
  const vof::WyCourant loc = vofAdv_.maxCourantInterfaceAuto(dtInt / vofAdv_.h());
  return vofAdv_.globalMax ? vofAdv_.globalMax(loc) : loc;
}

template <class Grid>
double Solver<Grid>::vofMaxCourant() {
  requireTimeStep("vof_max_courant");
  return vofCourantOver(dt_).face;
}

template <class Grid>
double Solver<Grid>::vofLastCourant() const {
  return vofEnabled_ ? vofAdv_.lastCfl() : 0.0;
}

template <class Grid>
void Solver<Grid>::setVofCflLimit(double v) {
  vofCflLimit_ = v;
  if (vofEnabled_)
    vofAdv_.cflLimit = v;
}

template <class Grid>
double Solver<Grid>::vofCflLimit() const {
  return vofCflLimit_;
}

template <class Grid>
void Solver<Grid>::requireVofGeometry(const char* who) {
  if constexpr (Grid::collocated) {
    // Rung V8 scope, re-checked here because `set_solid` can follow `enable_vof`.
    if (hasSolid_)
      throw std::runtime_error(
          std::string(who) +
          ": geometric VoF on SolverColocated (rung V8) is ALL-FLUID only. The cut-cell colour "
          "transport (rung V5a) is validated on the STAGGERED solver.");
  }
  if (!hasSolid_ || vofAdv_.hasGeometry())
    return;
  std::string m(who);
  m += ": an immersed solid is present but the colour block has no cut-cell geometry. Rung V5a "
       "needs the cut-cell openness, i.e. set_solid(sdf, cutcell_pressure=True) (the staircase "
       "pressure operator has no face openness to weight the geometric fluxes with).";
  throw std::runtime_error(m);
}

template <class Grid>
bool Solver<Grid>::vofHasGeometry() const {
  return vofAdv_.hasGeometry();
}

template <class Grid>
void Solver<Grid>::setVofCutFluxClamp(bool on) {
  vofAdv_.cutFluxClamp = on;
}

template <class Grid>
bool Solver<Grid>::vofCutFluxClamp() const {
  return vofAdv_.cutFluxClamp;
}

template <class Grid>
void Solver<Grid>::setVofSolidColourZero(bool on) {
  vofSolidZero_ = on;
}

template <class Grid>
bool Solver<Grid>::vofSolidColourZero() const {
  return vofSolidZero_;
}

template <class Grid>
std::vector<double> Solver<Grid>::getVofFilledColour() {
  if (!vofEnabled_)
    throw std::runtime_error("vof_filled_color: VoF is not enabled");
  bridgeColourToVof();
  CCField t("vofFilled", n_);
  copyInner(t, e_, G, CCConst(vofAdv_.colour()), e3_, kVofG);
  return gatherInner(t);
}

template <class Grid>
std::vector<double> Solver<Grid>::getVofGeometry(int which) {
  if (!vofEnabled_)
    throw std::runtime_error("vof_geometry: VoF is not enabled (needs enable_vof)");
  if (which < 0 || which > 4)
    throw std::runtime_error("vof_geometry: `which` must be 0..4");
  // ISSUES sweep item 4. An ALL-FLUID VoF solver has no cut-cell geometry block, but the
  // geometry it would carry is not undefined -- it is the trivial one, and it is exactly what
  // the V1 transport kernels execute: every cell fully fluid (eps = 1), every face fully open
  // (o = 1), no solid (kind = 0). Returning it lets ONE diagnostic --
  // `vof_geometry(0) * (1 - get_vof())` for the gas volume, say -- serve a packed scene and its
  // all-fluid control, instead of forcing the caller to branch on `vof_has_geometry()` and
  // synthesise the ones itself (which is what examples/bubble-through-packing had to do).
  if (!vofAdv_.hasGeometry())
    return std::vector<double>((std::size_t)nx_ * ny_ * nz_, which == 4 ? 0.0 : 1.0);
  CCField t("vofGeom", n_);
  CCConst src;
  if (which == 0)
    src = CCConst(vofAdv_.epsFraction());
  else if (which < 4)
    src = CCConst(vofAdv_.faceOpenness(which - 1));
  else
    src = CCConst(vofAdv_.kindDouble());
  copyInner(t, e_, G, src, e3_, kVofG);
  return gatherInner(t);
}

template <class Grid>
void Solver<Grid>::vofExchangeScalar(CCField f) {
  const bool px = vofAxisPeriodic(0), py = vofAxisPeriodic(1), pz = vofAxisPeriodic(2);
  vofExchangeHalo(f);
  if (px && py && pz)
    return;
  const I3 gs = vofGlobalSize(), org = vofOrigin();
  vof::clampFill(f, I3{e3_.x, e3_.y, e3_.z}, kVofG, org, gs, px, py, pz);
}

template <class Grid>
double Solver<Grid>::vofTick() const {
  if (!vofTiming_)
    return 0.0;
  // As phaseTick(): the step's device work is on the default instance, so its fence times it; a
  // global fence would also wait on the side factor (X) and bill it to the stage (curvature).
  CCExec().fence("peclet::flow::vof_tick");
  return vof::WyAdvector::wallSeconds();
}

template <class Grid>
void Solver<Grid>::vofAdd(double& acc, double t0) {
  if (!vofTiming_)
    return;
  CCExec().fence("peclet::flow::vof_add");  // as vofTick()
  acc += vof::WyAdvector::wallSeconds() - t0;
}

}  // namespace peclet::flow

#include "flow_ibm_vof_advect.hpp"
#include "flow_ibm_vof_bc.hpp"
#include "flow_ibm_vof_blocks.hpp"
#include "flow_ibm_vof_forces.hpp"
#include "flow_ibm_vof_wetting.hpp"

#endif  // PECLET_FLOW_FLOW_IBM_VOF_HPP
