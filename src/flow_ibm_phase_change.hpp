/// @file
/// @brief flow — IbmSolver phase change, setup and diagnostics: enable_phase_change and its
/// setters, interface area, budget values, the divergence source / sink and the step driver
/// (applyPhaseChange, phaseChangeStep).
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own. The pc* machinery lives in two parts this
/// file includes at its bottom: flow_ibm_phase_change_interface.hpp (interface build and regress)
/// and flow_ibm_phase_change_thermal.hpp (thermal mask, carry and budget).
#ifndef PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_HPP
#define PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::enablePhaseChange(double rhoG, double rhoL, double hlv) {
  if constexpr (Grid::collocated)
    throw std::runtime_error(
        "enable_phase_change: rungs P0/P1 are STAGGERED-ONLY (the collocated variable-density "
        "pair has not been composed with the divergence-source deposit).");
  enableVof();
  if (hasSolid_)
    throw std::runtime_error(
        "enable_phase_change: an immersed solid is out of scope at rungs P0/P1 (the source "
        "deposit and the regression would need the solid-clipped flux polygons of rung V5a's "
        "follow-on). Use an all-fluid set_pressure_geometry.");
  if (vofMomEnabled_)
    throw std::runtime_error(kVofMomPhaseChangeMsg);
  if (!(rhoG > 0.0) || !(rhoL > 0.0))
    throw std::runtime_error("enable_phase_change: both phase densities must be > 0");
  if (!(hlv > 0.0))
    throw std::runtime_error("enable_phase_change: the latent heat h_lv must be > 0");
  pcRhoGPhys_ = rhoG;
  pcRhoLPhys_ = rhoL;
  pcHlvPhys_ = hlv;
  pcRefreshUnits();
  // WO-P23: phase change and WO-R2 item 4's wisp guard are NOT compatible, and the measurement
  // is in the findings. `enable_vof` sets `WyAdvector::wispEps = 1e-8`, which makes the advector
  // treat a cell with `C <= 1e-8` as a PURE phase for reconstruction and flux. The phase-change
  // driver needs the colour it reconstructs a plane from, deposits a source behind and pins a
  // Dirichlet row in to be the colour that is actually advected; over the band
  // `1e-12 < C < 1e-8` the two disagree, and on a CURVED interface that diverges the run — the
  // P3 Scriven bubble at Ja = 0.5 reads `R(t)` error 48 % and trips the study's dt-collapse guard
  // at step 34, against 2.002 % and 80 clean steps with the guard off. Sharing the tolerance
  // (`pcEffInterfaceEps` / `pcEffPureEps`) is necessary but not sufficient: it fixes the planar
  // gates and moves the Scriven blow-up from step 34 to step ~200 of 80-worth of physical time,
  // and only `wispEps = 0` removes it. So phase change turns the guard off, loudly, and
  // `set_vof_wisp_eps` after `enable_phase_change` is the deliberate override.
  setVofWispEps(0.0);
  pcMdot_ = addField("mdot");
  pcSrc_ = addField("pc_source");
  if (pcArea_.extent(0) != n_) {
    pcArea_ = CCField("pc_area", n_);
    pcNrm_[0] = CCField("pc_nx", n_);
    pcNrm_[1] = CCField("pc_ny", n_);
    pcNrm_[2] = CCField("pc_nz", n_);
    pcDep_ = CCField("pc_dep", n_);
    pcTgt_ = CCField("pc_tgt", n_);
    pcCnew_ = CCField("pc_cnew", n_);
    pcDefic_ = CCField("pc_defic", n_);
  }
  pcEnabled_ = true;
}

template <class Grid>
bool Solver<Grid>::phaseChangeEnabled() const {
  return pcEnabled_;
}

template <class Grid>
void Solver<Grid>::setMassFluxUniform(double v) {
  requirePhaseChange("set_mass_flux_uniform");
  requireScalesPinned("set_mass_flux_uniform", true);
  Kokkos::deep_copy(pcMdot_, v * u_.mdotToInt());  // `v * 1.0` in cell units
  pcThermal_ = false;
}

template <class Grid>
void Solver<Grid>::setMassFlux(const std::vector<double>& v) {
  requirePhaseChange("set_mass_flux");
  requireScalesPinned("set_mass_flux", true);
  const double k = u_.mdotToInt();
  if (k != 1.0) {
    std::vector<double> vi(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      vi[i] = v[i] * k;
    scatterInner(pcMdot_, vi);
  } else {
    scatterInner(pcMdot_, v);
  }
  fillPropGhosts(pcMdot_);
  pcThermal_ = false;
}

template <class Grid>
void Solver<Grid>::requireScalesPinned(const char* who, bool needRho) const {
  if (!u_.physical)
    return;
  if (!u_.tRefSet || (needRho && !u_.rhoRefSet))
    throw std::runtime_error(
        std::string(who) +
        ": under a physical domain this writes a dimensional value into a field, converted once "
        "with the reference scales; call set_rho and set_dt first (the first of each pins the "
        "scale, and a field converted before that would be left in the wrong units)");
}

template <class Grid>
void Solver<Grid>::pcRefreshUnits() {
  // Every factor is exactly 1.0 in cell units, so each line is `x = x_phys * 1.0` there.
  pcRhoG_ = pcRhoGPhys_ * u_.rhoToInt();
  pcRhoL_ = pcRhoLPhys_ * u_.rhoToInt();
  pcHlv_ = pcHlvPhys_ * u_.latentToInt();
  pcKg_ = pcKgPhys_ * u_.condToInt();
  pcKl_ = pcKlPhys_ * u_.condToInt();
  pcRint_ = pcRintPhys_ * u_.rintToInt();
  pcRcpG_ = pcRcpGPhys_ * u_.rcpToInt();
  pcRcpL_ = pcRcpLPhys_ * u_.rcpToInt();
  if (pcEnergy_) {  // the consumers that cached the old internal values
    if (vofEnergy_.initialized())
      vofEnergy_.setPhaseRcp(pcRcpG_, pcRcpL_);
    pcUpdateEnergyProps();
  }
}

template <class Grid>
void Solver<Grid>::setPhaseChangeThermal(const std::string& tname, double Tsat, double kg,
                                         double kl, double Rint) {
  requirePhaseChange("set_phase_change_thermal");
  if (!hasScalar(tname))
    throw std::runtime_error("set_phase_change_thermal: no scalar named '" + tname +
                             "' (call add_scalar first)");
  if (isCutcellScalar(tname))
    throw std::invalid_argument("set_phase_change_thermal: '" + tname +
                                "' is a cut-cell scalar; the phase-change energy path takes a "
                                "legacy scalar only (doc/scalar_ibm_design.md §8.1)");
  pcTName_ = tname;
  pcTsat_ = Tsat;  // a temperature: never rescaled
  pcKgPhys_ = kg;
  pcKlPhys_ = kl;
  pcRintPhys_ = Rint;
  pcRefreshUnits();
  pcThermal_ = true;
  scalarDirichletMask(tname);  // allocate the per-cell Dirichlet mask + value fields
  pcUpdateThermalMask();
}

template <class Grid>
void Solver<Grid>::setPhaseChangeThermalOff() {
  pcThermal_ = false;
}

template <class Grid>
void Solver<Grid>::setPhaseChangePlaneDirichlet(bool on) {
  pcPlaneDir_ = on;
}

template <class Grid>
bool Solver<Grid>::phaseChangePlaneDirichlet() const {
  return pcPlaneDir_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeQuadraticFit(bool on) {
  pcQuadFit_ = on;
}

template <class Grid>
bool Solver<Grid>::phaseChangeQuadraticFit() const {
  return pcQuadFit_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeArea(int mode) {
  if (mode < 0 || mode > 7)
    throw std::runtime_error(
        "set_phase_change_area: mode must be 0 (PLIC/MYC), 1 (cascade metric), 2 (cascade "
        "normal), 3 (cascade footprint) or 4-7 (the joined marching-tetrahedra sheet: 4 colour/"
        "centroid, 5 colour/split, 6 PLIC-distance/centroid, 7 PLIC-distance/split)");
  pcAreaMode_ = mode;
}

template <class Grid>
int Solver<Grid>::phaseChangeArea() const {
  return pcAreaMode_;
}

template <class Grid>
double Solver<Grid>::vofInterfaceArea() {
  if (!vofEnabled_)
    throw std::runtime_error("vof_interface_area: VoF is not enabled (call enable_vof first)");
  bridgeColourToVof();
  double a = 0.0;
  if (pcAreaMode_ == vof::kAreaPlic) {
    const I3 e3 = I3{e3_.x, e3_.y, e3_.z};
    const int g = kVofG;
    const long sy = e3.x, sz = (long)e3.x * e3.y;
    CCConst c = CCConst(vofAdv_.colour());
    const double eps = pcEffInterfaceEps();
    // The PHYSICAL polygon area in hRef^2 (V5.1), as the phase-change build takes it: on box cells
    // the unit-cube `plicArea` is not an area at all. Bit-identical on cubic cells (det = s = 1).
    const vof::VofMetric gme = u_.vofMetric();
    Kokkos::parallel_reduce(
        "peclet::flow::vof_area_plic",
        MDRange3<CCExec>(CCExec(), {g, g, g}, {g + nx_, g + ny_, g + nz_}),
        KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
          const long i = (long)x + (long)y * e3.x + (long)z * sz;
          if (!vof::pcIsInterfacial(c(i), eps))
            return;
          double st[27];
          for (int kk = -1; kk <= 1; ++kk)
            for (int jj = -1; jj <= 1; ++jj)
              for (int ii = -1; ii <= 1; ++ii)
                st[vof::plicSt(ii + 1, jj + 1, kk + 1)] = c(i + ii + jj * sy + kk * sz);
          double m[3];
          vof::mycNormal(st, m);
          acc += vof::plicAreaMetric(m[0], m[1], m[2], vof::plicAlpha(m[0], m[1], m[2], c(i)), gme);
        },
        a);
    Kokkos::fence();
  } else {
    a = pcAreaCascadeCompute().area;
  }
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double gsum = 0.0;
    MPI_Allreduce(&a, &gsum, 1, MPI_DOUBLE, MPI_SUM, comm_);
    a = gsum;
  }
#endif
  return a * u_.areaToPhys();  // hRef^2 -> the caller's area (exactly 1.0 in cell units)
}

template <class Grid>
vof::VofInterfaceArea::Stats Solver<Grid>::pcAreaCascadeCompute() {
  if (pcAreaMode_ >= vof::kAreaMcColour) {
    if (!pcAreaMc_.ready())
      pcAreaMc_.init(nx_, ny_, nz_, kVofG);
    pcAreaMc_.interfaceEps = pcEffInterfaceEps();
    const auto m = pcAreaMc_.compute(vofAdv_.colour(), pcAreaMode_);
    vof::VofInterfaceArea::Stats s;
    s.interfacial = m.cells;
    s.hf = m.cells - m.orphanCells;  // the cells the flux integral can actually use
    s.hfMixed = 0;
    s.pv = 0;
    s.noEstimate = m.orphanCells;
    s.area = m.area;
    pcMcOrphanArea_ = m.orphanArea;
    return s;
  }
  pcMcOrphanArea_ = 0.0;
  if (!pcAreaC_.ready())
    pcAreaC_.init(nx_, ny_, nz_, kVofG);
  pcAreaC_.interfaceEps = pcEffInterfaceEps();
  pcAreaC_.pureEps = vofAdv_.wispEps;
  return pcAreaC_.compute(vofAdv_.colour(), pcAreaMode_);
}

template <class Grid>
SField Solver<Grid>::pcAreaCascadeField() const {
  return (pcAreaMode_ >= vof::kAreaMcColour) ? pcAreaMc_.area() : pcAreaC_.area();
}

template <class Grid>
void Solver<Grid>::setPhaseChangeEnergy(double rcpGas, double rcpLiquid) {
  requirePhaseChange("set_phase_change_energy");
  if (!pcThermal_)
    throw std::runtime_error(
        "set_phase_change_energy: call set_phase_change_thermal first (the consistent transport "
        "is for the energy scalar it names)");
  if (!(rcpGas > 0.0) || !(rcpLiquid > 0.0))
    throw std::runtime_error("set_phase_change_energy: both phase rho*c_p must be > 0");
  pcRcpGPhys_ = rcpGas;
  pcRcpLPhys_ = rcpLiquid;
  pcRefreshUnits();  // pcEnergy_ is not yet set here, so this only derives the constants
  if (pcKcell_.extent(0) != n_) {
    pcKcell_ = CCField("pc_k", n_);
    pcRcp_ = CCField("pc_rcp", n_);
  }
  ScalarField& sc = scalarField(pcTName_);
  sc.energy = true;
  sc.kcell = pcKcell_;
  sc.rcp = pcRcp_;
  if (!vofEnergy_.initialized())
    vofEnergy_.init(vofAdv_, pcRcpG_, pcRcpL_);
  else
    vofEnergy_.setPhaseRcp(pcRcpG_, pcRcpL_);
  vofEnergy_.exchange = [this](CCField f) { this->vofExchangeScalar(f); };
  pcEnergy_ = true;
  pcUpdateEnergyProps();
}

template <class Grid>
void Solver<Grid>::setPhaseChangeEnergyMuscl(bool on) {
  vofEnergy_.energyMuscl = on;
}

template <class Grid>
bool Solver<Grid>::phaseChangeEnergyMuscl() const {
  return vofEnergy_.energyMuscl;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeEnergyOff() {
  pcEnergy_ = false;
  if (!pcTName_.empty() && hasScalar(pcTName_))
    scalarField(pcTName_).energy = false;
}

template <class Grid>
bool Solver<Grid>::phaseChangeEnergy() const {
  return pcEnergy_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeBudget(bool on) {
  requirePhaseChange("set_phase_change_budget");
  pcBudgetOn_ = on;
  if (on && pcClsPrev_.extent(0) != n_) {
    pcClsPrev_ = CCField("pc_cls_prev", n_);
    Kokkos::deep_copy(pcClsPrev_, -1.0);  // "no previous step": the first call counts no changes
  }
}

template <class Grid>
bool Solver<Grid>::phaseChangeBudget() const {
  return pcBudgetOn_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeCarryConserve(bool on) {
  requirePhaseChange("set_phase_change_carry_conserve");
  pcCarryConserve_ = on;
  if (on && pcCarrySrc_.extent(0) != n_) {
    pcCarrySrc_ = CCField("pc_carry_src", n_);
    Kokkos::deep_copy(pcCarrySrc_, 0.0);
  }
}

template <class Grid>
bool Solver<Grid>::phaseChangeCarryConserve() const {
  return pcCarryConserve_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeFitCurvature(double kappa) {
  requirePhaseChange("set_phase_change_fit_curvature");
  pcFitKappa_ = kappa / u_.curvToPhys();
}

template <class Grid>
double Solver<Grid>::phaseChangeFitCurvature() const {
  return pcFitKappa_ * u_.curvToPhys();
}

template <class Grid>
void Solver<Grid>::setPhaseChangeEnergyOrder(int order) {
  requirePhaseChange("set_phase_change_energy_order");
  if (order != 1 && order != 2)
    throw std::runtime_error("set_phase_change_energy_order: order must be 1 or 2");
  setPhaseChangeMdotOperator(order == 2);
  setPhaseChangeGfmOrder(order);
  setPhaseChangeCurvatureDistance(order == 2);
  setPhaseChangeCarryConserve(order == 2);
}

template <class Grid>
int Solver<Grid>::phaseChangeEnergyOrder() const {
  return (pcMdotOperator_ && pcGfmOrder_ == 2 && pcCurvDist_ && pcCarryConserve_) ? 2 : 1;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeMdotOperator(bool on) {
  requirePhaseChange("set_phase_change_mdot_operator");
  if (on && pcRint_ != 0.0 && !pcThermal_)
    throw std::runtime_error("set_phase_change_mdot_operator: needs the thermal mass flux");
  pcMdotOperator_ = on;
  if (on && pcMdotFit_.extent(0) != n_)
    pcMdotFit_ = CCField("pc_mdot_fit", n_);
}

template <class Grid>
bool Solver<Grid>::phaseChangeMdotOperator() const {
  return pcMdotOperator_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeGfmOrder(int order) {
  requirePhaseChange("set_phase_change_gfm_order");
  if (order != 1 && order != 2)
    throw std::runtime_error("set_phase_change_gfm_order: order must be 1 or 2");
  pcGfmOrder_ = order;
}

template <class Grid>
int Solver<Grid>::phaseChangeGfmOrder() const {
  return pcGfmOrder_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeCurvatureDistance(bool on) {
  requirePhaseChange("set_phase_change_curvature_distance");
  pcCurvDist_ = on;
  if (on && pcKappa_.extent(0) != n_)
    pcKappa_ = CCField("pc_kappa", n_);
  pcMaskFresh_ = false;  // the row geometry has to be rebuilt with (or without) the curvature
}

template <class Grid>
bool Solver<Grid>::phaseChangeCurvatureDistance() const {
  return pcCurvDist_;
}

template <class Grid>
void Solver<Grid>::setPhaseChangeDepositFallback(bool on) {
  requirePhaseChange("set_phase_change_deposit_fallback");
  pcDepositFallback_ = on;
}

template <class Grid>
bool Solver<Grid>::phaseChangeDepositFallback() const {
  return pcDepositFallback_;
}

template <class Grid>
double Solver<Grid>::phaseChangeQOperator() const {
  return pcQOperator_ * u_.powerToPhys();
}

template <class Grid>
double Solver<Grid>::phaseChangeQOrphan() const {
  return pcQOrphan_ * u_.powerToPhys();
}

template <class Grid>
double Solver<Grid>::phaseChangeCarryDeposited() const {
  return pcCarryDeposited_ * pcLedgerEnergyToPhys();
}

template <class Grid>
double Solver<Grid>::phaseChangeCarryLost() const {
  return pcCarryLost_ * pcLedgerEnergyToPhys();
}

template <class Grid>
double Solver<Grid>::pcLedgerEnergyToPhys() const {
  // A per-cell sum of rcp' (T - T_ref), cell volume left out: an energy with the consistent
  // transport (internal energy unit x the cell volume in hRef^3), and with the constant-
  // diffusivity scalar — whose ledgers weight by 1 instead of rho c_p — a temperature x volume.
  return (pcEnergy_ ? u_.energyToPhys() : u_.volToPhys()) * u_.vol;
}

template <class Grid>
typename Solver<Grid>::PhaseChangeBudget Solver<Grid>::phaseChangeBudgetValues() const {
  PhaseChangeBudget b = pcBudget_;
  const double ke = pcLedgerEnergyToPhys();
  // the GFM fluxes are sums of FACE fluxes k' o (dT)/theta: a power (per time: divide the
  // energy unit by tRef), with no cell-volume factor
  const double kq = pcEnergy_ ? u_.powerToPhys() : u_.volToPhys() * u_.divToPhys();
  b.hOpen *= ke;
  b.hOpenNew *= ke;
  b.hLiquid *= ke;
  b.hMasked *= ke;
  b.dEoverwrite *= ke;
  b.dEoverwriteNew *= ke;
  b.eEnter *= ke;
  b.eLeave *= ke;
  b.qGfm *= kq;
  b.qBehind *= kq;
  return b;
}

template <class Grid>
double Solver<Grid>::pcBandDivergence() {
  const C3 e = e_;
  const long sx = 1, sy = e_.x, sz = (long)e_.x * e_.y;
  CCConst c = CCConst(cField_), U = CCConst(C[0].u), V = CCConst(C[1].u), W = CCConst(C[2].u);
  CCConst ox = CCConst(ox_), oy = CCConst(oy_), oz = CCConst(oz_);
  const double eps = pcEffInterfaceEps();
  double m = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_band_div",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
        const long i = (long)x + (long)y * sy + (long)z * sz;
        if (!vof::pcIsInterfacial(c(i), eps))
          return;
        const double d = (ox(i + sx) * U(i + sx) - ox(i) * U(i)) +
                         (oy(i + sy) * V(i + sy) - oy(i) * V(i)) +
                         (oz(i + sz) * W(i + sz) - oz(i) * W(i));
        acc = Kokkos::fmax(acc, Kokkos::fabs(d));
      },
      Kokkos::Max<double>(m));
  Kokkos::fence();
  return Kokkos::fmax(m, 0.0);
}

template <class Grid>
void Solver<Grid>::pcUpdateEnergyProps() {
  if (!pcEnergy_)
    return;
  const C3 e = e_;
  CCField kf = pcKcell_, rf = pcRcp_;
  CCConst c = CCConst(cField_);
  const double kg = pcKg_, kl = pcKl_, rg = pcRcpG_, rl = pcRcpL_;
  Kokkos::parallel_for(
      "peclet::flow::pc_energy_props",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const double cl = Kokkos::fmin(Kokkos::fmax(c(i), 0.0), 1.0);
        kf(i) = vof::pcPhaseMix(kg, kl, cl);
        rf(i) = vof::pcPhaseMix(rg, rl, cl);
      });
  Kokkos::fence();
  fillPropGhosts(pcKcell_);
  fillPropGhosts(pcRcp_);
}

template <class Grid>
void Solver<Grid>::setDivergenceSource(const std::vector<double>& v) {
  requireScalesPinned("set_divergence_source", false);
  if (pcUser_.extent(0) != n_)
    pcUser_ = addField("div_source");
  const double k = u_.divToInt();  // S' = S * tRef (exactly 1.0 in cell units)
  if (k != 1.0) {
    std::vector<double> vi(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      vi[i] = v[i] * k;
    scatterInner(pcUser_, vi);
  } else {
    scatterInner(pcUser_, v);
  }
  fillPropGhosts(pcUser_);
  pcHasUser_ = true;
}

template <class Grid>
void Solver<Grid>::clearDivergenceSource() {
  pcHasUser_ = false;
}

template <class Grid>
void Solver<Grid>::setDivergenceSink(const std::vector<double>& w) {
  requirePhaseChange("set_divergence_sink");
  if (pcSink_.extent(0) != n_)
    pcSink_ = addField("div_sink");
  scatterInner(pcSink_, w);
  fillPropGhosts(pcSink_);
  const C3 e = e_;
  CCConst wv = CCConst(pcSink_);
  double acc = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_sink_weight",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& a) {
        a += wv((long)x + (long)y * e.x + (long)z * (long)e.x * e.y);
      },
      acc);
  Kokkos::fence();
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g = 0;
    MPI_Allreduce(&acc, &g, 1, MPI_DOUBLE, MPI_SUM, comm_);
    acc = g;
  }
#endif
  if (!(acc > 0.0))
    throw std::runtime_error("set_divergence_sink: the weights must have a positive global sum");
  pcSinkW_ = acc;
  pcHasSink_ = true;
}

template <class Grid>
void Solver<Grid>::clearDivergenceSink() {
  pcHasSink_ = false;
}

template <class Grid>
void Solver<Grid>::applyPhaseChange(double dtPhysArg) {
  const double dt = dtPhysArg * u_.timeToInt();
  requirePhaseChange("apply_phase_change");
  pcBuildInterface();
  pcScatterSource();
  pcRegress(dt);
  pcUpdateEnergyProps();
  pcUpdateThermalMask();
  // WO-P3f: the a-priori half of the energy-budget instrument. With no energy solve to bracket,
  // `pcBudgetPost` on the CURRENT temperature and the just-rebuilt plane geometry answers the
  // one question an exact-state probe can ask of the energy side: how much heat do the
  // plane-anchored rows draw across this interface, against the `mdot h_lv A_Gamma` the SAME
  // fields make the regression book? Inert unless `set_phase_change_budget(true)` ran.
  if (pcBudgetOn_ && pcThermal_ && pcClsPrev_.extent(0) == n_) {
    ScalarField& sc = scalarField(pcTName_);
    if (sc.dmask.extent(0) == n_)
      pcBudgetPost(sc);
  }
}

template <class Grid>
void Solver<Grid>::phaseChangeStep() {
  if (!pcEnabled_)
    return;
  pcBuildInterface();
  pcScatterSource();
  pcRegress(dt_);
}

template <class Grid>
typename Solver<Grid>::PhaseChangeDiagnostics Solver<Grid>::phaseChangeDiagnostics() {
  requirePhaseChange("phase_change_diagnostics");
  PhaseChangeDiagnostics d = pcDiag_;
  // colour extrema of the CURRENT field (the regression's own boundedness read-out)
  CCConst c = CCConst(cField_);
  const C3 e = e_;
  double mn = 1e300, mx = -1e300;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_extrema",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& lo, double& hi) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        lo = Kokkos::fmin(lo, c(i));
        hi = Kokkos::fmax(hi, c(i));
      },
      Kokkos::Min<double>(mn), Kokkos::Max<double>(mx));
  Kokkos::fence();
  d.minC = mn;
  d.maxC = mx;
  d.bandDiv = pcBandDivergence();
  if (pcEnergy_ && vofEnergy_.initialized())
    vofEnergy_.extrema(d.Tmin, d.Tmax);
  // To the caller's units (every factor exactly 1.0 in cell units; counts, colours and
  // temperatures are unit-free). The colour ledger is a liquid VOLUME: colour x cell volume.
  const double km = u_.mdotToPhys(), ka = u_.areaToPhys(), kq = u_.powerToPhys(),
               kv = u_.volToPhys() * u_.vol, kd = u_.divToPhys();
  d.mdotMin *= km;
  d.mdotMax *= km;
  d.mdotMean *= km;
  d.mdotFit *= km;
  d.area *= ka;
  d.areaOrphan *= ka;
  d.qOperator *= kq;
  d.qOrphan *= kq;
  d.removedVolume *= kv;
  d.redistributed *= kv;
  d.unresolved *= kv;
  d.sourceSum *= kd;
  d.bandDiv *= kd;
  return d;
}

}  // namespace peclet::flow

#include "flow_ibm_phase_change_interface.hpp"
#include "flow_ibm_phase_change_thermal.hpp"

#endif  // PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_HPP
