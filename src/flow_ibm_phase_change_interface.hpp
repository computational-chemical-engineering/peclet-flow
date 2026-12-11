/// @file
/// @brief flow — IbmSolver phase change, the interface: the build inputs, the interface build
/// (mass flux, PLIC areas, normals; kernel `pc_build`), the divergence source and the interface
/// regression, the curvature and the in-domain mask.
///
/// Out-of-line member definitions of peclet::flow::Solver, one part of the phase-change domain
/// header flow_ibm_phase_change.hpp (declarations, docstrings and the class state live in
/// flow_ibm.hpp), which includes this file at its bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_INTERFACE_HPP
#define PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_INTERFACE_HPP

namespace peclet::flow {

template <class Grid>
bool Solver<Grid>::pcBuildInputs() {
  // WO-P23 (a defect found in the P0/P1 code): the gradient fit reads the temperature at +-2, so
  // the energy scalar's ghost band has to be VALID here. `set_field` and the coupling drivers
  // write inner cells only, and `advanceScalars` fills the ghosts at its END — so the FIRST
  // `apply_phase_change` / `step` of every run fitted its one-sided gradients against a band of
  // zeros. Measured on the P2 sucking-interface kernel probe (an exact analytic state, no time
  // stepping, quasi-2D so the y/z ghosts are inside the 5^3 stencil): mdot came out
  // **8.16 against the exact 18.48**, a 56 % error that did NOT converge under refinement,
  // because the transverse ghost samples are counted as pure liquid at T = 0 and pull the fit
  // towards zero. One line, and it is a correctness fix, not a tolerance.
  if (pcThermal_)
    scalarFillGhosts(scalarField(pcTName_));
  // WO-P3g item 1: the operator-flux `mdot` reads the very rows the energy solve uses, so the
  // Dirichlet mask, the plane geometry and (item 3) the curvature must belong to the colour this
  // build reconstructs from. In the COUPLED step they already do — `pcUpdateThermalMask` runs at
  // the bottom of `step()` on exactly this colour, and nothing has touched it since — so this
  // costs nothing there. After `set_vof` / `set_field`, i.e. in the one-shot `apply_phase_change`
  // probe, they do not, and rebuilding here is what makes the probe measure the same operator the
  // run does.
  if (pcMdotOperator_ && pcThermal_ && !pcMaskFresh_) {
    pcUpdateEnergyProps();
    pcUpdateThermalMask();
  }
  // WO-P3c: the cascade-consistent interfacial area, computed on the colour field's OWN g = 3
  // block (the height columns reach +-3, which the G = 2 phase-change block does not carry) and
  // copied back onto the inner region. Inert at `pcAreaMode_ == kAreaPlic`: the kernel below then
  // takes the branch it always took, and `pcAreaCg2_` is never even allocated.
  const bool cascadeArea = (pcAreaMode_ != vof::kAreaPlic);
  if (cascadeArea) {
    if (pcAreaCg2_.extent(0) != n_)
      pcAreaCg2_ = CCField("pc_area_cascade", n_);
    bridgeColourToVof();
    const auto as = pcAreaCascadeCompute();
    pcDiag_.areaHf = as.hf + as.hfMixed;
    pcDiag_.areaPv = as.pv;
    pcDiag_.areaNone = as.noEstimate;
    pcDiag_.areaOrphan = pcMcOrphanArea_;
    copyInner(pcAreaCg2_, e_, G, CCConst(pcAreaCascadeField()), e3_, kVofG);
  }
  return cascadeArea;
}

template <class Grid>
void Solver<Grid>::pcOperatorDomain(bool opMode, bool opEnergy) {
  // UNITS. Without the consistent energy transport the operator flux below is built from the
  // scalar's DIFFUSIVITY, i.e. it is the heat divided by an implicit rho c_p = 1 — one unit of
  // the solver's internal system, which is a different physical heat capacity in every unit
  // system. In cell units that is the shipped (and gated) behaviour and stays; under an armed
  // extent it has no physical meaning, so the combination is refused rather than guessed.
  if (opMode && !opEnergy && u_.physical)
    throw std::runtime_error(
        "set_phase_change_mdot_operator / set_phase_change_energy_order(2) under a physical "
        "domain need set_phase_change_energy(True, rho_cp_gas, rho_cp_liquid): without it the "
        "operator's interfacial heat is a diffusivity flux with an implicit rho*c_p of one "
        "internal unit, which is not a physical heat capacity");
  if (opMode)
    pcBuildInDomain();
}

template <class Grid>
void Solver<Grid>::pcMdotExtrema(long nIface) {
  const C3 e = e_;
  const long sz = (long)e_.x * e_.y;
  // extrema of mdot over interfacial cells
  double mn = 0.0, mx = 0.0;
  if (nIface > 0) {
    mn = 1e300;
    mx = -1e300;
    CCConst md = CCConst(pcMdot_), ar = CCConst(pcArea_);
    Kokkos::parallel_reduce(
        "peclet::flow::pc_mdot_extrema",
        MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
        KOKKOS_LAMBDA(int x, int y, int z, double& lo, double& hi) {
          const long i = (long)x + (long)y * e.x + (long)z * sz;
          if (ar(i) > 0.0) {
            lo = Kokkos::fmin(lo, md(i));
            hi = Kokkos::fmax(hi, md(i));
          }
        },
        Kokkos::Min<double>(mn), Kokkos::Max<double>(mx));
    Kokkos::fence();
  }
  pcDiag_.mdotMin = mn;
  pcDiag_.mdotMax = mx;
}

template <class Grid>
void Solver<Grid>::pcExchangeInterfaceGhosts() {
  // The exchange that makes the two consumers decomposition-independent. `fillGhosts` is the
  // halo/periodic base; on a NON-periodic domain face the periodic wrap would import the far
  // side's interface as a phantom source/deficit donor, so those ghosts are zeroed.
  fillGhosts(pcMdot_);
  fillGhosts(pcArea_);
  fillGhosts(pcDep_);
  fillGhosts(pcTgt_);
  for (int d = 0; d < 3; ++d)
    fillGhosts(pcNrm_[d]);
  pcZeroDomainGhosts(pcMdot_);
  pcZeroDomainGhosts(pcArea_);
  pcZeroDomainGhosts(pcDep_);
  pcZeroDomainGhosts(pcTgt_);
  for (int d = 0; d < 3; ++d)
    pcZeroDomainGhosts(pcNrm_[d]);
}

template <class Grid>
void Solver<Grid>::pcBuildInterface() {
  const bool cascadeArea = pcBuildInputs();
  CCConst areaCasc = CCConst(cascadeArea ? pcAreaCg2_ : pcMdot_);
  const C3 e = e_;
  const long sy = e_.x, sz = (long)e_.x * e_.y;
  CCField mdot = pcMdot_, area = pcArea_, dep = pcDep_, tgt = pcTgt_;
  CCField nx = pcNrm_[0], ny = pcNrm_[1], nz = pcNrm_[2];
  CCConst c = CCConst(cField_);
  const bool thermal = pcThermal_;
  CCConst T = thermal ? CCConst(scalarField(pcTName_).c) : CCConst(cField_);
  const double eps = pcEffInterfaceEps(), pureEps = pcEffPureEps();
  const bool quad = pcQuadFit_;
  const bool depFallback = pcDepositFallback_;
  const double Tsat = pcTsat_, kg = pcKg_, kl = pcKl_, hlv = pcHlv_, Rint = pcRint_;
  const double kapPresc = pcFitKappa_;  // WO-P3f, 0 = the shipped (tangent-plane) distance
  const double rhoG = pcRhoG_, rhoL = pcRhoL_;
  // WO-P3g. `curvDist` (item 3) replaces the prescribed curvature by the V3 cascade's per-cell
  // one; `opMode` (item 1) replaces the least-squares fit by the energy operator's own flux, for
  // which the whole Dirichlet row set has to be readable inside the kernel.
  const bool curvDist = pcCurvDist_ && pcKappa_.extent(0) == n_;
  CCConst kapF = CCConst(curvDist ? pcKappa_ : pcMdot_);
  ScalarField* scT = thermal ? &scalarField(pcTName_) : nullptr;
  const bool opMode =
      pcMdotOperator_ && thermal && pcGphi_.extent(0) == n_ && scT->dmask.extent(0) == n_;
  const bool opEnergy = opMode && scT->energy && scT->kcell.extent(0) == n_;
  pcOperatorDomain(opMode, opEnergy);
  CCConst mkF = CCConst(opMode ? scT->dmask : pcMdot_);
  CCConst inD = CCConst(opMode ? pcInDomain_ : pcMdot_);
  CCConst kcF = CCConst(opEnergy ? scT->kcell : pcMdot_);
  CCConst oxF = CCConst(ox_), oyF = CCConst(oy_), ozF = CCConst(oz_);
  const double Dconst = thermal ? scT->D : 0.0, thMin = pcGfmThMin_, thMax = pcGfmThMax_;
  const int gfmOrder = pcGfmOrder_;
  // Phase 3 (V5, `flow/doc/anisotropic_vof.md` §7): the phase-change layer is where lengths,
  // areas and the cell VOLUME all enter at once.  `gme` is the per-axis metric; `vCell` the cell
  // volume in hRef^3.  Both are exactly 1 on every isotropic run.
  const vof::VofMetric gme = u_.vofMetric();
  const double vCell = u_.vol;
  CCField mdotFit = opMode ? pcMdotFit_ : pcMdot_;
  long nIface = 0, nFallback = 0;
  double sumArea = 0.0, sumMdot = 0.0, sumQ = 0.0, sumQorph = 0.0, sumMdotFitA = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_build", MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, long& nif, long& nfb, double& aacc, double& macc,
                    double& qacc, double& qorph, double& mfacc) {
        const long i = (long)x + (long)y * e.x + (long)z * sz;
        area(i) = 0.0;
        dep(i) = 0.0;
        tgt(i) = 0.0;
        nx(i) = 0.0;
        ny(i) = 0.0;
        nz(i) = 0.0;
        if (!vof::pcIsInterfacial(c(i), eps)) {
          if (thermal)
            mdot(i) = 0.0;
          return;
        }
        double st[27];
        for (int kk = -1; kk <= 1; ++kk)
          for (int jj = -1; jj <= 1; ++jj)
            for (int ii = -1; ii <= 1; ++ii)
              st[vof::plicSt(ii + 1, jj + 1, kk + 1)] = c(i + ii + jj * sy + kk * sz);
        double m[3];
        vof::mycNormal(st, m);
        const double al = vof::plicAlpha(m[0], m[1], m[2], c(i));
        // PHYSICAL area (V5.1) — `areaCasc` already carries the metric from its own driver.
        const double A = cascadeArea ? areaCasc(i) : vof::plicAreaMetric(m[0], m[1], m[2], al, gme);
        // The PHYSICAL unit normal and the PHYSICAL centre distance (V5.2): `s(m)` is the shape
        // factor of §2, exactly 1.0 at equal spacings, so both are today's values there.
        double n[3] = {1.0, 0.0, 0.0};
        const double sMet = vof::vofPhysNormal(m, gme, n);
        if (!(sMet > 0.0))
          return;
        const double phic = vof::pcCentreDistance(m[0], m[1], m[2], al) / sMet;
        // **WO-P3g item 1 — the area is a UNIT CONVERSION, not a term in the mass balance.**
        // The regression removes `dV = mdot A dt/rho_l` and the source deposits
        // `S = mdot A (1/rho_g - 1/rho_l)`, and with `mdot = q/(h_lv A)` BOTH are `A`-free:
        // `dV = q dt/(h_lv rho_l)`, `S = q (1/rho_g - 1/rho_l)/h_lv`. So a cell the AREA
        // ESTIMATOR gave nothing still has to evaporate the heat its Dirichlet rows draw, or
        // that heat is simply destroyed. Measured on the a-priori probe (exact sphere, R = 20,
        // Ja 0.5, area mode 6): **27.6 % of the operator's total interfacial heat sits on
        // interfacial cells with A = 0** -- the joined marching-tetrahedra sheet deposits each
        // triangle to the cell holding its centroid, so a band cell can carry an interface and
        // no area. `Aeff` is the unit conversion those cells use; the DIAGNOSTIC area
        // (`interface_area`) stays the geometric one, so `mdot_area` is unaffected.
        double Aeff = A;
        double md = mdot(i);
        if (thermal) {
          const double Tg = vof::pcInterfaceTemperature(Tsat, md, Rint);
          // WO-P3g item 3: the sample distance is measured to the CURVED interface, with the
          // curvature taken per cell from the V3 cascade (`curvDist`) or, as WO-P3f shipped it,
          // prescribed for the whole field. Bitwise unchanged when both are 0.
          const double kapFit = curvDist ? kapF(i) : kapPresc;
          vof::PcGradFit fg, fl;
          for (int dz = -2; dz <= 2; ++dz)
            for (int dy = -2; dy <= 2; ++dy)
              for (int dx = -2; dx <= 2; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0)
                  continue;
                // V5.2: the sample offset is PHYSICAL — `delta = H d` — because the fit models
                // T against the physical normal distance and returns a physical dT/dn.  With
                // index offsets the fitted gradient would be off by the shape factor `s(m)`.
                // `g.h = {1,1,1}` multiplies each component by 1.0.
                const double di[3] = {(double)dx, (double)dy, (double)dz};
                double dp[3];
                gme.toPhys(di, dp);
                const double w = vof::pcGradWeight(dp[0], dp[1], dp[2], n);
                if (!(w > 0.0))
                  continue;
                const long j = i + dx + dy * sy + dz * sz;
                const double cj = c(j);
                double phi = vof::pcOffsetDistance(phic, n, dp[0], dp[1], dp[2]);
                // WO-P3f: bitwise unchanged at kappaFit == 0 (the shipped default)
                if (kapFit != 0.0)
                  phi = vof::pcCurvedDistance(phi, dp[0], dp[1], dp[2], n, kapFit);
                if (cj <= pureEps && phi > 0.0)
                  vof::pcGradAdd(fg, w, phi, T(j), Tg);
                else if (cj >= 1.0 - pureEps && phi < 0.0)
                  vof::pcGradAdd(fl, w, phi, T(j), Tg);
              }
          md = quad ? vof::pcMassFlux(kg, vof::pcGradSolve2(fg), kl, vof::pcGradSolve2(fl), hlv)
                    : vof::pcMassFlux(kg, vof::pcGradSolve(fg), kl, vof::pcGradSolve(fl), hlv);
          // **WO-P3g item 1 — `mdot` from the ENERGY OPERATOR's own interfacial flux.**
          //
          // The rows the energy solve runs are `scalarMaskGfm2`'s, one per (pure cell, masked
          // neighbour) face; this gathers the SAME rows from the masked side and asks how much
          // heat they draw. Every ingredient is read from the state that solve used — the
          // Dirichlet mask, the face openness, `k(C)` and the plane geometry — and the plane this
          // kernel just reconstructed is bitwise the plane `pcUpdateThermalMask` stored (same
          // colour, same `mycNormal`/`plicAlpha`), so `theta` is identical to the row's own.
          //
          // What it buys: `mdot h_lv A = q` makes the heat the energy equation loses and the mass
          // the regression produces ONE discrete quantity (WO-P3f measured the shipped pair
          // disagreeing by 0.95…1.04), and `A` then cancels out of both the plane shift
          // `dV = mdot A dt/rho_l` and the divergence source — the interfacial area stops being a
          // term in the mass balance at all.
          if (opMode) {
            const long stq[3] = {1, sy, sz};
            double qsum = 0.0, csum = 0.0;
            for (int d = 0; d < 3; ++d)
              for (int sg = -1; sg <= 1; sg += 2) {
                const long pc = i + (long)sg * stq[d];
                if (mkF(pc) > 0.5)
                  continue;  // an identity row: it carries no Dirichlet coupling
                if (!(inD(pc) > 0.5))
                  continue;  // outside the global domain: no row exists there at all
                const double of = (d == 0)   ? ((sg > 0) ? oxF(i + 1) : oxF(i))
                                  : (d == 1) ? ((sg > 0) ? oyF(i + sy) : oyF(i))
                                             : ((sg > 0) ? ozF(i + sz) : ozF(i));
                if (!(of > 0.0))
                  continue;
                const double ofB = (d == 0)   ? ((sg > 0) ? oxF(pc + 1) : oxF(pc))
                                   : (d == 1) ? ((sg > 0) ? oyF(pc + sy) : oyF(pc))
                                              : ((sg > 0) ? ozF(pc + sz) : ozF(pc));
                const long jb = pc + (long)sg * stq[d];
                const bool behind = !(mkF(jb) > 0.5) && ofB > 0.0;
                // the step from the PURE cell `pc` to this (masked) cell is -sg
                // V5.3: `theta` is a distance ALONG a grid line, i.e. an axis ratio — it takes
                // the INDEX centre distance and the INDEX normal component, both of which the
                // metric-aware overload reconstructs from the physical pair.
                const double th = vof::pcGfmThetaKAniso(
                    phic, n, d, (double)(-sg), curvDist ? kapF(i) : 0.0, thMin, thMax, gme);
                const vof::PcGfmRow row = vof::pcGfmRow(th, behind, gfmOrder);
                const double cf = (opEnergy ? kcF(pc) : Dconst) * of * row.aGamma;
                qsum += cf * (T(pc) - Tsat);
                csum += cf;
                // The three-point row also RESCALES `pc`'s band toward the cell BEHIND it, and
                // that rescaling is one-sided (cell `jb`'s own row does not mirror it), so it is
                // part of the heat the interface removes from the solved set. Booking it here is
                // what makes `sum_j Q_j` the EXACT total the operator transfers -- and, on a
                // 1-D quadratic, the exact conductive flux through the interfacial face at every
                // theta (gate (a); with the Dirichlet coupling alone it is a factor 2/(1+theta)
                // off, which is the whole point of the second-order row).
                if (behind && row.aBehind != 1.0) {
                  const double kb = opEnergy ? 0.5 * (kcF(pc) + kcF(jb)) : Dconst;
                  qsum += (row.aBehind - 1.0) * kb * ofB * (T(pc) - T(jb));
                }
              }
            mdotFit(i) = md;  // the least-squares estimator, kept as a diagnostic
            Aeff = (A > 0.0) ? A : 1.0;
            md = vof::pcOperatorMassFlux(qsum, csum, Aeff, hlv, Rint);
            qacc += qsum;
            if (!(A > 0.0))
              qorph += qsum;  // reported, but no longer dropped
            mfacc += mdotFit(i) * A;
          }
          mdot(i) = md;
        }
        area(i) = Aeff;
        nx(i) = n[0];
        ny(i) = n[1];
        nz(i) = n[2];
        ++nif;
        aacc += A;  // the GEOMETRIC area, for the diagnostics; `Aeff` is the unit conversion
        macc += md;
        // the divergence source and the pure-gas cell that will carry it
        // V5.5: `S` is a volumetric source, so the interfacial flux is divided by the cell
        // VOLUME `V' = hp_x hp_y hp_z` (exactly 1.0 isotropic: `x / 1.0 == x`).
        const double S = vof::pcDivSource(md, Aeff, rhoG, rhoL) / vCell;
        if (S != 0.0) {
          // WO-P23: the receiving PURE GAS cell is the BEST cell of the 5^3 neighbourhood on
          // the `+n` side, scored by Malan's own collinearity weight `(d.n)^2/|d|^3` — closest
          // and most nearly along the normal wins, so it returns the `d = round(n)` cell whenever
          // that one is pure and degrades gracefully when it is not. The rung P0/P1 rule tried
          // exactly two candidates (`round(k n)`, k = 1, 2) and left the source IN the
          // interfacial cell when both were still interfacial — which is what happens on a
          // CURVED interface: measured 48 … 262 such cells on the P3 Scriven bubble, and each of
          // them then carries `div(open u) = S` on its OWN faces, i.e. Weymouth-Yue advects it
          // with a field that is not the liquid velocity (that is exactly what
          // `phase_change_diagnostics()['band_div']` reports). The search order is fixed and the
          // comparison strict, so the choice is deterministic and decomposition-independent.
          int tx = 0, ty = 0, tz = 0;
          bool found = false;
          for (int k = 1; k <= 2 && !found; ++k) {  // the rung P0/P1 rule, FIRST and unchanged
            const int ox = (int)Kokkos::round(k * n[0]);
            const int oy = (int)Kokkos::round(k * n[1]);
            const int oz = (int)Kokkos::round(k * n[2]);
            if (ox == 0 && oy == 0 && oz == 0)
              continue;
            if (c(i + ox + oy * sy + oz * sz) <= pureEps) {
              tx = ox;
              ty = oy;
              tz = oz;
              found = true;
            }
          }
          if (!found && depFallback) {
            // Only where that rule FAILS does the deposit fall back to the best cell of the `+n`
            // half of the 5^3 box, scored by Malan's collinearity weight. Those are the cells the
            // P0/P1 code left the source in (48 … 262 of them on the Scriven bubble), and each
            // one then carries `div(open u) = S` on its OWN faces, i.e. Weymouth-Yue advecting
            // the colour with a field that is not the liquid velocity.
            //
            // The order matters and the measurement says so: making the search the PRIMARY rule
            // (best-`w` over the whole box) DIVERGES the Scriven bubble — `max|uf|` runs away and
            // the study's dt-collapse guard trips at step 316 of the Ja = 0.5 run with the
            // Weymouth-Yue Courant number pinned at 0.38 however small dt is. The planar gates
            // (P0a/P0b/P1/P2) never saw it, because there the two rules choose the same cell.
            // Preferring the along-the-normal candidates keeps the validated behaviour wherever
            // it existed and only fills the holes.
            double best = 0.0;
            for (int dz = -2; dz <= 2; ++dz)
              for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                  if (dx == 0 && dy == 0 && dz == 0)
                    continue;
                  // V5.5: the candidate is scored on its PHYSICAL offset, so on a stretched
                  // grid the search still prefers the cell that is nearest AND most along the
                  // normal. `g.h = {1,1,1}` multiplies each component by 1.0.
                  const double di[3] = {(double)dx, (double)dy, (double)dz};
                  double dp[3];
                  gme.toPhys(di, dp);
                  if (!(dp[0] * n[0] + dp[1] * n[1] + dp[2] * n[2] > 0.0))
                    continue;  // the deposit goes BEHIND the interface, into the gas
                  const double w = vof::pcGradWeight(dp[0], dp[1], dp[2], n);
                  if (!(w > best))
                    continue;
                  if (c(i + dx + dy * sy + dz * sz) > pureEps)
                    continue;
                  best = w;
                  tx = dx;
                  ty = dy;
                  tz = dz;
                }
            if (!(best > 0.0))
              ++nfb;  // no pure gas cell in the 5^3 box on the +n side: the source stays put
          } else if (!found) {
            ++nfb;  // the default: no pure gas cell within two cells, the source stays put
          }
          dep(i) = S;
          tgt(i) = (double)((tx + 2) + 5 * (ty + 2) + 25 * (tz + 2));
        }
      },
      nIface, nFallback, sumArea, sumMdot, sumQ, sumQorph, sumMdotFitA);
  Kokkos::fence();
  pcQOperator_ = sumQ;
  pcQOrphan_ = sumQorph;
  pcMdotFitMean_ = sumArea > 0.0 ? sumMdotFitA / sumArea : 0.0;
  pcDiag_.qOperator = sumQ;
  pcDiag_.qOrphan = sumQorph;
  pcDiag_.mdotFit = pcMdotFitMean_;
  pcDiag_.interfaceCells = nIface;
  pcDiag_.fallbackCells = nFallback;
  pcDiag_.area = sumArea;
  pcDiag_.mdotMean = nIface > 0 ? sumMdot / (double)nIface : 0.0;
  pcMdotExtrema(nIface);
  pcExchangeInterfaceGhosts();
}

template <class Grid>
void Solver<Grid>::pcScatterSource() {
  const C3 e = e_;
  const long sy = e_.x, sz = (long)e_.x * e_.y;
  CCField src = pcSrc_;
  CCConst dep = CCConst(pcDep_), tgt = CCConst(pcTgt_);
  double sum = 0.0;
  long ncell = 0;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_source_gather",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& acc, long& nc) {
        const long i = (long)x + (long)y * e.x + (long)z * sz;
        double s = 0.0;
        for (int dz = -2; dz <= 2; ++dz)
          for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
              const long j = i + dx + dy * sy + dz * sz;
              const double dj = dep(j);
              if (dj == 0.0)
                continue;
              const int code = (int)tgt(j);
              const int tx = code % 5 - 2, ty = (code / 5) % 5 - 2, tz = code / 25 - 2;
              if (tx + dx == 0 && ty + dy == 0 && tz + dz == 0)
                s += dj;
            }
        src(i) = s;
        acc += s;
        if (s != 0.0)
          ++nc;
      },
      sum, ncell);
  Kokkos::fence();
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double g = 0;
    MPI_Allreduce(&sum, &g, 1, MPI_DOUBLE, MPI_SUM, comm_);
    sum = g;
  }
#endif
  // WO-P23: the auto-balanced sink. Subtract the GLOBAL deposited source, spread over the sink
  // weights, so a closed domain's Poisson RHS is compatible by construction.
  if (pcHasSink_) {
    const double f = sum / pcSinkW_;
    CCConst wv = CCConst(pcSink_);
    Kokkos::parallel_for(
        "peclet::flow::pc_sink_apply",
        MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = (long)x + (long)y * e.x + (long)z * sz;
          src(i) -= f * wv(i);
        });
    Kokkos::fence();
  }
  pcDiag_.sourceSum = sum;
  pcDiag_.sourceCells = ncell;
  fillPropGhosts(pcSrc_);
}

template <class Grid>
void Solver<Grid>::pcRegress(double dt) {
  const C3 e = e_;
  const long sy = e_.x, sz = (long)e_.x * e_.y;
  CCField Cf = cField_, cnew = pcCnew_, defic = pcDefic_;
  CCConst md = CCConst(pcMdot_), ar = CCConst(pcArea_);
  const double rhoL = pcRhoL_;
  // V5.5: `mdot A dt/rho_l` is a liquid VOLUME; the colour it removes is that volume divided by
  // the CELL volume `V' = hp_x hp_y hp_z` (exactly 1.0 on every isotropic run).
  const double vCell = u_.vol;
  double removed = 0.0;
  long ndef = 0, nexc = 0;
  double redist = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_regress_raw", MDRange3<CCExec>(CCExec(), {0, 0, 0}, {e.x, e.y, e.z}),
      KOKKOS_LAMBDA(int x, int y, int z, double& rem, long& nd, long& ne, double& rd) {
        const long i = (long)x + (long)y * e.x + (long)z * sz;
        const double A = ar(i);
        if (!(A > 0.0)) {
          cnew(i) = Cf(i);
          defic(i) = 0.0;
          return;
        }
        const double dV = vof::pcRegressVolume(md(i), A, dt, rhoL) / vCell;
        const double raw = Cf(i) - dV;
        const double cl = Kokkos::fmin(Kokkos::fmax(raw, 0.0), 1.0);
        cnew(i) = cl;
        defic(i) = raw - cl;
        const bool inner =
            (x >= G && x < e.x - G && y >= G && y < e.y - G && z >= G && z < e.z - G);
        if (inner) {
          rem += dV;
          if (raw < 0.0)
            ++nd;
          if (raw > 1.0)
            ++ne;
          rd += Kokkos::fabs(raw - cl);
        }
      },
      removed, ndef, nexc, redist);
  Kokkos::fence();
  CCConst cn = CCConst(pcCnew_), df = CCConst(pcDefic_);
  CCConst nxv = CCConst(pcNrm_[0]), nyv = CCConst(pcNrm_[1]), nzv = CCConst(pcNrm_[2]);
  Kokkos::parallel_for(
      "peclet::flow::pc_regress_apply",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * sz;
        double v = cn(i);
        const long st[3] = {1, sy, sz};
        for (int d = 0; d < 3; ++d)
          for (int s = -1; s <= 1; s += 2) {
            const long j = i + (long)s * st[d];  // the neighbour that might push into i
            const double dj = df(j);
            if (dj == 0.0)
              continue;
            // Recompute j's WHOLE allocation here (not just i's share): every receiver runs the
            // identical arithmetic on the identical inputs, so the sum each cell forms has a
            // fixed order and is bitwise independent of the decomposition.
            const double sgn = dj < 0.0 ? -1.0 : 1.0;
            double n[3] = {nxv(j), nyv(j), nzv(j)};
            int step[3];
            double w[3];
            bool avail[3];
            for (int q = 0; q < 3; ++q) {
              const double p = sgn * n[q];
              const int sq = (p > 0.0) ? 1 : ((p < 0.0) ? -1 : 0);
              const double ct = sq == 0 ? 0.0 : cn(j + (long)sq * st[q]);
              avail[q] = sq != 0 && (dj < 0.0 ? (ct > 0.0) : (ct < 1.0));
            }
            vof::pcPushWeights(n, sgn, avail, step, w);
            // j pushes into j + step[d]*e_d; that is i iff step[d] == -s
            if (step[d] == -s)
              v += dj * w[d];
          }
        Cf(i) = v;
      });
  Kokkos::fence();
  pcDiag_.removedVolume = removed;
  pcDiag_.deficitCells = ndef;
  pcDiag_.excessCells = nexc;
  pcDiag_.redistributed = redist;
  // How much residue found no neighbour able to absorb it (pushed anyway, on the unrestricted
  // weights, so conservation holds and the colour goes slightly out of [0,1] instead).
  double unres = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_unresolved",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
        const long i = (long)x + (long)y * e.x + (long)z * sz;
        const double dj = df(i);
        if (dj == 0.0)
          return;
        const double sgn = dj < 0.0 ? -1.0 : 1.0;
        const long st[3] = {1, sy, sz};
        double n[3] = {nxv(i), nyv(i), nzv(i)};
        bool avail[3];
        for (int q = 0; q < 3; ++q) {
          const double p = sgn * n[q];
          const int sq = (p > 0.0) ? 1 : ((p < 0.0) ? -1 : 0);
          const double ct = sq == 0 ? 0.0 : cn(i + (long)sq * st[q]);
          avail[q] = sq != 0 && (dj < 0.0 ? (ct > 0.0) : (ct < 1.0));
        }
        int step[3];
        double w[3];
        if (!vof::pcPushWeights(n, sgn, avail, step, w))
          acc += Kokkos::fabs(dj);
      },
      unres);
  Kokkos::fence();
  pcDiag_.unresolved = unres;
  fillPropGhosts(cField_);
}

template <class Grid>
void Solver<Grid>::pcUpdateCurvature() {
  if (pcKappa_.extent(0) != n_)
    pcKappa_ = CCField("pc_kappa", n_);
  bridgeColourToVof();
  vofCurv_.compute(vofAdv_.colour());
  copyInner(pcKappa_, e_, G, CCConst(vofCurv_.kappa()), e3_, kVofG);
  // read at depth 1 (the GFM row asks for the INTERFACIAL neighbour's curvature), so exchange;
  // a periodic wrap on a non-periodic domain face would import a phantom curvature, so zero it.
  fillGhosts(pcKappa_);
  pcZeroDomainGhosts(pcKappa_);
}

template <class Grid>
void Solver<Grid>::pcBuildInDomain() {
  if (pcInDomain_.extent(0) == n_)
    return;
  pcInDomain_ = CCField("pc_indomain", n_);
  Kokkos::deep_copy(pcInDomain_, 0.0);
  const C3 e = e_;
  CCField f = pcInDomain_;
  Kokkos::parallel_for(
      "peclet::flow::pc_indomain",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        f((long)x + (long)y * e.x + (long)z * (long)e.x * e.y) = 1.0;
      });
  Kokkos::fence();
  fillGhosts(pcInDomain_);
  pcZeroDomainGhosts(pcInDomain_);
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_INTERFACE_HPP
