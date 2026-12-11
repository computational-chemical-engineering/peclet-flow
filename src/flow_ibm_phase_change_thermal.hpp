/// @file
/// @brief flow — IbmSolver phase change, the thermal side: the thermal mask, the energy carry
/// (deposit, apply), the energy budget, the divergence-source application and the step helpers.
///
/// Out-of-line member definitions of peclet::flow::Solver, one part of the phase-change domain
/// header flow_ibm_phase_change.hpp (declarations, docstrings and the class state live in
/// flow_ibm.hpp), which includes this file at its bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_THERMAL_HPP
#define PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_THERMAL_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::pcUpdateThermalMask() {
  if (!pcThermal_)
    return;
  if (pcCurvDist_)
    pcUpdateCurvature();  // WO-P3g item 3: kappa for the row's theta and for the carried-value fit
  ScalarField& sc = scalarField(pcTName_);
  scalarFillGhosts(sc);  // the carried-value refit reads T at +-2 (see pcBuildInterface)
  const C3 e = e_;
  const long sy = e_.x, sz = (long)e_.x * e_.y;
  CCField mk = sc.dmask, dv = sc.dval, tg = pcTgam_;
  CCField gn0 = pcGn_[0], gn1 = pcGn_[1], gn2 = pcGn_[2], gph = pcGphi_;
  CCConst c = CCConst(cField_), md = CCConst(pcMdot_), T = CCConst(sc.c);
  const double eps = pcEffInterfaceEps(), pureEps = pcEffPureEps(), Tsat = pcTsat_, Rint = pcRint_;
  const double kapPresc = pcFitKappa_;                            // WO-P3f
  const vof::VofMetric gme = u_.vofMetric();                      // Phase 3 (V5.2/V5.3)
  const bool curvDist = pcCurvDist_ && pcKappa_.extent(0) == n_;  // WO-P3g item 3
  CCConst kapF = CCConst(curvDist ? pcKappa_ : pcMdot_);
  const bool carry = pcPlaneDir_, quad = pcQuadFit_;
  const long syl = sy, szl = sz;
  Kokkos::parallel_for(
      "peclet::flow::pc_thermal_mask",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * sz;
        const bool on = vof::pcIsInterfacial(c(i), eps);
        const double Tgam = vof::pcInterfaceTemperature(Tsat, md(i), Rint);
        mk(i) = on ? 1.0 : 0.0;
        tg(i) = Tgam;
        dv(i) = Tgam;
        gn0(i) = 0.0;
        gn1(i) = 0.0;
        gn2(i) = 0.0;
        gph(i) = 0.0;
        if (!on)
          return;
        // WO-P23: the plane geometry the PLANE-ANCHORED (ghost-fluid) Dirichlet rows need — the
        // unit normal and the signed centre distance of THIS cell's PLIC plane, rebuilt from the
        // colour the energy solve is about to run with (the head-of-step values belong to C^n and
        // the interface has moved since).
        double st[27];
        for (int kk = -1; kk <= 1; ++kk)
          for (int jj = -1; jj <= 1; ++jj)
            for (int ii = -1; ii <= 1; ++ii)
              st[vof::plicSt(ii + 1, jj + 1, kk + 1)] = c(i + ii + jj * sy + kk * sz);
        double m[3];
        vof::mycNormal(st, m);
        // V5.2/V5.3: the stored normal and centre distance are PHYSICAL — the plane-anchored
        // rows and the one-sided fit both measure in physical lengths, and the axis pullback
        // happens in `pcGfmThetaKAniso`. Identity at the unit metric.
        double n[3] = {0.0, 0.0, 0.0};
        const double sMet = vof::vofPhysNormal(m, gme, n);
        if (!(sMet > 0.0))
          return;
        const double al = vof::plicAlpha(m[0], m[1], m[2], c(i));
        gn0(i) = n[0];
        gn1(i) = n[1];
        gn2(i) = n[2];
        const double phic = vof::pcCentreDistance(m[0], m[1], m[2], al) / sMet;
        gph(i) = phic;
        if (!carry)
          return;
        // The value this cell CARRIES until the interface sweeps past it and it becomes pure.
        // Nothing reads it across a face (the plane-anchored rows use `tg`), so it is free to be
        // the one-sided extrapolation of the profile on the side the cell CENTRE lies on.
        const bool gasSide = phic > 0.0;
        const double kapFit = curvDist ? kapF(i) : kapPresc;  // WO-P3g item 3
        vof::PcGradFit f;
        for (int dz = -2; dz <= 2; ++dz)
          for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
              if (dx == 0 && dy == 0 && dz == 0)
                continue;
              const double di[3] = {(double)dx, (double)dy, (double)dz};
              double dp[3];
              gme.toPhys(di, dp);  // V5.2: PHYSICAL sample offsets
              const double w = vof::pcGradWeight(dp[0], dp[1], dp[2], n);
              if (!(w > 0.0))
                continue;
              const long j = i + dx + dy * syl + dz * szl;
              const double cj = c(j);
              double phi = vof::pcOffsetDistance(phic, n, dp[0], dp[1], dp[2]);
              if (kapFit != 0.0)  // WO-P3f, bitwise unchanged at 0
                phi = vof::pcCurvedDistance(phi, dp[0], dp[1], dp[2], n, kapFit);
              if (gasSide) {
                if (cj <= pureEps && phi > 0.0)
                  vof::pcGradAdd(f, w, phi, T(j), Tgam);
              } else if (cj >= 1.0 - pureEps && phi < 0.0) {
                vof::pcGradAdd(f, w, phi, T(j), Tgam);
              }
            }
        dv(i) = vof::pcCarriedValue(Tgam, quad ? vof::pcGradSolve2(f) : vof::pcGradSolve(f), phic);
      });
  Kokkos::fence();
  // The GFM rows read mask / dval / n / phi of a FACE NEIGHBOUR, i.e. at depth 1: exchange, then
  // kill the periodic wrap on non-periodic domain faces (a wrapped "interfacial" ghost would turn
  // a domain-boundary face into a phantom Dirichlet).
  fillGhosts(sc.dmask);
  fillGhosts(sc.dval);
  fillGhosts(pcTgam_);
  fillGhosts(pcGn_[0]);
  fillGhosts(pcGn_[1]);
  fillGhosts(pcGn_[2]);
  fillGhosts(pcGphi_);
  pcZeroDomainGhosts(sc.dmask);
  pcZeroDomainGhosts(sc.dval);
  pcZeroDomainGhosts(pcTgam_);
  pcZeroDomainGhosts(pcGn_[0]);
  pcZeroDomainGhosts(pcGn_[1]);
  pcZeroDomainGhosts(pcGn_[2]);
  pcZeroDomainGhosts(pcGphi_);
  // WO-P3f: the enthalpy the overwrite is about to destroy, returned to the phase it came from.
  // Runs AFTER the exchanges above (it reads the donor's mask/normal/T_Gamma at depth 1 and the
  // donor's own neighbours at depth 2). Inert -- no kernel, no allocation -- when the option
  // is off.
  if (pcCarryConserve_ && pcCarrySrc_.extent(0) == n_)
    pcCarryDeposit(sc);
  // WO-P3g item 1: the Dirichlet rows now describe THIS colour field, which is what the
  // operator-flux `mdot` needs before it may read them (see the note in `pcBuildInterface`).
  pcMaskFresh_ = true;
}

template <class Grid>
void Solver<Grid>::pcZeroDomainGhosts(CCField f) {
  for (int face = 0; face < 6; ++face) {
    if (bc_[face] == 0 || !touchesGlobalFace(face))
      continue;
    const int a = face / 2, side = face % 2;
    const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
    const int nt1 = (t1 == 0) ? nx_ : (t1 == 1) ? ny_ : nz_;
    const int nt2 = (t2 == 0) ? nx_ : (t2 == 1) ? ny_ : nz_;
    const int na = (a == 0) ? nx_ : (a == 1) ? ny_ : nz_;
    const long sx = 1, sy = e_.x, sz = (long)e_.x * e_.y;
    const long sa = (a == 0) ? sx : (a == 1) ? sy : sz;
    const long st1 = (t1 == 0) ? sx : (t1 == 1) ? sy : sz;
    const long st2 = (t2 == 0) ? sx : (t2 == 1) ? sy : sz;
    const int aInner = (side == 0) ? G : (G + na - 1);
    const int dir = (side == 0) ? -1 : +1;
    Kokkos::parallel_for(
        "peclet::flow::pc_zero_ghosts", MDRange2<CCExec>(CCExec(), {G, G}, {G + nt1, G + nt2}),
        KOKKOS_LAMBDA(int j1, int j2) {
          const long base = (long)aInner * sa + (long)j1 * st1 + (long)j2 * st2;
          for (int L = 1; L <= 2; ++L)
            f(base + (long)dir * L * sa) = 0.0;
        });
  }
  Kokkos::fence();
}

template <class Grid>
void Solver<Grid>::pcCarryDeposit(ScalarField& sc) {
  const C3 e = e_;
  const long sx = 1, sy = e_.x, sz = (long)e_.x * e_.y;
  CCConst c = CCConst(cField_), T = CCConst(sc.c), dv = CCConst(sc.dval), mk = CCConst(sc.dmask),
          tg = CCConst(pcTgam_), gn0 = CCConst(pcGn_[0]), gn1 = CCConst(pcGn_[1]),
          gn2 = CCConst(pcGn_[2]);
  CCField srcF = pcCarrySrc_;
  const bool useRcp = pcEnergy_;
  const double rcpG = pcRcpG_, rcpL = pcRcpL_;
  double dep = 0.0, lost = 0.0;
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_carry_deposit", MD(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
        const long st[3] = {sx, sy, sz};
        const long i = (long)x + (long)y * sy + (long)z * sz;
        if (mk(i) > 0.5)
          return;  // masked cells are the identity rows; they receive nothing
        double add = 0.0;
        for (int d = 0; d < 3; ++d)
          for (int sg = -1; sg <= 1; sg += 2) {
            const long j = i + (long)sg * st[d];
            if (!(mk(j) > 0.5))
              continue;
            const double rj = useRcp ? vof::pcPhaseMix(rcpG, rcpL, c(j)) : 1.0;
            const double dE = rj * (T(j) - dv(j));
            if (!(dE != 0.0))
              continue;
            const double nn[3] = {gn0(j), gn1(j), gn2(j)};
            const double devj = T(j) - tg(j);
            int chosen[3] = {0, 0, 0};
            double w[3] = {0.0, 0.0, 0.0}, wsum = 0.0;
            for (int dd = 0; dd < 3; ++dd) {
              if (nn[dd] == 0.0)
                continue;
              const int sL = (nn[dd] > 0.0) ? -1 : +1;  // n points into the GAS
              const double dl = T(j + (long)sL * st[dd]) - tg(j);
              const double dg = T(j - (long)sL * st[dd]) - tg(j);
              const int s = (dl * devj >= dg * devj) ? sL : -sL;
              if (mk(j + (long)s * st[dd]) > 0.5)
                continue;  // that neighbour is itself an identity row: it cannot absorb
              chosen[dd] = s;
              w[dd] = nn[dd] * nn[dd];
              wsum += w[dd];
            }
            if (!(wsum > 0.0))
              continue;  // no neighbour left in the solve; the residual is booked below
            if (chosen[d] != -sg)
              continue;
            add += (w[d] / wsum) * dE;
          }
        if (add == 0.0)
          return;
        const double ri = useRcp ? vof::pcPhaseMix(rcpG, rcpL, c(i)) : 1.0;
        srcF(i) += add / ri;  // stored as a TEMPERATURE increment for cell i
        acc += add;
      },
      dep);
  // The donor total, so `lost` is the EXACT unplaced remainder rather than a census of one
  // failure mode: an interfacial cell whose whole `n_d^2` allocation lands on cells that are
  // themselves identity rows keeps its discarded enthalpy, and on a curved interface the band is
  // thicker than one cell, so that is not a rare event. Report it, never hide it.
  Kokkos::parallel_reduce(
      "peclet::flow::pc_carry_total", MD(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& tot) {
        const long i = (long)x + (long)y * sy + (long)z * sz;
        if (!(mk(i) > 0.5))
          return;
        const double ri = useRcp ? vof::pcPhaseMix(rcpG, rcpL, c(i)) : 1.0;
        tot += ri * (T(i) - dv(i));
      },
      lost);
  Kokkos::fence();
  pcCarryDeposited_ = dep;
  pcCarryLost_ = lost - dep;
}

template <class Grid>
void Solver<Grid>::pcCarryApply(ScalarField& sc) {
  const C3 e = e_;
  const long sy = e_.x, sz = (long)e_.x * e_.y;
  CCField cOld = sc.cOld, srcF = pcCarrySrc_;
  CCConst mk = CCConst(sc.dmask);
  Kokkos::parallel_for(
      "peclet::flow::pc_carry_apply",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * sy + (long)z * sz;
        if (!(mk(i) > 0.5))
          cOld(i) += srcF(i);
        srcF(i) = 0.0;
      });
  Kokkos::fence();
}

template <class Grid>
void Solver<Grid>::pcBudgetPre(ScalarField& sc) {
  const C3 e = e_;
  const long sy = e_.x, sz = (long)e_.x * e_.y;
  CCConst c = CCConst(cField_), T = CCConst(sc.cOld), dvl = CCConst(sc.dval),
          mk = CCConst(sc.dmask), cls = CCConst(pcClsPrev_);
  const bool useRcp = sc.energy && sc.rcp.extent(0) == n_;
  CCConst rcp = useRcp ? CCConst(sc.rcp) : CCConst(sc.c);
  const double Tsat = pcTsat_;
  double hOpen = 0, hLiq = 0, hMask = 0, dEo = 0, dEoN = 0, eEnt = 0, eLev = 0;
  long nEL = 0, nEG = 0, nLL = 0, nLG = 0, nM = 0;
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_budget_pre", MD(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& a1, double& a2, double& a3, double& a4, double& a5,
                    double& a6, double& a7) {
        const long i = (long)x + (long)y * sy + (long)z * sz;
        const double r = useRcp ? rcp(i) : 1.0;
        const double h = r * (T(i) - Tsat);
        const bool msk = mk(i) > 0.5;
        if (msk) {
          a3 += h;
          a4 += r * (dvl(i) - T(i));
        } else {
          a1 += h;
          if (c(i) >= 0.5)
            a2 += h;
        }
        const double cp = cls(i);
        if (!(cp >= 0.0))
          return;  // the first instrumented step has no previous class
        const bool wasMsk = (cp > 0.5 && cp < 1.5);
        if (msk && !wasMsk) {
          a6 += h;
          a5 += r * (dvl(i) - T(i));
        } else if (!msk && wasMsk) {
          a7 += h;
        }
      },
      hOpen, hLiq, hMask, dEo, dEoN, eEnt, eLev);
  Kokkos::parallel_reduce(
      "peclet::flow::pc_budget_counts", MD(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, long& c1, long& c2, long& c3, long& c4, long& c5) {
        const long i = (long)x + (long)y * sy + (long)z * sz;
        const bool msk = mk(i) > 0.5;
        if (msk)
          c5 += 1;
        const double cp = cls(i);
        if (!(cp >= 0.0))
          return;
        const bool wasMsk = (cp > 0.5 && cp < 1.5);
        if (msk && !wasMsk) {
          if (cp > 1.5)
            c1 += 1;
          else
            c2 += 1;
        } else if (!msk && wasMsk) {
          if (c(i) >= 0.5)
            c3 += 1;
          else
            c4 += 1;
        }
      },
      nEL, nEG, nLL, nLG, nM);
  Kokkos::fence();
  pcBudget_.hOpen = hOpen;
  pcBudget_.hLiquid = hLiq;
  pcBudget_.hMasked = hMask;
  pcBudget_.dEoverwrite = dEo;
  pcBudget_.dEoverwriteNew = dEoN;
  pcBudget_.eEnter = eEnt;
  pcBudget_.eLeave = eLev;
  pcBudget_.nEnterLiquid = nEL;
  pcBudget_.nEnterGas = nEG;
  pcBudget_.nLeaveLiquid = nLL;
  pcBudget_.nLeaveGas = nLG;
  pcBudget_.nMasked = nM;
}

template <class Grid>
void Solver<Grid>::pcBudgetPost(ScalarField& sc) {
  const C3 e = e_;
  const long sx = 1, sy = e_.x, sz = (long)e_.x * e_.y;
  CCConst c = CCConst(cField_), T = CCConst(sc.c), mk = CCConst(sc.dmask), tg = CCConst(pcTgam_),
          gnx = CCConst(pcGn_[0]), gny = CCConst(pcGn_[1]), gnz = CCConst(pcGn_[2]),
          gph = CCConst(pcGphi_);
  CCConst ox = CCConst(ox_), oy = CCConst(oy_), oz = CCConst(oz_);
  const bool useRcp = sc.energy && sc.rcp.extent(0) == n_;
  const bool useK = sc.energy && sc.kcell.extent(0) == n_;
  CCConst rcp = useRcp ? CCConst(sc.rcp) : CCConst(sc.c);
  CCConst kc = useK ? CCConst(sc.kcell) : CCConst(sc.c);
  const double Tsat = pcTsat_, Dc = sc.D, thMin = pcGfmThMin_, thMax = pcGfmThMax_;
  const bool gfm = pcPlaneDir_ && pcGphi_.extent(0) == n_;
  // WO-P3g: the instrument has to mirror the ROW, or it measures a scheme nobody ran.
  const int gfmOrder = pcGfmOrder_;
  const bool curvDist = pcCurvDist_ && pcKappa_.extent(0) == n_;
  CCConst kapF = CCConst(curvDist ? pcKappa_ : pcGphi_);
  const vof::VofMetric gme = u_.vofMetric();  // Phase 3 (V5.3)
  CCField clsOut = pcClsPrev_;
  double hOpen = 0, q = 0, qb = 0;
  using MD = MDRange3<CCExec>;
  Kokkos::parallel_reduce(
      "peclet::flow::pc_budget_post", MD(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& a1, double& a2, double& a3) {
        const long i = (long)x + (long)y * sy + (long)z * sz;
        const double r = useRcp ? rcp(i) : 1.0;
        const bool msk = mk(i) > 0.5;
        clsOut(i) = msk ? 1.0 : (c(i) >= 0.5 ? 2.0 : 0.0);
        if (msk)
          return;
        a1 += r * (T(i) - Tsat);
        if (!gfm)
          return;
        const long st[3] = {sx, sy, sz};
        const double kd = useK ? kc(i) : Dc;
        for (int d = 0; d < 3; ++d)
          for (int sgn = -1; sgn <= 1; sgn += 2) {
            const long j = i + (long)sgn * st[d];
            if (!(mk(j) > 0.5))
              continue;
            const double of = (d == 0)   ? ((sgn < 0) ? ox(i) : ox(i + sx))
                              : (d == 1) ? ((sgn < 0) ? oy(i) : oy(i + sy))
                                         : ((sgn < 0) ? oz(i) : oz(i + sz));
            const double nvec[3] = {gnx(j), gny(j), gnz(j)};
            const double th = vof::pcGfmThetaKAniso(gph(j), nvec, d, (double)sgn,
                                                    curvDist ? kapF(j) : 0.0, thMin, thMax, gme);
            const long jb = i - (long)sgn * st[d];
            const double ofB = (d == 0)   ? ((sgn < 0) ? ox(i + sx) : ox(i))
                               : (d == 1) ? ((sgn < 0) ? oy(i + sy) : oy(i))
                                          : ((sgn < 0) ? oz(i + sz) : oz(i));
            const bool behind = !(mk(jb) > 0.5) && ofB > 0.0;
            const vof::PcGfmRow row = vof::pcGfmRow(th, behind, gfmOrder);
            a2 += kd * of * row.aGamma * (tg(j) - T(i));
            if (behind && row.aBehind != 1.0) {
              const double kb = useK ? 0.5 * (kc(i) + kc(jb)) : Dc;
              a3 += (row.aBehind - 1.0) * kb * ofB * (T(jb) - T(i));
            }
          }
      },
      hOpen, q, qb);
  Kokkos::fence();
  pcBudget_.hOpenNew = hOpen;
  pcBudget_.qGfm = q;
  pcBudget_.qBehind = qb;
  pcBudget_.calls += 1;
}

template <class Grid>
void Solver<Grid>::pcApplyDivergenceSource(CCField div) {
  if (!pcEnabled_ && !pcHasUser_)
    return;
  const C3 e = e_;
  const bool hasPc = pcEnabled_, hasUser = pcHasUser_;
  CCConst sp = hasPc ? CCConst(pcSrc_) : CCConst(div);
  CCConst su = hasUser ? CCConst(pcUser_) : CCConst(div);
  Kokkos::parallel_for(
      "peclet::flow::pc_div_source",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        double s = 0.0;
        if (hasPc)
          s += sp(i);
        if (hasUser)
          s += su(i);
        div(i) -= s;
      });
}

template <class Grid>
double Solver<Grid>::pcEffInterfaceEps() const {
  return Kokkos::fmax(pcInterfaceEps_, vofAdv_.wispEps);
}

template <class Grid>
double Solver<Grid>::pcEffPureEps() const {
  return Kokkos::fmax(pcPureEps_, vofAdv_.wispEps);
}

template <class Grid>
void Solver<Grid>::requirePhaseChange(const char* who) const {
  if (!pcEnabled_)
    throw std::runtime_error(std::string(who) +
                             ": phase change is not enabled (call "
                             "enable_phase_change first)");
}

template <class Grid>
double Solver<Grid>::phaseTick() {
  // S4 (doc/vof_gpu_coarse_tail_design.md §5.5): the step's device work is all on the default
  // instance, so its fence times it; a global fence would also wait on the side factor (X).
  CCExec().fence("peclet::flow::phase_tick");
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_PHASE_CHANGE_THERMAL_HPP
