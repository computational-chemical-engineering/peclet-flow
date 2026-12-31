/// @file
/// @brief flow — IbmSolver momentum solves that end above their tolerance: ended by the round-off /
/// stagnation guard (checkMomentumExit) or by their cap (checkMomentumCap), the counts of both, and
/// the warnings they leave for the caller (takeWarning).
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_MOMENTUM_EXIT_HPP
#define PECLET_FLOW_FLOW_IBM_MOMENTUM_EXIT_HPP

namespace peclet::flow {

template <class Grid>
double Solver<Grid>::pressureSumMax(int c) const {
  CCConst P = CCConst(P_), mask = CCConst(C[c].mask);
  const C3 e = e_;
  const long s = strideOf(c);
  double m = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::pressure_sum_max",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const double d = Kokkos::fabs(P(i)) + Kokkos::fabs(P(i - s));
        if (mask(i) <= 0.5 && d > acc)
          acc = d;
      },
      Kokkos::Max<double>(m));
  return m;
}

template <class Grid>
double Solver<Grid>::rowMagnitudeMax(int c) const {
  const CCConst x(C[c].u), b(C[c].b), pin(C[c].mask);
  const FPC AC(C[c].AC), AW(C[c].AW), AE(C[c].AE), AS(C[c].AS), AN(C[c].AN), AB(C[c].AB),
      AT(C[c].AT);
  const C3 e = e_;
  double m = 0.0;
  Kokkos::parallel_reduce(
      "peclet::flow::row_magnitude",
      MDRange3<CCExec>(CCExec(), {G, G, G}, {e.x - G, e.y - G, e.z - G}),
      KOKKOS_LAMBDA(int lx, int ly, int lz, double& acc) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)lx + (long)ly * sy + (long)lz * sz;
        if (pin(i) > 0.5)
          return;
        const auto t = [&](double a, double v) { return Kokkos::fabs(a * v); };
        const double s = Kokkos::fabs(b(i)) + t(AC(i), x(i)) + t(AE(i), x(i + sx)) +
                         t(AW(i), x(i - sx)) + t(AN(i), x(i + sy)) + t(AS(i), x(i - sy)) +
                         t(AT(i), x(i + sz)) + t(AB(i), x(i - sz));
        if (s > acc)
          acc = s;
      },
      Kokkos::Max<double>(m));
  return m;
}

template <class Grid>
void Solver<Grid>::noteMomentumExit(bool guard, double r, double bound, double ratio) {
  if (!std::isfinite(ratio)) {
    momentumStall_ = ratio;
    return;
  }
  if (r <= bound)
    return;
  momentumExitRatio_ = ratio;
  if (guard)
    momentumStall_ = r;
  else  // the solve used up its sweeps
    momentumCapped_ = true;
}

template <class Grid>
void Solver<Grid>::addWarning(const char* msg) {
  if (!pendingWarning_.empty())
    pendingWarning_ += "\n";
  pendingWarning_ += msg;
}

// A solve that used up its sweeps is common at large time steps and does not spoil a steady state:
// the next step goes on from it. In a transient the velocity of the step is off by about half of
// max|r|/max|b|, hence one warning, and only above 1e-2. The ratio is that of the global maxima, so
// every rank decides the same.
template <class Grid>
void Solver<Grid>::checkMomentumCap(int c) {
  constexpr double kWarnAbove = 1e-2;
  if (!momentumCapped_)
    return;
  ++numMomentumCappedSolves_;
  if (momentumCapWarned_ || !(momentumExitRatio_ > kWarnAbove))
    return;
  momentumCapWarned_ = true;
  const char* solver = "gauss_seidel";
  const char* advice =
      "A smaller time step, more iterations (diagnostics.set_velocity_solver_params) or the "
      "velocity multigrid (set_velocity_multigrid)";
  if (velocityMultigridActive()) {
    solver = "multigrid";
    advice = "A smaller time step or more cycles (set_velocity_multigrid(True, vcycles=...))";
  } else if (velocityChebyshevActive()) {  // its number of iterations is fixed
    solver = "chebyshev";
    advice = "A smaller time step or the velocity multigrid (set_velocity_multigrid)";
  }
  char msg[800];
  std::snprintf(
      msg, sizeof msg,
      "a momentum solve (velocity component %d, solver '%s') used up its iterations at "
      "max|r|/max|b| = %.3g where %.1e was asked. A steady state is not spoiled by this, but the "
      "velocity of this step is off by about half of that ratio. %s help. This "
      "message appears once per solver, above 1e-2; diagnostics.num_momentum_capped_solves counts "
      "all such solves.",
      c, solver, momentumExitRatio_, velocityResidualTolerance(), advice);
  addWarning(msg);
}

template <class Grid>
void Solver<Grid>::warnNotFinite(const char* solve) {
  if (notFiniteWarned_)
    return;
  notFiniteWarned_ = true;
  addWarning((std::string(solve) +
              " met a value that is not finite (NaN or infinity), in the velocity, the pressure, a "
              "body force or a fluid property. The fields of this step cannot be used, and a step "
              "that starts from them gives no better ones. This message appears once per solver.")
                 .c_str());
}

template <class Grid>
void Solver<Grid>::checkMomentumExit(int c) {
  if (!(momentumStall_ >= 0.0))
    return;
  if (!std::isfinite(momentumStall_)) {
    ++numMomentumStalledSolves_;
    warnNotFinite(("the momentum solve of velocity component " + std::to_string(c)).c_str());
    return;
  }
  // The round-off of the residual, from the terms it is formed of. With u = 2^-53 and
  // M = max_i (|b_i| + sum_j |a_ij| |x_j|), evaluating b - A x costs at most 8 u M (eight terms),
  // and the last sweep's own update leaves each row as far off again, on its own row and through
  // the neighbours it moved: 24 u M. The guard ends an iteration whose residual falls by a factor
  // rho per check once (1 - rho) r is below that, so an iteration as slow as rho = 0.99 may stop at
  // 2400 u M without a fault. b is itself known only to the round-off of ITS terms, and in balance
  // (hydrostatic, capillary, driven) those cancel: M also takes the body force and the two
  // pressures of the gradient (their size, not their difference, sets its round-off).
  constexpr double kRoundOff = 2400.0 * 1.1102230246251565e-16;
  double m = 0.0;
  if (hasBc_ && !Grid::collocated && !bcStencilPath()) {
    // the constant-coefficient domain-BC operator: |a_ii| + sum |a_ij| <= 2 a_ii
    const double ac = rho_ / dt_ + 2.0 * mu_ * (u_.w[0] + u_.w[1] + u_.w[2]);
    m = maxAbsInner(CCConst(C[c].b), e_, G) + 2.0 * ac * maxAbsInner(CCConst(C[c].u), e_, G);
  } else {
    m = rowMagnitudeMax(c);
  }
  m += std::fabs(f_[c]) + u_.w[c] * pressureSumMax(c);
  m = maxOverRanks(m);
  if (momentumStall_ <= kRoundOff * m)
    return;
  if (++numMomentumStalledSolves_ > 1)
    return;
  char msg[800];
  std::snprintf(
      msg, sizeof msg,
      "a momentum solve (velocity component %d, solver '%s') stopped because its "
      "residual no longer decreased, at max|r|/max|b| = %.3g where %.1e was asked. The "
      "velocity it returned does not solve the momentum equation to that tolerance. Another solver "
      "(diagnostics.set_velocity_solver) or a smaller time step may converge. This "
      "message appears once per solver; diagnostics.num_momentum_stalled_solves counts, "
      "diagnostics.last_momentum_residual() reads the last step.",
      c, velocityMultigridActive() ? "multigrid" : "gauss_seidel", momentumExitRatio_,
      velocityResidualTolerance());
  addWarning(msg);
}

template <class Grid>
long Solver<Grid>::numMomentumStalledSolves() const {
  return numMomentumStalledSolves_;
}

template <class Grid>
long Solver<Grid>::numMomentumCappedSolves() const {
  return numMomentumCappedSolves_;
}

template <class Grid>
std::string Solver<Grid>::takeWarning() {
  return std::exchange(pendingWarning_, std::string());
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_MOMENTUM_EXIT_HPP
