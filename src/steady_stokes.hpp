/// @file
/// @brief flow — SteadyStokes: the steady Stokes solve of a region with held data
/// (an object beside the Solver, as AndersonAccelerator).
///
/// set_region(mask) builds the region's unknowns (SteadyRegion), its operator K (SteadyOperator)
/// and the block preconditioner (SteadyPreconditioner) once; solve(u, v, w, p) takes the held data
/// (physical units, this rank's block) and returns the fields with the region's unknowns solved:
/// FGMRES(m) right preconditioned on W K x = W b (W = 1/mu on the momentum rows, 1 on the
/// continuity rows), zero initial guess.
///
/// The consistency and stop rule (doc/steady_stokes.md): with s_t = ||W b||_t per segment t,
/// S = ||W b|| and D = {components with s_t > 1e-13 S}, a true residual is accepted iff every
/// segment has ||W r||_t <= max(rtol s_t, 1e-13 S) for t in D and <= max(1e-13 S, rtol min_D s_d)
/// off D (the extra segment included); the Arnoldi target is max(rtol min_D s_d, 1e-13 S). A
/// right-hand side with max_c delta_c > rtol is refused as "inconsistent" before any iteration;
/// S = 0 returns the exact solution x = 0 without iterating. D can be empty with S > 0 (data on the
/// extra segment only): that is solved like any other. "converged" is that test: a component with
/// rtol s_t < 1e-13 S (a floor segment) may end far above rtol. The result says so (rtolMet,
/// rtolResidual, floorResidual, floorSegments); under MPI every rank has the same values.
///
/// Pressure offset: b carries rscale p at the held/unknown interfaces, so a
/// constant added to the input pressure would move s_t, S and D. The solve subtracts p0 = the mean
/// held input pressure over the gauge cells of all components from every input pressure before b
/// is formed and adds it back to the solved pressures; held values are returned as given.
///
/// solve() overwrites the Solver's live fields (u, v, w, p, u^n and the predictor's work arrays).
/// Afterwards u, v, w hold the solution on the unknowns and 0 on every held entry; p holds the
/// solution minus p0 on the unknowns and 0 on held entries and gauges; u^n is not updated. Set the
/// state again before stepping. It refuses by name when rho, mu, dt, the geometry, the wall
/// closure or the partition changed since set_region. Collective under MPI.
#ifndef PECLET_FLOW_STEADY_STOKES_HPP
#define PECLET_FLOW_STEADY_STOKES_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fgmres.hpp"
#include "flow_ibm.hpp"
#include "steady_operator.hpp"
#include "steady_preconditioner.hpp"
#include "steady_region.hpp"

namespace peclet::flow {

struct SteadyStokesParams {
  double rtol = 1e-10;
  int maxIterations = 400;
  int restart = 40;  // FGMRES(m); 20 halves the memory of the Krylov basis
};

struct SteadyStokesResult {
  bool converged = false;
  int iterations = 0;
  int restarts = 0;
  double residual = 0.0;       // max over D of ||W r||_c / ||W b||_c (the last true residual)
  bool rtolMet = false;        // every component of D has ||W r||_c <= rtol ||W b||_c
  double rtolResidual = 0.0;   // `residual` over the components of D held to rtol
  double floorResidual = 0.0;  // `residual` over the floorSegments, held to 1e-13 S instead
  double consistency = 0.0;    // max_c delta_c
  std::string reason;          // "converged", "max_iterations" or "inconsistent"
  double seconds = 0.0;
  int floorSegments = 0;        // segments of D accepted at the 1e-13 S floor (rtol s_c below it)
  int noDataSegments = 0;       // segments off D (the extra segment included)
  double pressureOffset = 0.0;  // p0, physical units
  std::vector<std::uint8_t> data;  // per segment: 1 = in D (a component with data)
  // Per segment (component id = SteadyRegion::componentIds; the extra segment last), internal
  // units:
  std::vector<double> dataNorm;      // ||W b||_t
  std::vector<double> residualNorm;  // ||W r||_t, the last true residual; empty when "inconsistent"
  std::vector<double> estimate;      // the Arnoldi residual estimate per iteration (absolute)
  std::vector<double> trueNorm;      // ||W r||_2 at the end of every cycle
};

template <class Grid>
class SteadyStokes {
 public:
  using Fields = std::array<std::vector<double>, 4>;  // u, v, w, p: (nx, ny, nz) x fastest

  explicit SteadyStokes(Solver<Grid>& solver);

  // `cells`: this rank's inner block, x fastest, nonzero = in the region. Collective. A throw
  // leaves the object without a region.
  void setRegion(const std::vector<std::uint8_t>& cells);
  bool hasRegion() const { return region_ != nullptr; }
  const steady::SteadyRegion<Grid>& region() const;
  steady::SteadyPreconditioner<Grid>& preconditioner();
  // Held data in, solution out (physical units). Collective.
  SteadyStokesResult solve(Fields& f, const SteadyStokesParams& p);
  // The Schur arm; after set_region a change rebuilds the Schur weights (collective). A
  // throw in that rebuild drops the region (its weights are half replaced).
  void setSchurApproximation(steady::SchurApproximation a);
  steady::SchurApproximation schurApproximation() const { return schur_.arm; }
  // k FCG iterations of the Schur inverse (1 <= k <= 16, default 8).
  void setSchurCycles(int k);
  int schurCycles() const { return schur_.cycles; }
  // Pocket deflation of the Schur inverse at threshold theta (default 0.1, 0 = off);
  // after set_region a change rebuilds it (collective); a throw keeps the previous theta in use.
  void setSchurDeflation(double theta);
  double schurDeflation() const { return schur_.deflation; }

  // (public for nvcc extended lambdas) y *= s on the momentum entries of a compact vector.
  void scaleMomentum(CCField y, double s) const;

 private:
  void dropRegion();
  bool rebuildsPreconditioner();  // a setter acts on pc_ (a stale region is dropped first)
  void indexSolved(const steady::SteadyRegion<Grid>& region);
  struct Stop;  // the segment thresholds of one right-hand side
  Stop stopRule(const steady::Consistency& c, double rtol, SteadyStokesResult& res) const;
  void toInternal(Fields& f, double& p0) const;
  void fromInternal(Fields& f, const Fields& in, double p0);
  bool accept(const Stop& st, CCConst r, SteadyStokesResult& res) const;
  void runKrylov(CCField b, CCField x, const Stop& st, const SteadyStokesParams& p,
                 SteadyStokesResult& res);

  Solver<Grid>& s_;
  steady::SchurOptions schur_;
  std::unique_ptr<steady::SteadyRegion<Grid>> region_;
  std::unique_ptr<steady::SteadyOperator<Grid>> op_;
  std::unique_ptr<steady::SteadyPreconditioner<Grid>> pc_;
  std::unique_ptr<krylov::Fgmres<CCExec, CCMem>> krylov_;
  std::array<std::vector<std::uint8_t>, 4> unknown_;  // host: 1 = solved (p: gauges excluded)
  std::vector<long> gaugeLocal_;                      // inner index of each gauge here, or -1
  CCField work_;                                      // compact scratch
};

template <class Grid>
struct SteadyStokes<Grid>::Stop {
  std::vector<double> threshold;  // per segment
  std::vector<std::uint8_t> data;
  std::vector<double> scale;
  double rtol = 0.0;
  double target = 0.0;
  bool atFloor(std::size_t t) const { return threshold[t] > rtol * scale[t]; }  // t in D
};

template <class Grid>
SteadyStokes<Grid>::SteadyStokes(Solver<Grid>& solver) : s_(solver) {
  s_.steadyRequireScope("SteadyStokes");
}

template <class Grid>
const steady::SteadyRegion<Grid>& SteadyStokes<Grid>::region() const {
  if (!region_)
    throw std::runtime_error("SteadyStokes: call set_region(mask) first");
  return *region_;
}

template <class Grid>
steady::SteadyPreconditioner<Grid>& SteadyStokes<Grid>::preconditioner() {
  if (!pc_)
    throw std::runtime_error("SteadyStokes: call set_region(mask) first");
  return *pc_;
}

template <class Grid>
void SteadyStokes<Grid>::dropRegion() {
  krylov_.reset();
  pc_.reset();
  op_.reset();
  region_.reset();
}

// Nothing is rebuilt on the views of a stale region: it goes, and solve asks for set_region.
template <class Grid>
bool SteadyStokes<Grid>::rebuildsPreconditioner() {
  if (region_ && region_->staleReason(s_))
    dropRegion();
  return pc_ != nullptr;
}

template <class Grid>
void SteadyStokes<Grid>::setSchurApproximation(steady::SchurApproximation a) {
  if (rebuildsPreconditioner()) {
    try {
      pc_->setSchur(a);
    } catch (...) {
      dropRegion();
      throw;
    }
  }
  schur_.arm = a;
}

template <class Grid>
void SteadyStokes<Grid>::setSchurCycles(int k) {
  if (rebuildsPreconditioner())
    pc_->setCycles(k);  // validates k
  else if (k < 1 || k > steady::kSchurCyclesMax)
    throw std::invalid_argument(
        "SteadyStokes.diagnostics.set_schur_cycles: cycles must be in [1, 16]");
  schur_.cycles = k;
}

template <class Grid>
void SteadyStokes<Grid>::setSchurDeflation(double theta) {
  if (rebuildsPreconditioner())
    pc_->setDeflation(theta);  // validates theta
  else
    steady::checkDeflation(theta);
  schur_.deflation = theta;
}

template <class Grid>
void SteadyStokes<Grid>::setRegion(const std::vector<std::uint8_t>& cells) {
  dropRegion();
  s_.steadyRequireScope("SteadyStokes.set_region");
  s_.requireTimeStep("SteadyStokes.set_region",
                     ". The steady solution does not depend on its value: the operator is built "
                     "from the momentum rows, and the rho/dt term they hold is taken out again");
  // The momentum operator current: steadyResidual rebuilds it from the present rho, mu, dt and
  // geometry, whatever the last step() left there (and restores every field it writes).
  const auto c = s_.steadyAccess().cells;
  const std::size_t ni = (std::size_t)c[0] * c[1] * c[2];
  if (cells.size() != ni)
    throw std::runtime_error(
        "SteadyStokes.set_region: the region must be an (nx, ny, nz) mask of this rank's block");
  const std::vector<double> zero(ni, 0.0);
  s_.steadyResidual(zero, zero, zero, zero);
  // Built into locals and moved in at the end: hasRegion() means a complete set.
  auto region = std::make_unique<steady::SteadyRegion<Grid>>(s_, cells);
  auto op = std::make_unique<steady::SteadyOperator<Grid>>(s_, *region);
  auto pc = std::make_unique<steady::SteadyPreconditioner<Grid>>(s_, *region, true, schur_);
  work_ = CCField("steady_stokes_work", region->size());
  indexSolved(*region);
  region_ = std::move(region);
  op_ = std::move(op);
  pc_ = std::move(pc);
}

// Host masks of the solved entries, and the gauges this rank owns.
template <class Grid>
void SteadyStokes<Grid>::indexSolved(const steady::SteadyRegion<Grid>& region) {
  const steady::BlockIndex& b = region.block();
  const auto host = [&b](CCConst f, double lo, double hi) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f);
    std::vector<std::uint8_t> m((std::size_t)b.inner());
    for (long n = 0; n < b.inner(); ++n)
      m[(std::size_t)n] = (h(b.padded(n)) > lo && h(b.padded(n)) < hi) ? 1 : 0;
    return m;
  };
  for (int a = 0; a < 3; ++a)
    unknown_[a] = host(region.unknownFaces(a), 0.5, 1.5);
  unknown_[3] = host(region.unknownCells(), 0.5, 1.5);  // gauges (2) are held
  const std::vector<std::uint8_t> gauge = host(region.unknownCells(), 1.5, 2.5);
  gaugeLocal_.assign(region.gaugeCells().size(), -1);
  for (long n = 0; n < b.inner(); ++n) {
    if (!gauge[(std::size_t)n])
      continue;
    const double g = b.flat(n);
    const auto& gc = region.gaugeCells();
    const auto it = std::find(gc.begin(), gc.end(), g);
    if (it != gc.end())
      gaugeLocal_[(std::size_t)(it - gc.begin())] = n;
  }
}

template <class Grid>
void SteadyStokes<Grid>::toInternal(Fields& f, double& p0) const {
  const auto& u = region_->access().units;
  for (int a = 0; a < 3; ++a)
    for (double& x : f[a])
      x *= u.velToInt(a);
  for (double& x : f[3])
    x *= u.pToInt();
  // p0 = the mean held pressure over the gauges of all components (one allreduce).
  double sum = 0.0;
  for (const long n : gaugeLocal_)
    if (n >= 0)
      sum += f[3][(std::size_t)n];
#ifdef PECLET_FLOW_MPI
  if (region_->access().comm != MPI_COMM_NULL)
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, region_->access().comm);
#endif
  const std::size_t nc = gaugeLocal_.size();
  p0 = nc > 0 ? sum / (double)nc : 0.0;
  for (double& x : f[3])
    x -= p0;
}

template <class Grid>
void SteadyStokes<Grid>::fromInternal(Fields& f, const Fields& in, double p0) {
  const auto& u = region_->access().units;
  const char* names[4] = {"u", "v", "w", "p"};
  for (int t = 0; t < 4; ++t) {
    const std::vector<double> x = s_.gatherInner(s_.fieldView(names[t]));
    const double add = t == 3 ? p0 : 0.0;
    const double toPhys = t == 3 ? u.pToPhys() : u.velToPhys(t);
    f[t] = in[t];
    for (std::size_t n = 0; n < x.size(); ++n)
      if (unknown_[t][n])
        f[t][n] = (x[n] + add) * toPhys;
  }
}

template <class Grid>
void SteadyStokes<Grid>::scaleMomentum(CCField y, double s) const {
  Kokkos::parallel_for(
      "peclet::flow::steady_stokes_w", Kokkos::RangePolicy<CCExec>(0, region_->offsets()[3]),
      KOKKOS_LAMBDA(long k) { y(k) *= s; });
}

template <class Grid>
typename SteadyStokes<Grid>::Stop SteadyStokes<Grid>::stopRule(const steady::Consistency& c,
                                                               double rtol,
                                                               SteadyStokesResult& res) const {
  Stop st;
  const std::size_t ns = c.scale.size();
  const double floor = steady::SteadyRegion<Grid>::dataFloor * c.total;
  double minD = 0.0;
  bool any = false;
  for (std::size_t t = 0; t < ns; ++t)
    if (c.data[t]) {
      minD = any ? std::min(minD, c.scale[t]) : c.scale[t];
      any = true;
    }
  st.threshold.resize(ns);
  st.data = c.data;
  st.scale = c.scale;
  st.rtol = rtol;
  res.data = c.data;
  res.dataNorm = c.scale;
  res.floorSegments = 0;
  res.noDataSegments = 0;
  for (std::size_t t = 0; t < ns; ++t) {
    if (c.data[t]) {
      st.threshold[t] = std::max(rtol * c.scale[t], floor);
      res.floorSegments += rtol * c.scale[t] < floor ? 1 : 0;
    } else {
      st.threshold[t] = std::max(floor, rtol * minD);
      ++res.noDataSegments;
    }
  }
  st.target = std::max(rtol * minD, floor);
  return st;
}

template <class Grid>
bool SteadyStokes<Grid>::accept(const Stop& st, CCConst r, SteadyStokesResult& res) const {
  res.residualNorm = region_->segmentNorms(r, 1.0);  // r is W-scaled already
  const std::vector<double>& nr = res.residualNorm;
  bool ok = true;
  res.rtolMet = true;
  res.rtolResidual = res.floorResidual = 0.0;
  for (std::size_t t = 0; t < nr.size(); ++t) {
    ok = ok && nr[t] <= st.threshold[t];
    if (!st.data[t])
      continue;
    double& worst = st.atFloor(t) ? res.floorResidual : res.rtolResidual;
    worst = std::max(worst, nr[t] / st.scale[t]);
    res.rtolMet = res.rtolMet && nr[t] <= st.rtol * st.scale[t];
  }
  res.residual = std::max(res.rtolResidual, res.floorResidual);
  return ok;
}

template <class Grid>
void SteadyStokes<Grid>::runKrylov(CCField b, CCField x, const Stop& st,
                                   const SteadyStokesParams& p, SteadyStokesResult& res) {
  const long n = region_->size();
  if (!krylov_ || krylov_->restartLength() != p.restart)
    krylov_ = std::make_unique<krylov::Fgmres<CCExec, CCMem>>(n, p.restart);
  const double mu = region_->access().mu;
  using Vec = typename krylov::Fgmres<CCExec, CCMem>::Vec;
  typename krylov::Fgmres<CCExec, CCMem>::Ops ops;
  ops.apply = [this, mu](const Vec& in, const Vec& out) {
    op_->apply(in, out);
    scaleMomentum(out, 1.0 / mu);
  };
  ops.precond = [this, mu](const Vec& v, const Vec& z) {
    Kokkos::deep_copy(work_, v);
    scaleMomentum(work_, mu);  // M_W^-1 = M^-1 W^-1
    pc_->apply(CCConst(work_), z);
  };
  ops.sum = [this](double* v, int k) {
#ifdef PECLET_FLOW_MPI
    if (region_->access().comm != MPI_COMM_NULL)
      MPI_Allreduce(MPI_IN_PLACE, v, k, MPI_DOUBLE, MPI_SUM, region_->access().comm);
#else
    (void)v;
    (void)k;
#endif
  };
  ops.accept = [this, &st, &res](const Vec& r) { return accept(st, CCConst(r), res); };
  krylov::FgmresParams fp;
  fp.restart = p.restart;
  fp.maxIterations = p.maxIterations;
  fp.target = st.target;
  krylov::FgmresResult kr = krylov_->solve(ops, Vec(b), Vec(x), fp);
  res.converged = kr.converged;
  res.iterations = kr.iterations;
  res.restarts = kr.restarts;
  res.estimate = std::move(kr.estimate);
  res.trueNorm = std::move(kr.trueNorm);
  res.reason = kr.converged ? "converged" : "max_iterations";
}

template <class Grid>
SteadyStokesResult SteadyStokes<Grid>::solve(Fields& f, const SteadyStokesParams& p) {
  const auto t0 = std::chrono::steady_clock::now();
  if (!region_)
    throw std::runtime_error("SteadyStokes.solve: call set_region(mask) first");
  region_->requireCurrent(s_, "SteadyStokes.solve", "call set_region(mask) again");
  // Every refusal comes before the input goes into the live fields below.
  s_.steadyRequireScope("SteadyStokes.solve");
  if (s_.steadyAccess().stencilStale)  // changed and set back: the values alone do not show it
    throw std::runtime_error(
        "SteadyStokes.solve: rho, mu or dt changed since the region was set; call "
        "set_region(mask) again");
  const std::size_t ni = (std::size_t)region_->block().inner();
  for (const auto& x : f)
    if (x.size() != ni)
      throw std::runtime_error(
          "SteadyStokes.solve: each field must be an (nx, ny, nz) array of this rank's block");
  SteadyStokesResult res;
  const Fields in = f;
  Fields z = f;
  double p0 = 0.0;
  toInternal(z, p0);
  res.pressureOffset = p0 * region_->access().units.pToPhys();
  const char* names[4] = {"u", "v", "w", "p"};
  for (int t = 0; t < 4; ++t)
    s_.scatterInner(s_.fieldView(names[t]), z[t]);
  const long n = region_->size();
  CCField b("steady_stokes_b", n), x("steady_stokes_x", n);
  op_->rhs(b);
  const steady::Consistency c = region_->consistency(b);
  for (const double d : c.delta)
    res.consistency = std::max(res.consistency, d);
  const Stop st = stopRule(c, p.rtol, res);
  if (res.consistency > p.rtol) {
    res.reason = "inconsistent";
  } else {
    if (c.total == 0.0) {  // W b = 0: x = 0 (its initial value) solves K x = b exactly
      res.converged = true;
      res.rtolMet = true;
      res.reason = "converged";
      res.residualNorm.assign(c.scale.size(), 0.0);
    } else {
      op_->refresh();
      scaleMomentum(b, 1.0 / region_->access().mu);  // W b
      runKrylov(b, x, st, p, res);
    }
    region_->scatter(x,
                     {s_.fieldView("u"), s_.fieldView("v"), s_.fieldView("w"), s_.fieldView("p")});
    fromInternal(f, in, p0);
  }
  CCExec().fence();
  res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

#ifndef PECLET_FLOW_INSTANTIATING
extern template class SteadyStokes<Staggered>;
#endif

}  // namespace peclet::flow

#endif  // PECLET_FLOW_STEADY_STOKES_HPP
