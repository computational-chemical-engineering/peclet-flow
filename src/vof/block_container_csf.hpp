/// @file
/// @brief flow — VoF block container, rung W2 per block: the curvature and the CSF face force
/// (enableCsf, computeCsf, setKappaMax, allocateCsf, buildCsfForce).
///
/// Out-of-line member definitions of `peclet::flow::vof::VofBlockSet`. Declarations, docstrings
/// and the class state live in vof/block_container.hpp, which includes this file at its bottom;
/// this file is never included on its own. The batched CSF is in block_container_batched.hpp.
#ifndef PECLET_FLOW_VOF_BLOCK_CONTAINER_CSF_HPP
#define PECLET_FLOW_VOF_BLOCK_CONTAINER_CSF_HPP

namespace peclet::flow::vof {

inline void VofBlockSet::enableCsf(double sigmaValue) {
  csfEnabled = true;
  sigma = sigmaValue;
  for (std::size_t i = 0; i < blocks_.size(); ++i)
    if (blocks_[i].mine_ && blocks_[i].allocated_)
      allocateCsf(i);
}

inline void VofBlockSet::computeCsf(SField fx, SField fy, SField fz) {
  if (!exch_)
    throw std::runtime_error("peclet::flow::vof::VofBlockSet: no exchange installed");
  curvStats_ = VofCurvature::Stats{};
  if (csfBatchEligible()) {  // C1 §5.9 stage 6: every pass for all blocks in one launch
    computeCsfBatched();
    exch_->scatterForceSum(blocks_, fx, fy, fz);
    return;
  }
  // Tier 3 of every local block in ONE batched launch (VofCurvature::computeBegin): bit-identical
  // to the per-block cascade, which ran the 5^3 fit's full latency once per block, serially.
  bool batch = true;
  for (auto& b : blocks_)
    if (b.mine_ && !b.curv_.useWorklist)
      batch = false;
  if (batch) {
    std::vector<VofCurvFallbackJob> jobs;
    for (auto& b : blocks_)
      if (b.mine_) {
        b.curv_.computeBegin(b.adv_.colour());
        jobs.push_back(b.curv_.fallbackJob(b.adv_.colour()));
      }
    VofCurvature::fallbackBatch(jobs);
  }
  for (auto& b : blocks_) {
    if (!b.mine_)
      continue;
    const VofCurvature::Stats st = batch ? b.curv_.computeEnd() : b.curv_.compute(b.adv_.colour());
    curvStats_.interfacial += st.interfacial;
    curvStats_.hf += st.hf;
    curvStats_.hfMixed += st.hfMixed;
    curvStats_.hfFit += st.hfFit;
    curvStats_.pv += st.pv;
    curvStats_.pvReduced += st.pvReduced;
    curvStats_.noEstimate += st.noEstimate;
    curvStats_.clipped += st.clipped;
    buildCsfForce(b);
  }
  exch_->scatterForceSum(blocks_, fx, fy, fz);
}

inline void VofBlockSet::setKappaMax(double km) {
  curvProto.kappaMax = km;
  for (auto& b : blocks_)
    b.curv_.kappaMax = km;
}

inline void VofBlockSet::allocateCsf(std::size_t idx) {
  VofBlock& b = blocks_[idx];
  const I3 n = b.adv_.inner();
  b.curv_.init(n.x, n.y, n.z, ghost_);
  // EVERY tunable of the prototype, the metric included (review finding 1: this list once
  // dropped `pureEps`, so a block WY at wispEps 1e-8 was judged at the 1e-10 purity floor and the
  // HF tier decayed into the PV fallback silently, 63.8 % -> 52.3 %; and it never carried the
  // metric, so a cascade re-allocated by a re-centring ran an anisotropic block at unit metric).
  b.curv_.copyTunablesFrom(curvProto);
  const long len = static_cast<long>(b.adv_.extent().x) * b.adv_.extent().y * b.adv_.extent().z;
  for (int c = 0; c < 3; ++c)
    b.f_[c] = SField("vof::block::csf", len);
}

inline void VofBlockSet::buildCsfForce(VofBlock& b) {
  const I3 e = b.adv_.extent(), n = b.adv_.inner();
  const int g = ghost_;
  // Phase 3 (V3.1): the same per-axis pressure-gradient weight `1/h_a'^2` the global
  // `Solver::addCsfRhs` uses. `h_` stays the (index) block spacing and is not that weight.
  const double sig = sigma;
  const double wgt[3] = {metric_.h[0] * metric_.h[0], metric_.h[1] * metric_.h[1],
                         metric_.h[2] * metric_.h[2]};
  SField cv = b.adv_.colour(), kp = b.curv_.kappa(), kb = b.curv_.branch();
  const long sy = e.x, sz = static_cast<long>(e.x) * e.y;
  for (int c = 0; c < 3; ++c) {
    SField ff = b.f_[c];
    const double wc = wgt[c];
    const long strd = (c == 0) ? 1 : (c == 1 ? sy : sz);
    Kokkos::parallel_for(
        "vof::block::csf_force", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = L3(x, y, z, e);
          const double dC = cv(i) - cv(i - strd);
          double f = 0.0;
          if (dC != 0.0) {
            double kf = 0.0;
            vof::csfFaceCurvature(kp(i - strd), kb(i - strd), kp(i), kb(i), kf);
            f = vof::csfFaceForce(sig, kf, dC, wc);
          }
          ff(i) = f;
        });
  }
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_BLOCK_CONTAINER_CSF_HPP
