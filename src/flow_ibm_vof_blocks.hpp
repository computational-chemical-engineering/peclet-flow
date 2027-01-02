/// @file
/// @brief flow — IbmSolver Volume-of-Fluid, the per-bubble block container: block overlap
/// (union, debris, phantom capillary bound) and the enable/step/read-out of VoF blocks and their
/// CSF.
///
/// Out-of-line member definitions of peclet::flow::Solver, one part of the VoF domain header
/// flow_ibm_vof.hpp (declarations, docstrings and the class state live in flow_ibm.hpp), which
/// includes this file at its bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_VOF_BLOCKS_HPP
#define PECLET_FLOW_FLOW_IBM_VOF_BLOCKS_HPP

namespace peclet::flow {

template <class Grid>
std::vector<vof::VofBox> Solver<Grid>::vofBlockRankBoxes(int size) const {
  std::vector<vof::VofBox> rb(static_cast<std::size_t>(size));
  const I3 gs = vofGlobalSize();
#ifdef PECLET_FLOW_MPI
  if (distributed_ && dec_) {
    for (int r = 0; r < size; ++r) {
      const auto b = dec_->block(static_cast<std::size_t>(r));
      for (int d = 0; d < 3; ++d) {
        rb[r].lo[d] = static_cast<int>(b.origin[d]);
        rb[r].hi[d] = static_cast<int>(b.origin[d] + b.size[d]);
      }
    }
    return rb;
  }
#endif
  rb[0].hi[0] = gs.x;
  rb[0].hi[1] = gs.y;
  rb[0].hi[2] = gs.z;
  return rb;
}

template <class Grid>
void Solver<Grid>::bindVofBlockPatch() {
  if (!vofBlockExch_)
    return;
  // The rank table first, for the same reason: `buildVofBlock` runs on every re-decomposition
  // (redistribute -> initMpi), and the pieces are meaningless against the old boxes.
  int size = 1;
#ifdef PECLET_FLOW_MPI
  if (distributed_)
    MPI_Comm_size(comm_, &size);
#endif
  vofBlockExch_->setRankBoxes(vofBlockRankBoxes(size));
  vof::VofBlockExchange::Patch pp;
  pp.e = I3{e3_.x, e3_.y, e3_.z};
  pp.n = I3{nx_, ny_, nz_};
  pp.o = vofOrigin();
  pp.g = kVofG;
  vofBlockExch_->setPatch(pp, vofAdv_.faceVel(0), vofAdv_.faceVel(1), vofAdv_.faceVel(2));
}

template <class Grid>
void Solver<Grid>::harvestVofBlockUnion() {
  if (vofOverlapDensity_ && vofBlkS_.extent(0)) {
    // vof_overlap_design §5.6, opt-in: the overlap volume as film liquid (the "tent").
    const long len3 = static_cast<long>(e3_.x) * e3_.y * e3_.z;
    if (static_cast<long>(vofBlkCeff_.extent(0)) != len3)
      vofBlkCeff_ = SField("vof::blockcsf::ceff", len3);
    const I3 e = I3{e3_.x, e3_.y, e3_.z};
    const int g = kVofG;
    SField un = vofAdv_.colour(), sm = vofBlkS_, ce = vofBlkCeff_;
    Kokkos::parallel_for(
        "vof::block::tent", MDRange3<SExec>(SExec(), {g, g, g}, {g + nx_, g + ny_, g + nz_}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = L3(x, y, z, e);
          const double sv = sm(i);
          ce(i) = (sv <= 1.0 + 1e-8) ? un(i) : Kokkos::fmax(0.0, 2.0 - sv);
        });
    Kokkos::fence();
    copyInner(cField_, e_, G, CCConst(vofBlkCeff_), e3_, kVofG);
  } else {
    copyInner(cField_, e_, G, CCConst(vofAdv_.colour()), e3_, kVofG);
  }
  fillPropGhosts(cField_);
}

template <class Grid>
void Solver<Grid>::updateVofBlockOverlap() {
  vofOverlap_ = VofOverlapCensus{};
  if (!vofBlocks_ || !(vofBlocks_->csfEnabled || vofOverlapDensity_))
    return;
  const long len3 = static_cast<long>(e3_.x) * e3_.y * e3_.z;
  if (static_cast<long>(vofBlkS_.extent(0)) != len3)
    vofBlkS_ = SField("vof::blockcsf::sum", len3);
  vofBlocks_->scatterSum(vofBlkS_);
  const I3 e = I3{e3_.x, e3_.y, e3_.z};
  const int g = kVofG;
  SField sm = vofBlkS_;
  double mx = 0.0, ex = 0.0;
  long nc = 0;
  Kokkos::parallel_reduce(
      "vof::block::overlap_census",
      MDRange3<SExec>(SExec(), {g, g, g}, {g + nx_, g + ny_, g + nz_}),
      KOKKOS_LAMBDA(int x, int y, int z, double& m, double& a, long& c) {
        const double sv = sm(L3(x, y, z, e));
        m = Kokkos::fmax(m, sv);
        if (sv > 1.0 + 1e-8) {
          a += sv - 1.0;
          ++c;
        }
      },
      Kokkos::Max<double>(mx), ex, nc);
  CCExec().fence("peclet::flow::vof_overlap_census");  // S4: instance, not global
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    double gm = 0.0, ge = 0.0;
    long gc = 0;
    MPI_Allreduce(&mx, &gm, 1, MPI_DOUBLE, MPI_MAX, comm_);
    MPI_Allreduce(&ex, &ge, 1, MPI_DOUBLE, MPI_SUM, comm_);
    MPI_Allreduce(&nc, &gc, 1, MPI_LONG, MPI_SUM, comm_);
    mx = gm;
    ex = ge;
    nc = gc;
  }
#endif
  vofOverlap_.maxSum = mx;
  vofOverlap_.excess = ex;
  vofOverlap_.cells = nc;
  // Under the opt-in overlap density the phantom is an ordinary liquid-gas interface (C_eff runs
  // 0.5 -> 0 across it), so the base bound is the right one there (vof_overlap_design §5.6, G7a).
  // The TRIGGER is S > 1 + 1e-2, not the census's 1 + 1e-8 (vof_overlap_design §11): Weymouth-Yue
  // residue of one marker inside another keeps S a hair above 1 on nearly every step after a
  // contact (measured: bound on 5028 of 5907 shear steps, every channel_18 step), whereas a
  // phantom interface worth a capillary mode means a marker's band inside another's body.
  constexpr double kPhantomTrigger = 1e-2;
  vofOverlap_.active = vofPhantomBound_ && vofBlocks_->csfEnabled && !vofOverlapDensity_ &&
                       mx > 1.0 + kPhantomTrigger;
}

template <class Grid>
void Solver<Grid>::setVofPhantomCapillaryBound(bool enabled) {
  vofPhantomBound_ = enabled;
  vofOverlap_.active = vofOverlap_.active && enabled;  // takes effect for the very next step
}

template <class Grid>
void Solver<Grid>::setVofBlockDebris(bool enabled) {
  vofBlockDebris_ = enabled ? 1 : 0;
  if (vofBlocks_ && vofBlocks_->csfEnabled)
    vofBlocks_->debrisRemove = enabled;
}

template <class Grid>
void Solver<Grid>::setVofBlockOverlapDensity(bool enabled) {
  if (!vofBlocks_)
    throw std::runtime_error("set_vof_block_overlap_density: call enable_vof_blocks first");
  vofOverlapDensity_ = enabled;
  updateVofBlockOverlap();
  harvestVofBlockUnion();
}

template <class Grid>
void Solver<Grid>::enableVofBlocks(const std::vector<std::array<double, 4>>& seeds) {
  prepareVofBlocks();
  for (const auto& sd : seeds)
    vofBlocks_->seedSphere(sd[0], sd[1], sd[2], sd[3]);
  vofBlocks_->scatter(vofAdv_.colour());
  finishVofBlocks();
}

template <class Grid>
void Solver<Grid>::prepareVofBlocks() {
  if (!vofEnabled_)
    throw std::runtime_error("enable_vof_blocks: VoF is not enabled (call enable_vof first)");
  if (vofMomEnabled_)
    throw std::runtime_error(kVofMomBlocksMsg);
  if (hasSolid_)
    throw std::runtime_error(
        "enable_vof_blocks: the block container is ALL-FLUID at rung W0 (the cut-cell block is "
        "rung W12). Drop set_solid, or use the structured colour field (advect_vof).");
  refuseBlocksOnWettingWall("enable_vof_blocks", contactAngleSet_, true);
  int rank = 0, size = 1;
#ifdef PECLET_FLOW_MPI
  if (distributed_) {
    MPI_Comm_rank(comm_, &rank);
    MPI_Comm_size(comm_, &size);
  }
#endif
  vofBlocks_ = std::make_shared<vof::VofBlockSet>();
  const std::array<bool, 3> per{vofAxisPeriodic(0), vofAxisPeriodic(1), vofAxisPeriodic(2)};
  vofBlocks_->init(vofGlobalSize(), per, rank, size, 1.0);  // flow works in cell units
  // The anisotropic metric: `pushVofMetric` runs from `refreshUnitDerived`, which in the documented
  // order (Solver(extent) -> set_rho -> ... -> enable_vof_blocks) fires BEFORE the block set
  // exists, so the set is created here with the metric already in force (review2 finding 1: the
  // block CSF silently ran on the unit metric on every anisotropic box).
  vofBlocks_->setMetric(u_.vofMetric());
  vofBlocks_->cflLimit = vofCflLimit_;
  // vof_overlap_design §12.1: the block advectors run the SAME wisp guard as the global one (the
  // enable_vof value); at 0 they reconstruct 1e-33 residue into NaN (channel_18, step 10908).
  vofBlocks_->setWispEps(vofAdv_.wispEps);
  vofBlockExch_ = std::make_shared<vof::VofBlockExchange>();
  vofBlockExch_->init(vofGlobalSize(), per, vofBlockRankBoxes(size), rank);
#ifdef PECLET_FLOW_MPI
  if (distributed_)
    vofBlockExch_->setComm(comm_);
#endif
  bindVofBlockPatch();
  vofBlocks_->setExchange(vofBlockExch_);
}

template <class Grid>
void Solver<Grid>::finishVofBlocks() {
  vofBlocks_->assignMasters();
  vofBlocks_->scatter(vofAdv_.colour());
  harvestVofBlockUnion();
}

template <class Grid>
bool Solver<Grid>::vofBlocksEnabled() const {
  return static_cast<bool>(vofBlocks_);
}

template <class Grid>
void Solver<Grid>::disableVofBlocks() {
  vofBlocks_.reset();
  vofBlockExch_.reset();
}

template <class Grid>
void Solver<Grid>::advectVofBlocks(double dtPhysArg, bool requireSolenoidal) {
  advectVofBlocksInternal(dtPhysArg * u_.timeToInt(), requireSolenoidal);
}

template <class Grid>
void Solver<Grid>::advectVofBlocksInternal(double dt, bool requireSolenoidal) {
  if (!vofBlocks_)
    throw std::runtime_error("advect_vof_blocks: call enable_vof_blocks first");
  if (requireSolenoidal) {
    refuseGhostFaceField("advect_vof_blocks");
    refuseGhostVof("advect_vof_blocks", faceMotion());
  }
  const double div = requireSolenoidal ? maxOpenDivergenceInternal() : 0.0;  // index-unit gate
  if (!(div <= 1e-10)) {
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "advect_vof_blocks: the current face velocity is not discretely "
                  "divergence-free (max|div(open*u)| = %.6g > 1e-10). Weymouth-Yue conservation "
                  "is conditional on it; project the field first (step() / project()).",
                  div);
    throw std::runtime_error(msg);
  }
  const double _tv0 = vofTick();
  vofBlocks_->timingOn = vofTiming_;
  const double _td0 = vofBlocks_->debrisSeconds;
  bridgeVelocityToVof();  // the block exchange reads THESE views (advector high-face convention)
  vofBlocks_->advect(dt, vofAdv_.colour());
  updateVofBlockOverlap();  // vof_overlap_design §5.6: S, the census, the phantom-bound gate
  harvestVofBlockUnion();
  if (vofTiming_) {
    vofAdd(vt_.blockAdvect, _tv0);
    vt_.blockDebris += vofBlocks_->debrisSeconds - _td0;
  }
}

template <class Grid>
std::vector<vof::VofBlockStats> Solver<Grid>::vofBlockStats() const {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_stats: call enable_vof_blocks first");
  return vofBlocks_->statsAll();
}

template <class Grid>
double Solver<Grid>::vofBlockImbalance() const {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_imbalance: call enable_vof_blocks first");
  return vofBlocks_->cellImbalance();
}

template <class Grid>
void Solver<Grid>::vofBlockCensus(std::vector<long>& masters, std::vector<long>& cells) const {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_census: call enable_vof_blocks first");
  vofBlocks_->masterCensus(masters, cells);
}

template <class Grid>
void Solver<Grid>::setVofBlockAssign(int mode, long every) {
  if (!vofBlocks_)
    throw std::runtime_error("set_vof_block_assign: call enable_vof_blocks first");
  vofBlocks_->assignMode = static_cast<vof::VofMasterAssign>(mode);
  vofBlocks_->reassignEvery = every;
  vofBlocks_->assignMasters();
}

template <class Grid>
int Solver<Grid>::vofBlockAssign() const {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_assign: call enable_vof_blocks first");
  return static_cast<int>(vofBlocks_->assignMode);
}

template <class Grid>
double Solver<Grid>::vofBlockImbalanceOf(int mode) const {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_imbalance_of: call enable_vof_blocks first");
  const auto save = vofBlocks_->assignMode;
  vofBlocks_->assignMode = static_cast<vof::VofMasterAssign>(mode);
  const std::vector<int> m = vofBlocks_->plannedMasters();
  vofBlocks_->assignMode = save;
  const int np = vofBlocks_->size();
  std::vector<long> load(static_cast<std::size_t>(np), 0);
  long tot = 0, mx = 0;
  for (std::size_t i = 0; i < m.size(); ++i) {
    const long w = vofBlocks_->blocks()[i].box.cells();
    load[static_cast<std::size_t>(m[i])] += w;
    tot += w;
  }
  for (long v : load)
    mx = std::max(mx, v);
  return tot == 0 ? 1.0 : static_cast<double>(mx) * np / static_cast<double>(tot);
}

template <class Grid>
void Solver<Grid>::setVofBlockDeviceStaging(bool on) {
  if (!vofBlockExch_)
    throw std::runtime_error("set_vof_block_device_staging: call enable_vof_blocks first");
  vofBlockExch_->deviceStaging = on;
}

template <class Grid>
void Solver<Grid>::setVofBlockPool(bool on) {
  if (!vofBlocks_)
    throw std::runtime_error("set_vof_block_pool: call enable_vof_blocks first");
  vofBlocks_->usePool = on;
  if (!on)
    vofBlocks_->clearPool();
}

template <class Grid>
std::array<long, 2> Solver<Grid>::vofBlockPoolStats() const {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_pool_stats: call enable_vof_blocks first");
  return {vofBlocks_->poolHits(), vofBlocks_->poolMisses()};
}

template <class Grid>
void Solver<Grid>::enableVofBlocksFromField(const std::vector<std::array<int, 6>>& boxes) {
  prepareVofBlocks();
  for (const auto& q : boxes) {
    vof::VofBox bb;
    for (int d = 0; d < 3; ++d) {
      bb.lo[d] = q[d];
      bb.hi[d] = q[3 + d];
    }
    vofBlocks_->seedBox(bb);
  }
  bridgeColourToVof();  // the caller's `set_vof` field -> the g=3 patch the gather reads
  vofBlocks_->finishSeeding(vofAdv_.colour());
  finishVofBlocks();
}

template <class Grid>
std::vector<double> Solver<Grid>::vofBlockColour(long id) {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_color: call enable_vof_blocks first");
  if (id < 0 || static_cast<std::size_t>(id) >= vofBlocks_->count())
    throw std::runtime_error("vof_block_color: no such block id");
  return vofBlocks_->blockColourHost(static_cast<std::size_t>(id));
}

template <class Grid>
std::vector<double> Solver<Grid>::vofBlockKappa(long id) {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_kappa: call enable_vof_blocks first");
  if (id < 0 || static_cast<std::size_t>(id) >= vofBlocks_->count())
    throw std::runtime_error("vof_block_kappa: no such block id");
  return vofBlocks_->blockKappaHost(static_cast<std::size_t>(id));
}

template <class Grid>
void Solver<Grid>::enableVofBlocksFromColours(const std::vector<std::array<int, 6>>& boxes,
                                              const std::vector<std::vector<double>>& colours) {
  if (boxes.size() != colours.size())
    throw std::runtime_error("enable_vof_blocks_from_colors: one color array per box is required");
  prepareVofBlocks();
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    vof::VofBox bb;
    for (int d = 0; d < 3; ++d) {
      bb.lo[d] = boxes[i][d];
      bb.hi[d] = boxes[i][3 + d];
    }
    vofBlocks_->seedBoxWithColour(bb, colours[i]);
  }
  finishVofBlocks();
}

template <class Grid>
void Solver<Grid>::enableVofBlockCsf() {
  if (!vofBlocks_)
    throw std::runtime_error("enable_vof_block_csf: call enable_vof_blocks first");
  if (!(sigmaCsf_ > 0.0))
    throw std::runtime_error("enable_vof_block_csf: set_surface_tension(sigma) first (sigma > 0)");
  if constexpr (Grid::collocated)
    throw std::runtime_error(
        "enable_vof_block_csf: the block CSF is STAGGERED-only at rung W2 (the collocated face "
        "-acceleration form is V8's, and composing the two is not this rung).");
  // The block cascade must be the SAME estimator as the structured one -- above all the wisp
  // guard: without `interfaceEps` a Weymouth-Yue round-off wisp is an "interfacial" cell whose
  // zero-area PLIC polygon returns |kappa| ~ 1e8, and the face between it and a real interface
  // carries a force eight orders too large.  Measured consequence when it was missing: the
  // distributed run's CSF force differed from the single-rank one by 6.7e-3 after two steps,
  // amplified from a 3e-16 colour difference by a flipped cascade branch.
  // Every tunable from the structured cascade in ONE copy (review2 finding 2: a hand-written list
  // here once dropped the debug switches), then the three the block path sets itself.
  vofBlocks_->curvProto.copyTunablesFrom(vofCurv_);
  vofBlocks_->curvProto.interfaceEps = csfInterfaceEps_;
  // Same contract as the structured cascade: the purity test follows the advector
  // (VofCurvature::pureEps).
  vofBlocks_->curvProto.pureEps = vofAdv_.wispEps;
  vofBlocks_->setWispEps(vofAdv_.wispEps);  // §12.1: the advectors follow the same value
  vofBlocks_->curvProto.kappaMax = vofBlockKappaMax_;  // the clip: BLOCK path only (§5.1, §11)
  vofBlocks_->debrisRemove = (vofBlockDebris_ != 0);   // debris removal: default ON (§5.3)
  vofBlocks_->enableCsf(sigmaCsf_);
  const long len3 = static_cast<long>(e3_.x) * e3_.y * e3_.z;
  for (int c = 0; c < 3; ++c) {
    vofBlkF_[c] = SField("vof::blockcsf::patch", len3);
    csfBlkF_[c] = CCField("vof::blockcsf", n_);
  }
  updateVofBlockOverlap();  // an overlap present at seeding gates the very first step
  computeVofBlockCsf();
}

template <class Grid>
void Solver<Grid>::computeVofBlockCsf() {
  if (!vofBlocks_ || !vofBlocks_->csfEnabled)
    return;
  vofBlocks_->computeCsf(vofBlkF_[0], vofBlkF_[1], vofBlkF_[2]);
  for (int c = 0; c < 3; ++c)
    copyInner(csfBlkF_[c], e_, G, CCConst(vofBlkF_[c]), e3_, kVofG);
}

template <class Grid>
std::vector<double> Solver<Grid>::getVofBlockForce(int c) {
  if (!csfBlkF_[c].extent(0))
    throw std::runtime_error("vof_block_force: call enable_vof_block_csf() first");
  return gatherInner(csfBlkF_[c]);
}

template <class Grid>
vof::VofCurvature::Stats Solver<Grid>::vofBlockCurvatureStats() const {
  if (!vofBlocks_)
    throw std::runtime_error("vof_block_curvature_stats: call enable_vof_blocks first");
  return vofBlocks_->csfCurvatureStats();
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_VOF_BLOCKS_HPP
