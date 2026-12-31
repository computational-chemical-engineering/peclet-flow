/// @file
/// @brief flow — IbmSolver MPI: initMpi, redistribute, rebalanceByWeights and the post-repartition
/// field-resize passes.
///
/// Out-of-line member definitions of peclet::flow::Solver (QUALITY_PLAN G.1 domain split).
/// Declarations, docstrings and the class state live in flow_ibm.hpp, which includes this file at
/// the bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_MPI_HPP
#define PECLET_FLOW_FLOW_IBM_MPI_HPP

#if defined(PECLET_FLOW_MPI) && defined(__linux__) && defined(KOKKOS_ENABLE_OPENMP)
#include <omp.h>
#include <sched.h>

#include <fstream>
#endif

namespace peclet::flow {

#ifdef PECLET_FLOW_MPI
namespace detail {
// doc/vof_distributed_partition_design.md §5.4 (WO-5): this rank's OpenMP placement against the
// L3 (CCD) domains -- 0 unknown (not a host OpenMP build, not Linux, a thread not pinned to ONE
// cpu, or sysfs unreadable), 1 every thread in one L3 domain, 2 threads in more than one. Each
// thread of one host parallel region reads its own affinity mask. No result depends on it.
inline int hostL3PlacementStatus() {
#if defined(__linux__) && defined(KOKKOS_ENABLE_OPENMP)
  if constexpr (!std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::OpenMP>) {
    return 0;
  } else {
    const int T = Kokkos::OpenMP().concurrency();  // the Kokkos pool, not omp_get_max_threads()
    std::vector<int> cpu(T, -1);
#pragma omp parallel num_threads(T)
    {
      cpu_set_t m;
      CPU_ZERO(&m);
      if (sched_getaffinity(0, sizeof m, &m) == 0 && CPU_COUNT(&m) == 1)
        for (int c = 0; c < CPU_SETSIZE; ++c)
          if (CPU_ISSET(c, &m)) {
            cpu[omp_get_thread_num()] = c;
            break;
          }
    }
    long first = -1;
    bool many = false;
    for (int c : cpu) {
      if (c < 0)
        return 0;
      std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/id");
      long id = -1;
      if (!(f >> id))
        return 0;
      if (first < 0)
        first = id;
      else if (id != first)
        many = true;
    }
    return many ? 2 : 1;
  }
#else
  return 0;
#endif
}
// Collective over `comm` (one MPI_Gather): rank 0 prints one stderr line, once per process, if
// any rank's OpenMP threads span more than one L3 domain. No API, no flag, no result effect.
// One rank stays silent: it has no better layout to move to (design §5.4, ruling 2026-10-19).
inline void warnL3Placement(MPI_Comm comm) {
  static bool printed = false;
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (size < 2)
    return;  // the same answer on every rank of `comm`, so no rank waits in the gather
  const int mine = hostL3PlacementStatus();
  std::vector<int> all(rank == 0 ? size : 0);
  MPI_Gather(&mine, 1, MPI_INT, all.data(), 1, MPI_INT, 0, comm);
  if (rank != 0 || printed)
    return;
  std::string list;
  int n = 0;
  for (int r = 0; r < size; ++r)
    if (all[r] == 2) {
      if (n < 8)
        list += (n ? "," : "") + std::to_string(r);
      else if (n == 8)
        list += ",...";
      ++n;
    }
  if (n == 0)
    return;
  printed = true;
  std::fprintf(stderr,
               "peclet.flow: rank%s %s run%s OpenMP threads on more than one L3 cache domain "
               "(measured up to +18 %% step time); use threads per rank dividing the cores per L3 "
               "domain (AMD EPYC Zen 4: 8), ideally one rank per domain.\n",
               n > 1 ? "s" : "", list.c_str(), n > 1 ? "" : "s");
  std::fflush(stderr);
}
}  // namespace detail

template <class Grid>
void Solver<Grid>::initMpi(int gnx, int gny, int gnz, MPI_Comm comm) {
  int size = 1;
  MPI_Comm_size(comm, &size);
  detail::warnL3Placement(comm);  // WO-5: one stderr line on rank 0 for a CCD-straddling placement
  weightedDec_ = false;           // the equal-weight partition; rebalanceByWeights sets it
  // Build the shared decomposition so the pressure MG can derive nested coarse levels
  // (CutcellMG::coarsened) — the auto policy by default (set_decomposition(0)), the legacy
  // aligned ORB at 1, coarse-first at >= 2. Depends only on the global grid and that setting, so
  // it matches mpi_block()'s sizing exactly when the same values are passed there.
  initMpi(CutcellMG::decomposition(static_cast<std::size_t>(size), gnx, gny, gnz, decompLevels_,
                                   decompMaxImbalance_),
          comm);
}

template <class Grid>
void Solver<Grid>::initMpi(const peclet::core::decomp::BlockDecomposer<3>& dec, MPI_Comm comm) {
  // The FIRST initMpi must precede the geometry. setSolid builds the pressure MG, the velocity MG,
  // the SDF ghost ring and the cut-cell overlays for the partition in force when it runs; before
  // initMpi that is the single-rank one, so each rank's hierarchy treats its own block as a
  // periodic domain of its own. Nothing below rebuilds it, and the step then runs with a
  // distributed momentum solve but P independent pressure solves: every PCG converges, and the
  // velocity leaves each rank carrying the divergence of its block-local mean (measured, one
  // step: a Gaussian cell force at np = 4, 2x2x1, max|du| 4.0e-2 of max|u| 0.36; a pure-gradient
  // force at np = 2, max|div u| 7.5e-2 where single-rank gives 2e-15). np = 1 is exact by
  // accident -- its block IS the domain -- so the order is enforced at every rank count.
  // redistribute() re-enters here with distributed_ already set and rebuilds the geometry itself.
  if (geometryBuilt_ && !distributed_)
    throw std::runtime_error(
        "init_mpi: call BEFORE the geometry (set_solid / set_pressure_geometry / "
        "set_solid_from_scene) -- the geometry builds the pressure and velocity multigrids for the "
        "partition in force when it runs, so a geometry built first gives every rank an "
        "independent, block-periodic pressure solve (a wrong answer at np > 1, with no error)");
  // The fields were sized by the constructor (or allocateBlock) from SOME partition; the halo is
  // built from `dec`. If the two differ -- a block sized from another ORB, or ranks holding
  // different decompositions -- the exchange would read and write the wrong cells with no error.
  // One collective agrees both: a local mismatch flag (LOR) and the decomposition fingerprint
  // (MIN == MAX), as MAX over {flag, fp, ~fp}. Every rank throws together.
  {
    int csize = 1, crank = 0;
    MPI_Comm_size(comm, &csize);
    MPI_Comm_rank(comm, &crank);
    bool bad = dec.numBlocks() != static_cast<std::size_t>(csize);
    if (!bad) {
      const auto b = dec.block(static_cast<std::size_t>(crank));
      bad = (int)b.size[0] != nx_ || (int)b.size[1] != ny_ || (int)b.size[2] != nz_;
    }
    const std::uint64_t fp = CutcellMG::fingerprint(dec);
    std::uint64_t loc[3] = {bad ? 1ull : 0ull, fp, ~fp}, all[3] = {0, 0, 0};
    MPI_Allreduce(loc, all, 3, MPI_UINT64_T, MPI_MAX, comm);
    if (all[0] != 0 || all[1] != ~all[2])
      throw std::runtime_error(
          all[0] != 0
              ? "init_mpi: the solver's local block does not match the decomposition on at least "
                "one rank -- size Solver(*size) from flow.mpi_block(gnx, gny, gnz, levels=, "
                "max_imbalance=) with the SAME values given to set_decomposition (C++: "
                "CutcellMG::decomposition(np, gnx, gny, gnz, levels, max_imbalance).block(rank))"
              : "init_mpi: the ranks hold different decompositions -- every rank must pass the "
                "same set_decomposition(levels, max_imbalance) and flow.mpi_block(...) values");
  }
  pcInDomain_ = CCField();  // WO-P3g: which ghosts carry a row depends on the decomposition
  pguessCount_ = 0;  // E-dist (doc/vof_projection_distributed_design.md §6 item 4): a new partition
  vmgBuiltLevels_ = 0;
  distributed_ = true;
  comm_ = comm;
  const auto& gs = dec.globalSize();
  gnx_ = (int)gs[0];
  gny_ = (int)gs[1];
  gnz_ = (int)gs[2];
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  std::array<bool, 3> per{true, true, true};
  velHalo_ = std::make_shared<GridHaloTopology<3>>();
  velHalo_->buildTopology(dec, rank, G, per, comm);
  velDev_ = std::make_shared<GridHalo<double>>();
  velDev_->setLabel("velocity g2");
  velDev_->init(*velHalo_);
  // Communication-avoiding momentum sweeps (see smoothComp): the velocity block is g=2 already,
  // so the CA pair needs no new topology — only this float exchange for the stencil ring
  // (operator coefficients are float). Eligible when every rank's block is >= 4 on every axis
  // (rank-uniform: the decomposition is replicated), gated by `set_comm_avoiding`.
  velDevF_ = std::make_shared<GridHalo<MReal>>();
  velDevF_->init(*velHalo_);
  svDev_.reset();  // the sharp fit's stacked exchange follows the partition (rebuilt at the fit)
  svHalo_.reset();
  long minExt = std::numeric_limits<long>::max();
  for (const auto& s : dec.sizes())
    for (int k = 0; k < 3; ++k)
      minExt = std::min(minExt, (long)s[k]);
  minBlockExtent_ = minExt;
  // Also off on an ODD periodic global extent: the wrap ring slot then has the opposite parity of
  // its image, so the colour-0 ring sweep would update it in the wrong colour (per-colour path).
  bool oddPeriodic = false;
  for (int a = 0; a < 3; ++a)
    oddPeriodic = oddPeriodic || (per[a] && gs[a] % 2 != 0);
  caMomentum_ = (caMode_ & kCaMomentum) && minExt >= 4 && !oddPeriodic;
  for (bool& d : momStencilDirty_)
    d = true;
  dec_ = std::make_shared<peclet::core::decomp::BlockDecomposer<3>>(dec);  // remember the partition
  const auto oig = velHalo_->indexer().originInclGhost();
  og_ = {(int)oig[0] + G, (int)oig[1] + G, (int)oig[2] + G};  // block inner origin -> global parity
  // The colour field's OWN g=3 topology follows the same partition (VOF_PLAN §3 rule 1). Rebuilt
  // here rather than only in enableVof() so the order enable_vof/init_mpi does not matter — and
  // because a redistribute() re-inits through this path. The advector's block carries no state
  // between steps (C's canonical storage is the G=2 registry field "C"), so reallocating it is
  // free of consequence.
  if (vofEnabled_)
    buildVofBlock();
}

template <class Grid>
void Solver<Grid>::redistribute(const peclet::core::decomp::BlockDecomposer<3>& newDec) {
  if (!distributed_ || !dec_)
    return;
  int rank = 0;
  MPI_Comm_rank(comm_, &rank);
  const auto ob = dec_->block(rank), nb = newDec.block(rank);
  const int oex = (int)ob.size[0] + 2 * G, oey = (int)ob.size[1] + 2 * G,
            oez = (int)ob.size[2] + 2 * G;
  const int nex = (int)nb.size[0] + 2 * G, ney = (int)nb.size[1] + 2 * G,
            nez = (int)nb.size[2] + 2 * G;

  // 1. gather the surviving registered fields to host padded buffers on the OLD block.
  const auto names = fields_.names();
  std::vector<std::vector<double>> oldHost(names.size()), newHost(names.size());
  for (std::size_t k = 0; k < names.size(); ++k) {
    CCField f = fields_.at(names[k]).data;
    auto h = Kokkos::create_mirror_view(f);
    Kokkos::deep_copy(h, f);
    oldHost[k].assign(h.data(), h.data() + (std::size_t)oex * oey * oez);
    newHost[k].assign((std::size_t)nex * ney * nez, 0.0);
  }
  // 2. redistribute each field OLD -> NEW (host, bit-exact pure data movement).
  std::vector<const double*> op(names.size());
  std::vector<double*> np(names.size());
  for (std::size_t k = 0; k < names.size(); ++k) {
    op[k] = oldHost[k].data();
    np[k] = newHost[k].data();
  }
  // 2b. The Chebyshev driver's kept power iterates (D3, doc/vof_step_performance_design.md §5.13)
  //    are cross-step state of the pressure MG, held on its g = 1 level-0 block: carried along
  //    in the same exchange (inner cells re-padded to G), handed back after the MG rebuild (5b).
  //    Dropping them would make the next re-estimate cold, and an np = 1 rebalance would stop
  //    being bit-exact. Collective decision: every rank carries them or none does.
  int warmLocal = mg_.eigenWarmReady() ? 1 : 0, warmAll = 0;
  MPI_Allreduce(&warmLocal, &warmAll, 1, MPI_INT, MPI_MIN, comm_);
  std::vector<double> eigOld[2], eigNew[2];
  if (warmAll) {
    const CCField src[2] = {mg_.eigenWarmMax(), mg_.eigenWarmMin()};
    const int o1x = (int)ob.size[0] + 2, o1y = (int)ob.size[1] + 2;
    for (int v = 0; v < 2; ++v) {
      auto h = Kokkos::create_mirror_view(src[v]);
      Kokkos::deep_copy(h, src[v]);
      eigOld[v].assign((std::size_t)oex * oey * oez, 0.0);
      eigNew[v].assign((std::size_t)nex * ney * nez, 0.0);
      for (int z = 0; z < (int)ob.size[2]; ++z)
        for (int y = 0; y < (int)ob.size[1]; ++y)
          for (int x = 0; x < (int)ob.size[0]; ++x)
            eigOld[v][(std::size_t)(x + G) + (std::size_t)(y + G) * oex +
                      (std::size_t)(z + G) * oex * oey] =
                h((std::size_t)(x + 1) + (std::size_t)(y + 1) * o1x +
                  (std::size_t)(z + 1) * o1x * o1y);
      op.push_back(eigOld[v].data());
      np.push_back(eigNew[v].data());
    }
  }
  peclet::core::decomp::redistributeGridFields<double>(*dec_, newDec, rank, G, op, np, comm_);

  // 3. reallocate every buffer to the new block; re-init the halo + MG on the new partition.
  //    `resizeForBlock` must run BETWEEN the two: `allocateBlock` only re-creates the buffers it
  //    owns by name, and `initMpi` -> `buildVofBlock` already writes through `cField_`, which is
  //    a registry alias. Without it the scatter below memcpy's the new padded extent into the
  //    old allocation (ASan heap-buffer-overflow -> `free(): invalid pointer`).
  allocateBlock((int)nb.size[0], (int)nb.size[1], (int)nb.size[2]);
  resizeForBlock();
  initMpi(newDec, comm_);
  // scatter a padded host buffer into a registered field's device buffer.
  auto scatterPadded = [&](const std::string& name, const std::vector<double>& src) {
    CCField f = fields_.at(name).data;
    auto h = Kokkos::create_mirror_view(f);
    std::memcpy(h.data(), src.data(), sizeof(double) * (std::size_t)nex * ney * nez);
    Kokkos::deep_copy(f, h);
  };
  // 4. scatter all migrated fields into the fresh (new-block) buffers.
  for (std::size_t k = 0; k < names.size(); ++k)
    scatterPadded(names[k], newHost[k]);
  // 5. rebuild geometry-derived state (openness/IBM/stencils/MG) from the migrated SDF. setSolid
  //    zeroes the velocity + pressure (it is the initial-geometry setup), so re-instate every
  //    non-SDF field afterward from the migrated data.
  {
    // A repartition is not an operator change: the balanced-force pre-projection keeps its
    // Chebyshev bounds across it, as the main solve keeps its own (setSolid's MG rebuild would
    // otherwise force a re-estimate, and an np = 1 rebalance would stop being bit-exact).
    // Bounds of a mode that went off since the last projection are not kept.
    const bool keepBfpBounds = bfpChebSet_ && !pressureOperatorStale();
    resampleOwners();
    renewExactCrossings(ob, nb);
    const bool ghostFaceField = ghostFaceField_;  // kept with the velocity
    setSolid(gatherInner(sdf_), cutcellPressure_);
    ghostFaceField_ = ghostFaceField;
    bfpChebSet_ = keepBfpBounds;
  }
  for (std::size_t k = 0; k < names.size(); ++k)
    if (names[k] != "sdf")
      scatterPadded(names[k], newHost[k]);
  // 5b. hand the migrated Chebyshev power iterates back to the rebuilt MG (see 2b): inner cells
  //    into a fresh g = 1 level-0 vector (ghosts zero; no consumer reads them before a refill).
  if (warmAll) {
    const int n1x = (int)nb.size[0] + 2, n1y = (int)nb.size[1] + 2, n1z = (int)nb.size[2] + 2;
    CCField dst[2];
    for (int v = 0; v < 2; ++v) {
      dst[v] = CCField(v == 0 ? "ev_vmax" : "ev_vmin", (std::size_t)n1x * n1y * n1z);
      auto h = Kokkos::create_mirror_view(dst[v]);
      Kokkos::deep_copy(h, 0.0);
      for (int z = 0; z < (int)nb.size[2]; ++z)
        for (int y = 0; y < (int)nb.size[1]; ++y)
          for (int x = 0; x < (int)nb.size[0]; ++x)
            h((std::size_t)(x + 1) + (std::size_t)(y + 1) * n1x +
              (std::size_t)(z + 1) * n1x * n1y) =
                eigNew[v][(std::size_t)(x + G) + (std::size_t)(y + G) * nex +
                          (std::size_t)(z + G) * nex * ney];
      Kokkos::deep_copy(dst[v], h);
    }
    mg_.setEigenWarm(dst[0], dst[1]);
  }
  // 6. REFILL THE GHOSTS. `redistributeGridFields` moves the INNER cells only and says so
  //    ("the caller refills ghosts with a halo exchange afterwards"); the padded destination
  //    buffers were zero-initialised in step 1, so without this every migrated field enters the
  //    next step with a zero halo on the new partition. Measured at np = 4 on the VoF gate: one
  //    step after the move, du = 1.01e-01 against the single-rank reference (a run started
  //    directly on the SAME weighted partition reproduces it to 6.5e-17), and 0.00e+00 with the
  //    refill. np = 1/2 hid it because the new neighbour set happened to reproduce the old one.
  for (std::size_t k = 0; k < names.size(); ++k)
    fillGhosts(fields_.at(names[k]).data);
  for (auto& sc : scalars_)
    applyScalarBc(sc);  // a scalar's own domain BCs override the halo/periodic base
  // 6b. RE-SEED eps^n. It is STATE, not scratch: a re-partition is not a time step, so the
  //    porosity must not appear to have jumped across it -- eps^n := the migrated eps^{n+1}, i.e.
  //    d(eps)/dt = 0 over the redistribute, the only choice that leaves the projection RHS
  //    unchanged. It must happen HERE, after step 4 scattered the migrated eps into `epsField_`:
  //    it used to happen in `resizeForBlock` (step 3), where `epsField_` is the freshly allocated
  //    ZERO buffer whenever the block changes size, so eps^n = 0 and the first porous projection
  //    after a rebalance saw d(eps)/dt = eps/dt. Measured on coupling's test_mpi_rebalance (a
  //    32^3 heap, np = 2 and 4): pressure off by 2.2e+02 and velocity by 2.4 (|u| <= 0.07) one
  //    step after the move; a rebalance that keeps every block's size hid it (no reallocation).
  if (epsPrev_.extent(0) == n_ && epsField_.extent(0) == n_)
    Kokkos::deep_copy(epsPrev_, epsField_);
  // 7. RE-SEED THE COLLOCATED FACE FIELD. `uf_/vf_/wf_` are block scratch, not registry fields:
  //    step 3's `allocateBlock` handed us fresh ZERO buffers and nothing above migrates them, so
  //    the projected face field of the old partition is simply gone. Everything that rides it --
  //    momentum advection (ufAdvVelocity()), the colour transport, the scalars -- would read
  //    zeros on the step after a rebalance, and `advect_vof`'s divergence guard would wave them
  //    through (a zero field is perfectly solenoidal). Seeding from the migrated cell velocity
  //    with the same `centerToFace` map `project()` uses restores a consistent (not yet
  //    divergence-free) field, exactly as `set_state` does; the next `project()` makes it
  //    solenoidal again. A no-op on the staggered grid.
  seedFaceFieldFromCells();
}

template <class Grid>
int Solver<Grid>::rebalanceByWeights(const std::vector<peclet::core::Real>& w) {
  if (!distributed_)
    return 1;
  int size = 1, rank = 0;
  MPI_Comm_size(comm_, &size);
  MPI_Comm_rank(comm_, &rank);
  // The ALIGNED weighted ORB (amr/docs/amr_mg_core_boundary.md §6, §9.2, §11.4): split planes on
  // multiples of 2^a, a the largest alignment whose weight imbalance stays within the 1.05 budget
  // (a = 0: the plain weighted ORB, bit for bit). Every split is then even for a lifts, so the
  // pressure MG coarsens in place for a levels before any telescope stage can fire, and whatever
  // stage fires does so on a level 8^a smaller. A pure function of (ranks, grid, weights): every
  // rank computes the same partition, and so must any code that co-decomposes from `w` -- which is
  // why the chosen alignment is RETURNED: dem rebuilds this partition as the aligned weighted ORB
  // `init(size, G, w, {2^a,...})`, and at a = 0 as the plain weighted ORB (core guarantees the
  // two coincide bit for bit at align 1).
  const auto c = peclet::core::decomp::chooseAlignedWeighted(
      (std::size_t)size, peclet::core::IVec<3>{gnx_, gny_, gnz_}, w);
  if (mgDebugLevel() && rank == 0) {
    std::printf(
        "[mg] rebalanceByWeights: aligned weighted ORB a = %d (align %d), weight imbalance "
        "%.4f\n",
        c.a, 1 << c.a, (double)c.imbalance);
    std::fflush(stdout);
  }
  weightedDec_ = true;  // before redistribute: its setSolid rebuilds the pressure MG
  redistribute(c.dec);
  return 1 << c.a;
}

template <class Grid>
std::vector<CutcellMG::PlanRow> Solver<Grid>::pressureMgPlan() const {
  return mg_.builtPlan();
}

template <class Grid>
void Solver<Grid>::renewExactCrossings(const peclet::core::decomp::Block<3>& from,
                                       const peclet::core::decomp::Block<3>& to) {
  if (!hasExactCross_)
    return;
  if (sceneCrossings_) {
    setExactCrossingsFromScene();
    return;
  }
  // A set from the caller (setExactCrossings, before initMpi) belongs to the old block. One rank
  // must not drop it alone: the overlay would mix exact and sampled distances.
  int local = from.origin != to.origin || from.size != to.size ? 1 : 0, any = 0;
  MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, comm_);
  if (!any)
    return;
  hasExactCross_ = false;
  for (auto& perComponent : tEx_)
    for (CCField& t : perComponent)
      t = CCField();
}
#endif

template <class Grid>
void Solver<Grid>::resizeForBlock() {
  ++operatorStamp_;  // redistribute: the block layout changed
  reallocOwnedFields();
  rebindFieldAliases();
  resizeBlockScratch();
  for (int f = 0; f < 6; ++f)
    resampleBcProfile(f);  // the resampled inlet profile is indexed by LOCAL face position
}

template <class Grid>
void Solver<Grid>::reallocOwnedFields() {
  for (const auto& nm : fields_.names()) {
    auto& rec = fields_.at(nm);
    if (!rec.ownStorage || rec.data.extent(0) == n_)
      continue;
    rec.data = CCField(nm, n_);
  }
}

template <class Grid>
void Solver<Grid>::rebindFieldAliases() {
  auto bind = [this](CCField& f, const std::string& nm) {
    if (fields_.has(nm))
      f = fields_.at(nm).data;
  };
  bind(cField_, "C");          // VoF: the canonical G=2 colour mirror
  bind(kappaField_, "kappa");  // VoF: the curvature mirrors
  bind(kappaBranch_, "kappa_branch");
  bind(rhoField_, "rho");   // property closures
  bind(Pb_, "p_balanced");  // balanced-force projection split (doc/collocated_varrho_forces.md)
  bind(muField_, "mu");
  bind(epsField_, "eps");  // CFD-DEM: porosity + drag
  bind(dragBeta_, "drag_beta");
  bind(pcMdot_, "mdot");  // phase change
  bind(pcSrc_, "pc_source");
  bind(pcUser_, "div_source");
  bind(pcSink_, "div_sink");
  static const char* fn[3] = {"force_x", "force_y", "force_z"};
  for (int c = 0; c < 3; ++c)
    bind(cellForce_[c], fn[c]);
  for (auto& sc : scalars_) {
    bind(sc.c, sc.name);
    if (sc.cut && sc.cut->solid.extent(0) > 0)  // WO-7: a conjugate scalar's solid field
      bind(sc.cut->solid, sc.name + "_solid");
  }
  for (auto& cl : closures_) {  // property_closures.hpp keeps the registry keys for exactly this
    if (fields_.has(cl.outName))
      cl.out = fields_.at(cl.outName).data;
    if (fields_.has(cl.in0Name))
      cl.in0 = CCConst(fields_.at(cl.in0Name).data);
    if (!cl.in1Name.empty() && fields_.has(cl.in1Name))
      cl.in1 = CCConst(fields_.at(cl.in1Name).data);
  }
}

template <class Grid>
void Solver<Grid>::resizeIfAllocated(CCField& f, const char* label, std::size_t n) {
  if (f.extent(0) != 0 && f.extent(0) != n)
    f = CCField(label, n);
}

template <class Grid>
void Solver<Grid>::resizeBlockScratch() {
  const std::size_t n = n_, n1 = n1_;
  // --- velocity / pressure scratch --------------------------------------------------------
  resizeIfAllocated(velRes_, "velRes", n);
  resizeIfAllocated(zp1_, "zp1", n1);
  resizeIfAllocated(vmgTheta_, "vmgTheta", n);
  resizeIfAllocated(vmgClean_, "vmgClean", n);
  for (int c = 0; c < 3; ++c) {
    resizeIfAllocated(uStar_[c], "uStar", n);
    resizeIfAllocated(advRhs_[c], "advRhs", n);
    resizeIfAllocated(uBc_[c], "uBc", n);
    resizeIfAllocated(uwCell_[c], "uwCell", n);
    resizeIfAllocated(uwAdv_[c], "uwAdv", n);
    resizeIfAllocated(faceAcc_[c], "faceAcc", n);
  }
  resizeIfAllocated(pb1_, "pb1",
                    n1);  // balanced-force projection scratch (P_b itself is registered)
  haveUStar_ = false;     // u* belonged to the old block's last momentum solve
  haveAdvRhs_ = false;
  // --- ghost projection (its overlay is rebuilt by setSolid) ------------------------------
  resizeIfAllocated(oxb_, "oxb", n);
  resizeIfAllocated(oyb_, "oyb", n);
  resizeIfAllocated(ozb_, "ozb", n);
  resizeIfAllocated(sdfGp_, "peclet::flow::sdfGp", n);
  resizeIfAllocated(gpRh_, "gpRh", n1);
  resizeIfAllocated(gpT_, "gpT", n1);
  resizeIfAllocated(gpZ2_, "gpZ2", n1);
  resizeIfAllocated(gpX2_, "gpXg2", n);
  // --- VoF (the g=3 block itself is rebuilt by buildVofBlock) -----------------------------
  resizeIfAllocated(vofCs_, "vofCs", n);
  resizeIfAllocated(vofSolidG2_, "vofSolidG2", n);
  for (int c = 0; c < 3; ++c) {
    resizeIfAllocated(uAdv_[c], "uAdv", n);
    resizeIfAllocated(vofDynVel_[c], "vofDynVel", n);
    resizeIfAllocated(csfBlkF_[c], "vof::blockcsf", n);
  }
  // --- phase change -----------------------------------------------------------------------
  resizeIfAllocated(pcArea_, "pc_area", n);
  for (int c = 0; c < 3; ++c) {
    resizeIfAllocated(pcNrm_[c], "pc_nrm", n);
    resizeIfAllocated(pcGn_[c], "pc_gn", n);
  }
  resizeIfAllocated(pcDep_, "pc_dep", n);
  resizeIfAllocated(pcTgt_, "pc_tgt", n);
  resizeIfAllocated(pcCnew_, "pc_cnew", n);
  resizeIfAllocated(pcDefic_, "pc_defic", n);
  resizeIfAllocated(pcKcell_, "pc_k", n);
  resizeIfAllocated(pcRcp_, "pc_rcp", n);
  resizeIfAllocated(pcClsPrev_, "pc_cls_prev", n);
  resizeIfAllocated(pcCarrySrc_, "pc_carry_src", n);
  resizeIfAllocated(pcMdotFit_, "pc_mdot_fit", n);
  resizeIfAllocated(pcKappa_, "pc_kappa", n);
  resizeIfAllocated(pcAreaCg2_, "pc_area_cascade", n);
  resizeIfAllocated(pcTgam_, "pc_tgam", n);
  resizeIfAllocated(pcGphi_, "pc_gphi", n);
  pcInDomain_ = CCField();  // which ghosts carry a row depends on the decomposition (WO-P3g)
  pcMaskFresh_ = false;
  // --- sharp viscous interface (doc/vof_sharp_viscous_stress.md) --------------------------
  // `sharpActive_` and `sharpGeom_` are per-step state of the OLD block: the geometry's views,
  // extents and strides index the old colour/plane blocks. Left set, `setSolid`'s
  // `rebuildStencils` (redistribute step 5) assembled the band edges through them on the new
  // block -- an out-of-bounds read (host SEGFAULT in `vof_redistribute_mpi`). Back to the
  // initial-setup state instead: `resolveSharpViscous` re-decides at the next step head and
  // `sharpViscousGeometry` re-allocates the band buffers at the new n (zero-initialised fallback
  // flags, as at the first step). Inert under 'averaged' (never active, buffers never allocated).
  sharpActive_ = false;
  sharpGeom_ = vof::SharpGeom{};
  svCls_ = vof::SvByte();
  svFb_ = vof::SvByte();
  svFit_ = CCField();
  for (int a = 0; a < 3; ++a)
    svTau_[a] = CCField();
  svDnn_ = CCField();
  svList_ = vof::SvList();
  svRhsList_ = vof::SvList();
  svRhsN_ = 0;
  svRows_ = vof::SharpRows{};
  // --- transported scalars (their operator is rebuilt; the solution rides the registry) -----
  for (auto& sc : scalars_) {
    resizeIfAllocated(sc.cOld, "scalar_old", n);
    resizeIfAllocated(sc.b, "scalar_b", n);
    resizeIfAllocated(sc.AC, "scalar_AC", n);
    resizeIfAllocated(sc.AW, "scalar_AW", n);
    resizeIfAllocated(sc.AE, "scalar_AE", n);
    resizeIfAllocated(sc.AS, "scalar_AS", n);
    resizeIfAllocated(sc.AN, "scalar_AN", n);
    resizeIfAllocated(sc.AB, "scalar_AB", n);
    resizeIfAllocated(sc.AT, "scalar_AT", n);
    resizeIfAllocated(sc.dmask, "scalar_dmask", n);
    resizeIfAllocated(sc.dval, "scalar_dval", n);
    resizeIfAllocated(sc.gfmB, "scalar_gfmb", n);
    sc.stencilBuilt = false;  // the operator is a property of the block
  }
  // `ScalarField::kcell`/`rcp` are NOT the scalar's own storage: they ALIAS `pcKcell_`/`pcRcp_`
  // (set at `set_phase_change_energy`). Resizing them independently would give the energy
  // operator a different buffer from the one `pcUpdateEnergyProps` fills every step — measured
  // as dP 3.09e-04 against the never-rebalanced control at np = 4. Re-alias instead.
  if (pcEnergy_ && !pcTName_.empty() && hasScalar(pcTName_)) {
    ScalarField& sc = scalarField(pcTName_);
    sc.kcell = pcKcell_;
    sc.rcp = pcRcp_;
  }
  // --- variable density / porous (CFD-DEM) -------------------------------------------------
  resizeIfAllocated(rho1_, "rho1", n1);
  resizeIfAllocated(cx1_, "cx1", n1);
  resizeIfAllocated(cy1_, "cy1", n1);
  resizeIfAllocated(cz1_, "cz1", n1);
  resizeIfAllocated(eps1_, "eps1", n1);
  resizeIfAllocated(beta1_, "beta1", n1);
  resizeIfAllocated(depsdt_, "depsdt", n);
  resizeIfAllocated(divAdv_, "divAdv", n);
  resizeIfAllocated(epsRho_, "epsRho", n);
  resizeIfAllocated(epsPrev_, "epsPrev", n);  // eps^n is STATE: `redistribute` re-seeds it (6b)
  // `cutOwner_` and `tEx_` are not resized here: `redistribute` evaluates them again from the scene
  // (step 5). A test of their size does not see a move to a block of the same size.
}

#ifdef PECLET_FLOW_MPI
// The first rank that holds fewer than `least` cells, but not all, along the axis of domain face f,
// at that face; -1 = none.
inline long rankWithThinBlockAt(const peclet::core::decomp::BlockDecomposer<3>& dec, int f,
                                long least) {
  const int a = f / 2;
  const long cells = (long)dec.globalSize()[a];
  for (std::size_t r = 0; r < dec.numBlocks(); ++r) {
    const auto b = dec.block(r);
    const long size = (long)b.size[a], at = f % 2 == 0 ? 0 : cells - size;
    if (size < std::min(least, cells) && (long)b.origin[a] == at)
      return (long)r;
  }
  return -1;
}

// The refusal of requireFaceBlocks: rank r at domain face f.
inline std::string thinBlockMessage(const peclet::core::decomp::BlockDecomposer<3>& dec, int f,
                                    long r) {
  const std::string axis(1, "xyz"[f / 2]);
  const bool one = dec.block((std::size_t)r).size[f / 2] == 1;
  return ": rank " + std::to_string(r) + " holds " + (one ? "a single cell" : "only 2 cells") +
         " along " + axis + " (of " + std::to_string(dec.globalSize()[f / 2]) +
         ") at the domain face " + "-+"[f % 2] + axis + ", which is not periodic. " +
         (one ? "The next rank reads two cells deep and would take the second one from behind the "
                "face"
              : "Momentum advection on the next rank would read the velocity on the face before it "
                "is set") +
         ". Use fewer ranks or more cells along " + axis;
}
#endif

template <class Grid>
void Solver<Grid>::requireFaceBlocks(const char* caller, bool momentum) const {
#ifdef PECLET_FLOW_MPI
  if (!distributed_ || minBlockExtent_ > 2 || !hasBc_)
    return;
  for (int f = 0; f < 6; ++f) {
    if (bc_[f] == 0)
      continue;
    const bool faceRow = momentum && !Grid::collocated && f % 2 == 0;
    const long r = rankWithThinBlockAt(*dec_, f, faceRow ? 3 : 2);
    if (r >= 0)
      throw std::runtime_error(caller + thinBlockMessage(*dec_, f, r));
  }
#else
  (void)caller;
  (void)momentum;
#endif
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_MPI_HPP
