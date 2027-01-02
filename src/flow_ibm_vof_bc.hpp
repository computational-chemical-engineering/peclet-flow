/// @file
/// @brief flow — IbmSolver Volume-of-Fluid, open boundaries: colour inflow/outflow/backflow, the BC
/// ghost block and the boundary volume ledger.
///
/// Out-of-line member definitions of peclet::flow::Solver, one part of the VoF domain header
/// flow_ibm_vof.hpp (declarations, docstrings and the class state live in flow_ibm.hpp), which
/// includes this file at its bottom; this file is never included on its own.
#ifndef PECLET_FLOW_FLOW_IBM_VOF_BC_HPP
#define PECLET_FLOW_FLOW_IBM_VOF_BC_HPP

namespace peclet::flow {

template <class Grid>
void Solver<Grid>::setVofInflow(int f, double value) {
  checkVofBcFace(f, 2, "set_vof_inflow");
  vofInflowSet_[f] = true;
  vofInflowC_[f] = value;
  vofInflowProfRaw_[f].clear();
  vofBcArm();
}

template <class Grid>
void Solver<Grid>::setVofInflowProfile(int f, const std::vector<double>& prof, int nb, int nc) {
  checkVofBcFace(f, 2, "set_vof_inflow_profile");
  if ((int)prof.size() != nb * nc)
    throw std::runtime_error("set_vof_inflow_profile: profile size != nb*nc");
  vofInflowSet_[f] = true;
  vofInflowProfRaw_[f] = prof;
  vofInflowProfNb_[f] = nb;
  vofInflowProfNc_[f] = nc;
  vofBcArm();
}

template <class Grid>
void Solver<Grid>::setVofBackflow(int f, double value) {
  checkVofBcFace(f, 3, "set_vof_backflow");
  vofBackflowSet_[f] = true;
  vofBackflowC_[f] = value;
  vofBcArm();
}

template <class Grid>
bool Solver<Grid>::vofBcActive() const {
  return vofBcActive_;
}

template <class Grid>
std::vector<double> Solver<Grid>::vofBcVolumes() const {
  return std::vector<double>(vofBcVol_, vofBcVol_ + 6);
}

template <class Grid>
std::vector<double> Solver<Grid>::vofBcVolumesTotal() const {
  return std::vector<double>(vofBcVolTotal_, vofBcVolTotal_ + 6);
}

template <class Grid>
void Solver<Grid>::resetVofBcVolumes() {
  for (int f = 0; f < 6; ++f)
    vofBcVol_[f] = vofBcVolTotal_[f] = 0.0;
}

template <class Grid>
void Solver<Grid>::vofShareBackflowVelocity() {
  if (!distributed_)
    return;
  for (int a = 0; a < 3; ++a) {
    const bool low = bc_[2 * a] == 3 && vofBackflowSet_[2 * a];
    const bool high = bc_[2 * a + 1] == 3 && vofBackflowSet_[2 * a + 1];
    if (!low && !high)
      continue;
    vofExchangeOwned(vofAdv_.faceVel(a));
    vofClearBeyondEnd(vofAdv_.faceVel(a), (a + 1) % 3);
    vofClearBeyondEnd(vofAdv_.faceVel(a), (a + 2) % 3);
  }
}

template <class Grid>
void Solver<Grid>::vofClearBeyondEnd(CCField f, int t) {
  const int ext[3] = {e3_.x, e3_.y, e3_.z}, b = (t + 1) % 3, c = (t + 2) % 3;
  const long st[3] = {1, ext[0], (long)ext[0] * ext[1]}, sb = st[b], sc = st[c];
  for (int sd = 0; sd < 2; ++sd) {
    if (!touchesGlobalFace(2 * t + sd))
      continue;
    const long layer = st[t] * (sd == 0 ? 0 : ext[t] - 1);
    Kokkos::parallel_for(
        "peclet::flow::vof_clear_beyond_end", MDRange2<CCExec>(CCExec(), {0, 0}, {ext[b], ext[c]}),
        KOKKOS_LAMBDA(int p0, int p1) { f(layer + p0 * sb + p1 * sc) = 0.0; });
  }
  CCExec().fence();
}

template <class Grid>
void Solver<Grid>::vofApplyColourBc(CCField f) {
  if (!vofBcActive_ || !vofEnabled_)
    return;
  if (f.data() != vofAdv_.colour().data())
    return;
  const I3 e3{e3_.x, e3_.y, e3_.z};
  for (int face = 0; face < 6; ++face) {
    if (!touchesGlobalFace(face))
      continue;  // rank-owned global faces only (the WO-F rule)
    const int a = face / 2, sd = face % 2;
    if (bc_[face] == 2 && vofInflowSet_[face]) {
      if (vofInflowProf3_[face].extent(0))
        vof::bcColourProfile(f, e3, kVofG, a, sd, vofInflowProf3_[face], vofProf3Nc_[face]);
      else
        vof::bcColourConst(f, e3, kVofG, a, sd, vofInflowC_[face]);
    } else if (bc_[face] == 3 && vofBackflowSet_[face]) {
      // reads the face velocity the advector is about to flux with, so it must run after
      // bridgeVelocityToVof() — which it does: advectVof bridges the velocity first.
      vof::bcColourBackflow(f, e3, kVofG, a, sd, vofAdv_.faceVel(a), vofBackflowC_[face]);
    }
  }
  vofShareThinBlocks(f);
}

template <class Grid>
void Solver<Grid>::vofShareThinBlocks([[maybe_unused]] CCField f) {
#ifdef PECLET_FLOW_MPI
  if (distributed_ && vofDev_ && minBlockExtent_ < kVofG)
    vofOutsideHalo_.exchange(f);
#endif
}

template <class Grid>
void Solver<Grid>::vofBcPropGhosts(CCField f) {
  if (!vofBcActive_ || !vofEnabled_)
    return;
  const bool isColour = cField_.extent(0) && f.data() == cField_.data();
  const I3 e2{e_.x, e_.y, e_.z};
  for (int face = 0; face < 6; ++face) {
    if (bc_[face] != 2 || !vofInflowSet_[face] || !touchesGlobalFace(face))
      continue;
    const int a = face / 2, sd = face % 2;
    if (isColour) {
      if (vofInflowProfG2_[face].extent(0))
        vof::bcColourProfile(f, e2, G, a, sd, vofInflowProfG2_[face], vofProfG2Nc_[face]);
      else
        vof::bcColourConst(f, e2, G, a, sd, vofInflowC_[face]);
    } else {
      for (const auto& cl : closures_)
        if (cl.out.data() == f.data())
          applyClosureFaceGhost(cl, e_, G, a, sd);
    }
  }
}

template <class Grid>
int Solver<Grid>::vofProfiledFaces() const {
  int faces = 0;
  for (int f = 0; f < 6; ++f)
    faces |= vofInflowProfRaw_[f].empty() ? 0 : 1 << f;
#ifdef PECLET_FLOW_MPI
  if (distributed_)
    MPI_Allreduce(MPI_IN_PLACE, &faces, 1, MPI_INT, MPI_BOR, comm_);
#endif
  return faces;
}

template <class Grid>
void Solver<Grid>::vofRebuildBcBlock() {
  if (!vofEnabled_)
    return;
  const I3 e3{e3_.x, e3_.y, e3_.z};
  const bool px = vofAxisPeriodic(0), py = vofAxisPeriodic(1), pz = vofAxisPeriodic(2);
  if (vofBcActive_) {
    vofOutside_ = vof::UCField("vof::outside", vofAdv_.size());
    vof::buildOutsideMask(vofOutside_, e3, kVofG, vofOrigin(), vofGlobalSize(), px, py, pz);
    vofAdv_.setOutsideMask(vofOutside_);
  } else {
    vofAdv_.setOutsideMask(vof::UCField());
  }
  // the boundary-flux ledger counts only the GLOBAL domain faces this rank owns
  for (int face = 0; face < 6; ++face)
    vofAdv_.setBcFaceOwned(face, vofBcActive_ && bc_[face] != 0 && touchesGlobalFace(face));
  const int profiled = vofProfiledFaces();
  for (int face = 0; face < 6; ++face) {
    vofInflowProf3_[face] = CCField();
    vofInflowProfG2_[face] = CCField();
    if (!(profiled & (1 << face)))
      continue;
    // the exchange below needs every rank; one without a profile enters its constant colour
    const auto& raw = vofInflowProfRaw_[face];
    vofInflowProf3_[face] =
        raw.empty()
            ? resampleFaceScalar({vofInflowC_[face]}, 1, 1, face, e3_, kVofG, vofProf3Nc_[face])
            : resampleFaceScalar(raw, vofInflowProfNb_[face], vofInflowProfNc_[face], face, e3_,
                                 kVofG, vofProf3Nc_[face]);
    vofShareInflowProfile(face);
    vofNarrowInflowProfile(face);
  }
}

template <class Grid>
void Solver<Grid>::vofNarrowInflowProfile(int face) {
  const int ext[3] = {e_.x, e_.y, e_.z}, a = face / 2;
  const int nb = ext[(a + 1) % 3], nc = ext[(a + 2) % 3], wide = vofProf3Nc_[face];
  constexpr int s = kVofG - G;
  CCField from = vofInflowProf3_[face], to("vof::bcprofG2", (std::size_t)nb * nc);
  Kokkos::parallel_for(
      "peclet::flow::vof_narrow_profile", MDRange2<CCExec>(CCExec(), {0, 0}, {nb, nc}),
      KOKKOS_LAMBDA(int p0, int p1) {
        to((long)p0 * nc + p1) = from((long)(p0 + s) * wide + p1 + s);
      });
  CCExec().fence();
  vofInflowProfG2_[face] = to;
  vofProfG2Nc_[face] = nc;
}

template <class Grid>
void Solver<Grid>::vofShareInflowProfile(int face) {
  if (!distributed_)
    return;
  const int a = face / 2, sd = face % 2, b = (a + 1) % 3, c = (a + 2) % 3;
  const I3 e3{e3_.x, e3_.y, e3_.z};
  CCField prof = vofInflowProf3_[face], t("vof::bcprofShared", vofAdv_.size());
  const int nc = vofProf3Nc_[face];
  if (touchesGlobalFace(face))
    vof::bcColourProfile(t, e3, kVofG, a, sd, prof, nc);
  vofExchangeOwned(t);
  if (!touchesGlobalFace(face))
    return;
  const I3 global = vofGlobalSize();
  const int ext[3] = {e3_.x, e3_.y, e3_.z}, gs[3] = {global.x, global.y, global.z},
            o[3] = {og_.x, og_.y, og_.z};
  const long st[3] = {1, ext[0], (long)ext[0] * ext[1]};
  // a column beyond the end of the face keeps the clamped value it has on one rank
  const int lob = kVofG - o[b], hib = lob + gs[b] - 1, loc = kVofG - o[c], hic = loc + gs[c] - 1;
  const long sb = st[b], sc = st[c], plane = st[a] * (sd == 0 ? kVofG - 1 : ext[a] - kVofG);
  Kokkos::parallel_for(
      "peclet::flow::vof_share_profile", MDRange2<CCExec>(CCExec(), {0, 0}, {ext[b], ext[c]}),
      KOKKOS_LAMBDA(int p0, int p1) {
        const long q0 = Kokkos::clamp(p0, lob, hib), q1 = Kokkos::clamp(p1, loc, hic);
        prof((long)p0 * nc + p1) = t(plane + q0 * sb + q1 * sc);
      });
  CCExec().fence();
}

template <class Grid>
CCField Solver<Grid>::resampleFaceScalar(const std::vector<double>& prof, int nb, int nc, int face,
                                         C3 ext, int g, int& outNc) {
  const int a = face / 2;
  const int dims[3] = {ext.x, ext.y, ext.z};
  const int bax = (a + 1) % 3, cax = (a + 2) % 3;
  const int Lb = dims[bax], Lc = dims[cax];
  CCField pf("vof::bcprof", (std::size_t)Lb * Lc);
  auto h = Kokkos::create_mirror_view(pf);
  auto cl = [](int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); };
  for (int p0 = 0; p0 < Lb; ++p0)
    for (int p1 = 0; p1 < Lc; ++p1)
      h((long)p0 * Lc + p1) = prof[(std::size_t)cl(p0 - g, nb) * nc + cl(p1 - g, nc)];
  Kokkos::deep_copy(pf, h);
  outNc = Lc;
  return pf;
}

template <class Grid>
void Solver<Grid>::checkVofBcFace(int f, int wantType, const char* who) {
  if (f < 0 || f > 5)
    throw std::runtime_error(std::string(who) + ": face must be 0..5 (-x,+x,-y,+y,-z,+z)");
  enableVof();
  if (bc_[f] != wantType)
    throw std::runtime_error(std::string(who) + ": face " + std::to_string(f) +
                             " has domain BC type " + std::to_string(bc_[f]) + ", not " +
                             std::to_string(wantType) + " — call set_domain_bc(face, " +
                             std::to_string(wantType) +
                             ", ...) first (2 = inflow, "
                             "3 = outflow).");
}

template <class Grid>
void Solver<Grid>::vofBcArm() {
  vofBcActive_ = true;
  vofRebuildBcBlock();
  // Refresh C's G=2 ghost band NOW. The property ghosts derive from it (vofBcPropGhosts) and the
  // first step's `project()` fills rho's ghosts BEFORE the colour advection refills C's, so
  // without this the first step would evaluate rho(C) at the inflow ghost on the pre-BC (Neumann
  // copy) colour — i.e. on the interior's phase.
  if (vofEnabled_ && cField_.extent(0))
    fillPropGhosts(cField_);
}

template <class Grid>
void Solver<Grid>::vofHarvestBcVolumes() {
  if (!vofBcActive_)
    return;
  for (int f = 0; f < 6; ++f) {
    vofBcVol_[f] = vofAdv_.bcFaceVolume(f);
    vofBcVolTotal_[f] += vofBcVol_[f];
  }
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FLOW_IBM_VOF_BC_HPP
