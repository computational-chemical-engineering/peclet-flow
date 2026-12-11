/// @file
/// @brief flow — VoF block container, per-block measure and recentre: bubbleBox, recentre,
/// recentreTo, interfaceArea, measure.
///
/// Out-of-line member definitions of `peclet::flow::vof::VofBlockSet`. Declarations, docstrings
/// and the class state live in vof/block_container.hpp, which includes this file at its bottom;
/// this file is never included on its own.
#ifndef PECLET_FLOW_VOF_BLOCK_CONTAINER_MEASURE_HPP
#define PECLET_FLOW_VOF_BLOCK_CONTAINER_MEASURE_HPP

namespace peclet::flow::vof {

inline bool VofBlockSet::bubbleBox(const VofBlock& b, VofBox& out) const {
  const I3 e = b.adv_.extent(), n = b.adv_.inner();
  const int g = ghost_;
  const double eps = bubbleEps > wispEps ? bubbleEps : wispEps;  // §12.2
  SField c = b.adv_.colour();
  int lo[3] = {n.x, n.y, n.z}, hi[3] = {-1, -1, -1};
  using MD = MDRange3<SExec>;
  MD pol(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z});
  Kokkos::parallel_reduce(
      "vof::block::bbox_lo", pol,
      KOKKOS_LAMBDA(int x, int y, int z, int& lx, int& ly, int& lz) {
        if (!(Kokkos::fabs(c(L3(x, y, z, e))) > eps))
          return;
        const int px = x - g, py = y - g, pz = z - g;
        lx = px < lx ? px : lx;
        ly = py < ly ? py : ly;
        lz = pz < lz ? pz : lz;
      },
      Kokkos::Min<int>(lo[0]), Kokkos::Min<int>(lo[1]), Kokkos::Min<int>(lo[2]));
  Kokkos::parallel_reduce(
      "vof::block::bbox_hi", pol,
      KOKKOS_LAMBDA(int x, int y, int z, int& hx, int& hy, int& hz) {
        if (!(Kokkos::fabs(c(L3(x, y, z, e))) > eps))
          return;
        const int px = x - g, py = y - g, pz = z - g;
        hx = px > hx ? px : hx;
        hy = py > hy ? py : hy;
        hz = pz > hz ? pz : hz;
      },
      Kokkos::Max<int>(hi[0]), Kokkos::Max<int>(hi[1]), Kokkos::Max<int>(hi[2]));
  Kokkos::fence();
  if (hi[0] < lo[0])
    return false;  // the block is empty
  for (int d = 0; d < 3; ++d) {
    out.lo[d] = lo[d] + b.box.lo[d];
    out.hi[d] = hi[d] + 1 + b.box.lo[d];
  }
  return true;
}

inline void VofBlockSet::recentre(std::size_t idx) {
  VofBox bb;
  if (!bubbleBox(blocks_[idx], bb))
    return;
  recentreTo(idx, bb);
}

inline void VofBlockSet::recentreTo(std::size_t idx, const VofBox& bb) {
  VofBlock& b = blocks_[idx];
  const VofBox need = vofClampBox(VofBox::grown(bb, margin_), gs_, per_);
  bool wasteful = false;
  if (allowShrink)
    for (int d = 0; d < 3; ++d)
      if (b.box.n(d) > need.n(d) + 2 * (margin_ + recentrePad))
        wasteful = true;
  if (b.box.contains(need) && !wasteful)
    return;
  const VofBox want = VofBox::grown(bb, margin_ + recentrePad);
  const VofBox nb = vofClampBox(want, gs_, per_);
  if (nb == b.box)
    return;
  // §12.3: an axis on which the box spans the whole periodic domain is copied WITH the wrap
  // (source index = destination global index mod L) -- lossless, a marker as long as the domain
  // is legal. Every other axis keeps the plain copy by unwrapped global index.
  const int L[3] = {gs_.x, gs_.y, gs_.z};
  bool wrap[3];
  bool anyWrap = false;
  for (int d = 0; d < 3; ++d) {
    wrap[d] = per_[d] && nb.n(d) == L[d];
    anyWrap = anyWrap || (wrap[d] && want.n(d) >= L[d]);
  }
  // What the move DROPS: the colour of old-box cells that fall outside the new box. Measured
  // directly rather than as `sum(old) - sum(new)`, which at |sum| ~ 1e2 is 1e-13 of summation
  // rounding and says nothing about the wisps (measured -5.7e-14 that way on the G1 scene).
  const double dropped = outOfBoxSum(b, nb, wrap);
  // exact copy by global index (both boxes are in the same unwrapped global frame)
  WyAdvector fresh = acquireAdvector(nb.n(0), nb.n(1), nb.n(2));
  const I3 se = b.adv_.extent(), de = fresh.extent();
  const I3 dn = fresh.inner();
  const int g = ghost_;
  const int sx = b.box.lo[0], sy = b.box.lo[1], sz = b.box.lo[2];
  const int snx = b.box.n(0), sny = b.box.n(1), snz = b.box.n(2);
  const int dx = nb.lo[0], dy = nb.lo[1], dz = nb.lo[2];
  const bool wx = wrap[0], wy = wrap[1], wz = wrap[2];
  const int Lx = L[0], Ly = L[1], Lz = L[2];
  SField src = b.adv_.colour(), dst = fresh.colour();
  Kokkos::parallel_for(
      "vof::block::recentre_copy", MDRange3<SExec>(SExec(), {0, 0, 0}, {dn.x, dn.y, dn.z}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        const int gx = x + dx, gy = y + dy, gz = z + dz;
        int lx = gx - sx, ly = gy - sy, lz = gz - sz;
        if (wx)
          lx = ((lx % Lx) + Lx) % Lx;
        if (wy)
          ly = ((ly % Ly) + Ly) % Ly;
        if (wz)
          lz = ((lz % Lz) + Lz) % Lz;
        double v = 0.0;
        if (lx >= 0 && lx < snx && ly >= 0 && ly < sny && lz >= 0 && lz < snz)
          v = src(L3(lx + g, ly + g, lz + g, se));
        dst(L3(x + g, y + g, z + g, de)) = v;
      });
  SExec().fence("vof::block::recentre_copy");  // S4: instance, not global
  b.box = nb;
  retireAdvector(std::move(b.adv_));
  b.adv_ = std::move(fresh);
  b.adv_.cflLimit = cflLimit;
  b.adv_.globalMax = nullptr;
  installHook(idx);
  if (csfEnabled)
    allocateCsf(idx);
  fillBlockGhosts(blocks_[idx]);
  blocks_[idx].st_.recentred = true;
  blocks_[idx].st_.discarded += dropped;
  if (anyWrap)
    ++blocks_[idx].st_.fullAxis;
}

inline double VofBlockSet::interfaceArea(const VofBlock& b) const {
  const I3 e = b.adv_.extent(), n = b.adv_.inner();
  const int g = ghost_;
  const double hh = h_, aeps = areaEps;
  SField c = b.adv_.colour();
  const long sy = e.x, sz = static_cast<long>(e.x) * e.y;
  double a = 0.0;
  Kokkos::parallel_reduce(
      "vof::block::area", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
      KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
        const long i = L3(x, y, z, e);
        const double ci = c(i);
        if (!(ci > aeps) || !(ci < 1.0 - aeps))
          return;
        double st[27];
        for (int dz = -1; dz <= 1; ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
              st[vof::plicSt(dx + 1, dy + 1, dz + 1)] = c(i + dx + dy * sy + dz * sz);
        double m[3];
        vof::mycNormal(st, m);
        const double al = vof::plicAlpha(m[0], m[1], m[2], ci);
        double v[8][3], ctr[3], ar = 0.0;
        const int nv = vof::plicPolygon(m[0], m[1], m[2], al, v);
        vof::polygonAreaCentroid(v, nv, ctr, ar);
        acc += ar;
      },
      a);
  Kokkos::fence();
  (void)hh;
  return a;  // CELL units squared, matching `volume`'s cell volumes
}

inline void VofBlockSet::measure(VofBlock& b, double dt) {
  const I3 e = b.adv_.extent(), n = b.adv_.inner(), o = b.box.origin();
  const int g = ghost_;
  const double hh = h_;
  SField c = b.adv_.colour();
  using MD = MDRange3<SExec>;
  MD pol(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z});
  double v = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
  Kokkos::parallel_reduce(
      "vof::block::moments1", pol,
      KOKKOS_LAMBDA(int x, int y, int z, double& av, double& ax, double& ay, double& az) {
        const double q = c(L3(x, y, z, e));
        av += q;
        ax += q * (x - g + o.x + 0.5) * hh;
        ay += q * (y - g + o.y + 0.5) * hh;
        az += q * (z - g + o.z + 0.5) * hh;
      },
      v, mx, my, mz);
  Kokkos::fence();
  b.st_.id = b.id;
  b.st_.master = b.master;
  for (int d = 0; d < 3; ++d) {
    b.st_.lo[d] = b.box.lo[d];
    b.st_.hi[d] = b.box.hi[d];
  }
  b.st_.cells = b.box.cells();
  b.st_.volume = v;
  if (v <= 0.0) {
    b.st_.area = 0.0;
    for (int d = 0; d < 3; ++d)
      b.st_.centroid[d] = b.st_.velocity[d] = 0.0;
    for (int d = 0; d < 6; ++d)
      b.st_.moment[d] = 0.0;
    return;
  }
  const double cx = mx / v, cy = my / v, cz = mz / v;
  double sxx = 0, syy = 0, szz = 0, sxy = 0, sxz = 0, syz = 0;
  Kokkos::parallel_reduce(
      "vof::block::moments2", pol,
      KOKKOS_LAMBDA(int x, int y, int z, double& axx, double& ayy, double& azz, double& axy,
                    double& axz, double& ayz) {
        const double q = c(L3(x, y, z, e));
        const double px = (x - g + o.x + 0.5) * hh - cx, py = (y - g + o.y + 0.5) * hh - cy,
                     pz = (z - g + o.z + 0.5) * hh - cz;
        axx += q * px * px;
        ayy += q * py * py;
        azz += q * pz * pz;
        axy += q * px * py;
        axz += q * px * pz;
        ayz += q * py * pz;
      },
      sxx, syy, szz, sxy, sxz, syz);
  Kokkos::fence();
  const double nc[3] = {cx, cy, cz};
  for (int d = 0; d < 3; ++d) {
    b.st_.velocity[d] = (b.hasPrev_ && dt > 0.0) ? (nc[d] - b.prevCentroid_[d]) / dt : 0.0;
    b.prevCentroid_[d] = nc[d];
    b.st_.centroid[d] = nc[d];
  }
  b.hasPrev_ = true;
  b.st_.area = interfaceArea(b);
  const double iv = 1.0 / v;
  b.st_.moment[0] = sxx * iv;
  b.st_.moment[1] = syy * iv;
  b.st_.moment[2] = szz * iv;
  b.st_.moment[3] = sxy * iv;
  b.st_.moment[4] = sxz * iv;
  b.st_.moment[5] = syz * iv;
}

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_BLOCK_CONTAINER_MEASURE_HPP
