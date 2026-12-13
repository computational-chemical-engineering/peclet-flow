/// @file
/// @brief flow — the transpose half of the full deviatoric viscous stress on the staggered grid.
///
/// Design: `doc/full_viscous_stress.md` (§4–§5). The Laplacian band kernel
/// (`ibmBuildDiffusionVar`) discretizes ∇·(μ∇u); with variable μ the momentum equation needs
/// ∇·(μ(∇u + ∇uᵀ)) = ∇·(2μD). This header adds the missing term
///
///   T_c = Σ_a ∂_a(μ ∂_c u_a)
///
/// as the divergence of conservative MAC stress elements, EXPLICIT on the time base uⁿ:
///
///   normal element at cell k:      N_c(k)    = β_c(k, k+s_c) · (v_c(k+s_c) − v_c(k))
///   shear element, edge (+a):      S_c(i,+a) = β_c(i, i+s_a) · (v_a(i+s_a) − v_a(i+s_a−s_c))
///   shear element, edge (−a):      S_c(i,−a) = β_c(i, i−s_a) · (v_a(i)     − v_a(i−s_c))
///   T_c(i) = w_c · (((N_c(i) − N_c(i−s_c)) + (S_c(i,+a1) − S_c(i,−a1))) + (S_c(i,+a2) −
///   S_c(i,−a2))) bb_c(i) += rs_c(i) · T_c(i)
///
/// with a1 < a2 the two other axes (this association order is fixed), β_c the SAME face viscosity
/// the Laplacian bands use (`VarFaceProps::beta` of component c, before the ×w multiplication),
/// and w_c the metric weight of the COMPONENT axis (§3). Because β is bitwise symmetric under
/// (i, j) swap, S_c(i,+a) ≡ S_c(i+s_a,−a) and the sum telescopes exactly. Never the product form
/// (∇μ)·(∇u)ᵀ, never on the Picard iterate: register, flow "Variable viscosity uses the full
/// deviatoric stress".
#ifndef PECLET_FLOW_FULL_STRESS_HPP
#define PECLET_FLOW_FULL_STRESS_HPP

#include <cstdint>
#include <Kokkos_Core.hpp>

#include "mac_cutcell.hpp"

namespace peclet::flow {

/// Per-component regular-node mask (§5.4): 1 = a velocity node with neither a solid nor a cut
/// row. Read only on the solid path (`kSolid`).
using RegMask = Kokkos::View<std::uint8_t*, CCMem>;
using RegConst = Kokkos::View<const std::uint8_t*, CCMem>;

/// The three regular-node masks of one full-stress row of component c (its own, then those of
/// the two other axes a1 < a2) and the matching strides (doc/vof_viscous_stress_solids.md §3.4).
struct FullStressRegRow {
  RegConst rc, ra1, ra2;
  long sc, s1, s2;
  /// The inclusion flags of row i, in the order nP, nM, p1, m1, p2, m2: an element is included
  /// iff every velocity node it touches is regular (masks are 0/1, so `&` is the conjunction).
  /// Returns true iff all six are (a complete row).
  KOKKOS_INLINE_FUNCTION bool flags(long i, bool (&f)[6]) const {
    f[0] = rc(i + sc);
    f[1] = rc(i - sc);
    f[2] = rc(i + s1) & ra1(i + s1) & ra1(i + s1 - sc);
    f[3] = rc(i - s1) & ra1(i) & ra1(i - sc);
    f[4] = rc(i + s2) & ra2(i + s2) & ra2(i + s2 - sc);
    f[5] = rc(i - s2) & ra2(i) & ra2(i - sc);
    return f[0] & f[1] & f[2] & f[3] & f[4] & f[5];
  }
};

/// One element of an incomplete row under the near-wall excess rule, eq. (2):
/// (beta_e - mu*) d_e if included, else nothing.
KOKKOS_INLINE_FUNCTION double fullStressExcess(bool included, double beta, double muStar,
                                               double d) {
  return included ? (beta - muStar) * d : 0.0;
}

/// Add rs_c · T_c(uⁿ) to the momentum RHS `bb` of component `c` over the inner cells [g, e−g)³.
///
///   v[3]      the time-base velocity uⁿ (index units), ghosts filled incl. the (a, c) edges;
///   fp        the component-c face props (`makeFaceProps(c)`), μ ghosts filled incl. edges;
///   wc        the metric weight of axis c (1.0 exactly on the isotropic path);
///   skipLoC   rows at coordinate g along c are BC-imposed (low face of a non-periodic global
///             c-face on this rank): they receive nothing (§5.5);
///   reg[3]    (kSolid only) the regular-node masks, ghosts filled: an element is included iff
///             every velocity node it touches is regular; a non-regular row receives nothing.
///             A row with all six elements included (complete) is evaluated as without solids; an
///             incomplete row takes the near-wall excess rule (doc/vof_viscous_stress_solids.md
///             §3.4): each included element contributes (beta_e - fp.muRef(i)) d_e.
template <class FaceProps, bool kSolid>
inline void addFullStressRhs(int c, CCField bb, CCConst rs, const CCConst (&v)[3], FaceProps fp,
                             C3 e, int g, double wc, bool skipLoC,
                             const RegConst (&reg)[3] = {RegConst(), RegConst(), RegConst()}) {
  const long st[3] = {1L, (long)e.x, (long)e.x * e.y};
  const int a1 = (c == 0) ? 1 : 0, a2 = (c == 2) ? 1 : 2;
  const long sc = st[c], s1 = st[a1], s2 = st[a2];
  const CCConst vc = v[c], va1 = v[a1], va2 = v[a2];
  const RegConst rc = reg[c], ra1 = reg[a1], ra2 = reg[a2];
  const FullStressRegRow row{rc, ra1, ra2, sc, s1, s2};
  const int lo[3] = {g + ((skipLoC && c == 0) ? 1 : 0), g + ((skipLoC && c == 1) ? 1 : 0),
                     g + ((skipLoC && c == 2) ? 1 : 0)};
  ccFor3(
      "peclet::flow::full_stress_rhs", C3{lo[0], lo[1], lo[2]}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * st[1] + (long)z * st[2];
        if (kSolid) {  // not constexpr-if: nvcc cannot first-capture inside one
          if (!rc(i))
            return;  // every element of this row touches u_c(i): nothing is included
        }
        // Normal elements at the cell centres i and i - s_c.
        double nP = fp.beta(i, i + sc) * (vc(i + sc) - vc(i));
        double nM = fp.beta(i - sc, i) * (vc(i) - vc(i - sc));
        // Shear elements on the four (a, c) edges of the node.
        double p1 = fp.beta(i, i + s1) * (va1(i + s1) - va1(i + s1 - sc));
        double m1 = fp.beta(i, i - s1) * (va1(i) - va1(i - sc));
        double p2 = fp.beta(i, i + s2) * (va2(i + s2) - va2(i + s2 - sc));
        double m2 = fp.beta(i, i - s2) * (va2(i) - va2(i - sc));
        if (kSolid) {  // not constexpr-if: nvcc cannot first-capture inside one
          bool f[6];
          if (!row.flags(i, f)) {
            // Incomplete row: the near-wall excess rule, eq. (2) of
            // doc/vof_viscous_stress_solids.md §3.2/§3.4. Each included element carries
            // (beta_e - mu*) d_e with mu* the row's own two-cell mean, so a locally uniform mu
            // gives exactly 0.0; excluded elements carry nothing. Complete rows keep the
            // products above, operand for operand.
            const double ms = fp.muRef(i);
            nP = fullStressExcess(f[0], fp.beta(i, i + sc), ms, vc(i + sc) - vc(i));
            nM = fullStressExcess(f[1], fp.beta(i - sc, i), ms, vc(i) - vc(i - sc));
            p1 = fullStressExcess(f[2], fp.beta(i, i + s1), ms, va1(i + s1) - va1(i + s1 - sc));
            m1 = fullStressExcess(f[3], fp.beta(i, i - s1), ms, va1(i) - va1(i - sc));
            p2 = fullStressExcess(f[4], fp.beta(i, i + s2), ms, va2(i + s2) - va2(i + s2 - sc));
            m2 = fullStressExcess(f[5], fp.beta(i, i - s2), ms, va2(i) - va2(i - sc));
          }
        }
        const double t = wc * (((nP - nM) + (p1 - m1)) + (p2 - m2));
        bb(i) += rs(i) * t;
      });
}

/// The local min and max of `mu` over [g−1, e−g+1)³ — the inner cells plus the one ghost ring the
/// transpose term reads (§4.3 step 2). One instance-scoped reduction; the caller reduces across
/// ranks and compares exactly.
inline void muRangeInner(CCConst mu, C3 e, int g, double& lo, double& hi) {
  CCExec space;
  Kokkos::MinMaxScalar<double> r;
  Kokkos::parallel_reduce(
      "peclet::flow::full_stress_mu_range",
      MDRange3<CCExec>(space, {g - 1, g - 1, g - 1}, {e.x - g + 1, e.y - g + 1, e.z - g + 1}),
      KOKKOS_LAMBDA(int x, int y, int z, Kokkos::MinMaxScalar<double>& acc) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        const double m = mu(i);
        if (m < acc.min_val)
          acc.min_val = m;
        if (m > acc.max_val)
          acc.max_val = m;
      },
      Kokkos::MinMax<double>(r));
  lo = r.min_val;
  hi = r.max_val;
}

/// Debug check of the excess rule's premise (doc/vof_viscous_stress_solids.md Amendment S1.3).
/// Pass 1 (`lo`, `hi` out): the range of `mu` over the fully-fluid inner cells, those whose six
/// face nodes are all regular. Pass 2 (`countMuRefViolations`): on every incomplete row of
/// component c (the rows `addFullStressRhs<FaceProps, true>` treats by eq. (2)) the two cells mu*
/// reads, i and i - s_c, must carry a finite mu > 0 within [lo, hi]: no solid sentinel or
/// extension value leaks into mu*. Called by the solver in debug builds only (`#ifndef NDEBUG`).
inline void muRangeFluid(CCConst mu, const RegConst (&reg)[3], C3 e, int g, double& lo,
                         double& hi) {
  const long st[3] = {1L, (long)e.x, (long)e.x * e.y};
  const RegConst r0 = reg[0], r1 = reg[1], r2 = reg[2];
  const long nx = e.x - 2 * g, ny = e.y - 2 * g, nz = e.z - 2 * g;
  lo = Kokkos::Experimental::finite_max_v<double>;
  hi = -lo;
  Kokkos::parallel_reduce(
      "peclet::flow::full_stress_mu_range_fluid",
      Kokkos::RangePolicy<CCExec>(CCExec(), 0, nx * ny * nz),
      KOKKOS_LAMBDA(long k, double& mn, double& mx) {  // k: the inner cell, x fastest
        const long i = (g + k % nx) + (g + (k / nx) % ny) * st[1] + (g + k / (nx * ny)) * st[2];
        if (r0(i) & r0(i + 1) & r1(i) & r1(i + st[1]) & r2(i) & r2(i + st[2])) {
          mn = Kokkos::min(mn, mu(i));
          mx = Kokkos::max(mx, mu(i));
        }
      },
      Kokkos::Min<double>(lo), Kokkos::Max<double>(hi));
}

/// The number of incomplete rows of component c violating the S1.3 premise (see muRangeFluid).
inline long countMuRefViolations(int c, CCConst mu, const RegConst (&reg)[3], C3 e, int g,
                                 bool skipLoC, double lo, double hi) {
  const long st[3] = {1L, (long)e.x, (long)e.x * e.y};
  const int a1 = (c == 0) ? 1 : 0, a2 = (c == 2) ? 1 : 2;
  const long sc = st[c], s1 = st[a1], s2 = st[a2];
  const RegConst rc = reg[c], ra1 = reg[a1], ra2 = reg[a2];
  const FullStressRegRow row{rc, ra1, ra2, sc, s1, s2};
  const int lc = (skipLoC ? 1 : 0);
  long bad = 0;
  Kokkos::parallel_reduce(
      "peclet::flow::full_stress_muref_check",
      MDRange3<CCExec>(CCExec(),
                       {g + (c == 0 ? lc : 0), g + (c == 1 ? lc : 0), g + (c == 2 ? lc : 0)},
                       {e.x - g, e.y - g, e.z - g}),
      KOKKOS_LAMBDA(int x, int y, int z, long& acc) {
        const long i = (long)x + (long)y * st[1] + (long)z * st[2];
        bool f[6];
        if (!rc(i) || row.flags(i, f))
          return;
        for (const double m : {mu(i - sc), mu(i)})
          if (!(Kokkos::isfinite(m) && m > 0.0 && m >= lo && m <= hi)) {
            ++acc;
            return;
          }
      },
      bad);
  return bad;
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_FULL_STRESS_HPP
