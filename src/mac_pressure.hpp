/// @file
/// @brief flow — portable (Kokkos) Chorin projection on the cut-cell grid.
///
/// Kokkos port of diverg_open_k / correct_k from distributed_ns.cuh: the open-weighted flux
/// divergence, the staggered gradient correction, and the face coefficients of the pressure
/// operator for variable density and for porous (volume-averaged) flow, each correction next to
/// the coefficient it must match. The harmonic face density is its own pair of kernels beside the
/// arithmetic one, so that the validated default stays untouched; the high-side outflow plane
/// both means share (buildRhoCoeffOutflowFace) takes the mean as a flag and follows the two pairs.
/// gf = 1/h^2 per axis (1 in grid units). The operator itself (build, smoother, matvec) is in
/// mac_pressure_operator.hpp, included here for the files that take it from this header. Runs on
/// any Kokkos backend.
#ifndef PECLET_FLOW_MAC_PRESSURE_HPP
#define PECLET_FLOW_MAC_PRESSURE_HPP

#include <Kokkos_Core.hpp>

#include "mac_cutcell.hpp"
// Re-export only: scalar_mg.hpp, test_cutcell.cpp, test_distributed_pressure.cpp take it from here.
#include "mac_pressure_operator.hpp"
#include "policy.hpp"

namespace peclet::flow {

// Open-weighted flux divergence d_i = sum_f signed(o_f * face-velocity), consistent with A
// (diverg_open_k).
inline void divergOpen(CCConst u, CCConst v, CCConst w, CCConst ox, CCConst oy, CCConst oz,
                       CCField d, C3 e, int g) {
  ccFor3(
      "peclet::flow::diverg_open", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        d(i) = (ox(i + sx) * u(i + sx) - ox(i) * u(i)) + (oy(i + sy) * v(i + sy) - oy(i) * v(i)) +
               (oz(i + sz) * w(i + sz) - oz(i) * w(i));
      });
}

// PHASE 2 (anisotropic cells), doc/anisotropic_metric.md §1.3/§3: every correction kernel below
// takes the per-axis pressure weight `w_a = 1/h_a'^2` and applies it OUTSIDE the whole existing
// expression (`u -= w_x * (today's term)`) — the same weight `CutcellMG::setOpenness` puts on the
// operator row of that axis, which is what makes the corrected open flux telescope. On the
// isotropic path `w == 1.0` exactly and `1.0 * x == x` in IEEE-754, so these are bit-identical;
// the defaulted arguments keep the kernel-level tests calling the historical signature.
//
// Projection correction u -= grad(phi) on the staggered faces (correct_k port). No openness here —
// the openness lives in the operator + divergence. A closed face takes a meaningless correction
// (phi is arbitrary in a cell with closed faces only); the caller masks it.
inline void projectCorrect(CCField u, CCField v, CCField w, CCConst phi, C3 e, int g,
                           double wx = 1.0, double wy = 1.0, double wz = 1.0) {
  ccFor3(
      "peclet::flow::correct", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        u(i) -= wx * (phi(i) - phi(i - sx));
        v(i) -= wy * (phi(i) - phi(i - sy));
        w(i) -= wz * (phi(i) - phi(i - sz));
      });
}

// The same for one component uf of the collocated face field (stride s), on its open faces only
// (openness o > 0): no mask resets the closed ones.
inline void projectCorrectOpen(CCField uf, CCConst phi, CCConst o, long s, double w, C3 e, int g) {
  ccFor3(
      "peclet::flow::correct_open", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long i = (long)x + (long)y * e.x + (long)z * (long)e.x * e.y;
        uf(i) -= o(i) > 0.0 ? w * (phi(i) - phi(i - s)) : 0.0;
      });
}

// Variable-density projection correction (sibling of projectCorrect): u_f -= (rho0/rho_f) grad(phi)
// with rho_f the arithmetic face mean — the SAME face density that scaled the Poisson coefficient
// c_f = open_f*rho0/rho_f, so the corrected open flux telescopes to A*phi exactly (discrete
// consistency; constant rho == rho0 reduces to projectCorrect identically, ratio 1.0 exact in FP).
inline void projectCorrectVar(CCField u, CCField v, CCField w, CCConst phi, CCConst rho,
                              double rho0, C3 e, int g, double wx = 1.0, double wy = 1.0,
                              double wz = 1.0) {
  ccFor3(
      "peclet::flow::correct_var", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        auto mobility = [&](long s) { return rho0 / (0.5 * (rho(i) + rho(i - s))); };
        u(i) -= wx * (mobility(sx) * (phi(i) - phi(i - sx)));
        v(i) -= wy * (mobility(sy) * (phi(i) - phi(i - sy)));
        w(i) -= wz * (mobility(sz) * (phi(i) - phi(i - sz)));
      });
}

// Variable-density Poisson face coefficients on the MG (g=1) block: c_f = open_f * rho0 / rho_f,
// rho_f = arithmetic face mean. Computed over the inner cells only — CutcellMG::setOpenness runs
// its own periodic/halo ghost fill + non-periodic boundary re-imposition on whatever level-0 fields
// it receives, exactly as for the raw openness (the coefficient "rides the openness rails"). The
// rho ghost ring of the g=1 block must be valid (bridged from the filled G=2 field).
inline void buildRhoCoeff(CCField cx, CCField cy, CCField cz, CCConst ox, CCConst oy, CCConst oz,
                          CCConst rho, double rho0, C3 e, int g) {
  ccFor3(
      "peclet::flow::rho_coeff", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        auto cf = [&](long s, CCConst o) { return o(i) * rho0 / (0.5 * (rho(i) + rho(i - s))); };
        cx(i) = cf(sx, ox);
        cy(i) = cf(sy, oy);
        cz(i) = cf(sz, oz);
      });
}

// --- Harmonic rho_f face mean (VoF rung V2a / WO-J item 5; the flagged coarsening trap of
// MULTIPHYSICS_PLAN.md:474) -------------------------------------------------------------------
//
// SIBLINGS of buildRhoCoeff / projectCorrectVar with rho_f = 2*rho_a*rho_b/(rho_a+rho_b) instead of
// the arithmetic mean. Default OFF (set_rho_face_harmonic); the validated arithmetic kernels above
// are untouched and stay the default.
//
// Read this before turning it on. The two means are NOT interchangeable, and the arithmetic one is
// the correct fine-level choice for THIS discretization, for two independent reasons:
//   1. The face coefficient is c_f = open_f * rho0/rho_f, i.e. proportional to the mobility
//      beta = 1/rho. The ARITHMETIC mean of rho is exactly the HARMONIC mean of beta — the
//      series-resistance / homogenization-correct choice for a flux crossing two half-cells
//      (VOF_PLAN.md §5). Taking rho harmonic makes beta arithmetic, i.e. the parallel rule, which
//      is the wrong one for a normal flux.
//   2. Discrete hydrostatic balance is EXACT only because the momentum time term, the
//      face-interpolated body force, and the projection coefficient use the SAME rho_f
//      (doc/variable_density_projection.md §1/§3). The momentum side interpolates rho
//      arithmetically (mass is volume-additive on the staggered control volume) and is not part of
//      this switch, so switching only the projection breaks that three-way consistency and leaves
//      a permanent spurious velocity at the interface. This is measured, not asserted — see the
//      WO-J findings entry.
// The knob exists because arithmetic COARSENING of the coefficient is what makes the V-cycle
// preconditioner indefinite past ratio ~1e3 (doc/variable_density_projection.md §2), so the
// question "does a harmonic face mean help the solver" needs to be answerable by measurement
// rather than by argument. It ships measured.
//
// The projection stays an EXACT projection either way: the operator coefficient and the velocity
// correction must use the same rho_f or the corrected open flux no longer telescopes to A*phi, so
// the flag switches BOTH kernels together (IbmSolver::project / projectVelocities).
inline void buildRhoCoeffHarm(CCField cx, CCField cy, CCField cz, CCConst ox, CCConst oy,
                              CCConst oz, CCConst rho, double rho0, C3 e, int g) {
  ccFor3(
      "peclet::flow::rho_coeff_harm", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        // 2 a b/(a+b) written as rho0*(a+b)/(2ab) for the coefficient rho0/rho_f.
        auto cf = [&](long s, CCConst o) {
          return o(i) * rho0 * (rho(i) + rho(i - s)) / (2.0 * rho(i) * rho(i - s));
        };
        cx(i) = cf(sx, ox);
        cy(i) = cf(sy, oy);
        cz(i) = cf(sz, oz);
      });
}

inline void projectCorrectVarHarm(CCField u, CCField v, CCField w, CCConst phi, CCConst rho,
                                  double rho0, C3 e, int g, double wx = 1.0, double wy = 1.0,
                                  double wz = 1.0) {
  ccFor3(
      "peclet::flow::correct_var_harm", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        auto mobility = [&](long s) {
          return rho0 * (rho(i) + rho(i - s)) / (2.0 * rho(i) * rho(i - s));
        };
        u(i) -= wx * (mobility(sx) * (phi(i) - phi(i - sx)));
        v(i) -= wy * (mobility(sy) * (phi(i) - phi(i - sy)));
        w(i) -= wz * (mobility(sz) * (phi(i) - phi(i - sz)));
      });
}

// WO-R2 item 1 — the variable-density coefficient of the HIGH-side outflow domain face.
//
// `buildRhoCoeff` runs over the INNER cells, and the staggered face index of a cell is its LOW
// face, so the low domain face of an axis (inner index `g`) is covered and the high one
// (`dims-g`, a ghost index) is not. `CutcellMG::applyBoundaryOpenness` used to fill that gap with
// the literal openness 1.0, which is right for the raw-openness operator and wrong by the density
// ratio for the coefficient one. This writes the missing plane, `open_f * rho0/rho_f` with:
//   * open_f = 1 — the same fully-open value the raw path imposed there (the g=1 coefficient
//     block's ghost ring carries no geometric openness of its own; a solid cutting an OUTFLOW
//     plane is a separate, pre-existing gap that the raw path has too);
//   * rho_f = the arithmetic (or harmonic) face mean of the LAST INNER cell and the domain ghost,
//     literally the expression `bcCorrectOutflowVar` applies at that face — which is what makes
//     the projection there exact. Under the Neumann property ghost (`fillPropGhosts`) both
//     evaluate to the last inner cell's own rho.
// The whole transverse plane is written (ghost ring included) so that a distributed CA level's
// ring rows coarsen from a valid fine plane; `rho`'s ghost ring must be filled first, which is
// what the bridge in IbmSolver::project guarantees.
inline void buildRhoCoeffOutflowFace(CCField ca, CCConst oa, CCConst rho, double rho0, C3 e, int g,
                                     int a, bool harmonic) {
  CCExec space;
  int dims[3] = {e.x, e.y, e.z};
  long st[3] = {1, (long)e.x, (long)e.x * e.y};
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  const long sa = st[a], sb = st[b], sc = st[c];
  const int bf = dims[a] - g;
  using MD = MDRange2<CCExec>;
  Kokkos::parallel_for(
      "peclet::flow::rho_coeff_outflow", MD(space, {0, 0}, {dims[b], dims[c]}),
      KOKKOS_LAMBDA(int p0, int p1) {
        const long i = (long)p0 * sb + (long)p1 * sc + (long)bf * sa;
        const double ra = rho(i), rb = rho(i - sa);
        const double rf = harmonic ? (2.0 * ra * rb / (ra + rb)) : (0.5 * (ra + rb));
        // SCALING_ISSUES #3: `oa(i)` is this face's cut-cell aperture, which every OTHER face of
        // the coefficient carries (buildRhoCoeff multiplies by it) and this one used to drop --
        // invisible while the outlet is clear of solid (aperture 1), an operator that disagrees
        // with the divergence constraint by (1 - aperture) once a solid cuts the outlet.
        ca(i) = oa(i) * rho0 / rf;
      });
}

// --- Volume-averaged (porous) continuity for unresolved CFD-DEM ---------------------------------
// The proper continuity is d(eps)/dt + div(eps u) = 0 (eps = void fraction from the particles), so
// the velocity is NOT solenoidal: div(eps u) = -d(eps)/dt. These size the projection to that
// constraint.

// eps-weighted open-face divergence: d = div(open * eps_f * u), eps_f = arithmetic face mean.
// Reduces to divergOpen when eps == 1 everywhere (no particles).
inline void divergOpenEps(CCConst u, CCConst v, CCConst w, CCConst ox, CCConst oy, CCConst oz,
                          CCConst eps, CCField d, C3 e, int g) {
  ccFor3(
      "peclet::flow::diverg_open_eps", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        // Net open*eps_f outflow through the high and low face of axis stride s.
        auto flux = [&](long s, CCConst o, CCConst vel) {
          const double epsHi = 0.5 * (eps(i) + eps(i + s));
          const double epsLo = 0.5 * (eps(i) + eps(i - s));
          return o(i + s) * epsHi * vel(i + s) - o(i) * epsLo * vel(i);
        };
        d(i) = flux(sx, ox, u) + flux(sy, oy, v) + flux(sz, oz, w);
      });
}

// Porous Poisson face coefficient c_f = open_f * eps_f (eps_f = arithmetic face mean).
// Constant-density gas: the correction stays u -= grad(phi) (projectCorrect) so the open*eps flux
// telescopes to A*phi. (Combining with variable rho — c_f *= rho0/rho_f, projectCorrectVar — is a
// later composition.)
// SCALING_ISSUES #3: the three porous builders run ONE index past the inner block along each axis,
// so the HIGH domain face of each axis -- a ghost index no other kernel writes, and the face the
// MG's `applyBoundaryOpenness` carries at a Dirichlet outlet -- is built by the same formula as
// every other face, cut-cell aperture `o(i)` included. The extra plane is read-only elsewhere (the
// per-level ghost fill overwrites it) and every operand it reads is a ghost-filled index.
inline void buildPorousCoeff(CCField cx, CCField cy, CCField cz, CCConst ox, CCConst oy, CCConst oz,
                             CCConst eps, C3 e, int g) {
  ccFor3(
      "peclet::flow::porous_coeff", C3{g, g, g}, C3{e.x - g + 1, e.y - g + 1, e.z - g + 1},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        cx(i) = ox(i) * 0.5 * (eps(i) + eps(i - sx));
        cy(i) = oy(i) * 0.5 * (eps(i) + eps(i - sy));
        cz(i) = oz(i) * 0.5 * (eps(i) + eps(i - sz));
      });
}

// Semi-implicit-drag porous coefficient: c_f = open_f * eps_f * w_f, with the face drag-relaxation
// w_f = idt/(idt + beta_f) (idt = rho/dt, beta = the momentum-diagonal drag coefficient). This
// makes the pressure correction CONSISTENT with the drag-loaded momentum diagonal A_P = idt + beta:
// where the drag is stiff (dense bed) w_f -> 0 and the pressure barely moves the velocity (the drag
// holds it) — the SIMPLE/PISO-with-implicit-drag scheme (OpenFOAM rAU, MFIX). Reduces to
// buildPorousCoeff when beta==0 (w==1). The correction MUST use the same w_f
// (projectCorrectPorousDrag) so the open*eps*w flux telescopes to A*phi.
inline void buildPorousCoeffDrag(CCField cx, CCField cy, CCField cz, CCConst ox, CCConst oy,
                                 CCConst oz, CCConst eps, CCConst beta, double idt, C3 e, int g) {
  ccFor3(
      "peclet::flow::porous_coeff_drag", C3{g, g, g}, C3{e.x - g + 1, e.y - g + 1, e.z - g + 1},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        auto cf = [&](long s, CCConst o) {
          return o(i) * 0.5 * (eps(i) + eps(i - s)) * idt / (idt + 0.5 * (beta(i) + beta(i - s)));
        };
        cx(i) = cf(sx, ox);
        cy(i) = cf(sy, oy);
        cz(i) = cf(sz, oz);
      });
}

// Drag-relaxed velocity correction (sibling of projectCorrect): u_f -= w_f * grad(phi), w_f the
// SAME face drag relaxation as buildPorousCoeffDrag. beta==0 -> w==1 -> projectCorrect exactly.
inline void projectCorrectPorousDrag(CCField u, CCField v, CCField w, CCConst phi, CCConst beta,
                                     double idt, C3 e, int g, double wx = 1.0, double wy = 1.0,
                                     double wz = 1.0) {
  ccFor3(
      "peclet::flow::correct_porous_drag", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        auto mobility = [&](long s) { return idt / (idt + 0.5 * (beta(i) + beta(i - s))); };
        u(i) -= wx * (mobility(sx) * (phi(i) - phi(i - sx)));
        v(i) -= wy * (mobility(sy) * (phi(i) - phi(i - sy)));
        w(i) -= wz * (mobility(sz) * (phi(i) - phi(i - sz)));
      });
}

// --- eps-CONSERVATIVE porous projection pair -------------------------------------------------
// For the conservative volume-averaged momentum (time term (eps_f rho/dt) u, Model-B full -grad p)
// the face momentum diagonal is D_f = eps_f*rho*idt + beta_f, the velocity correction is
//   u_f -= (rho*idt / D_f) * grad(phi)          (beta=0, eps=1 -> plain projectCorrect exactly)
// and the flux constraint div(eps u) = rhs makes the Poisson coefficient
//   c_f = open_f * eps_f * (rho*idt/D_f) = open_f * (eps_f*rho*idt) / D_f
// — the eps of the flux cancels against the eps of the inertia, unlike the plain-u pair above
// (buildPorousCoeff*/projectCorrectPorousDrag), which is consistent only for the non-conservative
// momentum form and kinematically drags gas along with the moving porosity (energy injection).
inline void buildPorousCoeffCons(CCField cx, CCField cy, CCField cz, CCConst ox, CCConst oy,
                                 CCConst oz, CCConst eps, CCConst beta, bool useBeta, double rhoidt,
                                 C3 e, int g) {
  ccFor3(
      "peclet::flow::porous_coeff_cons", C3{g, g, g}, C3{e.x - g + 1, e.y - g + 1, e.z - g + 1},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        auto cf = [&](long s, CCConst o) {
          const double epsF = 0.5 * (eps(i) + eps(i - s));
          const double bF = useBeta ? 0.5 * (beta(i) + beta(i - s)) : 0.0;
          const double inert = epsF * rhoidt;
          return o(i) * inert / (inert + bF);
        };
        cx(i) = cf(sx, ox);
        cy(i) = cf(sy, oy);
        cz(i) = cf(sz, oz);
      });
}
inline void projectCorrectPorousCons(CCField u, CCField v, CCField w, CCConst phi, CCConst eps,
                                     CCConst beta, bool useBeta, double rhoidt, C3 e, int g,
                                     double wx = 1.0, double wy = 1.0, double wz = 1.0) {
  ccFor3(
      "peclet::flow::correct_porous_cons", C3{g, g, g}, C3{e.x - g, e.y - g, e.z - g},
      KOKKOS_LAMBDA(int x, int y, int z) {
        const long sx = 1, sy = e.x, sz = (long)e.x * e.y;
        const long i = (long)x + (long)y * sy + (long)z * sz;
        auto mobility = [&](long s) {
          const double epsF = 0.5 * (eps(i) + eps(i - s));
          const double bF = useBeta ? 0.5 * (beta(i) + beta(i - s)) : 0.0;
          return rhoidt / (epsF * rhoidt + bF);
        };
        u(i) -= wx * (mobility(sx) * (phi(i) - phi(i - sx)));
        v(i) -= wy * (mobility(sy) * (phi(i) - phi(i - sy)));
        w(i) -= wz * (mobility(sz) * (phi(i) - phi(i - sz)));
      });
}

}  // namespace peclet::flow

#endif  // PECLET_FLOW_MAC_PRESSURE_HPP
