/// @file
/// @brief flow — VoF rung V1: Weymouth & Yue (2010) directionally-split, exactly volume-conserving
/// geometric advection of a colour field on a structured block.
///
/// **Standalone.** This header owns its own extended field block with its own ghost width
/// (`g = 3`, `suite/docs/VOF_PLAN.md` §3 design rule 1) and knows nothing about `IbmSolver`, the
/// solver's `G = 2` machinery, MPI, or cut cells. The ghost refresh is a host-side callback
/// (`exchange`), so the same header drives the single-block periodic case in `tests/kokkos` and the
/// multi-rank `core::halo::GridHaloTopology` case in `tests/kokkos_mpi` with no code change.
///
/// ## The algorithm (Weymouth & Yue, JCP 229:2853, 2010)
///
/// Primary source used here: G. D. Weymouth, *Physics and learning based computational models for
/// breaking bow waves based on new boundary immersion approaches*, PhD thesis, MIT 2008
/// (dspace 1721.1/44754) — its §2.2.2 and Appendix A are the JCP paper's own derivation and the
/// full boundedness proof. Cross-checked against the restatement in Arrufat et al., *Computers &
/// Fluids* 215:104785 (2021), arXiv:1811.12327, §3.3.4.
///
/// Split the colour equation `dC/dt + div(u C) = C div(u)` into three one-dimensional sweeps
///
///     C^{l+1}_i = C^l_i - (F_{i+1/2} - F_{i-1/2}) + c_i (a_{i+1/2} - a_{i-1/2}) ,
///     a_{i+1/2} = uf_{i+1/2} dt / h  (the face Courant number),
///
/// where `F` is the **Eulerian donor-cell geometric flux**: the fluid volume of the upwind cell's
/// PLIC polyhedron inside the un-stretched slab of width |a| adjacent to the face (thesis Fig. 2-4;
/// `plicSlabVolume`). The interface is re-reconstructed before every sweep from the current C
/// (thesis: "to avoid the possibility of fluxing the same fluid into two different cells the
/// surface must be reconstructed after each sweep").
///
/// **The dilation coefficient is the frozen cell-centre indicator**
///
///     c_i = H(C^n_i - 1/2)     (thesis eq. A.28: 1 if C^n_i > 1/2, else 0)
///
/// evaluated ONCE per step from `C^n` and **used unchanged by all three sweeps**. This is the whole
/// method. Because `c_i` is a constant of the step and direction-independent, summing the three
/// sweeps gives
///
///     C^{n+1}_i - C^n_i = -sum_faces F + c_i (dt/h) sum_d (uf_{d+} - uf_{d-}) ,
///
/// whose flux part telescopes to zero over the domain and whose second part is `c_i` times the
/// *discrete* divergence — zero for a discretely solenoidal face field. Hence exact conservation,
/// to the accuracy with which the discrete face divergence vanishes (thesis §2.2.2 requirements
/// 1–3). Recomputing `c_i` between sweeps destroys exactly this cancellation, and the damage is
/// quiet: conservation degrades from ~1e-15 to ~1e-10 rather than failing outright.
///
/// Two further consequences of the same structure, both relied on here:
/// - a cell whose whole 1D neighbourhood is full (C = 1) is **exactly** stationary in floating
///   point: its fluxes are the algebraic `1 * a_{+/-}` and the dilation term is the negation of
///   the flux difference, and IEEE subtraction is antisymmetric — so `(a_- - a_+) + (a_+ - a_-)`
///   is an exact zero. Only interface cells accumulate round-off, which is why the conservation
///   floor scales with the interface area and not with the domain volume. To keep this, the flux
///   and the dilation term must scale the SAME `uf` by the SAME `dt/h` (see `applySweep`).
/// - empty cells (C = 0) stay exactly empty.
///
/// **Boundedness needs a limit on the axis SUM of the Courant numbers.** For a cell define
///
///     S = sum_axes max(|a_lo|, |a_hi|).
///
/// With the frozen flag, donors in [0,1] and an exactly divergence-free face field, `S <= 1/2`
/// keeps C in [0,1] after EVERY sweep, in 2-D and in 3-D, in any sweep order. Proof: in a cell with
/// flag 0 a sweep adds `F_in - F_out` with `F_in` at most the inflow volume of that axis and
/// `F_out <= C`; so C never drops below 0 and rises by at most the total inflow Q of the step. Zero
/// divergence makes inflow and outflow equal, `2Q = sum (|a_lo| + |a_hi|) <= 2S`, so
/// `C <= 1/2 + Q <= 1`. A cell with flag 1 is the same with the gas fraction `1 - C`.
///   - Per face the theorem gives 1/4 in 2-D and **1/6 in 3-D**, both sharp. (This header used to
///     state 1/2 and 1/4; both are wrong: |a| = 1/4 on every face of a 3-D cell gives C = 1.25 or
///     -0.25 after a sweep.)
///   - A residual divergence eps = sum (a_hi - a_lo) adds at most |eps|/2 per step.
/// Two caps are enforced: `cflLimit` (default 0.25) on the largest single face, and
/// `kWyCourantSumMax` = 1/2 on S over the interface band. Raising `cflLimit` does not lift the
/// second. The default `cflLimit` implies S <= 1/2 in 2-D, not in 3-D.
///
/// NOT proved: (i) the band alone in 3-D. A PURE cell outside the band is safe for S <= 1; with
/// S > 1 it can leave [0,1] (constructed with free fluxes; no case with PLIC fluxes is known). In
/// 2-D the band is enough. (ii) Cut cells (openness, clipping), the shifted momentum volumes and
/// phase change (a velocity with a source): the same limit is applied there without a proof.
///
/// Note that conservation is *independent* of boundedness: the telescoping above holds whatever C
/// does, so an over-CFL run loses `0 <= C <= 1`, not volume — which is exactly why the failure is
/// easy to miss (volume still closes to round-off while C leaves [0,1]).
/// A smooth flow rarely violates it: C leaves [0,1] only by net inflow on one axis, i.e. by at most
/// the strain per step (a sweep to CFL 0.48 on the LeVeque field never left [0,1]).
///
/// No clipping is applied at this rung (`VOF_PLAN.md` §4 V1): conservation must close to round-off
/// with nothing hiding the error. `diagnostics()` reports the wisp census instead.
#ifndef PECLET_FLOW_VOF_ADVECT_WY_HPP
#define PECLET_FLOW_VOF_ADVECT_WY_HPP

#include <chrono>
#include <cstdio>
#include <functional>
#include <Kokkos_Core.hpp>
#include <stdexcept>

#include "mac_stencils.hpp"  // peclet::flow::SExec, SField, SMem, I3, L3
#include "policy.hpp"
#include "vof/cutcell.hpp"
#include "vof/plic.hpp"
#include "vof/wetting.hpp"

namespace peclet::flow::vof {

using UCField = Kokkos::View<unsigned char*, SMem>;
using LField = Kokkos::View<long*, SMem>;

/// The mixed-cell predicate. Reconstruction and fluxing MUST agree on it: the flux reads
/// `(m, alpha)` exactly for the cells the reconstruction pass wrote, so the two tests are the same
/// function by construction (that is also what makes the worklist a pure optimization).
KOKKOS_INLINE_FUNCTION bool wyIsMixed(double c) {
  return c > 0.0 && c < 1.0;
}

/// WO-R2 item 4 — the same predicate with a WISP TOLERANCE. `eps == 0` is `wyIsMixed(c)` bit for
/// bit (`1.0 - 0.0 == 1.0`), which is what makes `WyAdvector::wispEps = 0` the V1 scheme verbatim.
///
/// Why it exists. An open-boundary domain can DRAIN completely, and no earlier VoF configuration
/// could. When it does, the colour field is nothing but Weymouth-Yue round-off residue — values of
/// order 1e-18 — and `0 < c < 1` still calls those cells MIXED. The MYC normal of a stencil of
/// +-1e-18 values is degenerate and `plicAlpha` divides by it; WO-R measured the consequence on a
/// drained slug run (nvidia-cuda, np = 1): `sum C` -1.5e-17 at step 185, `-inf` at 186, NaN at 187.
/// Above the threshold a cell is treated as PURE for reconstruction and for fluxing, and its flux
/// is the ALGEBRAIC `C_donor * a` of its ACTUAL colour — so nothing is thrown away and the exact
/// telescoping conservation is untouched. 1e-8 is the same threshold the V3 curvature predicate
/// already uses under surface tension (`VofCurvature::interfaceEps`).
KOKKOS_INLINE_FUNCTION bool wyIsMixed(double c, double eps) {
  return c > eps && c < 1.0 - eps;
}

/// The interface-BAND jump test of `maxCourantInterface`: two neighbouring cells carry a
/// DIFFERENT colour. WO-R2 item 4b — with an exact `!=` the Weymouth-Yue round-off residue
/// (min C ~ -3.8e-17 in the wake of a passing interface) keeps the whole wake inside the band and
/// the interface-local limiter degenerates towards the global max: measured on Zalesak,
/// `vof_last_courant()` reads 0.2545 after step 1 and 0.3110 by step 1000 on a case whose
/// interface never exceeds 0.255, which forces the caller to raise `set_vof_cfl_limit`. `eps == 0`
/// is `a != b` bit for bit (`|a-b| > 0` is false exactly when `a == b`, NaN aside, and a NaN
/// colour has already failed every other gate).
KOKKOS_INLINE_FUNCTION bool wyColourJump(double a, double b, double eps) {
  const double d = a - b;
  return (d > eps) || (d < -eps);
}

/// Largest axis sum S of the face Courant numbers of an interface cell for which C stays in [0,1]
/// (the proof is in the file header). A constant of the method, not a setting.
inline constexpr double kWyCourantSumMax = 0.5;

/// The two Courant numbers of a colour step, both maxima.
struct WyCourant {
  double face = 0.0;  ///< the largest |a| of a single face
  double sum = 0.0;   ///< the largest S = sum_axes max(|a_lo|, |a_hi|) of an interface-band cell

  /// Take one band cell in, given the larger |a| of its two faces on each axis.
  KOKKOS_INLINE_FUNCTION void addCell(double ax, double ay, double az) {
    face = Kokkos::fmax(Kokkos::fmax(Kokkos::fmax(face, ax), ay), az);
    sum = Kokkos::fmax(sum, ax + ay + az);
  }
};

/// Max reducer over `WyCourant`. ONE reduction result, on purpose: a `parallel_reduce` with two
/// results goes through Kokkos' combined reducer, which adds a fence per launch.
struct WyCourantMax {
  using reducer = WyCourantMax;
  using value_type = WyCourant;
  using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;

  KOKKOS_INLINE_FUNCTION explicit WyCourantMax(value_type& v) : value_(&v) {}
  KOKKOS_INLINE_FUNCTION void join(value_type& dst, const value_type& src) const {
    dst.face = Kokkos::fmax(dst.face, src.face);
    dst.sum = Kokkos::fmax(dst.sum, src.sum);
  }
  KOKKOS_INLINE_FUNCTION void init(value_type& v) const { v = value_type{}; }
  KOKKOS_INLINE_FUNCTION value_type& reference() const { return *value_; }
  KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(value_); }
  KOKKOS_INLINE_FUNCTION bool references_scalar() const { return true; }

 private:
  value_type* value_;
};

/// The six permutations of (x, y, z), cycled by step index so no direction is systematically
/// favoured (`perm[step % 6]`).
inline constexpr int kWySweepPerm[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1},
                                           {0, 2, 1}, {2, 1, 0}, {1, 0, 2}};

/// PLIC reconstruction of one cell: MYC normal from the 3^3 colour stencil + the analytic plane
/// offset. Container-free apart from the flat view read, so it stays a thin wrapper over
/// `plic.hpp`. A template on the field type (anything with `double& operator()(long)`: a `View`,
/// or the raw-pointer `VofRawField` a batched multi-block launch walks) -- the body is one
/// expression sequence whatever the accessor.
template <class SF>
KOKKOS_INLINE_FUNCTION void wyReconstructCell(const SF& c, long i, long sy, long sz, SF mx, SF my,
                                              SF mz, SF alpha) {
  double st[27];
  for (int kk = -1; kk <= 1; ++kk)
    for (int jj = -1; jj <= 1; ++jj)
      for (int ii = -1; ii <= 1; ++ii)
        st[plicSt(ii + 1, jj + 1, kk + 1)] = c(i + ii + jj * sy + kk * sz);
  double m[3];
  mycNormal(st, m);
  mx(i) = m[0];
  my(i) = m[1];
  mz(i) = m[2];
  alpha(i) = plicAlpha(m[0], m[1], m[2], c(i));
}

/// Signed Eulerian donor-cell flux through the `dir`-face between cell `p` and cell `p + sd`,
/// as a fraction of a cell volume, positive along +dir. `a` is the face Courant number.
template <class SF>
KOKKOS_INLINE_FUNCTION double wyFaceFlux(double a, long p, long sd, int dir, const SF& c,
                                         const SF& mx, const SF& my, const SF& mz, const SF& alpha,
                                         double eps = 0.0) {
  if (a > 0.0) {  // donor is p; the outflow slab is the |a|-thick layer at its + face
    const double cd = c(p);
    return wyIsMixed(cd, eps) ? plicSlabVolume(mx(p), my(p), mz(p), alpha(p), dir, 1.0 - a, 1.0)
                              : cd * a;
  }
  if (a < 0.0) {  // donor is p + sd; the outflow slab is the |a|-thick layer at its - face
    const long q = p + sd;
    const double cd = c(q), aa = -a;
    return -(wyIsMixed(cd, eps) ? faceFluxVolume(mx(q), my(q), mz(q), alpha(q), dir, aa) : cd * aa);
  }
  return 0.0;
}

/// **WO-R sibling of `wyFaceFlux`** for a face whose DONOR lies outside the global domain.
/// Identical in every branch except one: when the donor is marked `outside`, the flux is the
/// ALGEBRAIC `C_donor * a` instead of the PLIC slab volume of a reconstructed plane.
///
/// Why the donor's reconstruction must not be used there (see `vof/colour_bc.hpp` for the long
/// version): the ghost band on an inflow face is a uniform, prescribed DATUM — it has no MYC
/// normal worth the name, and a fractional inflow colour states what fraction of the incoming
/// FLUX is liquid, not where a sub-cell interface sits. `C_donor * a` is exactly that statement.
/// At a wall the two rules agree trivially (the normal face velocity is zero, so `a == 0`), and at
/// an outflow face the donor is the inner cell unless the flow reverses, so this branch is the
/// backflow rule and nothing else.
///
/// With `outside(donor) == 0` this returns `wyFaceFlux`'s value BIT FOR BIT — the same
/// expressions in the same order — which is what makes the mask branch inert (gate G5).
template <class SF, class MF>
KOKKOS_INLINE_FUNCTION double wyFaceFluxBc(double a, long p, long sd, int dir, const SF& c,
                                           const SF& mx, const SF& my, const SF& mz,
                                           const SF& alpha, const MF& outside, double eps = 0.0) {
  if (a > 0.0) {  // donor is p
    const double cd = c(p);
    return (wyIsMixed(cd, eps) && !outside(p))
               ? plicSlabVolume(mx(p), my(p), mz(p), alpha(p), dir, 1.0 - a, 1.0)
               : cd * a;
  }
  if (a < 0.0) {  // donor is p + sd
    const long q = p + sd;
    const double cd = c(q), aa = -a;
    return -((wyIsMixed(cd, eps) && !outside(q))
                 ? faceFluxVolume(mx(q), my(q), mz(q), alpha(q), dir, aa)
                 : cd * aa);
  }
  return 0.0;
}

/// The contact-angle fill of a solid cell reads no cell further away than this, per axis. It equals
/// the ghost width of the solver's colour block, so an inner cell finds all it may read inside the
/// block and its value does not depend on where the block edge lies.
inline constexpr int kVofBandReach = 3;

/// May the band cell `s` read cell `j`? Within the reach; a ghost cell must also stay in the block.
KOKKOS_INLINE_FUNCTION bool vofBandMayRead(const I3& s, const I3& j, const I3& e) {
  const auto ok = [](int from, int to, int len) {
    return to >= 0 && to < len && to - from <= kVofBandReach && from - to <= kVofBandReach;
  };
  return ok(s.x, j.x, e.x) && ok(s.y, j.y, e.y) && ok(s.z, j.z, e.z);
}

/// The colour of a solid cell that pass 1 left unfilled, only while the result of that pass is
/// exchanged. Outside [0, 1], so the receiving block reads the owner's state from the colour.
inline constexpr double kVofBandUnfilled = -1.0;

/// Weymouth-Yue split advection of a colour field on an extended (inner + ghost) block.
class WyAdvector {
 public:
  /// Per-step census. Volume/extrema are LOCAL to this block's inner region; a distributed caller
  /// reduces them itself (the advector stays MPI-free).
  struct Diagnostics {
    double sumC = 0.0;  ///< sum of C over inner cells (cell-volume units, not scaled by h^3)
    double minC = 0.0;  ///< min C over inner cells (may be < 0: no clipping at this rung)
    double maxC = 0.0;  ///< max C over inner cells (may be > 1)
    long mixed = 0;     ///< cells with 0 < C < 1
    long wisps = 0;     ///< cells with 0 < C < 1e-8 or 1-1e-8 < C < 1
    // --- rung V5a (WO-Q), all zero unless cut-cell geometry is attached -----------------------
    double volume = 0.0;     ///< sum of eps_eff*C over inner FLUID cells: the EXACTLY conserved
                             ///< functional of the cut-cell scheme (`cutcell.hpp` rule 1)
    double rawVolume = 0.0;  ///< sum of eps*C (raw buildCellFraction eps) over the same cells;
                             ///< differs from `volume` only on eps == 0 cells with an open face
    /// Sum of C over inner SOLID cells ON THE WORKING BLOCK, i.e. the neutral band fill. NOT the
    /// canonical colour: `IbmSolver` fills `solidSumC` with the sum over solid cells of the "C"
    /// field, which is 0 by construction.
    double solidFillSum = 0.0;
    double solidSumC = 0.0;      ///< filled by the SOLVER from the canonical G=2 colour field
    double minCFluid = 0.0;      ///< min C over inner fluid cells with eps == 1 (uncut fluid)
    double maxCFluid = 0.0;      ///< max C over the same set
    double clippedVolume = 0.0;  ///< |liquid volume| the cut-cell clip moved during the last step
    double clippedSigned = 0.0;  ///< the same, signed (created positive, destroyed negative)
    long cutCells = 0;           ///< inner cells with 0 < eps_eff < 1
    long solidCells = 0;         ///< inner cells classified SOLID
    long clampedFaces = 0;       ///< faces Weymouth's admissible interval had to clamp, last step
  };

  /// @param nx,ny,nz  inner cell counts of this block
  /// @param h         uniform cell size
  /// @param ghost     ghost width; >= 2 is required (donor-ring reconstruction reads a 3^3 stencil
  ///                  centred one cell outside the inner region), 3 is the plan's colour-field
  ///                  width (height-function columns at V3 need it).
  void init(int nx, int ny, int nz, double h, int ghost = 3) {
    if (ghost < 2)
      throw std::invalid_argument("peclet::flow::vof::WyAdvector: ghost width must be >= 2");
    if (nx < 1 || ny < 1 || nz < 1)
      throw std::invalid_argument("peclet::flow::vof::WyAdvector: empty block");
    n_ = I3{nx, ny, nz};
    g_ = ghost;
    h_ = h;
    e_ = I3{nx + 2 * ghost, ny + 2 * ghost, nz + 2 * ghost};
    len_ = static_cast<long>(e_.x) * e_.y * e_.z;
    c_ = SField("vof::C", len_);
    mx_ = SField("vof::mx", len_);
    my_ = SField("vof::my", len_);
    mz_ = SField("vof::mz", len_);
    alpha_ = SField("vof::alpha", len_);
    flux_ = SField("vof::flux", len_);
    uf_ = SField("vof::uf", len_);
    vf_ = SField("vof::vf", len_);
    wf_ = SField("vof::wf", len_);
    cc_ = UCField("vof::cc", len_);
    listCap_ = static_cast<long>(n_.x + 2) * (n_.y + 2) * (n_.z + 2);
    list_ = LField("vof::worklist", listCap_);
    // A re-init (a redistribute that resizes the block) drops the geometry and wetting views with
    // the base ones: they are sized by `len_`, and `enableGeometry`/`enableWetting` allocate only
    // when the flag is false. The caller re-enables and refills them (`buildVofGeometry`); none
    // carries state between steps (fill/mark/wetBranch are reset at every band fill).
    hasGeom_ = false;
    hasWet_ = false;
  }

  // ---- geometry / storage ------------------------------------------------------------------
  I3 inner() const { return n_; }
  I3 extent() const { return e_; }
  int ghost() const { return g_; }
  double h() const { return h_; }
  long size() const { return len_; }
  /// Linear index of the inner-block cell (x,y,z), 0-based within the inner region.
  long index(int x, int y, int z) const { return L3(x + g_, y + g_, z + g_, e_); }

  /// Colour field on the extended block (x-fastest).
  SField colour() const { return c_; }
  /// Face velocity in direction d at the `+d` face of each cell: `uf(i,j,k)` sits at (i+1/2,j,k).
  /// The caller owns these (prescribed field at this rung) and must fill them on the ghost ring
  /// too — the `-d` face of the first inner cell is the `+d` face of a ghost cell.
  SField faceU() const { return uf_; }
  SField faceV() const { return vf_; }
  SField faceW() const { return wf_; }
  SField faceVel(int d) const { return d == 0 ? uf_ : (d == 1 ? vf_ : wf_); }

  // ---- rung V5a (WO-Q): optional cut-cell geometry ------------------------------------------
  //
  // OFF by default and EVERY kernel branches on `hasGeometry()` OUTSIDE its lambda, so with no
  // geometry attached the arithmetic executed is literally the V1 expression (not a multiplication
  // by 1.0) and the whole V1/V2a/V3/V4 battery stays byte-identical. See `vof/cutcell.hpp` for the
  // three rules the geometry branch adds and why the conserved functional is `sum eps_eff C`.
  //
  // USAGE (the solver does exactly this in `buildVofBlock`):
  //   a.enableGeometry();
  //   <fill faceOpenness(d) with the +d face openness and epsFraction() with buildCellFraction,
  //    on the INNER region, then run the block's own ghost policy on each of them>
  //   a.classifyGeometry();            // writes kindDouble() over every index except the low plane
  //   <run the block's ghost policy on kindDouble()>   // makes the low plane / ghosts the owner's
  //   a.finalizeGeometry();            // kindDouble() -> the unsigned-char classification
  bool hasGeometry() const { return hasGeom_; }
  /// Allocate the geometry views. Idempotent; does not classify.
  void enableGeometry() {
    if (len_ <= 0)
      throw std::runtime_error("peclet::flow::vof::WyAdvector: enableGeometry before init()");
    if (!hasGeom_) {
      for (int d = 0; d < 3; ++d)
        of_[d] = SField("vof::openness", len_);
      eps_ = SField("vof::eps", len_);
      kindD_ = SField("vof::kindD", len_);
      kind_ = UCField("vof::kind", len_);
      fill_ = UCField("vof::fillState", len_);
      mark_ = UCField("vof::fillMark", len_);
      hasGeom_ = true;
    }
  }
  /// Drop the geometry (back to the uncut kernels, byte-identically).
  void disableGeometry() { hasGeom_ = false; }
  /// Face openness of the `+d` face of each cell (the advector's own high-face convention — the
  /// SAME convention and the SAME one-cell shift the face velocity uses, `colour_field.hpp`).
  SField faceOpenness(int d) const { return of_[d]; }
  /// Fluid volume fraction of each cell (`buildCellFraction`, a multiple of 1/64).
  SField epsFraction() const { return eps_; }
  /// The cell classification as a DOUBLE (1 = solid), so it can ride the block's own halo exchange.
  SField kindDouble() const { return kindD_; }
  /// The cell classification (`VofCellKind`).
  UCField cellKind() const { return kind_; }
  /// Weymouth's admissible-interval clamp on the openness-weighted flux (`cutcell.hpp`
  /// `vofCutFluxClamp`). ON by default; the ablation measures what the whole-cell-PLIC-times-open-
  /// area approximation costs in boundedness and hence in clipped volume.
  bool cutFluxClamp = true;
  /// Faces the clamp had to bind, last `advect()`.
  long clampedFaces() const { return clampedFaces_; }
  /// |liquid volume| the cut-cell clip moved during the last `advect()` (0 without geometry).
  double clippedVolume() const { return clippedVolume_; }
  double clippedSigned() const { return clippedSigned_; }

  /// Classify every cell from `eps` and the six face openness values (`cutcell.hpp` rule 1) into
  /// `kindDouble()`. The `-d` face of a cell at index 0 on axis d lies outside the block, so the
  /// low plane of each axis is left FLUID here and is meant to be overwritten by the block's own
  /// ghost exchange (which puts the owner's classification there) before `finalizeGeometry()`.
  void classifyGeometry() {
    if (!hasGeom_)
      return;
    const I3 e = e_;
    const long sx = 1, sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField ox = of_[0], oy = of_[1], oz = of_[2], ep = eps_, kd = kindD_;
    Kokkos::parallel_for(
        "vof::wy::classify", MDRange3<SExec>(SExec(), {0, 0, 0}, {e.x, e.y, e.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = L3(x, y, z, e);
          if (x == 0 || y == 0 || z == 0) {
            kd(i) = 0.0;  // the exchange owns this plane
            return;
          }
          const double oLo[3] = {ox(i - sx), oy(i - sy), oz(i - sz)};
          const double oHi[3] = {ox(i), oy(i), oz(i)};
          kd(i) = vofIsSolidCell(ep(i), oLo, oHi) ? 1.0 : 0.0;
        });
    Kokkos::fence();
  }
  /// `kindDouble()` (ghost-exchanged) -> the unsigned-char classification every kernel reads.
  void finalizeGeometry() {
    if (!hasGeom_)
      return;
    SField kd = kindD_;
    UCField kk = kind_;
    Kokkos::parallel_for(
        "vof::wy::finalize_geom", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
        KOKKOS_LAMBDA(long i) { kk(i) = kd(i) > 0.5 ? kVofSolid : kVofFluid; });
    Kokkos::fence();
  }

  // ---- rung V5b (WO-S): the theta-consistent band fill ---------------------------------------
  //
  // OFF by default: `hasWetting()` false runs WO-Q's neutral pass 1 verbatim, so the whole V5a
  // battery stays byte-identical. When on, PASS 1 ONLY is replaced (passes 2-3 and the shrinking
  // depth budget are untouched) by the theta-plane of `vof/wetting.hpp`.
  //
  // USAGE (the solver does exactly this):
  //   a.enableWetting();
  //   <fill wallSdf() and contactAngle() on the INNER region, then run the block's ghost policy>
  //   ... per fill:  a.buildWettingNormals();  <exchange wettingNormal(0..2)>;  a.solidBandFill();
  //
  // Every read the theta pass makes is owner-correct out to ghost depth 3 (the exchanged sdf, the
  // exchanged colour, the exchanged fluid-only normals), and an INNER cell reads nothing deeper
  // (`kVofBandReach`). A ghost cell may need more than this block holds, so with more than one
  // block or a periodic axis the caller passes `solidBandFill` an exchange that puts the owner's
  // pass-1 result there before pass 2 reads it. Both together keep the fill independent of where
  // the block edge lies.
  bool hasWetting() const { return hasWet_; }
  void enableWetting() {
    if (!hasGeom_)
      throw std::runtime_error("peclet::flow::vof::WyAdvector: enableWetting needs geometry");
    if (!hasWet_) {
      sdfB_ = SField("vof::wallSdf", len_);
      thetaB_ = SField("vof::contactAngle", len_);
      for (int d = 0; d < 3; ++d)
        mfl_[d] = SField("vof::fluidNormal", len_);
      appB_ = SField("vof::apparentAngle", len_);
      wetB_ = UCField("vof::wetBranch", len_);
      cKeep_ = SField("vof::colourBeforeFill", len_);
      hasWet_ = true;
    }
  }
  void disableWetting() { hasWet_ = false; }
  /// The SDF on this block, in cells, `> 0` in fluid (the solver embeds + exchanges it). The wall
  /// normal `n_w = grad(sdf)/|grad(sdf)|` is formed from it by central differences in the pass.
  SField wallSdf() const { return sdfB_; }
  /// The prescribed contact angle per cell, in RADIANS, measured through the liquid.
  SField contactAngle() const { return thetaB_; }
  /// The fluid-only Youngs normal of each fluid cell (`buildWettingNormals`, then exchanged).
  SField wettingNormal(int d) const { return mfl_[d]; }
  /// Which `VofWettingPivot` anchors the theta-plane (a measured ablation; see `wetting.hpp`).

  /// The anisotropic cell metric (Phase 3, `flow/doc/anisotropic_vof.md` §6). `{1,1,1}` — the
  /// default and every isotropic run — reproduces the pre-Phase-3 arithmetic bit for bit.
  /// `Solver::pushVofMetric()` sets it. NOTE `h_` above stays 1: the Weymouth-Yue sweeps run on
  /// the unit lattice and their Courant number `v dt'` IS the physical `u dt/h_a`, per axis
  /// (PHYSICAL_UNITS_PLAN deviation 1). Only the WETTING band fill, which rotates a normal and
  /// walks along a physical direction, reads this metric.
  VofMetric metric;
  int wettingPivot = kVofPivotVolume;
  /// Below `|sin(theta_apparent)| = wettingTangentEps` the interface is parallel to the wall and no
  /// rotation is defined.
  double wettingTangentEps = 1e-6;
  /// A donor with `C <= wettingPureEps` or `>= 1 - wettingPureEps` is pure phase: the band gets the
  /// plain continuation `C_s = C_f` (there is no interface to make an angle with).
  double wettingPureEps = 1e-8;

  /// The fluid-only Youngs normal at every FLUID cell of the INNER region (the block's own ghost
  /// policy then puts the owner's value in every ghost layer — see the usage note above).
  void buildWettingNormals() {
    if (!hasWet_)
      return;
    const I3 e = e_, n = n_;
    const int g = g_;
    SField c = c_, mx = mfl_[0], my = mfl_[1], mz = mfl_[2];
    UCField kk = kind_;
    Kokkos::parallel_for(
        "vof::wy::wetting_normals",
        MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = L3(x, y, z, e);
          mx(i) = 0.0;
          my(i) = 0.0;
          mz(i) = 0.0;
          if (kk(i) != kVofFluid)
            return;
          double c27[27];
          unsigned char fl[27];
          for (int kz = -1; kz <= 1; ++kz)
            for (int ky = -1; ky <= 1; ++ky)
              for (int kx = -1; kx <= 1; ++kx) {
                const int q = plicSt(kx + 1, ky + 1, kz + 1);
                const long j = L3(x + kx, y + ky, z + kz, e);
                c27[q] = c(j);
                fl[q] = kk(j) == kVofFluid ? 1u : 0u;
              }
          double m[3];
          if (!youngsNormalFluidOnly(c27, fl, m))
            return;
          mx(i) = m[0];
          my(i) = m[1];
          mz(i) = m[2];
        });
    Kokkos::fence();
  }

  /// Band-fill branch census over the INNER region (`VofWettingBranch` counts) and the mean
  /// APPARENT contact angle (degrees) over the cells that took the theta branch.
  /// `ghost` widens the counted region by that many ghost layers (default 0 = the INNER region,
  /// which is where an immersed SDF solid's band lives). A wetting DOMAIN wall's band is entirely
  /// in the GHOST layers -- the wall sits ON the boundary face -- so the solver passes `g` there,
  /// or the census reads 0 and is exactly the tell the user is looking for (ISSUES sweep item 3).
  void wettingCensusGhost(long counts[kVofWetCount], double& meanAppDeg, long& nApp,
                          int ghost) const {
    for (int b = 0; b < kVofWetCount; ++b)
      counts[b] = 0;
    meanAppDeg = 0.0;
    nApp = 0;
    if (!hasWet_)
      return;
    const I3 e = e_, n = n_;
    const int g = g_;
    UCField wb = wetB_, kk = kind_;
    SField ap = appB_;
    using MD = MDRange3<SExec>;
    const int gw = ghost < 0 ? 0 : (ghost > g ? g : ghost);
    MD pol(SExec(), {g - gw, g - gw, g - gw}, {g + n.x + gw, g + n.y + gw, g + n.z + gw});
    for (int b = 0; b < kVofWetCount; ++b) {
      long acc = 0;
      const unsigned char bb = static_cast<unsigned char>(b);
      Kokkos::parallel_reduce(
          "vof::wy::wet_census", pol,
          KOKKOS_LAMBDA(int x, int y, int z, long& a) {
            const long i = L3(x, y, z, e);
            if (kk(i) == kVofSolid && wb(i) == bb)  // SOLID cells only: the band is the write set
              ++a;
          },
          acc);
      counts[b] = acc;
    }
    double sum = 0.0;
    long cnt = 0;
    Kokkos::parallel_reduce(
        "vof::wy::wet_apparent", pol,
        KOKKOS_LAMBDA(int x, int y, int z, double& a, long& c2) {
          const long i = L3(x, y, z, e);
          if (wb(i) == static_cast<unsigned char>(kVofWetTheta)) {
            a += ap(i);
            ++c2;
          }
        },
        sum, cnt);
    Kokkos::fence();
    nApp = cnt;
    meanAppDeg = cnt ? sum / static_cast<double>(cnt) * (180.0 / 3.14159265358979323846) : 0.0;
  }

  /// The three-pass neutral (90 deg) solid-band fill of `cutcell.hpp`. Call from the block's ghost
  /// policy AFTER the exchange + non-periodic clamp, and exchange once more afterwards so the
  /// outermost ghost layer holds its owner's filled value.
  /// `exchangeOwned` is used after the contact-angle pass 1 only: it must put the owner's value in
  /// every ghost cell that has an owner and leave the ghost cells outside the domain as they are.
  void solidBandFill(const std::function<void(SField)>& exchangeOwned = nullptr) {
    if (!hasGeom_)
      return;
    {
      UCField fs = fill_, mk = mark_, kk = kind_;
      Kokkos::parallel_for(
          "vof::wy::fill_reset", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
          KOKKOS_LAMBDA(long i) {
            fs(i) = kk(i) == kVofSolid ? kVofFillNone : kVofFillFluid;
            mk(i) = 0u;
          });
    }
    if (hasWet_) {
      UCField wb = wetB_;
      Kokkos::parallel_for(
          "vof::wy::wet_reset", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
          KOKKOS_LAMBDA(long i) { wb(i) = static_cast<unsigned char>(kVofWetNone); });
    }
    for (int k = 1; k <= 3; ++k) {
      if (hasWet_ && k == 1) {
        Kokkos::deep_copy(cKeep_, c_);
        solidBandFillPassWetting();
        if (exchangeOwned)
          shareFirstFillPass(exchangeOwned);
      } else {
        solidBandFillPass(k);
      }
    }
    Kokkos::fence();
  }

  // ---- hooks -------------------------------------------------------------------------------
  /// Refresh EVERY ghost layer of the given cell field (MPI exchange + domain BC fill). Required.
  std::function<void(SField)> exchange;
  /// All-reduce max (of both members) across ranks; identity when unset (single block).
  std::function<WyCourant(WyCourant)> globalMax;

  // ---- rung V-BC (WO-R) hooks ----------------------------------------------------------------
  /// Install the OUT-OF-DOMAIN mask (`vof/colour_bc.hpp::buildOutsideMask`): 1 on every ghost cell
  /// outside the global domain on a non-periodic axis. While it is installed, `computeFluxes`
  /// takes `wyFaceFluxBc` — the algebraic `C_donor·a` for a donor that IS boundary data — and
  /// accumulates the per-face boundary liquid volume (`bcFaceVolume`). Pass an empty view to
  /// remove it and return to the validated V1 path bit for bit.
  ///
  /// The mask is a property of the BLOCK, not of the step: the caller builds it once with the
  /// block (`IbmSolver::buildVofBlock`) and only installs it when a VoF boundary colour is
  /// actually set, so nothing changes for a periodic or a purely-wall configuration (gate G5).
  void setOutsideMask(UCField m) { outside_ = m; }
  UCField outsideMask() const { return outside_; }
  bool hasOutsideMask() const { return outside_.extent(0) == static_cast<std::size_t>(len_); }

  /// Signed liquid volume that crossed domain face `f` (0..5 = −x,+x,−y,+y,−z,+z) since the last
  /// `resetBcFaceVolume()`, in cell-volume units, POSITIVE for liquid entering the domain. Only
  /// accumulated while the outside mask is installed; the value on an axis with no domain BC is
  /// the block-boundary flux and is meaningless (the caller reports only BC faces).
  ///
  /// This is the boundary term of the exact colour budget: WY's flux is computed ONCE per face and
  /// enters exactly one inner cell's update with one sign, so
  /// `Σ C(t) − Σ C(0) = Σ_faces bcFaceVolume` holds to round-off whatever the interface does —
  /// which is what WO-R gate G1 measures.
  double bcFaceVolume(int f) const { return bcVol_[f]; }
  void resetBcFaceVolume() {
    for (int f = 0; f < 6; ++f)
      bcVol_[f] = 0.0;
  }
  /// Which of the six BLOCK boundary faces are GLOBAL domain faces this block owns. Default: none.
  /// This is not cosmetic — a rank in the middle of a decomposition has a perfectly real flux
  /// through its own block boundary, and counting it would make the ledger a sum of interior
  /// fluxes that happen to cancel pairwise instead of the boundary term of the budget. The solver
  /// sets it from `bc_[f] != 0 && touchesGlobalFace(f)`.
  void setBcFaceOwned(int f, bool on) { bcOwn_[f] = on ? 1u : 0u; }

  // ---- WO-V9: per-kernel timing (OFF by default, and inert when off) ------------------------
  //
  // A phase boundary on a device backend is meaningless without a fence — queued kernels would be
  // billed to whichever phase happens to call the clock next — so every boundary here fences,
  // exactly as `IbmSolver::phaseTick` already does for the step's three coarse phases. That fence
  // is a synchronisation, not a computation: it changes WHEN work happens, never WHAT it computes,
  // and the gate on this instrument is that a run with `timingOn` true and one with it false agree
  // bit for bit. When it is false, `tick_()` returns 0.0 without fencing and `addT_` returns
  // without reading the clock, so the instrumented build is the uninstrumented one plus a
  // predictable branch.
  struct Timing {
    double freeze = 0.0;       ///< the frozen dilation flag (once per step)
    double reconstruct = 0.0;  ///< the MYC normal + plicAlpha pass (once per sweep)
    double fluxes = 0.0;       ///< the per-face geometric flux pass (once per sweep)
    double sweep = 0.0;        ///< the colour/momentum update pass (once per sweep)
    double clip = 0.0;         ///< the cut-cell [0,1] clip + census (once per sweep, V5a only)
    double exchange = 0.0;     ///< the g = 3 ghost exchange (once per sweep, plus the sibling
                               ///< fields of the momentum/energy advectors)
    long sweeps = 0;           ///< sweeps counted (3 per advect() call)
  };
  bool timingOn = false;
  Timing tm;
  void resetTiming() { tm = Timing(); }
  const Timing& timing() const { return tm; }
  static double wallSeconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  double tick_() const {
    if (!timingOn)
      return 0.0;
    Kokkos::fence();
    return wallSeconds();
  }
  void addT_(double& acc, double t0) {
    if (!timingOn)
      return;
    Kokkos::fence();
    acc += wallSeconds() - t0;
  }
  /// Run `fn` (a ghost exchange) under the exchange accumulator. The sibling advectors
  /// (`MomentumConsistentAdvector`, `VofEnergyAdvector`) exchange their own fields through this so
  /// the g = 3 halo cost is one number whichever driver is running.
  template <class F>
  void timedExchange(F&& fn) {
    const double t0 = tick_();
    fn();
    addT_(tm.exchange, t0);
  }
  void exchangeTimed(SField f) {
    timedExchange([&] { exchange(f); });
  }

  /// Compaction of the reconstruction pass onto the mixed cells. Pure optimization — switching it
  /// off must reproduce the same field bit for bit (gated in `tests/kokkos/test_vof_advect.cpp`).
  bool useWorklist = true;
  /// Abort threshold on max |uf| dt / h of a single face. The default 0.25 is the sharp per-face
  /// bound in 2-D; in 3-D that bound is 1/6, and what guards it is the limit `kWyCourantSumMax` on
  /// the axis sum, which holds whatever is set here — see the file header.
  double cflLimit = 0.25;
  /// Take the CFL over INTERFACE-ADJACENT cells only (mixed cells and their face neighbours)
  /// instead of over every owned face — see `maxCourantInterface()`. Default OFF so the V1
  /// standalone battery is byte-identical; `IbmSolver` turns it on (WO-J item 4).
  bool interfaceLocalCfl = false;
  /// DIAGNOSTIC ONLY — recompute the dilation flag before every sweep instead of freezing it once.
  /// This is the #1 documented trap of the method, kept switchable so the damage is a measured
  /// number rather than folklore (`tests/kokkos/test_vof_advect.cpp` gate G). Never enable it in
  /// production: it breaks the telescoping that gives exact conservation.
  bool debugRecomputeDilation = false;
  /// WO-R2 item 4 — the wisp tolerance on the mixed-cell predicate (`wyIsMixed(c, wispEps)`), used
  /// by the reconstruction pass, every flux branch and the interface Courant band. **Default 0 =
  /// V1 verbatim, bit for bit**; `IbmSolver::enableVof` sets it to 1e-8. See `wyIsMixed(c, eps)`
  /// for the drained-domain NaN it exists to stop, and `maxCourantInterface` for the second
  /// symptom (the band creeping along the interface's round-off wake).
  double wispEps = 0.0;

  /// Bring the colour ghosts up to date. `advect()` assumes valid ghosts on entry and leaves them
  /// valid on exit, so this is only needed once after initialization.
  void syncGhosts() {
    requireExchange();
    exchange(c_);
  }

  /// One Weymouth-Yue step: freeze the dilation flag, then three sweeps in the permutation
  /// selected by `step`. Throws if one of the two Courant limits is violated.
  void advect(double dt, long step) {
    requireExchange();
    checkCourant(dt);
    const double dth = dt / h_;

    // (1) THE dilation flag: frozen ONCE from C^n, used unchanged by all three sweeps.
    freezeDilationFlag();
    if (hasGeom_) {  // rung V5a: the clip / clamp census is per STEP, not per sweep
      clippedVolume_ = 0.0;
      clippedSigned_ = 0.0;
      clampedFaces_ = 0;
    }

    // (2) three directional sweeps
    const int* perm = kWySweepPerm[static_cast<int>(step % 6)];
    for (int s = 0; s < 3; ++s) {
      const int d = perm[s];
      if (debugRecomputeDilation && s > 0)
        freezeDilationFlag();  // the trap, on purpose — see `debugRecomputeDilation`
      reconstruct();
      computeFluxes(d, dth);
      applySweep(d, dth);
      if (hasGeom_)
        clipCutCells();  // rung V5a rule 3 (diagnostic clip, cut cells only)
      exchangeTimed(c_);
    }
    ++steps_;
  }

  double lastCfl() const { return lastCfl_; }
  long lastMixedCount() const { return mixedCount_; }

  // ---- rung V2b (WO-K) hooks -----------------------------------------------------------------
  // The momentum-consistent transport of `rho^c u_c` must be driven by the SAME PLIC planes, the
  // SAME face Courant numbers and the SAME sweep order as this colour advection. The planes are
  // re-reconstructed before EVERY sweep and overwritten in place, so a sibling advector that ran
  // after `advect()` returned would see only the last sweep's planes — the momentum sweeps have to
  // be INTERLEAVED with the colour sweeps. `MomentumConsistentAdvector` therefore drives the step
  // itself out of the public pieces below (`freezeDilationFlag` / `reconstruct` / `computeFluxes` /
  // `applySweep` / `exchange`) instead of calling `advect()`, and reads the planes through these
  // accessors between `computeFluxes` and `applySweep`, i.e. while they still describe the field
  // the sweep is about to move. Nothing here changes `advect()`.

  /// PLIC normal component `d` of the current reconstruction (valid on the inner region grown by 1,
  /// for mixed cells only — `wyIsMixed` is the contract, exactly as `wyFaceFlux` reads them).
  SField planeM(int d) const { return d == 0 ? mx_ : (d == 1 ? my_ : mz_); }
  /// PLIC plane offset of the current reconstruction.
  SField planeAlpha() const { return alpha_; }
  /// The frozen dilation indicator `H(C^n - 1/2)` of the current step (pressure cells).
  UCField dilationFlag() const { return cc_; }
  /// The geometric LIQUID volume flux of the sweep `computeFluxes` last ran, stored at the face's
  /// `-` side (so face `i` is the one between cells `i` and `i + s_d`). Read by the consistent
  /// `rho c_p T` transport (`vof/energy_advect.hpp`) between `computeFluxes` and `applySweep`,
  /// exactly as `MomentumConsistentAdvector` reads the planes: an accessor only, nothing here
  /// changes `advect()`.
  SField faceFlux() const { return flux_; }

  /// The Courant numbers of this dt, all-reduced, with both limits enforced: the check at the head
  /// of `advect()`, which the momentum-consistent and the energy step call on its own.
  void checkCourant(double dt) {
    const double dth = dt / h_;
    const WyCourant loc = interfaceLocalCfl ? maxCourantInterfaceAuto(dth) : maxCourant(dth);
    enforceCfl(globalMax ? globalMax(loc) : loc, dt);
  }

  /// Record the face maximum as this step's Courant number (`lastCfl()`) and enforce the two
  /// limits -- the one guard `checkCourant()` and the block container's batched step (which
  /// measures the Courant numbers of all its blocks in one launch, `vof/block_batch.hpp`) share.
  /// Both limits are INCLUSIVE (the proof holds at S = 1/2): only a strictly larger value aborts.
  /// NaN propagates to an abort. Drivers that retry at a smaller dt recognize both messages by the
  /// words "Weymouth-Yue boundedness cap".
  void enforceCfl(const WyCourant& cfl, double dt) {
    lastCfl_ = cfl.face;
    if (!(cfl.face <= cflLimit)) {
      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "peclet::flow::vof::WyAdvector: CFL = max|uf| dt/h = %.6g exceeds the "
                    "Weymouth-Yue boundedness cap %.6g (dt = %.6g, h = %.6g) - reduce dt",
                    cfl.face, cflLimit, dt, h_);
      throw std::runtime_error(msg);
    }
    if (!(cfl.sum <= kWyCourantSumMax))
      throw std::runtime_error(courantSumMessage(cfl.sum, dt));
  }

  /// The refusal of a step whose axis sum `sum` exceeds `kWyCourantSumMax`, with the dt that
  /// satisfies it (in the unit of `dt`).
  static std::string courantSumMessage(double sum, double dt) {
    char msg[384];
    std::snprintf(msg, sizeof(msg),
                  "peclet::flow::vof::WyAdvector: the axis sum S = sum_a max(|u_lo|,|u_hi|) dt/h_a "
                  "= %.6g in an interface cell exceeds the Weymouth-Yue boundedness cap %.6g "
                  "(dt = %.6g) - reduce dt to at most %.6g, a factor %.4g (set_vof_cfl_limit does "
                  "not lift this limit)",
                  sum, kWyCourantSumMax, dt, dt * kWyCourantSumMax / sum, kWyCourantSumMax / sum);
    return msg;
  }

  /// Bookkeeping of a step the block container ran on this advector's views in its batched launches
  /// (`VofBlockSet::advectBatched`): the step counter `advect()` keeps. `lastMixedCount()` is NOT
  /// updated there -- the worklist count stays on the device by design (C1) -- so it keeps the
  /// value of the last per-block `advect()`.
  void noteBatchedStep() { ++steps_; }
  /// The WO-R boundary ledger, for the batched step: whether face `f` is a global domain face this
  /// block owns, and the per-step addition `accumulateBcFaceVolume` would have made.
  bool bcFaceOwned(int f) const { return bcOwn_[f] != 0; }
  void addBcFaceVolume(int f, double v) { bcVol_[f] += v; }

  /// Local census over the inner region.
  Diagnostics diagnostics() const {
    const I3 e = e_, n = n_;
    const int g = g_;
    SField c = c_;
    using MD = MDRange3<SExec>;
    double sum = 0.0, mn = 0.0, mx = 0.0;
    long mixed = 0, wisps = 0;
    MD pol(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z});
    Kokkos::parallel_reduce(
        "vof::wy::diag_sum", pol,
        KOKKOS_LAMBDA(int x, int y, int z, double& acc) { acc += c(L3(x, y, z, e)); }, sum);
    Kokkos::parallel_reduce(
        "vof::wy::diag_min", pol,
        KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
          acc = Kokkos::fmin(acc, c(L3(x, y, z, e)));
        },
        Kokkos::Min<double>(mn));
    Kokkos::parallel_reduce(
        "vof::wy::diag_max", pol,
        KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
          acc = Kokkos::fmax(acc, c(L3(x, y, z, e)));
        },
        Kokkos::Max<double>(mx));
    Kokkos::parallel_reduce(
        "vof::wy::diag_counts", pol,
        KOKKOS_LAMBDA(int x, int y, int z, long& nm, long& nw) {
          const double v = c(L3(x, y, z, e));
          if (wyIsMixed(v)) {
            ++nm;
            if (v < 1e-8 || v > 1.0 - 1e-8)
              ++nw;
          }
        },
        mixed, wisps);
    Kokkos::fence();
    Diagnostics dg;
    dg.sumC = sum;
    dg.minC = mn;
    dg.maxC = mx;
    dg.mixed = mixed;
    dg.wisps = wisps;
    if (hasGeom_)
      cutDiagnostics(dg);
    return dg;
  }

  /// `face`: max |uf| dt / h over this block's owned faces (the `+` face of every inner cell; the
  /// `-` face of the first inner cell is a neighbour's owned face, so a global max covers every
  /// face once). `sum`: over the interface band only, as in `maxCourantInterface()`.
  WyCourant maxCourant(double dth) const {
    const I3 e = e_, n = n_;
    const int g = g_;
    const long sx = 1, sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField c = c_, u = uf_, v = vf_, w = wf_;
    const double weps = wispEps;
    WyCourant m;
    Kokkos::parallel_reduce(
        "vof::wy::cfl", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z, WyCourant& acc) {
          const long i = L3(x, y, z, e);
          acc.face = Kokkos::fmax(acc.face, Kokkos::fabs(u(i)));
          acc.face = Kokkos::fmax(acc.face, Kokkos::fabs(v(i)));
          acc.face = Kokkos::fmax(acc.face, Kokkos::fabs(w(i)));
          const double ci = c(i);
          const bool band = wyIsMixed(ci, weps) || wyColourJump(c(i - sx), ci, weps) ||
                            wyColourJump(c(i + sx), ci, weps) ||
                            wyColourJump(c(i - sy), ci, weps) ||
                            wyColourJump(c(i + sy), ci, weps) ||
                            wyColourJump(c(i - sz), ci, weps) || wyColourJump(c(i + sz), ci, weps);
          if (band)
            acc.sum = Kokkos::fmax(acc.sum,
                                   Kokkos::fmax(Kokkos::fabs(u(i)), Kokkos::fabs(u(i - sx))) +
                                       Kokkos::fmax(Kokkos::fabs(v(i)), Kokkos::fabs(v(i - sy))) +
                                       Kokkos::fmax(Kokkos::fabs(w(i)), Kokkos::fabs(w(i - sz))));
        },
        WyCourantMax(m));
    Kokkos::fence();
    return WyCourant{m.face * dth, m.sum * dth};
  }

  /// Max |uf| dt/h over the faces of INTERFACE-ADJACENT cells only (`face`), and the largest axis
  /// sum S of those cells (`sum`). A cell is interface-adjacent
  /// when its colour is not locally constant: it is mixed (`wyIsMixed` — the same predicate the V1
  /// worklist compacts on), or one of its six face neighbours carries a different colour.
  ///
  /// Why not the global max (`maxCourant`). In a sweep, a cell whose whole 1D neighbourhood is full
  /// (or empty) is EXACTLY stationary in floating point whatever its face Courant numbers are — the
  /// algebraic flux branch and the dilation term cancel bit for bit (see the file header). Over the
  /// three sweeps of a step the same holds for a cell whose 26 neighbours carry its own pure
  /// colour. What remains is a pure cell outside the band with liquid (or gas) at an edge or corner
  /// neighbour: safe for S <= 1, not proved beyond that in 3-D (file header, "NOT proved").
  /// Measured in V1: on Zalesak the domain-corner faces run at 0.314 while the interface never
  /// exceeds 0.157, so a global max throttles the step by 2x for nothing (`VOF_PLAN.md` §6).
  ///
  /// The predicate is a colour DIFFERENCE, not merely `mixed`, and that difference matters: a
  /// perfectly sharp grid-aligned interface (…1,1,0,0…) has NO mixed cell at all, so a
  /// mixed-only band would be empty and the limiter toothless on exactly the configuration the
  /// hydrostatic acid test starts from. With the difference test that face is in the band, and for
  /// a resolved PLIC interface (which always has mixed cells) the two definitions coincide.
  ///
  /// A pure reduction over inner cells with a ±1 predicate, so it is decomposition-independent
  /// under the global max the caller applies. Returns 0 for a uniform colour field (no interface,
  /// no constraint). Reads C at ±1, so the colour ghosts must be valid on entry (`advect()`
  /// requires that anyway).
  WyCourant maxCourantInterface(double dth) const {
    const I3 e = e_, n = n_;
    const int g = g_;
    const long sx = 1, sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField c = c_, u = uf_, v = vf_, w = wf_;
    const double weps = wispEps;
    WyCourant m;
    Kokkos::parallel_reduce(
        "vof::wy::cfl_interface", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z, WyCourant& acc) {
          const long i = L3(x, y, z, e);
          const double ci = c(i);
          const bool band = wyIsMixed(ci, weps) || wyColourJump(c(i - sx), ci, weps) ||
                            wyColourJump(c(i + sx), ci, weps) ||
                            wyColourJump(c(i - sy), ci, weps) ||
                            wyColourJump(c(i + sy), ci, weps) ||
                            wyColourJump(c(i - sz), ci, weps) || wyColourJump(c(i + sz), ci, weps);
          if (!band)
            return;
          acc.addCell(Kokkos::fmax(Kokkos::fabs(u(i)), Kokkos::fabs(u(i - sx))),
                      Kokkos::fmax(Kokkos::fabs(v(i)), Kokkos::fabs(v(i - sy))),
                      Kokkos::fmax(Kokkos::fabs(w(i)), Kokkos::fabs(w(i - sz))));
        },
        WyCourantMax(m));
    SExec().fence("vof::wy::cfl_interface");  // S4: instance, not global
    // An empty band (a uniform colour field) leaves the reducer's identity 0: no constraint.
    return WyCourant{m.face * dth, m.sum * dth};
  }

  /// The interface-local Courant number for this dt/h, using the CUT-CELL rule when geometry is
  /// attached (`o_f |a_f| / max(eps_i, 0.1)`, `cutcell.hpp` rule 2) and the uncut one otherwise.
  /// This is what `advect()` gates on, so a caller sizing dt sees the same number.
  WyCourant maxCourantInterfaceAuto(double dth) const {
    return hasGeom_ ? maxCourantInterfaceCut(dth) : maxCourantInterface(dth);
  }

  /// Max |discrete face divergence| * dt/h over inner cells — the exact quantity the conservation
  /// floor is set by (the dilation term contributes `c_i` times this to the global volume budget).
  double maxDiscreteDivergence(double dth) const {
    const I3 e = e_, n = n_;
    const int g = g_;
    const long sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField u = uf_, v = vf_, w = wf_;
    double m = 0.0;
    Kokkos::parallel_reduce(
        "vof::wy::divmax", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
          const long i = L3(x, y, z, e);
          const double d = (u(i) - u(i - 1)) + (v(i) - v(i - sy)) + (w(i) - w(i - sz));
          acc = Kokkos::fmax(acc, Kokkos::fabs(d) * dth);
        },
        Kokkos::Max<double>(m));
    Kokkos::fence();
    return m;
  }

 public:
  // ---- implementation detail -----------------------------------------------------------------
  // These stay PUBLIC only because nvcc rejects an extended __host__ __device__ lambda whose
  // enclosing member function has private or protected access. Treat them as private.

  void requireExchange() const {
    if (!exchange)
      throw std::runtime_error("peclet::flow::vof::WyAdvector: the `exchange` hook is not set");
  }

  void freezeDilationFlag() {
    const double _t0 = tick_();
    SField c = c_;
    UCField cc = cc_;
    Kokkos::parallel_for(
        "vof::wy::freeze", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
        // thesis eq. A.28: g = 1 if C^n > 1/2, else 0. Strict `>` (the tie is measure zero and the
        // proof only needs the flag to be a constant of the step).
        KOKKOS_LAMBDA(long i) { cc(i) = c(i) > 0.5 ? 1u : 0u; });
    addT_(tm.freeze, _t0);
  }

  /// PLIC over the inner region grown by one cell in every direction: the donor of a face of an
  /// inner cell is at most one cell outside it. Non-mixed cells are left untouched — the flux never
  /// reads their (m, alpha), which is what keeps `useWorklist` bit-neutral.
  void reconstruct() {
    const double _t0 = tick_();
    reconstructImpl();
    addT_(tm.reconstruct, _t0);
  }
  void reconstructImpl() {
    const I3 e = e_;
    const int g = g_;
    const int rx = n_.x + 2, ry = n_.y + 2, rz = n_.z + 2;
    const long region = static_cast<long>(rx) * ry * rz;
    const long sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField c = c_, mx = mx_, my = my_, mz = mz_, al = alpha_;
    const double weps = wispEps;  // WO-R2 item 4: the reconstruction and the flux share it

    if (useWorklist) {
      LField list = list_;
      long cnt = 0;
      Kokkos::parallel_scan(
          "vof::wy::worklist", Kokkos::RangePolicy<SExec>(SExec(), 0, region),
          KOKKOS_LAMBDA(const long r, long& upd, const bool final) {
            const int ix = static_cast<int>(r % rx);
            const int iy = static_cast<int>((r / rx) % ry);
            const int iz = static_cast<int>(r / (static_cast<long>(rx) * ry));
            const long i = L3(g - 1 + ix, g - 1 + iy, g - 1 + iz, e);
            if (wyIsMixed(c(i), weps)) {
              if (final)
                list(upd) = i;
              ++upd;
            }
          },
          cnt);
      Kokkos::fence();
      mixedCount_ = cnt;
      Kokkos::parallel_for(
          "vof::wy::plic", Kokkos::RangePolicy<SExec>(SExec(), 0, cnt),
          KOKKOS_LAMBDA(long t) { wyReconstructCell(c, list(t), sy, sz, mx, my, mz, al); });
    } else {
      Kokkos::parallel_for(
          "vof::wy::plic_dense", Kokkos::RangePolicy<SExec>(SExec(), 0, region),
          KOKKOS_LAMBDA(const long r) {
            const int ix = static_cast<int>(r % rx);
            const int iy = static_cast<int>((r / rx) % ry);
            const int iz = static_cast<int>(r / (static_cast<long>(rx) * ry));
            const long i = L3(g - 1 + ix, g - 1 + iy, g - 1 + iz, e);
            if (wyIsMixed(c(i), weps))
              wyReconstructCell(c, i, sy, sz, mx, my, mz, al);
          });
    }
  }

  /// One flux per `d`-face touched by an inner cell, stored at the cell on the face's `-` side.
  /// Computing the face once (rather than once per adjacent cell) is what makes the flux telescope
  /// bit-exactly, in-rank and across a rank boundary alike.
  void computeFluxes(int d, double dth) {
    const double _t0 = tick_();
    computeFluxesImpl(d, dth);
    addT_(tm.fluxes, _t0);
  }
  void computeFluxesImpl(int d, double dth) {
    if (hasGeom_) {  // rung V5a: openness-weighted flux (`cutcell.hpp` eq. 1)
      // COMPOSED with the V-BC boundary rule since WO-R2 item 2: `computeFluxesCut` carries the
      // out-of-domain mask and the per-face ledger itself, so `F = o_f * C_datum * a` at a domain
      // face of a geometry-carrying block, including a domain face a solid cuts (o_f < 1).
      computeFluxesCut(d, dth);
      return;
    }
    const I3 e = e_;
    const int g = g_;
    const long sd =
        d == 0 ? 1 : (d == 1 ? static_cast<long>(e_.x) : static_cast<long>(e_.x) * e_.y);
    // d-index [g-1, g+n_d): the `-` face of the first inner cell through the `+` face of the last.
    // Transverse indices stay on the inner region.
    int lo[3] = {g, g, g};
    const int hi[3] = {g + n_.x, g + n_.y, g + n_.z};
    lo[d] -= 1;
    SField c = c_, mx = mx_, my = my_, mz = mz_, al = alpha_, fl = flux_, u = faceVel(d);
    const double weps = wispEps;
    if (hasOutsideMask()) {  // WO-R: boundary donors are DATA, not a reconstructable interface
      UCField ob = outside_;
      Kokkos::parallel_for(
          "vof::wy::flux_bc",
          MDRange3<SExec>(SExec(), {lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]}),
          KOKKOS_LAMBDA(int x, int y, int z) {
            const long p = L3(x, y, z, e);
            fl(p) = wyFaceFluxBc(u(p) * dth, p, sd, d, c, mx, my, mz, al, ob, weps);
          });
      accumulateBcFaceVolume(d);
      return;
    }
    Kokkos::parallel_for(
        "vof::wy::flux", MDRange3<SExec>(SExec(), {lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long p = L3(x, y, z, e);
          fl(p) = wyFaceFlux(u(p) * dth, p, sd, d, c, mx, my, mz, al, weps);
        });
  }

  /// Sum the just-computed `d`-fluxes on the two block-boundary `d`-faces into `bcVol_`, signed so
  /// that POSITIVE means liquid entering the domain. Storage convention (`computeFluxes`): the
  /// flux of a `d`-face is stored at the cell on the face's `−` side, so the low boundary face of
  /// the block sits at `d`-index `g-1` and the high one at `g + n_d - 1`. Two reductions per
  /// sweep, and only on the WO-R path.
  void accumulateBcFaceVolume(int d) {
    const I3 e = e_, n = n_;
    const int g = g_;
    const int b = (d + 1) % 3, c2 = (d + 2) % 3;
    const long st[3] = {1, e_.x, static_cast<long>(e_.x) * e_.y};
    const long sd = st[d], sb = st[b], sc = st[c2];
    const int nb = (b == 0) ? n.x : (b == 1) ? n.y : n.z;
    const int nc = (c2 == 0) ? n.x : (c2 == 1) ? n.y : n.z;
    const int nd = (d == 0) ? n.x : (d == 1) ? n.y : n.z;
    SField fl = flux_;
    for (int s = 0; s < 2; ++s) {
      if (!bcOwn_[2 * d + s])
        continue;  // not a global domain face this block owns: nothing to account for
      const int fa = (s == 0) ? (g - 1) : (g + nd - 1);
      double acc = 0.0;
      Kokkos::parallel_reduce(
          "vof::wy::bcvol", MDRange2<SExec>(SExec(), {g, g}, {g + nb, g + nc}),
          KOKKOS_LAMBDA(int p0, int p1, double& r) {
            r += fl(static_cast<long>(p0) * sb + static_cast<long>(p1) * sc +
                    static_cast<long>(fa) * sd);
          },
          acc);
      Kokkos::fence();
      if (bcOwn_[2 * d + s])
        bcVol_[2 * d + s] += (s == 0) ? acc : -acc;
    }
  }

  /// `C_i += (F_{i-} - F_{i+}) + c_i (a_{i+} - a_{i-})`, over inner cells.
  void applySweep(int d, double dth) {
    const double _t0 = tick_();
    applySweepImpl(d, dth);
    addT_(tm.sweep, _t0);
    ++tm.sweeps;
  }
  void applySweepImpl(int d, double dth) {
    if (hasGeom_) {  // rung V5a: the update in FLUID-VOLUME units
      applySweepCut(d, dth);
      return;
    }
    const I3 e = e_, n = n_;
    const int g = g_;
    const long sd =
        d == 0 ? 1 : (d == 1 ? static_cast<long>(e_.x) : static_cast<long>(e_.x) * e_.y);
    SField c = c_, fl = flux_, u = faceVel(d);
    UCField cc = cc_;
    Kokkos::parallel_for(
        "vof::wy::update", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = L3(x, y, z, e);
          // The dilation term must scale the SAME uf by the SAME dt/h as the flux, or the exact
          // cancellation in full cells (file header) is lost to rounding.
          const double aP = u(i) * dth, aM = u(i - sd) * dth;
          const double dil = cc(i) ? (aP - aM) : 0.0;
          c(i) = c(i) + (fl(i - sd) - fl(i)) + dil;
        });
  }

  // ---- rung V5a (WO-Q) kernel bodies ---------------------------------------------------------
  // Siblings of the V1 kernels above, reached only through the `hasGeom_` branch at the top of
  // each. The V1 bodies are untouched, so "no geometry" is byte-identical by construction rather
  // than by a tolerance.

  /// `F_f = o_f * wyFaceFlux(a_f, ...)`. One number per face, stored at the face's `-` side exactly
  /// as the uncut kernel stores it, so the flux sum telescopes bit-exactly whatever `o` is.
  void computeFluxesCut(int d, double dth) {
    const I3 e = e_;
    const int g = g_;
    const long sd =
        d == 0 ? 1 : (d == 1 ? static_cast<long>(e_.x) : static_cast<long>(e_.x) * e_.y);
    int lo[3] = {g, g, g};
    const int hi[3] = {g + n_.x, g + n_.y, g + n_.z};
    lo[d] -= 1;
    SField c = c_, mx = mx_, my = my_, mz = mz_, al = alpha_, fl = flux_, u = faceVel(d),
           o = of_[d], ep = eps_;
    UCField kd = kind_;
    const bool clamp = cutFluxClamp;
    const double weps = wispEps;
    // WO-R2 item 2 — V5a x V-BC. With BOTH rungs armed a domain-face flux in a geometry-carrying
    // block is `o_f * C_datum * a`: the out-of-domain donor is fluxed ALGEBRAICALLY (it is a
    // prescribed datum with no reconstructable interface — `wyFaceFluxBc`), and the openness
    // weight `o_f` still applies, because a solid may cut the domain face itself (o_f < 1 there,
    // 1 on the clear part). The per-face boundary ledger then accumulates the SAME `o_f`-weighted
    // number the update telescopes on, so the WO-R budget identity holds unchanged in cut cells.
    // The clamp keeps its contract: it applies only to a MIXED donor, and an out-of-domain donor
    // has taken the algebraic branch, whose flux is already exactly bounded.
    const bool bc = hasOutsideMask();
    UCField ob = bc ? outside_ : UCField();
    long nclamp = 0;
    Kokkos::parallel_reduce(
        "vof::wy::flux_cut", MDRange3<SExec>(SExec(), {lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]}),
        KOKKOS_LAMBDA(int x, int y, int z, long& acc) {
          const long p = L3(x, y, z, e);
          const double op = o(p);
          if (op == 0.0) {
            fl(p) = 0.0;
            return;
          }
          const double a = u(p) * dth;
          const double raw =
              vofCutFlux(op, bc ? wyFaceFluxBc(a, p, sd, d, c, mx, my, mz, al, ob, weps)
                                : wyFaceFlux(a, p, sd, d, c, mx, my, mz, al, weps));
          if (!clamp || a == 0.0) {
            fl(p) = raw;
            return;
          }
          const long q = a > 0.0 ? p : p + sd;
          const double cq = c(q);
          // algebraic branch: already exactly bounded, and clamping it would break the exact
          // full-cell cancellation. An out-of-domain donor is on that branch by construction.
          if (!wyIsMixed(cq, weps) || (bc && ob(q))) {
            fl(p) = raw;
            return;
          }
          const double aa = a > 0.0 ? a : -a;
          const double mag = raw > 0.0 ? raw : -raw;
          const double cl = vofCutFluxClamp(mag, op * aa, vofEpsEff(ep(q), kd(q) == kVofSolid), cq);
          if (cl != mag)
            ++acc;
          fl(p) = a > 0.0 ? cl : -cl;
        },
        nclamp);
    Kokkos::fence();
    clampedFaces_ += nclamp;
    if (bc)
      accumulateBcFaceVolume(d);
  }

  /// `eps_i C_i += (F_- - F_+) + c_i (o_+ a_+ - o_- a_-)`, then divide by `eps_eff`. Solid cells
  /// (`kVofSolid`) are skipped entirely — their colour comes from `solidBandFill()`.
  void applySweepCut(int d, double dth) {
    const I3 e = e_, n = n_;
    const int g = g_;
    const long sd =
        d == 0 ? 1 : (d == 1 ? static_cast<long>(e_.x) : static_cast<long>(e_.x) * e_.y);
    SField c = c_, fl = flux_, u = faceVel(d), o = of_[d], ep = eps_;
    UCField cc = cc_, kd = kind_;
    Kokkos::parallel_for(
        "vof::wy::update_cut", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          const long i = L3(x, y, z, e);
          if (kd(i) == kVofSolid)
            return;
          const double epsEff = vofEpsEff(ep(i), false);
          // Same `o_f a_f` in the flux and in the dilation term — that shared factor is what makes
          // the two contributions telescope against the projection's openness-weighted divergence.
          // `o * (u * dth)` and NOT `(o * u) * dth`: the flux forms the Courant number FIRST
          // (`wyFaceFlux(u(p) * dth, ...)`), so only this association makes the two cancel to the
          // last bit in a full cell — the property that keeps the conservation floor on the
          // interface area rather than on the domain volume (see the file header).
          const double aP = o(i) * (u(i) * dth), aM = o(i - sd) * (u(i - sd) * dth);
          const double dil = cc(i) ? (aP - aM) : 0.0;
          c(i) = c(i) + ((fl(i - sd) - fl(i)) + dil) / epsEff;
        });
  }

  /// Rule 3: clip C into [0,1] in CUT cells only (`eps_eff < 1`), accumulating the liquid volume
  /// the clip moved. A diagnostic first — if it is not negligible the flux approximation, not the
  /// clip, is what needs fixing.
  void clipCutCells() {
    const double _t0 = tick_();
    clipCutCellsImpl();
    addT_(tm.clip, _t0);
  }
  void clipCutCellsImpl() {
    const I3 e = e_, n = n_;
    const int g = g_;
    SField c = c_, ep = eps_;
    UCField kd = kind_;
    double acc = 0.0, sgn = 0.0;
    Kokkos::parallel_reduce(
        "vof::wy::clip_cut", MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z, double& a, double& b) {
          const long i = L3(x, y, z, e);
          if (kd(i) == kVofSolid)
            return;
          const double epsEff = vofEpsEff(ep(i), false);
          if (!(epsEff < 1.0))
            return;  // whole fluid cell: V1 boundedness applies verbatim, do not touch it
          const double cv = c(i);
          if (cv >= 0.0 && cv <= 1.0)
            return;
          double moved = 0.0;
          c(i) = vofClipCut(cv, epsEff, moved);
          a += Kokkos::fabs(moved);
          b += moved;
        },
        acc, sgn);
    Kokkos::fence();
    clippedVolume_ += acc;
    clippedSigned_ += sgn;
  }

  /// Rule 2: the interface-local Courant number in cut cells is `o_f |a_f| / max(eps_i, 0.1)`; the
  /// axis sum adds the same number up (applied there without a proof, see the file header).
  /// Same interface band predicate as `maxCourantInterface` (a colour DIFFERENCE, not merely
  /// "mixed"), and solid cells are outside it by construction.
  WyCourant maxCourantInterfaceCut(double dth) const {
    const I3 e = e_, n = n_;
    const int g = g_;
    const long sx = 1, sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField c = c_, u = uf_, v = vf_, w = wf_, ox = of_[0], oy = of_[1], oz = of_[2], ep = eps_;
    UCField kd = kind_;
    const double weps = wispEps;
    WyCourant m;
    Kokkos::parallel_reduce(
        "vof::wy::cfl_interface_cut",
        MDRange3<SExec>(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z}),
        KOKKOS_LAMBDA(int x, int y, int z, WyCourant& acc) {
          const long i = L3(x, y, z, e);
          if (kd(i) == kVofSolid)
            return;
          const double ci = c(i);
          const bool band = wyIsMixed(ci, weps) || wyColourJump(c(i - sx), ci, weps) ||
                            wyColourJump(c(i + sx), ci, weps) ||
                            wyColourJump(c(i - sy), ci, weps) ||
                            wyColourJump(c(i + sy), ci, weps) ||
                            wyColourJump(c(i - sz), ci, weps) || wyColourJump(c(i + sz), ci, weps);
          if (!band)
            return;
          const double ei = ep(i);
          acc.addCell(Kokkos::fmax(vofCutCourant(ox(i), u(i) * dth, ei),
                                   vofCutCourant(ox(i - sx), u(i - sx) * dth, ei)),
                      Kokkos::fmax(vofCutCourant(oy(i), v(i) * dth, ei),
                                   vofCutCourant(oy(i - sy), v(i - sy) * dth, ei)),
                      Kokkos::fmax(vofCutCourant(oz(i), w(i) * dth, ei),
                                   vofCutCourant(oz(i - sz), w(i - sz) * dth, ei)));
        },
        WyCourantMax(m));
    Kokkos::fence();
    return m;
  }

  /// One pass of the neutral solid-band fill. Writes solid cells at ghost depth <= 3-k, reading
  /// only fluid cells and cells filled in an EARLIER pass — a cell being written in THIS pass still
  /// carries `kVofFillNone`, so it is never read and the pass is race-free without a second buffer.
  void solidBandFillPass(int k) {
    const I3 e = e_, n = n_;
    const int g = g_, maxDepth = 3 - k;
    const long sx = 1, sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField c = c_;
    UCField fs = fill_, mk = mark_;
    Kokkos::parallel_for(
        "vof::wy::band_fill", MDRange3<SExec>(SExec(), {0, 0, 0}, {e.x, e.y, e.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          if (vofGhostDepth(x, y, z, g, n.x, n.y, n.z) > maxDepth)
            return;
          const long i = L3(x, y, z, e);
          if (fs(i) != kVofFillNone)
            return;
          const long nb[6] = {i - sx, i + sx, i - sy, i + sy, i - sz, i + sz};
          double acc = 0.0;
          int cnt = 0;
          for (int q = 0; q < 6; ++q)
            if (vofFillReadable(fs(nb[q]), k)) {
              acc += c(nb[q]);
              ++cnt;
            }
          if (cnt == 0)
            return;  // no donor yet — a later pass may reach it, or it stays as it was
          c(i) = acc / cnt;
          mk(i) = 1u;
        });
    Kokkos::fence();
    Kokkos::parallel_for(
        "vof::wy::band_fill_commit", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
        KOKKOS_LAMBDA(long i) {
          if (mk(i)) {
            fs(i) = static_cast<unsigned char>(kVofFillPass0 + k);
            mk(i) = 0u;
          }
        });
    Kokkos::fence();
  }

  /// Pass 1 of the band fill with the theta-consistent rule (WO-S). Same write set and the same
  /// depth budget as `solidBandFillPass(1)`; only the VALUE differs, and a cell for which the
  /// theta rule has no data (no wall normal, no fluid cell along it, no usable fluid-only normal)
  /// falls back to the neutral mean, so the pass is never worse-defined than WO-Q's.
  void solidBandFillPassWetting() {
    const I3 e = e_, n = n_;
    const int g = g_, maxDepth = 2;  // pass k = 1
    const long sx = 1, sy = e_.x, sz = static_cast<long>(e_.x) * e_.y;
    SField c = c_, sdf = sdfB_, th = thetaB_, ap = appB_;
    SField mx = mfl_[0], my = mfl_[1], mz = mfl_[2];
    UCField fs = fill_, mk = mark_, kk = kind_, wb = wetB_;
    const int pivot = wettingPivot;
    const double tEps = wettingTangentEps, pureEps = wettingPureEps;
    const VofMetric gme = metric;  // `g` is the ghost width in this scope
    Kokkos::parallel_for(
        "vof::wy::band_fill_theta", MDRange3<SExec>(SExec(), {0, 0, 0}, {e.x, e.y, e.z}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          if (vofGhostDepth(x, y, z, g, n.x, n.y, n.z) > maxDepth)
            return;
          const long i = L3(x, y, z, e);
          if (fs(i) != kVofFillNone)
            return;  // fluid, or already carrying data
          // The wall normal, solid -> fluid, from the exchanged SDF. Depth <= 2 guarantees the
          // central difference stays inside the g = 3 block. The difference is taken on the INDEX
          // lattice, so `gw` is an index-space gradient; `vofWettingPlane` pulls it back to the
          // physical direction itself (V4.1).
          double nw[3] = {0.5 * (sdf(i + sx) - sdf(i - sx)), 0.5 * (sdf(i + sy) - sdf(i - sy)),
                          0.5 * (sdf(i + sz) - sdf(i - sz))};
          // Phase 3 (V4.2): the WALK is an index walk along the PHYSICAL wall normal, i.e. along
          // `H^-1 n_w ~ H^-2 grad_xi(sdf)`. Written as one division per axis followed by ONE L2
          // normalisation, so at `metric.h = {1,1,1}` it is `gw/|gw|` — today's vector, bit for
          // bit (a second normalisation of an already-unit vector would NOT be).
          double wk[3] = {nw[0] / (gme.h[0] * gme.h[0]), nw[1] / (gme.h[1] * gme.h[1]),
                          nw[2] / (gme.h[2] * gme.h[2])};
          const double nn = Kokkos::sqrt(wk[0] * wk[0] + wk[1] * wk[1] + wk[2] * wk[2]);
          if (nn > 1e-12) {
            wk[0] /= nn;
            wk[1] /= nn;
            wk[2] /= nn;
            for (int step = 1; step <= 4; ++step) {
              const int fx = x + static_cast<int>(Kokkos::round(step * wk[0]));
              const int fy = y + static_cast<int>(Kokkos::round(step * wk[1]));
              const int fz = z + static_cast<int>(Kokkos::round(step * wk[2]));
              if (!vofBandMayRead({x, y, z}, {fx, fy, fz}, e))
                break;
              const long fi = L3(fx, fy, fz, e);
              if (kk(fi) != kVofFluid)
                continue;  // still inside the solid: keep walking outward
              const double cf = c(fi);
              if (cf <= pureEps || cf >= 1.0 - pureEps) {
                // The anchor column carries no interface, but the CONTINUED interface may still
                // reach this band cell from the column next door (the wetting case: the contact
                // line crosses the first fluid row one column in). Average the theta-planes of the
                // anchor's MIXED fluid neighbours; with none, the pure continuation stands.
                double acc2 = 0.0;
                int cnt2 = 0;
                for (int kz = -1; kz <= 1; ++kz)
                  for (int ky = -1; ky <= 1; ++ky)
                    for (int kx = -1; kx <= 1; ++kx) {
                      const I3 q{fx + kx, fy + ky, fz + kz};
                      if (!vofBandMayRead({x, y, z}, q, e))
                        continue;
                      const long gi = L3(q.x, q.y, q.z, e);
                      if (kk(gi) != kVofFluid)
                        continue;
                      const double cg = c(gi);
                      if (cg <= pureEps || cg >= 1.0 - pureEps)
                        continue;
                      const double mg[3] = {mx(gi), my(gi), mz(gi)};
                      if (Kokkos::fabs(mg[0]) + Kokkos::fabs(mg[1]) + Kokkos::fabs(mg[2]) <= 0.0)
                        continue;
                      double mt2[3], al2, ca2;
                      const double t2 = th(i);
                      vofWettingPlane(mg, cg, nw, Kokkos::cos(t2), Kokkos::sin(t2), sdf(gi), pivot,
                                      tEps, mt2, al2, ca2, gme);
                      const int ds2[3] = {x - q.x, y - q.y, z - q.z};
                      acc2 += vofWettingFraction(mt2, al2, ds2);
                      ++cnt2;
                    }
                c(i) = cnt2 ? acc2 / cnt2 : cf;
                mk(i) = 1u;
                wb(i) = static_cast<unsigned char>(cnt2 ? kVofWetNeighbour : kVofWetPure);
                return;
              }
              const double mf[3] = {mx(fi), my(fi), mz(fi)};
              if (Kokkos::fabs(mf[0]) + Kokkos::fabs(mf[1]) + Kokkos::fabs(mf[2]) <= 0.0)
                break;  // no usable fluid-only normal -> the neutral fallback below
              double mth[3], alphaTh, cosApp;
              const double t0 = th(i);
              const int br = vofWettingPlane(mf, cf, nw, Kokkos::cos(t0), Kokkos::sin(t0), sdf(fi),
                                             pivot, tEps, mth, alphaTh, cosApp, gme);
              const int ds[3] = {x - fx, y - fy, z - fz};
              c(i) = vofWettingFraction(mth, alphaTh, ds);
              ap(i) = Kokkos::acos(cosApp < -1.0 ? -1.0 : (cosApp > 1.0 ? 1.0 : cosApp));
              mk(i) = 1u;
              wb(i) = static_cast<unsigned char>(br);
              return;
            }
          }
          // Fallback: WO-Q's neutral pass-1 rule, verbatim.
          const long nb[6] = {i - sx, i + sx, i - sy, i + sy, i - sz, i + sz};
          double acc = 0.0;
          int cnt = 0;
          for (int q = 0; q < 6; ++q)
            if (vofFillReadable(fs(nb[q]), 1)) {
              acc += c(nb[q]);
              ++cnt;
            }
          if (cnt == 0)
            return;
          c(i) = acc / cnt;
          mk(i) = 1u;
          wb(i) = static_cast<unsigned char>(kVofWetNeutral);
        });
    Kokkos::fence();
    Kokkos::parallel_for(
        "vof::wy::band_fill_theta_commit", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
        KOKKOS_LAMBDA(long i) {
          if (mk(i)) {
            fs(i) = static_cast<unsigned char>(kVofFillPass0 + 1);
            mk(i) = 0u;
          }
        });
    Kokkos::fence();
  }

  /// Give every ghost cell the owner's result of pass 1: the filled value, or the fact that the
  /// cell was not filled. Unfilled cells carry `kVofBandUnfilled` through the exchange and get
  /// their colour from before the fill back, so passes 2 and 3 see what a single block shows them.
  void shareFirstFillPass(const std::function<void(SField)>& exchangeOwned) {
    SField c = c_, keep = cKeep_;
    UCField fs = fill_, kk = kind_;
    Kokkos::parallel_for(
        "vof::wy::band_fill_mark", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
        KOKKOS_LAMBDA(long i) {
          if (fs(i) == kVofFillNone)
            c(i) = kVofBandUnfilled;
        });
    Kokkos::fence();
    exchangeOwned(c_);
    Kokkos::parallel_for(
        "vof::wy::band_fill_unmark", Kokkos::RangePolicy<SExec>(SExec(), 0, len_),
        KOKKOS_LAMBDA(long i) {
          if (kk(i) != kVofSolid)
            return;
          const bool unfilled = c(i) == kVofBandUnfilled;
          fs(i) = static_cast<unsigned char>(unfilled ? kVofFillNone : kVofFillPass0 + 1);
          if (unfilled)
            c(i) = keep(i);
        });
    Kokkos::fence();
  }

  /// The cut-cell half of `diagnostics()` (zero-cost when no geometry is attached).
  void cutDiagnostics(Diagnostics& dg) const {
    const I3 e = e_, n = n_;
    const int g = g_;
    SField c = c_, ep = eps_;
    UCField kd = kind_;
    using MD = MDRange3<SExec>;
    MD pol(SExec(), {g, g, g}, {g + n.x, g + n.y, g + n.z});
    double vol = 0.0, raw = 0.0, solidC = 0.0;
    long ncut = 0, nsolid = 0;
    Kokkos::parallel_reduce(
        "vof::wy::cut_sums", pol,
        KOKKOS_LAMBDA(int x, int y, int z, double& v, double& r, double& sc) {
          const long i = L3(x, y, z, e);
          if (kd(i) == kVofSolid) {
            sc += c(i);
            return;
          }
          v += vofEpsEff(ep(i), false) * c(i);
          r += ep(i) * c(i);
        },
        vol, raw, solidC);
    Kokkos::parallel_reduce(
        "vof::wy::cut_counts", pol,
        KOKKOS_LAMBDA(int x, int y, int z, long& nc, long& ns) {
          const long i = L3(x, y, z, e);
          if (kd(i) == kVofSolid) {
            ++ns;
            return;
          }
          const double ee = vofEpsEff(ep(i), false);
          if (ee < 1.0)
            ++nc;
        },
        ncut, nsolid);
    double mn = 1e300, mx = -1e300;
    Kokkos::parallel_reduce(
        "vof::wy::cut_minfluid", pol,
        KOKKOS_LAMBDA(int x, int y, int z, double& a) {
          const long i = L3(x, y, z, e);
          if (kd(i) == kVofSolid || ep(i) < 1.0)
            return;
          a = Kokkos::fmin(a, c(i));
        },
        Kokkos::Min<double>(mn));
    Kokkos::parallel_reduce(
        "vof::wy::cut_maxfluid", pol,
        KOKKOS_LAMBDA(int x, int y, int z, double& a) {
          const long i = L3(x, y, z, e);
          if (kd(i) == kVofSolid || ep(i) < 1.0)
            return;
          a = Kokkos::fmax(a, c(i));
        },
        Kokkos::Max<double>(mx));
    Kokkos::fence();
    dg.volume = vol;
    dg.rawVolume = raw;
    dg.solidFillSum = solidC;
    dg.cutCells = ncut;
    dg.solidCells = nsolid;
    dg.minCFluid = mn > 1e299 ? 0.0 : mn;
    dg.maxCFluid = mx < -1e299 ? 0.0 : mx;
    dg.clippedVolume = clippedVolume_;
    dg.clippedSigned = clippedSigned_;
    dg.clampedFaces = clampedFaces_;
  }

 private:
  I3 n_{0, 0, 0}, e_{0, 0, 0};
  int g_ = 3;
  double h_ = 1.0;
  long len_ = 0, listCap_ = 0;
  SField c_, mx_, my_, mz_, alpha_, flux_, uf_, vf_, wf_;
  UCField cc_, outside_;  // outside_: the WO-R out-of-domain mask (empty = the V1 path)
  double bcVol_[6] = {0, 0, 0, 0, 0, 0};
  unsigned char bcOwn_[6] = {0, 0, 0, 0, 0, 0};
  LField list_;
  long mixedCount_ = 0, steps_ = 0;
  double lastCfl_ = 0.0;
  // rung V5a (WO-Q) cut-cell geometry; `hasGeom_` false => every V1 kernel runs unchanged.
  bool hasGeom_ = false;
  SField of_[3], eps_, kindD_;
  UCField kind_, fill_, mark_;
  // rung V5b (WO-S) wetting; `hasWet_` false => pass 1 is WO-Q's neutral rule, byte-identically.
  bool hasWet_ = false;
  SField sdfB_, thetaB_, mfl_[3], appB_;
  SField cKeep_;  // the colour before the contact-angle fill
  UCField wetB_;
  double clippedVolume_ = 0.0, clippedSigned_ = 0.0;
  long clampedFaces_ = 0;
};

}  // namespace peclet::flow::vof

#endif  // PECLET_FLOW_VOF_ADVECT_WY_HPP
