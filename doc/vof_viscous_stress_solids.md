# Full viscous stress and the sharp VoF interface stress next to immersed cut-cell solids (staggered) — design note

Architect, first pass, 2026-12-12. Brief: `bubble_column_perf/organize/briefs/BRIEF_ARCH_SOLIDS.md` (Desk card
vof-solids-start = A). Code base: flow branch `sharpvisc-solids` at 18ee83d (= main 0f0e2bd + organize O0–O3,
numerics bit-identical). Companion notes, which this one extends and does not repeat: `doc/full_viscous_stress.md`
(FVS; §4.1, §5.1–§5.4, §13, Amendment A4) and `doc/vof_sharp_viscous_stress.md` (SVS; §5, §6, §7, §9, §11, §12).
Why a new note and not amendment blocks: the design couples the two operators through one lemma (§4.3), and both
notes already carry long amendment histories; one place keeps the composite readable. WO-D adds one-line pointers
to both notes when the work lands.

---

## 0. Summary

- **(a) Full stress next to solids: the near-wall excess rule.** On a regular row that has lost at least one
  transpose element to the regular-node rule (an *incomplete* row), every included element is taken relative to
  the row's own viscosity, Ẽ = (β_e − μ*)·d_e with μ* = ½(μ(i−s_c) + μ(i)). Complete rows are unchanged, bit for
  bit. The defect of Amendment A4, O(μγ/h) force in the first regular layer, becomes O(Δμ_loc·γ/h): exactly 0
  for locally uniform μ, O(h²) in velocity for smooth μ, first order only where a sharp μ jump meets the wall.
  No new data, no new communication.
- **(b) Sharp next to solids: a static clearance.** A cell is *eligible* for the sharp operator iff every cell
  within Chebyshev distance R_s = 2 of it is *clean* (a full fluid cell whose six face nodes are regular). The
  sharp band classifier maps non-eligible cells to `kSvNone`. Everything else in the sharp operator is
  unchanged. Lemma (§4.3): with R_s = 2, no row that receives a sharp sample is non-regular or incomplete, and
  no fit reads a non-regular node. The composite is therefore the landed sharp operator on the eligible region
  plus the (a)-repaired averaged full stress elsewhere, with no interaction terms. Fallback is per cell and is
  counted in the census (`solid_excluded`).
- **(c) Contact lines: no contact-line-specific viscous stress.** A contact line always lies inside the
  clearance strip, so it gets the averaged full stress of (a). Its physics stays with the existing wetting
  models (static/dynamic angle, Cox–Voinov, explicit slip). The gate is "sharp-with-solids no worse than
  averaged-with-solids". Sharp inside cut cells (WO-W2) is parked with a trigger.
- **AUTO.** Two isolated flips, each after its gates: full stress with static solids (WO-A2); sharp with static
  solids (WO-B2). Without solids nothing changes (bitwise).

---

## 1. Problem and scope

**In scope.** Static SDF solids with the cut-cell IBM on the staggered `Solver`:
- (a) the explicit transpose term T_c = Σ_a ∂_a(μ ∂_c u_a) (FVS §4–§5) for any variable μ (VoF LinearMix(C), a
  user μ field, any closure) next to immersed solids;
- (b) the sharp VoF interface stress (SVS §5: PLIC face fractions, kinked least-squares fit, T-terms, midsection
  term, the WO-5b cell split) when an immersed solid is present;
- (c) the scope decision for interfaces that touch an immersed solid (contact lines).

**Out of scope** (not designed here): the collocated grid; porous (ε-weighted) momentum; moving solids (§9 states
what they would need); phase change with solids; block VoF with solids (rung W12); the along-mode order (SVS §6.8
D, Q26); contact-line physics models themselves; the 'averaged' composite instability at high contrast (SVS Q23);
domain-wall contact (SVS G-SV1W, landed and unchanged here).

---

## 2. Constraints and invariants

- **Conventions.** As FVS §5.1 and SVS §2: index-space velocities v_a = `old_[a]` (uⁿ), β_c the component-c face
  viscosity (`VarFaceProps::beta`, or `SharpFaceProps::beta` in the explicit role), w_c the metric weight of the
  component axis, x-fastest strides s_a, rows over the inner cells [g, e−g)³. Force sign: RHS of ρDu/Dt.
- **Bitwise, without solids.** The `kSolid = false` instantiation of `addFullStressRhs`, `sharpClassify`, the
  fit and the census are unchanged when no solid exists. Gate: `.codehealth` tiers `state_hash`, `sharp_vof`,
  `vof_hash` bitwise identical after every WO.
- **Bitwise, with solids.** Explicit `set_viscous_stress("laplacian")` (any interface mode) is bitwise
  unchanged. Explicit `"full"` with solids changes on incomplete rows only (the repair). AUTO with solids changes
  only at the flips (WO-A2, WO-B2).
- **Parallel.** Every new datum is static per geometry build. No new per-step communication, no reduction.
  Pointwise kernels with fixed summation order: np-bitwise wherever the solids path already is.
- **Suite rules.** Device-resident production path (host only as an oracle); forces stay in the implicit
  predictor's RHS (T is, as today); no environment variable changes a result; no new public setter at all, so
  no cell-unit API. The clearance R_s is an internal discretization constant (like the fit's 3×3×3 block).
- **Register.** Nothing settled is reversed. Kept: conservative MAC transpose explicit on uⁿ, never the product
  form, never on the Picard iterate (FVS); sharp = staggered AUTO default; 'averaged' reproduces pre-sharp
  numbers. Closed by this note: the register's "OPEN: the cut-cell repair of the transpose flux".

---

## 3. (a) The transpose term next to an immersed solid

### 3.1 A-priori diagnosis

For row (c, i) write its six elements E_e = β_e·d_e (normal: e = n±; shear: e = (±a1), (±a2); d_e the velocity
difference of FVS §5.1) and the signed sum T_c(i) = w_c Σ_e ±E_e. For **any** constant μ*:

    T_c(i) = w_c Σ_e ±(β_e − μ*)·d_e  +  μ*·w_c Σ_e ±d_e .                                        (1)

On a complete row, w_c Σ_e ±d_e is the MAC gradient of the MAC divergence, δ_c D(v), over cells i−s_c and i. On a
complete row both cells are fully fluid (all their face nodes are regular), so D is the projection's divergence
and δ_c D(uⁿ) is at the projection tolerance. This is the discrete form of ∇·(μ∇uᵀ) = ∇μ·∇uᵀ + μ∇(∇·u), whose
second term vanishes for solenoidal u.

The regular-node rule (FVS §5.4) zeroes the elements that touch a non-regular node. On an incomplete row the
second term of (1) becomes the **truncated** sum μ*·w_c Σ_incl ±d_e. This no longer approximates a divergence: it
is the missing flux across the staircase face, O(μγ/h) for a near-wall shear rate γ. That is a force layer of one
cell, i.e. an O(μγ) traction, and an O(γh) velocity error, independent of how much μ varies. This is exactly A4:
K_full/K_lap − 1 = −4.743e-2 and max|u_full − u_lap|/U = 4.110e-2 at ε = 1e-9 and at ε = 1e-6.

### 3.2 Decision: the near-wall excess rule

On an incomplete row only, drop the second term of (1) and keep the first, over the included elements:

    T̃_c(i) = w_c Σ_{e included} ±(β_e − μ*_c(i))·d_e ,   μ*_c(i) = ½(μ(i−s_c) + μ(i)) .          (2)

Consequences, all a priori:
- **Locally uniform μ** (the row's ten stencil cells equal): β_e = μ* exactly (½(m+m) = m and the 4-cell edge
  mean of equal values is exact), so T̃ = 0.0 bitwise. That matches the continuum, which is zero for any boundary
  condition. This is the A4 configuration: the defect goes away.
- **Smooth μ.** |β_e − μ*| = O(h|∇μ|), so the error from the excluded elements is an O(|∇μ|γ) force in one cell
  layer, an O(h²) velocity error. The old rule gave O(h).
- **A sharp μ jump crossing the first regular layer** (a contact line, or a film under 2 cells): O(Δμγ/h) in
  that layer, first order, confined to O(h) of the contact line, where the continuum solution is singular anyway
  (§5).
- **Wall-parallel film of the row's phase.** When the excluded (wall-side) elements share the row's phase,
  β_excl = μ* and (2) is exact even though the included elements cross the interface. Porous-media wetting
  films are this configuration.
- **Conservation.** Complete rows keep exact telescoping among themselves. An incomplete row loses telescoping
  by μ*·w_c Σ_incl ±d_e, which is the spurious dipole that (2) removes. For uniform μ the net transpose force is
  ≈ 0 both ways (to the projection tolerance), as the continuum requires at a no-slip wall.
- **Stability.** For locally uniform μ the explicit term on incomplete rows is now 0 rather than the old
  energy-bounded remainder, so it cannot destabilize. For variable μ the FVS §6 proof does not cover (2), since a
  per-row reference is not symmetric. G-A3 and G-B5 are the arbiters.

### 3.3 Rejected

- **Wall-aware completion** (evaluate the excluded elements on IBM ghost values). For uniform μ this gives
  μ·δ_c D(v_ext), and D(v_ext) at a near-wall cell is not the projection's openness-weighted divergence. That
  leaves an O(μγ/h) residue, the same defect class. It also needs cross-component ghost closures (u_a extrapolated
  along c) that the overlay does not have.
- **Global excess (FVS R2, μ_ref = μ_min).** The defect then scales with μ_local − μ_min, not with the local
  variation: at water/air (ratio 55) it is the whole A4 defect in the liquid.
- **Per-element phase reference** (μ̃(e) constant per phase, telescoping kept). The dropped part
  Σ δ_a(μ̃ δ_c v_a) is the product form R1 at every interface, an O(1) surface-force error away from any wall.
- **Skip incomplete rows (T = 0 there).** Same orders as (2), and simpler by one accessor. It discards the
  included elements' share of the jump force, so a wall-parallel film (the production configuration) loses its
  exactness. Rejected for that reason only.
- **μ* = the mean β of the excluded elements.** This is exact in a larger set of configurations, but those β
  read cells next to cut and solid nodes, whose μ is μ(C = 0) by the V5a convention or band-fill data. μ* must
  read only the row's own two cells.
- **Include cut rows in the transpose** (reg = not masked). For smooth μ the change is second order (§3.2: the
  missing ∇μ·∇uᵀ in one layer is an O(h²) velocity error), and it would change the mask semantics and the
  cut-row scaling path. Deferred as Q-S7.

### 3.4 Exact specification (`src/full_stress.hpp`, `kSolid = true` instantiation only)

```
row (c,i), skipLoC and rc(i) tests unchanged
flags:  fP = rc(i+sc);  fM = rc(i−sc);
        f1p = rc(i+s1)&&ra1(i+s1)&&ra1(i+s1−sc);   f1m = rc(i−s1)&&ra1(i)&&ra1(i−sc);   (same for a2)
diffs:  dP = vc(i+sc)−vc(i);  dM = vc(i)−vc(i−sc);  d1p = va1(i+s1)−va1(i+s1−sc);  d1m = va1(i)−va1(i−sc);  (a2 alike)
betas:  bP = fp.beta(i,i+sc);  bM = fp.beta(i−sc,i);  b1p = fp.beta(i,i+s1);  b1m = fp.beta(i,i−s1);  (a2 alike)
if all six flags:                         // complete row: today's arithmetic, operand for operand
    nP = bP*dP; nM = bM*dM; p1 = b1p*d1p; m1 = b1m*d1m; p2 = b2p*d2p; m2 = b2m*d2m
else:                                     // incomplete row: eq. (2)
    ms = fp.muRef(i)
    nP = fP ? (bP−ms)*dP : 0.0;  …  (each of the six alike)
t = wc*(((nP − nM) + (p1 − m1)) + (p2 − m2));   bb(i) += rs(i)*t
```

- New FaceProps accessor `muRef(long i)`:
  - `VarFaceProps`: `haveMu ? 0.5*(mu(i − msc) + mu(i)) : muC`.
  - `SharpFaceProps`: `base.muRef(i)`, never the explicit role's zeroed cell link.
  - Harmonic is refused with full stress (unchanged), so the arithmetic form is the only one needed.
- The complete branch must use the same `fp.beta` calls and the same subtractions as today, so complete rows
  stay bitwise (G-A0(ii)).
- The sharp path calls `addFullStressRhs<vof::SharpFaceProps, true>` with the regular masks when a solid exists.
  Today it always passes `false`; that is the one-line change in `addFullStressRhsComp`.

---

## 4. (b) The sharp interface stress next to an immersed solid

### 4.1 What the sharp operator reads, around an interfacial cell K (from SVS §5, §7)

| piece | reads | reach from K (cells, Chebyshev) |
|---|---|---|
| fit of K | colour, planes, band class, velocities on the faces of the 5×5×5 block | 2 |
| edge sample E (β̄, T-terms) | planes and τ̂ of E's interfacial cells; rows on E's four nodes | 1 |
| cell sample (2μ split, midsection, normal T-term) | C_K, τ̂_K, D̂_K; rows u_c(K), u_c(K+s_c) | 0 (rows' stencils: 1) |
| MYC normal of an owner plane | colour 3×3×3 around the owner | owner + 1 |

### 4.2 Decision: a static clearance of R_s = 2 cells

```
clean(q)  :=  Cs(q) == 1.0   ∧   ∀c ∈ {0,1,2}:  reg_c(q) ∧ reg_c(q + s_c)
elig(q)   :=  ∀p with |p − q|_∞ ≤ R_s and p in the physical domain (SharpGeom::inDomain):  clean(p)
R_s       =   kSvSolidClearance = 2   (constexpr in src/vof/sharp_viscous.hpp)
```

- Cs is the V5a cell fluid fraction (`vofCs_`, solver block). `Cs < 1` is exactly what WY treats as a cut cell.
- reg_c is the existing full-stress regular-node mask (`fsReg_`, FVS §5.4): not masked, not cut.
- Cells beyond a non-periodic domain face are skipped: domain walls keep their landed treatment (SVS F7,
  G-SV1W).
- **`sharpClassify`:** right after the existing `inDomain` test, `if (g.hasElig && !g.elig(i)) { cls(i) =
  kSvNone; return; }`. Every consumer of the class (owner sets, τ̂ mean, the β̄ and split of `SharpFaceProps`,
  the T-term and midsection worklist, the fit schedule) then treats the cell as not in the band, which is the
  existing, conservative "non-band" operator: today's β, today's split, no correction.
- **Fit, the one new rule.** In `fitItem`'s shear branch, at the no-owner path (where `edgePhase` is called
  today): when `hasElig`, if the edge's in-domain cells are not all pure (`!vofIsInterface`) **and** of one phase,
  return 0 (drop the link). `edgePhase`'s precondition ("its in-domain cells are pure and of one phase") holds by
  construction without masking; masking can break it next to the strip, and dropping the link restores it.
  Apply the same guard at every other call site of `edgePhase`. Rank loss falls back to τ̂ = 0, the existing,
  counted fallback.
- **Census.** A new key `solid_excluded`: owned, in-domain cells with Cs > 0, `vofIsInterface(C, eps)` and
  elig = 0, summed like the existing keys.
- **No solid** ⇒ `hasElig = false`. Every branch above is the existing code, bitwise.

### 4.3 Lemma (disjointness), the load-bearing step

With R_s = 2:
- (i) every row that receives a sharp-modified sample is regular and complete;
- (ii) every velocity node read by the fit of an eligible cell is regular;
- (iii) every owner plane used anywhere belongs to an eligible cell, whose MYC stencil is clean.

*Proof sketch (distance bookkeeping).*
- A row u_c(k) has cells {k−s_c, k}. Its six elements touch only face nodes of cells within distance 1 of those
  two cells (FVS §5.2).
- (i), edges: an edge sample's rows are its four nodes, and their cells are the edge's four cells. These lie
  within 1 of an eligible owner K, so the rows' element stencils reach cells within 2 of K. All of those are
  clean, so every node touched is regular and the row is complete.
- (i), cell samples at K: the rows' cells are within 1 of K. The same argument applies.
- (ii): the fit reaches faces of cells within 2 of K, all clean.
- (iii): owners are cells with cls ≠ kSvNone, i.e. eligible, so their 3×3×3 is clean.

Conversely, an incomplete row has a non-clean cell within 1 of its cells, so every cell it touches is within 2 of a
non-clean cell and is not eligible. The (a) excess (§3) therefore only ever multiplies base β. ∎

G-B0 is the brute-force check of this lemma. The `derivation-checker` should confirm it before WO-B1 builds on it.

### 4.4 Accuracy consequences

- **Interfaces at more than ~3h from every solid surface:** the landed sharp operator, bit for bit in its
  arithmetic. The landed orders are the expectation (shear 1.9–2.0, drop κ 1e2: 2.14).
- **Interface cells inside the strip:** averaged, locally first order. Sharp and averaged samples are each
  conservative per face, so the seam along the interface is conservative.
- **Coverage cost:** about 1 cut layer + 2 cells along every solid surface. In a pore of 16 cells, roughly 40 %
  of a meniscus that spans the pore stays sharp. Gate G-B3 reports the fraction.

### 4.5 Rejected

- **Sharp inside cut cells** (PLIC relative to the fluid part of a cut cell, wall-truncated fits with no-slip
  point data, face fractions of partially blocked faces, the 2μ split on cut rows). Every piece is new.
  - The 2μ split on a cut row brings the A4 mechanism back: the implicit normal part with no shear transpose
    parts.
  - The C of a cut cell is fluid-relative (Σ eps_eff·C is conserved), while `plicAlpha` positions planes on full
    cubes.
  - At a contact line the continuum solution is singular, so second order is not a deliverable of any viscous
    operator (SVS §6.3).
  - Parked as WO-W2 with the trigger in Q-S6.
- **R_s = 1 with per-link dropping in the fit.** The fit then truncates at cut and masked nodes, which is
  untested for rank and accuracy. Incomplete rows would also meet band-edge β̄ and the explicit role's zeroed
  cell link, so (2) would have to know the implicit split. More rules for about one extra cell of coverage.
- **Masking only the fits** (sharp β̄ right up to the cut layer). This breaks lemma (i): incomplete rows would
  carry sharp coefficients, and the excess reference μ* would not be defined for them.

---

## 5. (c) Contact lines: decision and default

**Decision.** No contact-line-specific viscous stress in this package.
- By construction (§4.2) a contact line on an immersed solid lies in the clearance strip. It gets the averaged
  full stress with the (a) excess rule.
- The contact-line physics stays where the suite already models it:
  - the static, field and dynamic (Cox–Voinov) angle through the band fill and the curvature;
  - the explicit slip length λ in the cut-cell closure (WO-V6b);
  - the WY cut-cell fluxes (V5a).
- Reasons:
  - The continuum stress at a moving contact line is singular (or a corner flow when it is held), so no viscous
    operator is consistent there.
  - At low Ca the wedge dissipation that matters is the one Cox–Voinov integrates into the angle.
  - A resolved-stress refinement would only redistribute an O(h) neighbourhood that the slip model already
    regularizes.
- Domain-wall contact (SVS G-SV1W, F7 wall-lying edges) is unchanged.

**Default:** this rule, with gate G-B4: sharp-with-solids is no worse than averaged-with-solids on the existing
immersed-plate capillary rise and on the dynamic case.

**Trigger for revisiting:** a G-B4 miss, or a user request for near-wall film accuracy below 3 cells. Either
opens WO-W2 with a design pass first.

---

## 6. AUTO, API, notices

- **WO-A2.** In `resolveViscousStressAuto`, remove the `hasSolid_` clause. AUTO then falls back to laplacian only
  for collocated, harmonic, porous or moving geometry.
  *WO-R3 (orchestrator DECISION, 2026-12-17): staircase solids (`cutcell_pressure=False`) are excluded — only the
  cut-cell path was gated — so AUTO stays laplacian there and an explicit `'full'` keeps main's drop rule, bitwise.*
- **WO-B2.** In `resolveSharpViscous`, remove the `hasSolid_` clause. An explicit `'sharp'` with solids is then
  allowed.
- Update the docstrings and notice texts, SVS §9 ("Solids: …") and FVS §5.6.
- No new setter or getter. The census dict gains `solid_excluded` (check `docs/NAMING.md` for the key's
  spelling).
- If WO-B2 is blocked by a G-B miss, WO-A2 lands with one extra AUTO clause, "VoF active and a solid present ⇒
  laplacian" (today's behaviour for that combination). AUTO then changes only for single-phase variable-μ solids
  runs (Q-S4).

---

## 7. MPI, halo, device

- **(a)** uses only data the solids path already exchanges: μ ghosts with edges (`fillMuGhosts`), `fsReg_`
  ghosts with edges, and uⁿ ghosts with edges (`fillVelGhostsTo(…, faceEdges = true)`). Nothing new.
- **(b) `buildSharpSolidEligibility()`.** Runs once per geometry build: `svEligDirty_` is set where `regDirty_`
  is set (`flow_ibm_geometry.hpp:44`). It is called from `sharpViscousGeometry()` before `sharpClassify` when
  `hasSolid_ && svEligDirty_`.
  1. If `regDirty_`, call `buildFullStressRegMasks()` first (idempotent; ordering is not assumed).
  2. Allocate a transient double carrier `tmp` (as `buildFullStressRegMasks` does). Set tmp(q) = clean(q) on
     owned cells, then `fillPropGhosts(tmp, /*edges=*/true)`. GridHalo `Full` fills edges and corners; the
     cells beyond a non-periodic domain face are never read.
  3. Set tmp2(q) = elig(q) on owned cells: a 5×5×5 AND over in-domain cells. G = 2 makes the depth-2 ghosts
     valid. Then call `fillPropGhosts(tmp2, true)`.
  4. Pack to `vof::SvByte svElig_` (1 B/cell, persistent) and free the carriers.
  - Bind it with `g.elig = svElig_; g.hasElig = hasSolid_;` in `sharpViscousGeometry`.
- Two halo exchanges per geometry build and none per step. `sharpClassify` runs over the whole solver block,
  and every cell of it has a valid `svElig_`, identical across ranks (from the exchange).
- `vofCs_` must exist when VoF and a solid coexist (V5a builds it). Default if it does not: throw an internal
  error naming the invariant. Do not guess a substitute.
- **Device.** Every kernel is `MDRange3`/`ccFor3`, pointwise, fixed order. The fit is unchanged apart from one
  extra predicate on no-owner edges.

---

## 8. Cost

- **(a).** Only incomplete rows (one layer along every solid surface) take the second branch: six subtractions
  and a recomputed sum. μ(i), μ(i−s_c) are already in cache from the normal β. Expected < 1 % of the transpose
  kernel, and the kernel is unchanged elsewhere.
- **(b), per step.** One byte read per cell in the classifier. Fewer fits, since excluded cells are not fitted.
  At most four colour reads per no-owner edge in a fit block, and only on the solid path.
- **(b), per geometry build.** Two exchanges of one double field, plus a 125-point AND over the owned cells.
- **Memory.** +1 B/cell persistent, and a transient 8–16 B/cell during the build.
- **Gate G-B7:** sharp-with-solids / averaged-with-solids ≤ 1.15. The landed figures without solids are 1.07
  on GPU and 1.11 on host.

---

## 9. Moving solids: what they would need (not designed)

- `fsReg_` and `svElig_` per step, i.e. three to four extra exchanges and O(n) kernels per step.
- Regularity taken as the intersection of the masks at tⁿ and tⁿ⁺¹, since uⁿ does not exist on a freshly
  uncovered node.
- The excess rule (2) stays exact for rigid wall motion, because D(Ω×x + U) = 0.
- The wall velocity enters only through the overlay, as today.
- `requireFullStressScope` keeps refusing moving geometry until that is designed and gated.

---

## 10. Work orders (dependency order)

Each work order is its own commit. Stage named paths only and never push. Run long jobs with `jobrun --expect`,
estimating the time from a timed sample. Logs go to `bubble_column_perf/validation/highratio/solids/` (the default
unless the standing rules name another place).

| WO | class | size | files | content | acceptance |
|---|---|---|---|---|---|
| **A0** | design-implementer | ~300 lines of Python | `tests/study/full_stress_solids.py` | Harness for G-A1, G-A2, G-A3 (spheres from `full_stress_large_dt.py`; the oblique channel of G-A2). Run it on the **unchanged** code. Record the hashes for G-A4/G-B8: solids + 'laplacian'; solids + VoF + 'averaged' + 'laplacian'. Dump T on the 10× sphere array (3 steps) for G-A0(ii). | A4 reproduces to 3 digits (−4.743e-2, 4.110e-2). The G-A2 sensitivity check passes: e_full,old(128) ≥ 3·e_lap(128). Otherwise STOP: the harness cannot see the defect. |
| **A1** | design-implementer | ~40 lines C++ + tests | `src/full_stress.hpp`, `src/face_props.hpp`, `src/vof/sharp_viscous.hpp` (`SharpFaceProps::muRef`), `src/flow_ibm_closures.hpp` (`<SharpFaceProps, true>` with solids), `tests/` (G-A0) | §3.4 | G-A0, G-A1, G-A2, G-A3, G-A4 |
| **A2** | spec-implementer | ~20 lines + docs | `src/flow_ibm_closures.hpp` (`resolveViscousStressAuto`), FVS pointer amendment A5, CHANGELOG | §6 flip, isolated commit | G-A4 rerun. AUTO + sphere array gives the same digits as explicit 'full'. |
| **B1** | design-implementer | ~150 lines C++ + ~200 lines test | `src/vof/sharp_viscous.hpp` (constant, `SharpGeom::elig`, classifier line, `fitItem` guard, census key), `src/flow_ibm_closures.hpp` (`buildSharpSolidEligibility`, binding), `src/flow_ibm.hpp` (members, flag), `src/flow_ibm_geometry.hpp` (dirty flag), Python census binding, `tests/kokkos/test_sharp_viscous.cpp` (G-B0) | §4.2, §7 | G-B0, G-B8; census key present |
| **B2** | spec-implementer | ~20 lines + docs | `resolveSharpViscous`, SVS §9 pointer, CHANGELOG | §6 flip, isolated commit | G-B1 to G-B7 all judged PASS beforehand |
| **G** | design-implementer | ~500 lines of Python + runs | `tests/study/sharp_viscous_solids.py` | G-B1 to G-B7 harness and runs, one JSON line per row | numbers per §11 written to the log |
| **D** | spec-implementer | docs | FVS + SVS pointers; flow `CLAUDE.md` (the "Variable μ" and "SHARP by default" paragraphs drop "free of immersed solids" / "no solid"); `docs/decisions/flow.md` + `docs/DECISIONS.md` index (§12) | register entries | register entries and the CLAUDE.md lines land with A2 and B2 |

The order is A0 → A1 → (G-A) → A2 → B1 → G → B2 → D. B1 needs A1 (`muRef`, the kSolid sharp instantiation). If
G-B is blocked, A2 lands with the §6 VoF clause (Q-S4).

---

## 11. Verification gates (numbers fixed before any run)

All runs are on host, with OMP ≤ 4 unless a gate says otherwise. "Steady" means a march to a step change
≤ 1e-12·max|u|; the VoF gates use the G-SV1P steady procedure (SVS §6.6) and frozen colour. Rows that hit a solver
cap are reported, never silently dropped.

**G-A0 — operator (unit, host).**
- (i) Uniform μ next to a solid. μ = μ0 everywhere except one cell ≥ 6 cells from the solid at μ0(1 + 1e-3)
  (so the global skip is off). On the sphere array and on an oblique plane wall, every incomplete row outside
  that cell's stencil has T̃ = 0.0 exactly: count of nonzero rows = 0.
- (ii) Complete rows bitwise equal to the WO-A0 dump (10× μ(x) sphere array).
- (iii) `kSolid = false` bitwise: `full_stress_operator{,_np2,_np4}` and `state_hash`.

**G-A1 — Amendment A4 as a gate** (spheres of `full_stress_large_dt.py`, N = 32, dt = 20, μ = μ0(1 + ε cos 2πx/N)).
- ε = 1e-9: max|u_full − u_lap|/U ≤ 1e-6 and |K_full/K_lap − 1| ≤ 1e-6 (A4: 4.110e-2, 4.743e-2).
- Linear in Δμ: the ratio of max|u_full − u_lap|/U at ε = 1e-3 to that at ε = 1e-4 lies in [8, 12.5].
  The velocity metric is used here, not K: for this array the first-order K change vanishes by symmetry, since
  the base flow has period N/2 in x and cos 2πx/N is orthogonal to it.
- ε = 0: difference exactly 0 (the uniform skip, unchanged).

**G-A2 — oblique channel, analytic, single phase.**
- Geometry: periodic N × N × 4 box. Solid slabs with normal n = (1, 2, 0)/√5 and period P = N/√5 cells (periodic
  in the box); slab thickness 0.3P, fluid gap H = 0.7P.
- μ(n′) = μ0(1 + 0.5 sin(πn′/H)), with n′ the distance from the lower wall. The solid needs no μ, but give μ the
  smooth extension.
- Body force G along t = (2, −1, 0)/√5. ρ uniform, advection off.
- Analytic: u(n′) = ∫₀^{n′} (A − G s)/μ(s) ds with A from u(H) = 0, by quadrature to 1e-13.
- N ∈ {32, 64, 128}; e = max over fluid nodes of |u − u_ex|/max u_ex.
- PASS: LS order of e_full ≥ (order of e_lap) − 0.2, and e_full(128) ≤ 1.5·e_lap(128). For layered flow the
  continuum transpose vanishes, so full must not be worse than laplacian.
- Recorded (WO-A0): the old rule's e_full and order. The expected order is ≈ 1.

**G-A3 — large dt with solids.**
- G3(iii) (10× μ(x), sphere array): K(dt = 20) = K(dt = 100) to 1e-6, and steps full/laplacian ≤ 2.
- The same set-up at D = μ dt/(ρh²) = 1e4 for 2000 steps: FVS A3 no-growth (d_n ≤ 2 d_0 for all n,
  d_2000 ≤ 1e-8 d_0).
- Report K_full/K_lap − 1 before and after (physics only, no threshold).

**G-A4 — bitwise and parallel.**
- Without solids: `.codehealth` `state_hash`, `sharp_vof`, `vof_hash` all bitwise.
- With solids: the 'laplacian' hashes of WO-A0 bitwise.
- T bitwise at np 1/2/4 on the sphere array, 3 steps (`--bind-to none`).

**G-B0 — lemma §4.3, brute force (unit, `tests/kokkos/test_sharp_viscous.cpp`).**
- Battery: solids are oblique plane walls with normals (1, 2, 0), (1, 1, 1) and (2, 1, 1), one sphere, and two
  spheres 1.5 cells apart. Interfaces are planes at 0°, 22.5° and 45° crossing the wall, and wall-parallel planes
  at offsets of 1 to 6 cells.
- Count three kinds of violation:
  - a row with any element whose `SharpFaceProps` β (either role) differs from the base β, or a row on the T-term
    or midsection worklist, that is non-regular or incomplete;
  - a node read by an eligible cell's fit that is non-regular;
  - a fit that calls `edgePhase` on an edge whose cells are not uniformly pure.
- PASS: all three counts = 0. Without solids, `cls` is bitwise equal to the pre-change classifier on the SVS
  test fields.

**G-B1 — oblique two-layer Poiseuille, analytic.**
- Geometry: G-A2's slabs. Phase A on n′ < d, phase B above, d = H/2. μ_A/μ_B ∈ {1e-2, 1e2}, ρ uniform, σ = 0,
  frozen colour.
- Analytic: piecewise quadratic, with [u] = 0 and [μu′] = 0 at d.
- N ∈ {48, 96, 192}, which puts the interface ≥ 7 cells from each wall at N = 48.
- PASS:
  - sharp L∞ LS order ≥ 1.7;
  - e_sharp(192) ≤ 0.5·e_averaged(192);
  - census `solid_excluded` = 0 at all N;
  - fit fallbacks = 0.
- Film variant (reported, judged as "no worse"): d = 2.5 cells at N = 96, so the interface sits in the strip.
  Require e_sharp ≤ 1.05·e_averaged.

**G-B2 — drop near a solid, κ convergence** (SVS G-SV2 set-up, §6.7: ρ uniform, σ = 0, Boussinesq, frozen colour,
U_d the C-weighted drop mean).
- Geometry: periodic box N = 6R. A solid sphere of radius R; the drop's centre is 2.75R from it along
  (1, 2, 0)/√5, i.e. a gap of 0.75R. Gravity along z, so the drop moves past the solid.
- κ = μ_d/μ_c ∈ {1e-2, 1e2}; d/h ∈ {12, 16, 24}.
- PASS:
  - self-convergence order of U_d (G-SV2 procedure) ≥ 1.7 for sharp (the landed value without solids is 2.14);
  - the sharp Richardson error at d/h 24 ≤ 0.5 × the averaged one;
  - `solid_excluded` = 0 at all three resolutions. If not, set the gap to R, rerun, and record the change.

**G-B3 — porous media, two-phase, stated reference.**
- Geometry: simple-cubic sphere array (one sphere of radius 0.3N per periodic box; the throat is 0.4N).
- A frozen liquid slug on x ∈ [0.25N, 0.75N): both interface planes cut the sphere, so there are contact lines.
- μ_liquid/μ_gas = 55, body force along y (co-current, parallel to the interfaces), σ = 0, N ∈ {32, 48, 64}.
- Mobility M = ⟨u_y⟩ μ_gas/G over the box.
- Reference M_ext: Richardson extrapolation of the sharp sequence, with the order solved from the three
  non-uniformly spaced N.
- PASS:
  - observed sharp order in [1.0, 3.0] (otherwise NOT JUDGED, add N = 96);
  - |M_avg(64) − M_ext| ≥ |M_sharp(64) − M_ext|;
  - the averaged sequence's own extrapolation within 1 % of M_ext (both consistent);
  - fit fallbacks among eligible cells ≤ 0.1 %. `solid_excluded` is reported as a fraction.
- Control: at ratio 1 (sharp inert), M equals the validated Zick–Homsy-path value of the solids solver at the
  same N, bitwise to the 'laplacian' run.
- Dynamic smoke (reported): σ > 0, contact angle 60°, Ca = μ_l U/σ ≈ 1e-3, 2000 steps at N = 32, AUTO vs
  'averaged'.
  - No blow-up; the V5a mass floor holds.
  - Slug velocity agrees within 5 % at the last step.
  - Log D_hi = μ_hi dt/(ρ_hi h²) of the run.

**G-B4 — contact line (c).**
- `tests/study/vof_wetting_dynamic.py jurin` (immersed capsule plates) under AUTO (sharp with solids, after B1)
  vs explicit 'averaged':
  - the level difference agrees within 1 % between the two;
  - the existing jurin gate still passes;
  - equilibrium parasitic max|u| ≤ 1.5 × averaged's.
- `spread` likewise if its wall is an immersed solid: the fitted Cox–Voinov slope within 5 % of averaged's.

**G-B5 — stability.**
- Geometry: the G-SV9(b) configuration (N = 16, plane n(22.5°, 22.5°), SVS §11), plus an immersed slab of normal
  (1, 2, 0)/√5 occupying 30 % of the box. The interface crosses the slab (contact lines); repeat with a
  wall-parallel layer at offset 4 cells.
- (μ, ρ) ratio pairs (1e-3, 1e-4) and (1e3, 1e4); D_hi ∈ {0.3, 3, 100}; 2000 steps; A3 no-growth.
- Modes: 'sharp', 'averaged' + 'full', 'averaged' + 'laplacian'.
- PASS: sharp shows no growth in every row where 'averaged' + 'full' shows none.
- If sharp grows where 'averaged' + 'full' does not: STOP and return to the architect.
- If 'averaged' + 'full' grows where 'laplacian' does not: this is SVS Q23. Report it to the coordinator, and it
  decides Q-S4. It is not a miss of this package.

**G-B6 — parallel.**
- G-B3 at N = 32, 20 steps, np 1/2/4 (`--bind-to none`): every census key is equal.
- The state hash is bitwise across np if the solids + 'averaged' path is bitwise there. Otherwise require
  max|u_np − u_1|/U ≤ 1.1 × that path's discrepancy (the FVS G4 rule).

**G-B7 — cost** (TRS2; median of 50 steps after 10 warm-up steps; G-B3 at N = 64; same build).
- sharp-with-solids / averaged-with-solids (both full) ≤ 1.15 on host (OMP 8, bound pool) and ≤ 1.15 on GPU.
  GPU is NOT JUDGED if no CUDA build of the branch exists.
- full-with-solids / laplacian-with-solids (averaged) ≤ 1.10.
- Persistent memory delta ≤ 1 B/cell.

**G-B8 — bitwise regressions after B1:** the G-A4 set, plus the solids + VoF + 'averaged' + 'laplacian' hash of
WO-A0.

---

## 12. Register-entry drafts (for `docs/decisions/flow.md`, indexed in `docs/DECISIONS.md`; land with A2 and B2)

### Full stress next to immersed solids: the near-wall excess rule on incomplete rows (closes FVS Amendment A4)
- area: flow. source: `doc/vof_viscous_stress_solids.md` §3; `src/full_stress.hpp`; gates G-A0 to G-A4.
- decided: 2026-12-12 (architect design); the AUTO flip after the gates (WO-A2).
- Decision: on a regular row that lost a transpose element to the regular-node rule, every included element is
  taken as (β_e − μ*)d_e with μ* = ½(μ(i−s_c) + μ(i)). Complete rows are unchanged. The result is zero for
  locally uniform μ, O(h²) for smooth μ, and first order only where a μ jump meets the wall.
- Rejected:
  - wall-aware ghost completion (μδ_cD(v_ext) ≠ the projection's divergence: the same O(μγ/h) residue);
  - global excess μ_ref = μ_min (the defect scales with μ − μ_min);
  - per-phase element reference (product-form R1 error at every interface);
  - skipping incomplete rows (same order, but loses wall-parallel films);
  - excluded-element μ* (reads solid-cell μ).
- AUTO = full with static solids after G-A passes.

### Sharp VoF viscous stress with immersed solids: a static clearance of 2 cells, per-cell fallback to averaged
- area: flow. source: §4; gates G-B0 to G-B8.
- Decision: a cell is eligible iff every cell within Chebyshev distance 2 is a full fluid cell with regular face
  nodes. Non-eligible cells are not in the band, i.e. they get the averaged operator. Fits never touch a
  non-regular node, and no-owner fit edges that are not uniformly pure are dropped. Census key
  `solid_excluded`.
- Rejected:
  - sharp inside cut cells (WO-W2, parked);
  - a clearance of 1 with per-link dropping;
  - masking only the fits.
- AUTO = sharp with static solids after G-B passes.

### Contact lines on immersed solids: no contact-line-specific viscous stress
- Decision: contact lines lie in the clearance strip and get the averaged full stress. Their physics stays with
  the angle, Cox–Voinov and slip models.
- Rejected: a contact-line-aware sharp stress. The continuum is singular, so no viscous operator is consistent
  there.
- Revisit on a G-B4 miss or a user request for sub-3-cell film accuracy.

---

## 13. Risks and open questions (each with a default)

| # | question | needs | default |
|---|---|---|---|
| Q-S1 | R_s = 2 vs 3: are owner planes at the strip edge accurate enough? | **fact**: G-B2 and G-B3 with `kSvSolidClearance = 3` in a study build (not committed) | 2. Move to 3 only if G-B2's order or G-B3's sharp-vs-averaged comparison improves by > 20 % at 3. |
| Q-S2 | μ* = node viscosity vs an alternative | **fact**: G-B1 film variant, G-A2 | Node viscosity (§3.2). Revisit only on a G-B1 film miss. |
| Q-S3 | Weak averaged instability (SVS Q23) inside the strip at high contrast and large D | **fact**: G-B5 | Proceed. Apply the STOP rule of G-B5; Q23 stays the coordinator's separate package. Production at low Ca runs capillary-limited dt, where D ≪ 0.1 is expected (water/air at h = 10–100 µm: D ≈ 1e-4). A viscous oil (1 Pa·s) at h = 100 µm reaches D ≈ 0.2: log D_hi in G-B3's smoke run. |
| Q-S4 | AUTO flips change every solids run's default numbers | **user preference** (pre-authorized by the brief: "until your repair passes its gates") | Flip A2 and B2, each as its own commit and register entry, in the same umbrella bump. If B is blocked, A2 lands with the VoF clause of §6. |
| Q-S5 | Explicit `"full"` with solids changes numbers (the repair) | **user preference** (communication) | Accept. Add a CHANGELOG line: "full stress with immersed solids: near-wall defect repaired; results move by O(γh)". |
| Q-S6 | A 3-cell averaged strip along every wall in narrow pores | **user preference** (scope) | Accept for v1. WO-W2 (sharp in cut cells) is parked; triggers: G-B1 film variant or G-B4 shows sharp worse than averaged, or the user asks for wall-film accuracy below 3 cells. |
| Q-S7 | Cut rows still receive no transpose term | **fact**: G-A2 order | Keep (a second-order difference for smooth μ). Revisit if G-A2's full order is below laplacian's − 0.2. |
| Q-S8 | The body force is the discrete reaction (`hydro_force_torque_reaction()`); the excess breaks exact telescoping on incomplete rows | **fact**: G-A1 set-up, the reaction full vs laplacian at ε = 1e-9 (must agree to 1e-6 relative) and at the 10× μ(x) of G-A3 (reported) | Accept if the 1e-6 agreement holds. Otherwise STOP: the reaction sums the explicit RHS, and the design returns to the architect. |
| Q-S9 | A regular node whose face is clipped by a solid sliver (openness < 1), where complete-row D ≠ the projection's D | **fact**: in WO-B1, count regular nodes with openness < 1 on the G-B battery and the production geometries | Ignore while the count is 0. Otherwise mark them non-regular (one line in `buildFullStressRegMasks`, its own commit). |
| Q-S10 | `vofCs_` missing while VoF and a solid coexist | **fact** (V5a invariant) | Throw; no substitute predicate. Reachable from `set_solid(sdf, cutcell_pressure=False)` + VoF (WO-R), so the message names that cause. |
| Q-S11 | GPU cost of the classifier byte and of the fit guard | **fact**: G-B7 on TRS2 | Expected within 1.15. If missed, profile before changing anything. |
| Q-S12 | Is the G-B3 frozen-colour Stokes case enough as the porous reference? | **user preference** (what counts as validation for the target) | Yes for this package. The dynamic low-Ca smoke is reported; a published porous two-phase benchmark belongs to the paper programme, not here. |

## Amendment S1 (coordinator, 2026-12-12): derivation-checker verdict folded in
Independent check (bubble_column_perf/organize/checks/VERDICT_SOLIDS.md, scripts in checks/solids/): both load-bearing claims
CONFIRMED UNDER ADDED ASSUMPTIONS. Three sources now agree for each (this note, the checker's own derivation from the code,
a brute-force falsifier). Binding additions:
1. **Lemma §4.3 holds for R_s = 2, which is also the smallest Chebyshev radius that works** (single-defect sweep, periodic,
   all-interfacial block: R_s = 2 → 0/0/0 violations; R_s = 1 → 12/144/90). Conditions, now invariants of WO-B1:
   halo depth G ≥ 2 with edge AND corner exchange (§7); every block ≥ 2 cells thick in each axis; at non-periodic domain faces
   the fsReg_ ghosts are the Neumann copy of the in-domain layer (with raw ghost defects the model gives 9 violations).
   WO-B1 asserts the first two at setup and keeps the third (a comment at the ghost fill naming this lemma).
2. **G-B0 is extended:** add the 4-configuration single-defect sweep (one non-regular node / one Cs < 1 cell, including a
   non-regular node between two Cs = 1 cells) to tests/kokkos/test_sharp_viscous.cpp. Pass: 0 violations at R_s = 2 AND a
   non-zero count at R_s = 1 (sensitivity). Count kind 1 by band membership (cls ≠ None on the edge cells or the cell link),
   not by "β differs from base".
3. **Excess rule §3.2:** the exactness for uniform μ is algebraic (equal doubles average exactly), not the transpose-flux
   identity; it holds on any incomplete row. Condition: cut cells next to regular nodes carry the fluid's μ (V5a
   fluid-relative C); WO-A1 asserts it in debug builds. The force error on incomplete rows is O(1) in h (0.69–0.73 at
   N = 16…128, vs 7.7 → 66 for the old rule); velocity O(h²) remains an estimate decided by G-A2.
4. **Q-S8 sharpened:** the rule adds a net body force O(h|∇μ|/μ) (layered μ: 9.8e-3 → 1.6e-3 μ0γ per wall area, first order;
   uniform μ ~1e-17). The ε = 1e-9 reaction test is O(ε) and blind to it. New pass number in G-A3: on the 10× μ(x) sphere array,
   the relative difference of the reaction force full vs laplacian at N = 32 and N = 64 must fall by a factor ≥ 1.8 (first
   order) and be ≤ 2 % at N = 64. Miss → STOP back to the architect (the STOP rule of Q-S8 applies to this test too).
Not checked by the checker (stay with the gates): the WO-A1/B1 C++, the cut-list criterion against Cs, fsReg_ on domain-wall
nodes, whether `redistribute` rebuilds svElig_, MPI numerically, G-A2/G-B1/G-B2.

## Amendment S2 (coordinator, 2026-12-13): WO-A0 findings — G-A2 sensitivity, G-A0(ii), Q-S8 measure, G-A3 D = 1e4

WO-A0 (harness `tests/study/full_stress_solids.py`, 0acf43a; numbers in `organize/LOG.md`) found four premises of
§10–§11 and S1.4 false at 18ee83d. The gates below replace the named ones. Everything else stands.

1. **G-A2 cannot see the defect against the analytic solution.** The staircase channel makes 'laplacian' itself
   first order (e_lap 4.66e-2, 2.38e-2, 1.20e-2 at N = 32/64/128), and the old rule gives e_full,old(128)/e_lap(128)
   = 1.00 (1.03 on active nodes). The A0 sensitivity bar (≥ 3) was a false premise. The shared discretization
   error cancels in the difference, and for layered flow the continuum transpose vanishes, so
   **e_diff(N) = max over fluid nodes |u_full − u_lap| / max u_ex is a pure artifact of the rule**.
   Old rule (coordinator falsifier, same harness): e_diff = 1.944e-2 (N = 32), 1.137e-2 (N = 64); fall 1.71×.
   - G-A2 keeps its no-harm bars (order and e_full(128) ≤ 1.5·e_lap(128)).
   - **Added:** e_diff falls by ≥ 1.8× from N = 32 to N = 64, e_diff(64) ≤ 2 %, and e_diff ≤ e_diff,old at each N.
   - The discriminating gate for the A4 defect itself is G-A1 (old 4.110e-2 against the bar 1e-6). G-A2 is the
     accuracy guard on a non-trivial geometry, not the detector.
2. **S1.4 / Q-S8 pass number re-based.** The reaction is not measurable: `hydro_force_torque_reaction()` is empty on
   a `set_solid` geometry, and `hydroReactionChecks` refuses variable properties (`src/flow_ibm_hydro.hpp:167`).
   The spurious net body force of the rule is exactly what e_diff measures on the layered channel, since both
   forms carry the same continuum force there. **The S1.4 bars move to e_diff of item 1:** fall ≥ 1.8× from
   N = 32 to N = 64 and ≤ 2 % at N = 64. The old rule gives 1.71× and 1.14 %, so it fails the fall bar. Miss →
   STOP back to the architect, as before.
3. **G-A0(ii) moves into WO-A1.** T is added into `C[c].b` and no diagnostic exposes it, so Python cannot dump it.
   WO-A1 writes the C++ T evaluator test first, builds it on 0acf43a, and records T on the 10× μ(x) sphere array
   (3 steps from the WO-A0 dump's initial state). It then implements §3.4 and checks that complete rows are
   bitwise equal to that record. The WO-A0 state dump (517010674fd1…) stays as the input.
4. **G-A3 D = 1e4 bar re-based.** From rest, 2000 steps do not converge: the old rule gives d_2000/d_0 =
   1.39e-7 for laplacian and 1.37e-7 for full, against the bar 1e-8, which no form can pass. The no-growth bar
   d_n ≤ 2 d_0 for all n stays. **d_2000 ≤ 1e-8 d_0 is replaced by d_2000(full) ≤ 2·d_2000(laplacian)**, from the
   same start.

WO-A0 is accepted with these amendments: item 1 of its acceptance passed, item 2 is superseded by S2.1, and item 3
is met (hashes and dump bitwise over 3 runs).

## Amendment S3 (coordinator, 2026-12-13): G-B open points ruled before any sharp run

WO-G (harness `tests/study/sharp_viscous_solids.py`, 7a46fcf; smoke numbers in `organize/LOG.md`) found one false
premise and six readings that §11 leaves open. The rulings below are binding; everything else in §11 stands.

1. **G-B1 order bar re-based (false premise).** S2.1 showed the staircase channel is wall-limited first order for
   every form ('laplacian' 0.98), so "sharp L∞ order ≥ 1.7" cannot be met by any form. Re-based before any sharp
   run: **order(sharp) ≥ order(laplacian, ratio 1, same channel) − 0.2.** The discriminating bar stays
   e_sharp(192) ≤ 0.5·e_averaged(192) (smoke: averaged 0.36 at N = 48 against 0.039 at ratio 1, so the interface
   error dominates 'averaged'). Also reported: e_sharp − e_ratio1 per N (the interface part). The census, fallback
   and film-variant bars are unchanged.
2. **G-B2 reading confirmed.** Drop centre at the G-SV2 vertex L/2; solid centre 2.75R away along −(1,2,0)/√5;
   force zero-mean over the whole box (G-SV2 literal; the same set-up for both modes). Each mode's Richardson error
   is taken against **its own** 3-level fit (the gate bar); the error against sharp's U_∞ is reported only.
3. **G-B3 control bar.** The point is "sharp is inert at ratio 1": **M(sharp, ratio 1) bitwise equal to
   M(averaged, ratio 1).** Against 'laplacian' without VoF (a different projection path): relative difference
   ≤ 1e-12 (smoke at N = 16: 2.1e-22 absolute, round-off).
4. **G-B3 dynamic smoke (reported only).** G as in the static case; U_ref = mean u_y of the frozen N = 32 run;
   σ = μ_l·U_ref/1e-3 (Ca = 1e-3); static contact angle 60° through the existing wetting API (no dynamic
   contact-line model); dt from the driver's usual capillary + CFL rule as in `tests/study/vof_wetting_dynamic.py`;
   D_hi logged.
5. **G-B5 geometry.** The slab is G-A2's periodic slab construction (normal (1,2,0)/√5, period P = N/√5 cells along
   n, solid thickness 0.3P) overlaid on the G-SV9(b) box as it is (its boundaries kept; the slab SDF is clipped by
   them). "Wall-parallel layer at offset 4 cells": the G-SV9(b) plane interface is replaced by a plane parallel to
   the slab surface, 4 cells from it inside the fluid gap, with phase A between the solid and the plane.
6. **G-B4 spread.** μ is uniform, so 'auto' ≡ 'averaged' by construction: the spread row is **NOT APPLICABLE
   (inert)** and is not run. Jurin as written.

## Amendment S4 (orchestrator, 2026-12-14): G-B5 at N = 32, G-B4 scope, GPU rows in host sequences

Binding rulings of the WO-G2 brief; everything else in §11 and S3 stands.

1. **S4.1 G-B5 at N=32.** At N=16 the slab gap (0.7P = 5.0 cells) lies wholly inside the 2-cell clearance:
   band_cells = 0 in every sharp row, so sharp ≡ averaged and the gate tests nothing. The N=16 rows stay as
   reported ("formally PASS, non-discriminating"). The judged G-B5 is the same construction (S3 item 5 + the WO-G
   layer reading) at N=32 (gap 10 cells): same pairs, D_hi, modes, 2000 steps, same bars and STOP rule.
   Precondition: band_cells > 0 in every sharp row, else NOT JUDGED (report, do not change the geometry).
2. **S4.2 G-B4.** The flat-start θ30 Jurin run (vwd `g3_static(theta=30, steps=1200, flat_start=True)`) is not
   part of the gate judged for B2: it fails identically in both modes (−86.96 % AUTO, −86.98 % averaged), and
   averaged ≡ main (G-B8), so the failure predates this package. G-B4 = the two equilibrium-start rows + the
   AUTO-vs-averaged level difference ≤ 1 % on all three runs: PASS. The flat-start failure is an open item outside
   this package (orchestrator records it).
3. **S4.3 Platform.** A GPU row may join a host Richardson sequence only if the GPU rerun of that sequence's
   coarsest level agrees with the stored host row: |ΔM|/|M| (G-B3) or |ΔU_d|/|U_d| (G-B2) ≤ 1e-6 and status ok.
   Otherwise the whole sequence runs on one platform.
4. **S4.4 G-B3 mobility units.** The harness works in cell units (h = 1, box L = N), so the raw row value
   M_cell = ⟨u_y⟩ μ_gas/G grows as N² at fixed geometry, and a Richardson fit on it has no solution. The gate's M
   is the mobility of the unit box (h = 1/N): **M = M_cell/N²**. Measured (sharp): 1.04838e-2 (N 32),
   1.07730e-2 (48), 1.08356e-2 (64): apparent order 3.32, outside [1, 3], so by the bar **N = 96 is added**
   and the fit uses N ∈ {48, 64, 96}. The verdict script applies the normalization to the stored rows; the
   harness's cmd_gb3 gets the same fix after the battery (no edit while gate jobs import it).
5. **S4.5 Step cap of the steady solves.** gsv1.gmres_steady stops at GM_CAP = 3000 steps. At G-B3 N = 96 and for the
   G-B2 κ = 1e-2 rows (and G-B3 N = 48 averaged) it bound before the certificate (inc 1.4e-12 to 2.4e-11 against tol
   1e-12): such a row is NOT CONVERGED and is not judged. Those rows were rerun with cap 12000; the cap is a stop test only,
   so any row that converges below 3000 steps is bitwise unchanged. All judged G-B2/G-B3 rows are certified ('ok').

## Amendment S5 (orchestrator, 2026-12-17): G-B7 judged on the solid-path overhead (USER, Desk vof-gb7-gate, A)

Decided by the user on the Decision Desk (card vof-gb7-gate, option A, signed 2026-12-17T20:21Z, verified). Binding;
everything else in §11 stands.

1. **The original bar missed, and stays recorded as a miss.** On GPU (RTX 5080, build c74a407, run 12-14 06:15)
   sharp-with-solids / averaged-with-solids = **1.59 against ≤ 1.15: MISS** (min-based 1.46; a repeat at 1.33 ran beside
   a foreign GPU job and is not judged). full/laplacian with solids 1.012 ≤ 1.10 PASS; memory 1 B/cell PASS.
2. **False premise.** The 1.15 bar rested on G-SV7's 1.07 (P1 rising bubble, band ≈ 0.4 % of cells). G-B3 at N = 64 has
   4.85 % band cells and x-normal planes; the excess is in the landed sharp viscous stress (sharpFit, the two whole-grid
   SharpFaceProps kernels, addSharpViscousRhs), not in the solids work (organize/reports/REPORT_WO_P_GB7.md, nsys
   kernel sums).
3. **G-B7 as amended:** solid-path overhead = (sharp/averaged with solids) / (sharp/averaged, same colour field, no
   solid) ≤ 1.05. GPU: 1.509 / 1.500 = **1.006, PASS** (kernel-time sums, 20 steps after 10 warm-up). Host: the same
   ratio from a quiet TRS2 run (OMP 8, median of 50 steps after 10 warm-up), both configurations in one job; the
   original host ratio ≤ 1.15 is reported beside it.
4. **Performance package R1/R2** for the sharp viscous stress is opened separately (not a condition for B2):
   R1 split of the SharpFaceProps kernels (bulk faces on the averaged path, band cells from a compacted list; bitwise
   gate), R2 occupancy of sharpFit / addSharpViscousRhs (needs GPU profiling counters, an admin setting on TRS2).

## Amendment S6 (orchestrator, 2026-12-22): G-B7 host protocol, like for like (USER, Desk vof-gb7-host, A)

Decided by the user on the Decision Desk (card vof-gb7-host, option A, signed 2026-12-22T10:48Z, verified). It replaces the
host protocol of S5.3; the quantity, the bar and the GPU result of S5.3 stand. Written before the judged run.

1. **The host run under S5.3 missed, and stays recorded as a miss**: overhead **1.45 against ≤ 1.05** (quiet run
   2026-12-19 02:15Z, OMP 8, build d6e4277; sharp/averaged with solids 1.39, averaged/laplacian 1.006).
2. **Two faults of that protocol.** (a) Run order: the configuration that runs first in the process is slower per momentum
   sweep (sharp with solids 572 µs run first, 475 µs run last; averaged 474 µs); why is not identified. (b) Unequal work in
   the control: without a solid, sharp stops at 418 sweeps per step (median), averaged runs to its cap of 600. Reversing the
   order alone still gives 1.25.
3. **Protocol.** One process, OMP 8, quiet TRS2 run. Velocity residual tolerance 0, so that every configuration does 600
   sweeps per step. One discarded warm-up configuration, then sharp/averaged with solids and sharp/averaged without, forward
   and then reversed; 40 steps each, median wall time of steps 10–39, the two passes averaged per configuration.
4. **Criterion:** (sharp/averaged with solids) / (sharp/averaged without solid) **≤ 1.05**. Above it nothing lands.
5. Reported beside it, not gated: sharp/averaged with solids, and the extra time per step of sharp outside the momentum
   sweeps with and without solids. The ratio falls below 1 when that extra time is equal, because the averaged step with
   solids is the longer one; the extra times are the direct reading. The protocol was chosen after the miss; a run on a shared
   host gave 0.93 before this amendment (evidence, not the gate).
