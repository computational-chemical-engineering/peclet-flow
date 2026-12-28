# The volume-averaged (porous) CFD-DEM fluid scheme

How `peclet.flow` solves the gas phase of an unresolved point-particle CFD-DEM (`peclet.coupling`,
`porous=True`). Staggered MAC grid, divided-by-dt convention, constant gas density ρ. Companion:
`variable_density_projection.md` (the same face-consistent coefficient machinery for variable ρ);
consumer: `coupling/README.md`.

## 1. Equations (Model B)

```
∂ε/∂t + ∇·(εu) = 0                                                (volume-averaged continuity)
ρ( ∂u/∂t + u·∇u ) = −∇p + μ∇²u − β(u − u_p) + f                   (gas momentum)
```

*(Since flow `2d1564a`, default: the inertia is the ε-conservative `ερ(∂u/∂t + u·∇u)` with a matched
projection pair — see §6.)*

`ε` is the void fraction deposited from the particles, `u` the **interstitial** gas velocity,
`β` the interphase drag coefficient per unit volume, `u_p` the particle velocity, `f` body forces.
**Model B**: the gas feels the full `−∇p` (no `−ε∇p` split); the particles feel drag + gravity only
(no explicit `−V_p∇p`; for gas–solid density ratios the buoyancy this absorbs is negligible). The
drag closures are the literature Model-A forms converted once, in the coupling kernel:
`β_B = β_A/ε` (per particle: `F /= ε`). Model A vs B differ *only* in this pressure-force split —
both use the full continuity above. (The `porous=False` coupling mode is a separate *dilute
simplification* — `div u = 0`, ε only inside the drag law — not Model B.)

## 2. Discretization

Face means at the staggered face `f` of component `c` (cells `i−s_c, i`): `ε_f = ½(ε_i+ε_{i−s_c})`,
`β_f = ½(β_i+β_{i−s_c})`; `idt ≡ ρ/dt`; cut-cell face openness `open_f`.

**Momentum predictor** (backward Euler, incremental — carries the old pressure gradient):

```
A_{p,f} u*_f + Conv(u*) − μ(∇²u*)_f = idt·u^n_f + β_f u_{p,f} + f_f − (P^n_i − P^n_{i−1})
A_{p,f} = idt + β_f
```

- The drag is **face-averaged on the diagonal** — the same `β_f` as the projection below. This
  three-way consistency (diagonal ↔ operator ↔ correction) makes the incremental predictor cancel a
  pressure perturbation exactly in one step; with any mismatch the pressure loop has gain
  `|1 − (idt+β_f)/A_p^{momentum}|` and a fixed bed diverges whenever `β > ρ/dt`.
- **Cut cells of an immersed solid.** The row of a cut cell is the equation above multiplied by its
  cut-cell scale `D_f` (`rscale`; `θ(1+θ)` next to one flat wall at `θ` cells), the whole right-hand
  side included. The drag carries `D_f` as well, so the row divided by `D_f` has the diagonal
  `idt + β_f` in every cell, a pressure change `δP` moves `u*_f` by `−∂δP/(idt + β_f)` (the viscous
  part aside, as elsewhere), and the `w_f` below holds in cut cells without a factor of its own.
  *Until 2026-12 the drag was added to the diagonal without `D_f`.* It then acted as `β_f/D_f`: five
  times too strong at `θ = 0.17`, up to two times too weak for `θ → 1`. Walls and particles moving
  with one velocity did not carry the gas along, and one step of the pressure loop left the fraction
  `1 − (idt + β_f)/(idt + β_f/D_f)` of a pressure perturbation (between 0 and 1 for `D_f < 1`,
  down to −1 for `D_f → 2`) where it should leave none. Gates: `tests/python/test_drag_cut_cells.py`
  for the weight of the drag (the one-dimensional scheme; walls and particles that move together) and
  `tests/python/test_drag_pressure_loop.py` for the pressure loop (one step leaves less than `1e-9`
  of a disturbance at a sphere and in a square duct; before, 0.06 to 0.42).
  *Fixed walls on a coarse grid do not become more accurate.* The extra force of the old scheme acted
  on one cell, where the velocity is of order `h`; its effect on the flow rate is of second order, and
  it cancelled part of the error of the wall closure. The error of `dp/dx` in the developed flow through
  a porous slit between immersed plates (width `W` of `N` cells, `ε = 0.45`, r.m.s. over three wall
  positions, against the exact Brinkman solution) is now larger:

  | `βW²/μ` | scheme | `N` = 12 | 24 | 36 |
  |---|---|---|---|---|
  | 200 | drag × `D_f` | 1.48 % | 0.41 % | 0.19 % |
  | 200 | before | 0.38 % | 0.19 % | 0.12 % |
  | 5000 | drag × `D_f` | 2.45 % | 1.12 % | 0.62 % |
  | 5000 | before | 1.64 % | 0.46 % | 0.19 % |

  An order or an error of the flow rate between fixed walls is therefore no test of the drag's weight.
- **Convection**: fully-implicit first-order upwind (FOU) in the stencil + explicit
  deferred-correction TVD (Koren) — unconditionally stable at the large coupled dt. Enabled by the
  coupling by default.
- **Viscous**: implicit, Laplacian form `μ∇²u` (constant μ).
- Under domain BCs the solve always uses the assembled stencil (`bcStencilPath()` includes
  `hasDrag_`); ghosts are re-imposed per smoother colour.

- **Velocity multigrid** (an explicit `diagnostics.set_velocity_solver('multigrid')`, periodic boxes;
  AUTO keeps a drag on the red-black sweeps, and so do domain BCs): the coarse operators carry the
  mean of `β` over their children on the diagonal. Without it the coarse correction of a smooth error
  with viscous eigenvalue `ν` was `(idt + β + ν)/(idt + ν)` times too large, and the solve diverged
  for `β ≫ idt + ν`. Gate: `tests/python/test_drag_velocity_solver.py`.

**Projection** (SIMPLE-like coefficient; the pressure unknown is φ with `δp = idt·φ`):

```
∇·(C_f ∂φ) = ∇·(open·ε_f·u*) + ∂ε/∂t          C_f = open_f · ε_f · w_f,   w_f = idt / (idt + β_f)
u^{n+1}_f  = u*_f − w_f ∂_f φ
P^{n+1}    = P^n + idt·φ − μ·r                 (rotational term; r = the porous residual above)
```

`w_f = idt/A_{p,f}` is the SIMPLE `d_e` built from the drag-loaded momentum diagonal: stiff drag →
`w_f → 0` → the pressure barely moves the velocity (the drag holds it) — unconditionally stable for
any β. `ε ≡ 1, β ≡ 0` reduces every factor to 1.0 in floating point: the single-phase solver is
recovered identically. `∂ε/∂t = (ε^{n+1}−ε^n)/dt` from the deposited fields (`sync_porous_prev()`
seeds `ε^n` after the first deposition).

**Boundary-face ε (the distributor contract).** All porous consumers — the RHS divergence, the
Poisson coefficients, and `max_porous_residual` — read the eps field's ghosts through ONE fill
(`fillPorousEpsGhosts`): periodic/halo base, zero-gradient at walls, and **mirror-around-1 at
inflow/outflow faces so the arithmetic face mean is exactly 1** — the boundary is pure gas (below
the distributor plate / in the freeboard), so a prescribed inflow velocity is the **superficial**
gas velocity and the inlet face flux is `open_f·1·u_in` (the Kuipers/MFIX convention). Before this
policy the RHS read the coupling deposit's ghost leakage while the residual read zero-gradient
ghosts: two different constraints, leaving an irreducible residual `(ε_f^{rhs} − ε_f^{resid})·u_in`
pinned at the distributor row and feeding the bed only `ε_f·U` instead of `U` (a bed under-fed by
30–60%, with the target flux flickering with the bottom grains' deposit each step).

## 3. Pressure solver

Geometric multigrid (`CutcellMG`): **red-black Gauss–Seidel** smoother, **rediscretized** coarse
operator; the `ε_f·w_f` coefficients ride the openness rails (per-level ghost fill + boundary
re-imposition + rediscretized coarsening, zero MG-code changes). Driver: **MG-PCG** (default) or the
standalone V-cycle — verified equivalent on drag-loaded beds (porous residual → 1e-11). Chebyshev is
disabled for porous+drag (diverges on the high-`w_f`-contrast operator). The **GraphAMG bottom**
(agglomerated, decomposition-agnostic coarse solve) is the porous+drag default and is domain-BC
aware: the assembled bottom matrix does not wrap across non-periodic faces (the Dirichlet outflow
anchor stays diagonal-only) and the constant-mode projection is applied only when the operator is
singular (no outflow). `diagnostics.set_pressure_graph_amg` propagates to the MG immediately.

## 4. Defaults and knobs

| what | default | knob |
|---|---|---|
| convection (implicit FOU + deferred TVD) | on (set by the coupling) | `CfdDem(advection=…)` |
| incremental-rotational pressure | on | `diagnostics.set_incremental_pressure` |
| pressure driver | MG-PCG | `set_pressure_pcg` / `set_pressure_multigrid` |
| GraphAMG bottom | on for porous+drag | `diagnostics.set_pressure_graph_amg` |
| d(ε)/dt source in the projection | on | `diagnostics.set_porous_deps_dt` |
| pressure under-relaxation | off (ω=1) | `diagnostics.set_pressure_underrelax` |
| void-fraction floor | 0.05, a division guard, not a packing limit (the minimum voidage depends on particle shape; 0.4 under-predicted dense-bed drag ~3×; 0.25 was the default 2026-07-16 – 10-08) | `CfdDem(eps_min=…)` |

## 5. Validation

- **Ergun ΔP, porous path** (`coupling/tests/test_fixed_bed_ergun_porous.py`): uniform fixed bed,
  periodic + body force, Gidaspow closure — (f_drive, U=ε·u_i) lands on the Ergun curve to ~3%
  across the viscous → inertial regimes, no fitted factors.
- **Ergun ΔP, incompressible path** (`../../coupling/tests/test_fixed_bed_ergun.py`): 0.0% (unchanged).
- Synthetic fixed bed (hand-set ε, β): 300 steps, porous residual → 1e-11, ΔP = Σβ_f·w_f·h.
- Real frozen beds (deposited ε, Gidaspow β up to ~10³ at the packing floor): steady, square and
  cylindrical vessels, CUDA + OpenMP.
- Moving fluidized bed (`coupling/examples/fluidized_bed.py`): fluidizes, finite, 200+ steps, both
  backends. Single-phase regression suite: byte-identical.

## 6. Known limitations / roadmap

- ~~Inertia is `ρ∂u/∂t + ρu·∇u`, not `ρε(…)`~~ — **LANDED** in flow `2d1564a` (2026-07-13,
  "eps-conservative porous momentum + projection pair"): the `ρε_f` convection/time weight
  (consistent volume-averaged inertia, `ρ_eff = ερ` through the variable-density machinery) with the
  projection pair re-derived for it (coefficients in the commit message and the
  `set_porous_conservative` docstring), plus the advective-form compensation `−u·(∇·u)`. Default ON;
  `diagnostics.set_porous_conservative(False)` ablates it. Porous gas MUST use it (energy-consistent
  CFD-DEM: without it the MFIX-Exa HCS particle variance rose ~×30).
- Viscous stress is `μ∇²u`; the volume-averaged form `∇·[εμ(∇u+∇uᵀ)]` (ε and the transpose inside)
  is planned; the normal part slots into the existing `FaceProps` variable-coefficient band.
- The particle side of the drag is explicit (`u_p` frozen over the DEM sub-steps). For very stiff
  drag with *moving* particles (`m_p/β < Δt`) a per-substep implicit particle-drag update
  (PEA-style) is the planned upgrade; the fluid side is already implicit.
