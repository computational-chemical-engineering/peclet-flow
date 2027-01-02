# Two-phase flow with geometric VoF in `peclet.flow` — user guide

What the volume-of-fluid (VoF) stack offers, how to switch each part on, its defaults and units, and
which parts compose. The *why* of every scheme is in the design notes linked per section; this guide
repeats no numerics from them. Every setter below is on `peclet.flow.Solver` unless it is written as
`s.diagnostics.<name>` (the inspection, ablation and tuning tier). All inputs and outputs are in the
caller's own consistent units (`Solver(cells, extent=...)` for a physical box); the exceptions are
named where they occur.

The color function is `C`, the volume fraction of the phase you call 1. Nothing in the solver
assumes which phase that is: the density and viscosity closures say it.

## 1. The color field: PLIC + Weymouth–Yue advection

```python
s = peclet.flow.Solver((nx, ny, nz), extent=(Lx, Ly, Lz))
s.set_rho(rho_1); s.set_mu(mu_1)
s.set_pressure_geometry(np.full((nx, ny, nz), 1.0, order="F"))   # all-fluid; or set_solid(...)
s.enable_vof()
s.set_vof(C0)                                    # Fortran-order (nx, ny, nz), values in [0, 1]
```

- `enable_vof()` registers `C` as an ordinary cell field (`get_vof`, `get_field("C")`, closure input),
  and turns on two things: the exact level-0 pressure operator
  (`s.diagnostics.set_pressure_exact_residual`, ON) and the wisp guard `s.diagnostics.set_vof_wisp_eps`
  at 1e-8 (`enable_phase_change` sets it back to 0).
- The interface is a PLIC plane per cell (MYC normals); `C` is advected by Weymouth–Yue split
  geometric sweeps, exactly conservative on a discretely divergence-free face field, at the end of
  `step()` with the just-projected face velocity (at its head under `enable_vof_momentum`).
- Step limits, over the cells at the interface; `step()` raises if a step would exceed one:
  - the Courant number of a single face, capped at `set_vof_cfl_limit` (default **0.25**);
  - the axis sum S = Σ_axes max(|a_lo|, |a_hi|) of the face Courant numbers of a cell, limited to
    **1/2**. This one is fixed, and raising `set_vof_cfl_limit` does not lift it.

  S ≤ 1/2 keeps 0 ≤ C ≤ 1 after every sweep, in 2-D and 3-D (proof in `src/vof/advect_wy.hpp`). With
  equal faces it means 1/4 per face in 2-D and 1/6 in 3-D, so in 3-D the face cap alone does not
  guarantee it. Not proved: in 3-D, a pure cell just outside the interface cells with S > 1 (no case
  known with PLIC fluxes); cut cells; the shifted momentum volumes; phase change. A residual
  divergence ε (times dt) can add up to |ε|/2 per step.
- `vof_step_limits()` reports `cfl_dt` (face), `cfl_sum_dt` (axis sum) and `capillary_dt` for the
  current state, with `binding`, `courant` and `courant_sum`. It needs no time step (the two Courant
  numbers are `None` until one was given), so a driver can pick its first dt from it.
- `step_adaptive(cfl_target=0.4, capillary_cfl=0.4, dt_max=inf)` re-picks dt from these limits at
  every call and returns the dt used (dimensionless targets, dt in the caller's time units); the
  axis-sum limit enters as `0.95 * cfl_sum_dt`, which binds only above the default targets.
- Design record: `doc/history/vof_workorders.md` (rungs V1–V2a), `doc/anisotropic_vof.md`
  (stretched cells).

## 2. Variable density and viscosity

```python
s.set_property_model("rho", "linear", "C", [rho_0, rho_1 - rho_0])   # rho(C) = rho_0 + (rho_1 - rho_0) C
s.set_property_model("mu",  "linear", "C", [mu_0,  mu_1 - mu_0])
s.set_pressure_pcg(True, 500, 1e-10)   # select the pressure driver AFTER the rho closure
```

A `rho` closure selects Chebyshev as the pressure driver; name the driver you want after it. Units:
density and viscosity in the caller's units. The viscous term at variable μ is the full deviatoric
stress by default (`set_viscous_stress("auto")`, design `doc/full_viscous_stress.md`).

## 3. Momentum-consistent transport

`enable_vof_momentum(rho_c0, rho_c1)` advects ρu on the half-shifted control volumes with the color
field's own geometric fluxes (needed above a density ratio of about 100). `rho_c0` / `rho_c1` are the
densities at C = 0 / C = 1 and must match the `rho` closure (a mismatch or a swapped pair raises).
The transported face velocity is `s.diagnostics.set_vof_momentum_scheme(...)`, default
**`'muscl_phase'`** (`'upwind'` is the former, first-order default). It needs a `rho` closure on `C`
(or `set_density_mode('variable')`), the staggered grid, and no porous continuity. Momentum
advection itself is ON by default (`set_advection`); under VoF momentum the VoF fluxes own it.
Design: `doc/vof_momentum_second_order.md`; rung record `doc/history/vof_workorders_v2.md` (V2b).

## 4. Surface tension and curvature

`set_surface_tension(sigma)` (force per length; default 0 = off) turns on the balanced-force
continuum surface force at the faces with height-function curvature (PLIC-volumetric paraboloid
fallback). `step()` enforces the capillary limit `capillary_dt()` times `set_capillary_cfl`
(default **1.0**). `compute_vof_curvature()` evaluates κ on demand. The fallback fit is bounded at
|κ| ≤ 16/Δ_min: beside a sub-cell gas remnant it is arbitrary (up to 1.4e6 per cell was measured after
a break-up). The bound is off when `s.diagnostics.set_vof_interface_eps(0)` removes the wisp guard. The face form is the only
production mode (`s.diagnostics.set_csf_mode('face')`, default; `'cell'` is a rejected ablation).
Design record: `doc/history/vof_workorders_v34.md` (rungs V3, V4); collocated form
`doc/collocated_varrho_forces.md`.

## 5. Immersed solids (cut cells)

With `set_solid(sdf, cutcell_pressure=True)` the color is transported through the solid: geometric
fluxes weighted by the face openness, the update in fluid-volume units (`Σ ε C` conserved). The
staircase operator (`cutcell_pressure=False`) has no openness and is not supported. Nor is
`diagnostics.set_ghost_projection(True)`: beside a solid in a moving fluid `step()` raises. VoF momentum
runs its cut-cell flux path there. Design record: `doc/history/vof_workorders_v5.md` (V5a).

## 6. Wetting: static and dynamic contact angle, wall slip

- `set_contact_angle(theta)` (degrees; default: no call = neutral 90° band fill) and
  `set_contact_angle_field(theta)` (per cell). Needs a wetting wall: an immersed SDF solid or an
  impermeable domain face.
- `set_contact_angle_dynamic(True, theta_e, slip_length_cells, mu_liquid, sigma)`: the Cox–Voinov
  apparent angle at the cell scale with an explicit slip length λ (`slip_length_cells` = λ/Δ in (0, 1),
  a ratio to the cell size); `set_contact_angle_hysteresis(theta_a, theta_r)` (degrees). Default off.
  Both act only on an immersed solid: with a `'wall'` or `'slip'` domain face and VoF on, the setter or the next
  `step()`, `advect_vof()`, `compute_vof_curvature()` or `contact_angle_diagnostics()` raises `ValueError`.
- `set_wall_slip_length(lambda_cells)`: the Navier slip of the cut-cell wall closure, in the caller's
  length units despite the name; default **0** = the no-slip closure, bit for bit. One λ is shared
  with the dynamic angle (last call wins). Needs `set_solid(..., cutcell_pressure=True)`.
- State λ with every dynamic-wetting result. Ablations: `s.diagnostics.set_contact_angle_pivot`
  (default `'volume'`), `set_contact_angle_smoothing` (ON), `set_contact_angle_clamp` (1°, 179°).
- **Accuracy of the static angle.** The drop settles at an angle that differs from the one set, in degrees:

  | set | 30 | 60 | 90 | 120 | 150 |
  |---|---|---|---|---|---|
  | flat wall (cut-cell solid), density ratio 1 | +0.7 | 0.0 | -1.2 | -3.1 | -3.8 |
  | flat wall, density ratio 100 | 0.0 | -1.2 | -1.5 | -3.5 | -7.0 |
  | sphere of radius 12 cells, density ratio 1 | | +4.5 | -2.7 | -6.4 | |

  Flat wall: 24 cells per drop diameter; sphere: a drop with the volume of a sphere of radius 8 cells. Staggered grid, 500 to 600 steps
  from the set angle, one resolution only, so no order of convergence. Not measured: the collocated grid, domain walls, the dynamic angle.
- Design record: `doc/history/vof_workorders_v5.md` (V5b), `doc/history/vof_workorders_v6.md` (WO-V6, WO-V6b).

## 7. Open boundaries

On a face that is already `set_domain_bc(face, "inflow", velocity)`, `set_vof_inflow(face, value)`
sets the color of the entering fluid (a flux statement: a fractional value is the liquid fraction
of the incoming flux); `set_vof_inflow_profile(face, profile)` gives it per boundary cell
(with MPI the array is this rank's part of the face, and a rank away from the face may pass anything or call
`set_vof_inflow` instead, but every rank makes the call). On an
`"outflow"` face, `set_vof_backflow(face, value=0.0)` is the color that re-enters where the flow
reverses (inletOutlet); where fluid leaves, the color is zero-gradient. The variable-density outflow
correction `s.diagnostics.set_outflow_rho_correction` defaults to True. Ledgers: `vof_bc_volumes()`,
`vof_bc_volumes_total()`. Design record: `doc/history/vof_workorders_v5.md` (V-BC, WO-R2).

## 8. Per-bubble blocks (multiple markers)

`enable_vof_blocks(seeds)` carries each bubble on its own VoF block, so touching bubbles never
coalesce numerically; `C` is then the union max over markers. Seeds are `(cx, cy, cz, radius)` in
**cell units, global indices** (not converted by a physical domain); `enable_vof_blocks_from_field
(boxes)` and `enable_vof_blocks_from_colors(boxes, colors)` seed from a field or a checkpoint
(`vof_block_color(id)`). `enable_vof_block_csf()` forms the surface tension per marker (staggered
only); with it, debris removal is ON (`s.diagnostics.set_vof_block_debris`) and the phantom-aware
capillary limit is ON while markers overlap. Masters: `set_vof_block_assign('round-robin' | 'lpt' |
'orb', every=0)`, default round robin. Census: `s.diagnostics.vof_block_stats()`. Design:
`doc/vof_overlap_design.md`. A contact angle has no effect with blocks: on a `'wall'` or `'slip'` domain face it
raises `ValueError`; without an angle such a face is allowed.

## 9. Phase change

```python
s.add_scalar("T", alpha, "koren", 60)                         # temperature, diffusivity alpha
s.enable_phase_change(rho_gas, rho_liquid, h_lv)              # densities, latent heat (energy/mass)
s.set_phase_change_thermal(True, "T", t_sat, k_gas, k_liquid, r_int)
s.set_phase_change_energy(True, rho_cp_gas, rho_cp_liquid)    # consistent rho c_p T transport
```

The interfacial mass flux comes from the one-sided temperature gradients; with
`set_phase_change_energy` the temperature rides the color field's own fluxes. Defaults (diagnostics
tier): plane-anchored interfacial Dirichlet ON, quadratic one-sided fit ON, interfacial area
`'plic'`. Read-outs: `s.diagnostics.phase_change_diagnostics()`, `phase_change_budget()` (with
`set_phase_change_budget(True)`). `mdot` and `pc_source` are raw-registry fields in internal units
(convert with `s.unit_scales`). Design record: `doc/history/vof_workorders_v6.md` (Part II, WO-P01, WO-P23, WO-P3c).

## 10. Viscous stress at the interface

`set_vof_viscous_interface('auto' | 'sharp' | 'averaged')`, default **`'auto'`** = the sharp
interface stress on the staggered `Solver` with VoF, μ = LinearMix(C) varying and the full stress,
and no porous momentum, moving scene or phase change (static immersed solids on the cut-cell pressure operator: full stress with the near-wall excess rule, sharp with a 2-cell clearance, `doc/vof_viscous_stress_solids.md`; a staircase solid, `cutcell_pressure=False`, keeps AUTO = laplacian); elsewhere `'auto'` is `'averaged'` (with
a one-time notice). Census: `s.diagnostics.vof_viscous_interface_census()`. Design:
`doc/vof_sharp_viscous_stress.md`.

## 11. Collocated grid

`peclet.flow.SolverColocated` runs the color field all-fluid, with variable density and surface
tension through the mass-adjoint ABC face pair (design `doc/collocated_varrho_forces.md`). The
staggered `Solver` is the reference; the collocated path is rated at density ratio ~10 with motion.

## 12. Composability

Rows: what you switch on. Columns: what it is combined with. **yes** cites the ctest that exercises
the combination (`*_np{1,2,4}` = the MPI ctests at those rank counts); **refused** quotes the error
the source raises; **auto→averaged** is a documented fallback; **accepted, untested** means the
combination runs (probed one step) but no ctest exercises it — treat it as unvalidated. GPU = the same
Kokkos ctest on the CUDA build. "—" = not applicable.

| feature | staggered | collocated | cut-cell solid | blocks | phase change | MPI | GPU |
|---|---|---|---|---|---|---|---|
| color advection (`enable_vof`) | yes: `vof_advect`, `vof_plic` | yes: `vof_collocated` | yes: `vof_cutcell` | yes: `vof_blocks` | yes: `vof_phase_change` | yes: `vof_advect_mpi_np*`, `vof_cutcell_mpi_np*` | yes: `vof_advect` (CUDA) |
| VoF momentum (`enable_vof_momentum`) | yes: `vof_momentum`, `vof_momentum_slab` | refused [R1] | yes (cut-cell flux path): `vof_cutcell` | refused [R2], either order | refused [R3], either order: `vof_phase_change` | yes: `vof_momentum_mpi_np*` | yes: `vof_momentum` (CUDA) |
| surface tension (`set_surface_tension`) | yes: `vof_surface_tension`, `vof_curvature` | yes: `vof_collocated` | yes: `vof_cutcell`, `vof_wetting` | yes, per marker (`enable_vof_block_csf`): `vof_blocks`, `vof_blocks_overlap` | accepted, untested | yes: `vof_surface_tension_mpi_np*`, `vof_curvature_mpi_np*` | yes: `vof_surface_tension` (CUDA) |
| static contact angle (`set_contact_angle`) | yes: `vof_wetting` | immersed solid refused [R4]; on a domain wall accepted, untested | yes: `vof_wetting` | immersed solid refused [R5]; on a domain wall refused [R10], either order: `blocks_wetting_wall` | immersed solid refused [R6]; on a domain wall accepted, untested | yes: `vof_wetting_mpi_np*` | yes: `vof_wetting` (CUDA) |
| dynamic angle + wall slip (`set_contact_angle_dynamic`, `set_wall_slip_length`) | yes: `vof_wetting_dynamic`, `wall_slip_mpi_np1` | immersed solid refused [R4] | yes: `vof_wetting_dynamic`, `wall_slip_mpi_np1` | immersed solid refused [R5] | immersed solid refused [R6] | yes: `vof_wetting_dynamic_mpi_np*`, `wall_slip_mpi_np*` | yes: `vof_wetting_dynamic` (CUDA) |
| open-boundary color (`set_vof_inflow`, `set_vof_backflow`) | yes: `vof_bc` | accepted, untested | yes: `vof_bc` | accepted, untested | accepted, untested | yes: `vof_bc_mpi_np*` | yes: `vof_bc` (CUDA) |
| block markers (`enable_vof_blocks*`) | yes: `vof_blocks`, `vof_blocks_overlap`, `vof_blocks_physical_units` | kinematic container accepted, untested; block CSF refused [R7] | refused [R5] | — | accepted, untested (either order) | yes: `vof_blocks_mpi_np*`, `vof_blocks_ns_mpi_np*`, `vof_blocks_debris_mpi_np*` | yes: `vof_blocks` (CUDA) |
| phase change (`enable_phase_change`) | yes: `vof_phase_change`, `units_phase_change_scale_invariance` | refused [R8] | refused [R6] | accepted, untested (either order) | — | yes: `vof_phase_change_mpi_np*` | yes: `vof_phase_change` (CUDA) |
| sharp viscous interface (`set_vof_viscous_interface`) | yes: `sharp_viscous`, `vof_viscous_interface_auto` | auto→averaged (`vof_viscous_interface_auto`); explicit `'sharp'` refused [R9] | yes: `sharp_viscous` | yes: `mirror_symmetry` (block VoF + block CSF) | auto→averaged (`vof_viscous_interface_auto`) | yes: `sharp_viscous_mpi_np*` | yes: `sharp_viscous` (CUDA) |

Refusal texts, verbatim prefixes (grep `src/`):

- [R1] `enable_vof_momentum: momentum-consistent VoF transport is STAGGERED-ONLY (rung V2b)`
- [R2] `enable_vof_momentum and enable_vof_blocks* are not composable`
- [R3] `enable_phase_change is not composable with enable_vof_momentum at this rung`
- [R4] `enable_vof: geometric VoF on SolverColocated (rung V8) is ALL-FLUID only`
- [R5] `enable_vof_blocks: the block container is ALL-FLUID at rung W0`
- [R6] `enable_phase_change: an immersed solid is out of scope at rungs P0/P1`
- [R7] `enable_vof_block_csf: the block CSF is STAGGERED-only at rung W2`
- [R8] `enable_phase_change: rungs P0/P1 are STAGGERED-ONLY`
- [R9] `staggered-only (doc/vof_sharp_viscous_stress.md §8; 'auto' resolves to 'averaged'`
- [R10] `a contact angle has no effect with enable_vof_blocks`

Note on blocks × phase change: both are accepted in either order, but no ctest combines them; treat
the combination as unvalidated. (VoF momentum × phase change was accepted in one order until 2026-12;
it is now refused in both, with the one message [R3].)
