# Solving steady Stokes flow directly: `SteadyStokes`

`march_to_steady` steps the solver until nothing changes. For Stokes flow the steady state is the solution of a linear system, and
`SteadyStokes` solves that system. The equations are the solver's own: the cut-cell momentum operator without its time-derivative
term, the pressure gradient, the body and cell forces now set, and the discrete divergence. A solution is a fixed point of `step()`.

Use it for Stokes flow through a static periodic geometry, or for many right-hand sides on one geometry (`set_region` once, `solve` many
times). Use `march_to_steady` for everything outside the scope below, such as inertia, inflow and outflow, or the collocated grid.

## The whole box

```python
s = peclet.flow.Solver((N, N, N), extent=(L, L, L))
s.set_rho(rho); s.set_mu(mu); s.set_dt(dt)      # the steady equations do not contain dt; set it before set_region
s.set_advection(False)                          # required: advection is on by default
s.set_solid(sdf, cutcell_pressure=True)
s.set_body_force((f, 0.0, 0.0))

st = peclet.flow.SteadyStokes(s)
st.set_region(np.ones((N, N, N), np.uint8, order="F"))
zero = np.zeros((N, N, N), order="F")
u, v, w, p, res = st.solve(zero, zero, zero, zero)
assert res.converged and res.rtol_met, res.reason
```

Fields are Fortran-order `(nx, ny, nz)` arrays of this rank's block in physical units, laid out as `get_u()` and `get_p()` return them: `u[i, j, k]` sits
on the face between cells `i-1` and `i`.

## A region with held data

`set_region(mask)` takes a `uint8` mask. A velocity is unknown when both cells of its face are in the region and the face is not solid; a pressure
is unknown when its cell is in the region and has an open unknown face. Everything else keeps its input value. The input on the unknowns is
ignored: it is not an initial guess.

- **The held velocities must balance.** The unknown pressures split into connected *components*. Over the held faces of each component the net
  volume flux, the sum of ± openness × face area × velocity, must vanish to `rtol`; otherwise no solution exists, `res.reason` is
  `'inconsistent'` and the input comes back. `res.consistency` is the measure. The openness is `get_ox()`, `get_oy()`, `get_oz()`. The whole
  periodic box has no held open faces and always balances.
- **The input pressure sets the level.** Each component keeps the input pressure at one *gauge cell* (`get_gauge_cells()`).
- **Forces** are read at `solve` time and can change between solves.

## Reading the result

| field | meaning |
|---|---|
| `converged`, `reason` | the stop test below; `'converged'`, `'max_iterations'` or `'inconsistent'` |
| `rtol_met` | every component that has data reached `rtol` relative to its own data |
| `residual` | the largest relative residual of a component |
| `num_floor_segments`, `floor_residual` | the components accepted at the round-off floor instead of `rtol`, and their worst residual |

The stop test uses the true residual of each component, not an estimate. A component whose data are so small that `rtol` times them is below 1e-13 of the whole
right-hand side is accepted at that floor: `converged` is then true and `rtol_met` false. Check `rtol_met` when a weakly driven component matters.

## Limits

- **Scope:** staggered `Solver`, `set_solid(..., cutcell_pressure=True)` or `set_pressure_geometry`, no advection, one phase, constant density and viscosity,
  a periodic box, static geometry (after `set_instance_transform` call `rebuild_geometry()` first), and static cell forces: a force that a property
  model or table writes (`set_property_model`, `set_property_table`) is refused. Only `step()` and `update_properties()` evaluate the model, so `solve` cannot know
  whether the force is up to date, and a registered model cannot be removed. For a fixed force, such as buoyancy at a frozen temperature, use a second Solver without
  the model: `enable_cell_force()`, then write `force_x`, `force_y`, `force_z` with `set_field`, multiplied by `unit_scales["force_density_to_internal"]`.
  Anything else outside the scope raises and names the reason.
- **After any change** of density, viscosity, dt, geometry, wall slip or partition, `solve` raises until `set_region` is called again.
- **Components held at very different pressures.** One common pressure is subtracted from the input, and the tolerance of a component refers to what is
  left. With two separate regions, one driven 1e-6 times as hard and held at another pressure, the weak one had a relative velocity error of
  1.3e-6 at a reported residual of 8e-12. Hold weakly driven components at equal pressures, or solve them separately.
- **The Solver's fields are overwritten; use the returned arrays.** After `solve`, `get_u()`, `get_v()`, `get_w()` hold the solution on the unknowns and 0 on every
  held entry, so they equal the returned arrays only when every held velocity is zero, as for the whole box from zero input. `get_p()` holds the solution minus
  the mean input pressure over the gauge cells, and 0 on held entries and gauge cells.
- **Stepping on from a solution.** Write it back first: `s.set_field("u", u * s.unit_scales["velocity_to_internal"][0])`, the same for `v`, `w`, and `p` with
  `"pressure_to_internal"`. Where the pore space has several unconnected components, the MG-PCG pressure solve of `step()` (the single-rank default) can then report
  "did not converge" and disturb the solution, because its right-hand side is round-off. This is an open defect of `step()`, not of the solution.
- **Memory:** the Krylov basis takes `2 × restart + 1` vectors of the unknowns in double precision and is kept until the next `set_region`: 81 at the default
  `restart` of 40, about 650 bytes per unknown. Lower `restart` if it does not fit.
- **Stretched cells** work, but strong stretching costs iterations. At `rtol` 1e-12 on a 1 × 1 × 1 box with 8 spheres, 32³ cells take 29 iterations and 32 × 16 × 48 cells (spacings
  1 : 2 : 0.67) take 146; 32³ cells on a 1 × 1.5 × 0.75 box take 33. In each case 100 steps from the solution move it by less than 1e-13 of the largest velocity. No
  ctest covers them.

## Method

Flexible GMRES, right preconditioned, restarted. The preconditioner is lower block-triangular. *Velocity:* one multigrid V-cycle per component on
the cut-cell stencil. *Pressure:* the Schur complement is modeled as a Darcy problem on the pore space. Its face weights come from one
velocity solve at set-up, which measures how easily each face conducts; the pressure multigrid inverts it. Clusters of a few cut cells that hang
on the pore space by sliver faces ("pockets") are nearly null modes the multigrid misses, so they are solved exactly, and 8 conjugate-gradient iterations combine both.
`diagnostics.set_schur_cycles`, `set_schur_deflation` and `set_schur_approximation` change this for studies; the defaults need no tuning.
`diagnostics` also has the set-up record and the raw norms of the last solve per component (`data_norms`, `residual_norms`, internal units).

| region | unknowns | iterations (rtol 1e-10) | per iteration, RTX 5080 |
|---|---|---|---|
| 64³ crop of a packed bed of cubes, 152 components | 327,057 | 46 | 5.4 ms |
| one pore and its surroundings in a packed bed of spheres, 4 components | 132,689 | 32 | 22 ms (the kernels run over the whole bed's grid) |

Checks: against a sparse direct solve on a 32³ case, 6e-13 (velocity) and 2e-13 (pressure); 1, 2 and 4 ranks against serial, 1.6e-13; 100 steps from the solution move it by
3.3e-14 of the largest velocity (ctests `steady_stokes`, `steady_stokes_guard`, `steady_stokes*_mpi_np*`).
