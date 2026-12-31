# CLAUDE.md

Working reference for `peclet-flow` (`peclet.flow`): what the code does, how to build and test it,
and the rules and traps for editing it. Design notes for shipped behaviour are in
[`doc/`](doc/README.md); campaign narrative and superseded design in
[`doc/history/`](doc/history/README.md). **The measured numbers, rationale and long API notes behind
the rules below are in [`doc/CLAUDE_reference.md`](doc/CLAUDE_reference.md)** (cited as "ref §N").
Suite-wide contracts are in `../docs/`.

## What this is

Performance-portable incompressible Navier–Stokes for complex geometry, **in physical units**:
staggered MAC grid, signed-distance-field solids, a cut-cell IBM, and a pressure projection with a
geometric-multigrid Poisson solve. One Kokkos source runs on CUDA, HIP and OpenMP; simulations are
driven from Python, never from a C++ main. `peclet::flow::IbmSolver` (`src/flow_ibm.hpp`) is the
solver; `src/flow_bindings.cpp` exposes `peclet.flow.Solver` (staggered, the reference) and
`peclet.flow.SolverColocated` (cell-centred + ABC approximate projection) through a `GridLayout`
policy. Raw CUDA retired 2026-06 (tag `pre-cuda-retirement`); pore networks are `../pnm`.

## Build

```bash
source ../.venv/bin/activate                  # THE suite venv (../CLAUDE.md "One venv")
CMAKE_PREFIX_PATH="$PWD/../extern/install/host-openmp" pip install .     # canonical install
cmake -S . -B build_dev -DCMAKE_PREFIX_PATH="$PWD/../extern/install/host-openmp" \
      -DPECLET_FLOW_BUILD_TESTS=ON -DPECLET_FLOW_MPI=ON -DMPIEXEC_EXECUTABLE=/usr/bin/mpirun
cmake --build build_dev -j8
export PYTHONPATH=$PWD/build_dev              # -> build_dev/peclet/flow/_flow.*.so
```

Kokkos via `find_package` on `../extern/install/<backend>` (`nvidia-cuda` / `host-openmp` /
`lumi-hip`, built once by `../tools/bootstrap_deps.sh` — a **hard build dependency**); nanobind from
the active interpreter (`SuiteNanobind`); `nvcc` on `PATH` for CUDA. Kokkos 5.x (C++20), CMake 3.24+,
Python 3.10+, `../core`, MPI for the distributed path. `PECLET_FLOW_BUILD_TESTS=ON` registers every
suite; `PECLET_FLOW_MPI=ON` adds `init_mpi`/`rank`/`size` and `flow.mpi_block()` (OFF leaves the
single-rank module byte-identical). Another backend = another prefix and another tree.

- **Force `-DMPIEXEC_EXECUTABLE=/usr/bin/mpirun`.** FindMPI may pick ParaView's `mpiexec` off `PATH`;
  every `*_np4` then silently runs four independent np = 1 jobs.
- **Host builds always compile with `-ffp-contract=off`**; `-DPECLET_FLOW_HOST_ARCH=<arch>` (default
  generic x86-64; `native` dev box, `znver4` Snellius genoa, `znver3` workstation) adds `-march`
  without changing a bit on x86. Neither reaches CUDA/HIP; PyPI wheels stay generic. On aarch64
  contract-off does change bits against the old default (it makes host results ISA-independent).
- **`Solver<Grid>` is compiled ONCE per grid** (QUALITY_PLAN G.8, done 2026-09-11, `61e9f58`,
  `8f79c3b`): explicit instantiations in `src/flow_solver_{staggered,colocated}.cpp`, built into
  `peclet_flow_solver` by `cmake/PecletFlowSolver.cmake`; `flow_ibm.hpp` ends with `extern template`
  and includes the domain headers only in those TUs (`PECLET_FLOW_INSTANTIATING`). Rules: a member
  *template* that a test or the bindings call must be defined in `flow_ibm.hpp` itself (else it does
  not link); a target including `flow_ibm.hpp` links the `peclet_flow_solver` variant matching its
  `PECLET_FLOW_MPI` (never declared in a test); a third grid policy needs a third TU. Ref §1.
- **`ccache` is opt-in and HOST-ONLY** (`-DCMAKE_CXX_COMPILER_LAUNCHER=ccache` on a host prefix).
  On CUDA/HIP it structurally defeats Kokkos' launch-compiler routing; CMake rejects the combination
  at configure time — do not re-attempt it. Ref §1.

## Test

```bash
ctest --test-dir build_dev -N                                   # 290 registered, nothing hidden
OMP_NUM_THREADS=8 OMP_PROC_BIND=false ctest --test-dir build_dev --output-on-failure -LE bench
ctest --test-dir build_dev -R '_np[0-9]+$' --output-on-failure   # the distributed suite only
```

290 registered / **286 with `-LE bench`** (counted 2026-11-05 on `svl-owner` 9a5d2dc, host): 72 from `tests/kokkos`
(`bench_rbgs`, `vof_timing`, `bench_scalar_cutcell`, `bench_bottom_factor` carry `bench` — instruments,
not gates), 169 from `tests/kokkos_mpi` (cases at np = 1, 2, 4 — a few at a subset — + three np = 8 rungs), and 49 Python ctests on the
module of that tree (regression/verify, the guards `no_env_knobs`, `no_float_operator_casts`,
`iteration_order`, and 33 `scalar_cutcell_*` gates; the six `_g6_*` take 20–35 min each).

- **Threads per rank must divide the cores per L3 (CCD) domain; prefer one rank per L3 domain**
  (`doc/vof_distributed_partition_design.md` §4(d)): a rank whose threads straddle two CCDs runs its
  synchronization-bound kernels 1.4–2.7× slower (genoa 8×3: +17.6 ms/step), and no partition fixes
  it. With np > 1, `init_mpi` prints one stderr line on rank 0 naming such ranks when every OpenMP
  thread is pinned to one CPU (no API, no result effect; a one-rank job stays silent). Recipes:
  `../docs/SNELLIUS.md`.
- **Always bound the OpenMP pool** — unbounded on a many-core host is an hour-long trap. On a shared,
  loaded host run `_np*` with `OMP_NUM_THREADS=2` (threads per RANK): at 8 per rank, load ~110 on 48
  cores, `velocitymg_bc_mpi_np2` took 45 min instead of seconds.
- `tests/regression/state_hash.py` prints the SHA-256 of one fixed-seed run per public entry path —
  **the byte gate for any refactor that must not change numerics** (package-F hashes: commit
  messages). `tests/regression/sdflow_regression.py` is the accuracy + iteration regression
  (`--update` re-records; `--solver colocated --scheme ghost` has its own baseline). External
  ground truth: `scripts/validate_zick_homsy_sdflow.py`, plus `scripts/verify_*_sdflow.py`.
  `tests/study/` holds instruments, not gates.
- CI: `ci.yml` (single-rank tree, then MPI np = 1, 2, 4/8 if time allows); `quality.yml` (ruff +
  **blocking** clang-format 18.1.8 on `src/`, `tests/`; six `vof-w4` files excluded); `docs.yml`.

## Code health: run the ratchet before you commit source
`git fetch && .codehealth/ratchet.sh` (one line; exit 0 = pass). On the files your change touches it fails on a new
very large ("brain") function, a new file smell, or a rise of the code-health debt in any zone. Repair it in the
same change (split into named stages; in a kernel move the body whole, never reorder arithmetic). Never suppress,
never re-baseline, never edit `.codehealth/config.toml` to pass. An exception is an entry in
`.codehealth/exceptions.toml` in the same change, with its reason and who approved it. Details: `.codehealth/README.md`.

## Layout

All header-only Kokkos C++20 in `namespace peclet::flow`.

- `src/flow_ibm.hpp` — `template <class Grid> class Solver` (`IbmSolver` = `Solver<Staggered>`):
  nested structs, every member DECLARATION with its docstring, the whole state block. Out-of-line
  DEFINITIONS live in fifteen domain headers `src/flow_ibm_{core,project,velocity_mg,scene,geometry,
  hydro,vof,phase_change,closures,scalars,scalars_cutcell,bc,mpi,diagnostics,steady}.hpp`, each reopening the
  namespace; declarations and state never move out. Which member lives where: ref §2.
  `src/flow_bindings.cpp` is the nanobind module; `src/flow_solver_*.cpp` the instantiations (also
  of `AndersonAccelerator<Grid>`, `src/anderson_accelerator.hpp`).
- `src/mac_cutcell_mg.hpp` (`CutcellMG`), `src/mac_velocity_mg.hpp` (`VelocityMG`), the `src/mac_*.hpp`
  operators, `src/cut_cell_ibm.hpp` (Robust-Scaled overlay: `poly_*`, K/M/X/Nbc/R, `D_rescale`),
  `src/staggered_advection.hpp`, `src/gauge_exact_gradient.hpp`, `src/ghost_projection.hpp`.
- `src/vof/` — the VoF drivers. Its container-free kernels were promoted to `peclet::core::vof`
  (`src/vof/{plic,curvature,cutcell,wetting}.hpp` are thin includes): **new container-free VoF math
  belongs in `core`**.
- `tests/{kokkos,kokkos_mpi,python,regression,study}`, `scripts/`, `doc/` + `doc/history/`.

## Settled decisions — do not reverse silently

Each was chosen *against* the textbook alternative on measured evidence and has been re-proposed by
mistake. Full entries with quotes and provenance:
[`../docs/decisions/flow.md`](../docs/decisions/flow.md). Reversing one takes a new recorded decision.

- **Collocated pressure coupling is the Almgren–Bell–Colella approximate (MAC) projection — NEVER
  Rhie–Chow.** The residual cell divergence is intrinsic to cell-centred placement; the permeability
  gap lives in the momentum solve, not the projection. Rhie–Chow is not an "upgrade".
- **Collocated pressure and forces go INSIDE the implicit momentum predictor — never a face
  acceleration after the viscous solve (the Basilisk `centered.h` "kick")**: that gives Chorin's
  dt-dependent steady state and an explicit pressure diffusion (−12κ·dt/(ρh²) per step). Guard: the
  gate `collocated_stability_guard`, not a grep. `doc/collocated_varrho_forces.md`; ref §3.
- **The force on a body is the discrete REACTION — `hydro_force_torque_reaction()` — never the
  traction integral** (USER-approved 2026-09-30). `diagnostics.hydro_force_torque_traction()` reads
  0.69–0.73 of it at every resolution — a diagnostic only. The old `hydro_force_torque()` is
  DEPRECATED and warns — never hand it out as "the force". Register: coupling "The public force API
  returns the reaction"; planned fix under Open items; ref §3.
- **The pressure solve is PCG (Krylov), not RB-GS**, for cut-cell IBM.
- **Backward Euler is the default time integrator.** Crank–Nicolson was ported and reverted.
- **Porous beds use ε-weighted (ε-conservative) momentum with a matched projection** (`2d1564a`,
  `doc/porous_drag_scheme.md`). Plain incompressible continuity with ε only in the drag is the *wrong*
  constraint.
- **Masking excludes cut AND solid cells**, never cut cells alone.
- **IBM velocity-MG must never un-scale the residual by `1/D_rescale`.**
- **The ORB must never split the wall-normal axis** in wall-bounded flow.
- **Geometric const-coeff operators + masking are the validated defaults**; Galerkin/CG is opt-in.
- **Momentum advection is ON by default (`advect_ = true`, USER DIRECTIVE 2026-10-23); never
  reintroduce a default off.** NS drivers rely on it (an off default silently ran case A and the
  bubble-column benchmark as unsteady Stokes); Stokes scripts call `set_advection(False)`. Under
  `enable_vof_momentum` the VoF fluxes own the advection: every read goes through `advectsMomentum()`.
- **Variable μ uses the full stress: explicit conservative MAC elements on uⁿ, never the product form,
  never on the Picard iterate.** Guard: ctest `full_stress_operator` and case A. (Default AUTO = full
  since WO-7, USER 2026-10-23; `doc/full_viscous_stress.md`.)
- **Momentum advection uses the actual wall velocity field**, not `maskVelocity`'s solid zeros.
- **COLLOCATED momentum advection uses the PROJECTED face field** `uf_/vf_/wf_` — never the
  un-projected ½(u_i+u_j) (ablation `diagnostics.set_uf_advection(False)` only). Implicit FOU and the
  explicit (SOU−FOU) correction MUST read the same field: one predicate, `ufAdvVelocity()`
  (`doc/uf_advection.md`).
- **Operator storage is double by default** (`PECLET_FLOW_OPERATOR_DOUBLE=ON` since 2026-09-11,
  `dc6ae78`). Float silently breaks A·1 = 0 at high contrast — opting out costs correctness on dense
  beds. The double-*diagonal* fallback is different and stays retired (65× worse on divergence).
- **The rotational (Timmermans) pressure update must be restored, not the non-rotational Goda form.**
- **`set_ghost_projection(True)` must be called before `set_solid`** — call order is load-bearing.
- **Distributed cut-cell MG coarse levels must be nested**, never independently re-decomposed.
- **Fresh (newly-uncovered) cells are seeded with the local wall velocity**, not the stale interior.
- **Closed dead ends, do not re-attempt:** mode-10 quadrature, the Seo–Mittal pressure-only split,
  the double-diagonal fallback (measurably worse, not merely unnecessary). "Ghost as production",
  listed dead on 2026-08-20, was **reversed on 2026-08-25**: `'ghost'` is the collocated AUTO
  default (flow `c672014`, amr/core `7472306`).
- **Drag normalisation (settled by study A1, 2026-10):** our K is the TOTAL force per particle
  (F = f V / N_p, including the V_p∇p part) at the SUPERFICIAL velocity — the Zick & Homsy
  convention. The van der Hoef/Beetstra/Tang F_D (drag only, superficial) = (1−φ)K; van Wachem's
  F̃_D is also (1−φ)K, but because it is the total force at the interstitial velocity. The dilute
  limit cannot tell them apart; φ = 0.5 differs by 2×. Source: `~/Codes/peclet-study-A1-drag-audit`
  `work/RERUN_PLAN.md` §10 and `work/PORT_NOTES.md` F5. Still OPEN there: our drag is ~9 % below
  van Wachem's on the same bed.

## Conventions and hard rules

- **SDF sign:** negative inside solid, positive in fluid.
- **Indexing:** `I = x + y*nx + z*nx*ny` (x fastest); Python arrays `order='F'`, shape `(nx, ny, nz)`.
  **Staggered:** u at (i+½,j,k), v at (i,j+½,k), w at (i,j,k+½), p at cell centres.
- **Kokkos device code lives in `.hpp` compiled as C++** — never a `.cu`. Loops use `MDRange3<Exec>` /
  `MDRange2<Exec>` (`src/policy.hpp`), lambda `(x, y, z)`. **Iteration order follows storage — x
  fastest on every backend, never Kokkos' default** (z-fastest on OpenMP/Serial;
  `../docs/CONVENTIONS.md` §1). A bare `Kokkos::Rank<` / `MDRangePolicy<` outside `policy.hpp` fails
  ctest `iteration_order`.
- **No environment variable changes a result** (QUALITY_PLAN D3, `ad917b1`, 2026-09-08). Every
  numerics-changing read became a per-solver setter (old unset behaviour = default) or was deleted;
  the old-name → setter table is in the `ad917b1` message. Only debug *printing* reads remain
  (`PECLET_FLOW_MG_DEBUG`, `…_GP_DEBUG`, `…_AGMG_DEBUG`); ctest `no_env_knobs` fails on a new one.
  Do not add one, and do not document a workflow that sets one.
- **Two API tiers (QUALITY_PLAN D2).** `Solver` / `SolverColocated` carry the PUBLIC surface (set
  up, run, read out); inspection, profiling, ablation, tuning beyond driver selection and the MPI
  internals live on `s.diagnostics`. Integer codes are strings; an on/off pair is one setter with a
  leading `enabled` bool. Ref §4.
- **Call order is enforced where a wrong order gives a wrong result.** Settings folded into the
  operators at geometry build — `set_domain_bc` (a TYPE change), `set_domain_bc_profile`,
  `diagnostics.set_aperture_order`, `set_exact_crossings`, `set_openness_override`,
  `set_fluid_only_constraint`, `set_ghost_projection` / `set_collocated_scheme('ghost')` — raise after
  `set_solid`/`set_pressure_geometry`/`set_solid_from_scene`; `set_decomposition` and
  `diagnostics.set_comm_avoiding` raise after `init_mpi`. **`init_mpi` raises after the geometry**
  (built first, every rank ran its own block-periodic pressure solve, silently; gate
  `test_cellforce_mpi`): the order is `Solver(*size)` → `init_mpi` → geometry. `set_rho`/`set_mu`/
  `set_dt` may come any time (under a physical domain the FIRST `set_rho` and FIRST `set_dt` pin the
  reference scales). `set_decomposition(levels, max_imbalance)` and `flow.mpi_block(...)` must get the
  **same** values. Select the pressure driver **last**: `set_property_model("rho", …)` re-selects
  Chebyshev. Ref §4.

## Python API and units

```python
import peclet.flow
s = peclet.flow.Solver((nx, ny, nz), extent=(Lx, Ly, Lz))   # PHYSICAL box; spacing derived
s.set_rho(1.0); s.set_mu(0.01); s.set_dt(60.0)
s.set_body_force((1e-2, 0, 0))                              # force per unit volume
x, y, z = s.cell_centers()
s.set_solid(sdf, cutcell_pressure=True)                     # SDF [x,y,z], < 0 inside
for _ in range(n_steps):
    s.step()
u = s.get_u()                                               # [x,y,z]; get_p() = physical pressure
```

Everything in and out is in one consistent unit system of the caller's choosing — including the
scalar/energy surface since 2026-10-02 (full list ref §5); a transported scalar is **never
rescaled**. The two FIELD setters (`set_mass_flux*`, `set_divergence_source`) raise under an extent
until `set_rho`/`set_dt` have run; the operator-flux `mdot` without `set_phase_change_energy` raises
under an extent. Under MPI the constructor takes **this rank's** block, with `global_cells` and the
global `extent`/`origin`. `extent=None` keeps cell units and is bit-identical to the pre-2026-09 code.

- **The trap:** the solver computes on the unit lattice (`Solver::UnitScales`; `hRef = min h`,
  `rhoRef`/`tRef` = first `set_rho`/`set_dt`). **The raw registry — `get_field`/`set_field`,
  `diagnostics.field_view`/`exchange_field` — hands out INTERNAL arrays**, unlike `get_u`/`get_p`. A
  driver writing `force_x`/`drag_beta` (CFD-DEM does) or reading `mdot`/`pc_source`/`div_source` must
  convert with `s.unit_scales`.
- **Anisotropic cells** work on both solvers, single phase and VoF (`doc/anisotropic_*.md`); CFD-DEM
  refuses an anisotropic box, and `scripts/check_decomposition.py` models only isotropic coarsening.

## Pressure solve

Geometric multigrid (`CutcellMG`), RB-GS smoother, **rediscretized** cut-cell coarse operators,
**piecewise-constant prolongation P = c·Rᵀ and a palindromic smoothed bottom: the V-cycle is SPD**
(`doc/mg_depth_policy.md` A3; default since WO-S3, `diagnostics.set_pressure_vcycle_symmetric(False)`
restores the trilinear P bit for bit as the A/B lever). Four
outer drivers, **one per solver**; the three Krylov ones are mutually exclusive, last set wins:

| driver | select with | use |
|---|---|---|
| standalone V-cycle | default | multi-rank default; `set_pressure_multigrid(True, levels=1)` = pure RB-GS |
| MG-PCG | `set_pressure_pcg(True, iters, rtol)` | single-rank default (auto-enabled at np = 1) |
| flexible MG-CG | `set_pressure_fcg(True, iters, rtol)` | tolerant of a non-symmetric preconditioner — none by default since A3 |
| Chebyshev | `set_pressure_chebyshev(True, iters, rtol)` | no global dots per iteration; the variable-density / porous default |

`set_pressure_pcg(False)` **raises** (the terminal fallback cannot be deselected; name the driver
you want). Detail and numbers for every bullet: ref §6.

- **High coefficient CONTRAST: the CG drivers are healthy since A3** (measured G-CONTRAST: 128³ swarm,
  density ratio 10³, MG-PCG, 50 steps: 11.8 iterations/step, max 14, no cap; trilinear P: 229, 13 of
  50 capped at 800). NEVER reintroduce a prolongation that is not c·Rᵀ under a CG driver because
  'trilinear is more accurate'. Guard: ctest `mg_vcycle_symmetry`.
- **A CG driver that stops "converged" on a wrong field is reported, not returned silently** (Q18:
  FCG at 1e4, true residual 3e8× its tolerance, measured before A3): every PCG/FCG solve re-checks
  its TRUE residual once and warns + counts one above max(10 rtol, 1e-8)·r0 or capped
  (`diagnostics.num_pressure_unconverged_solves`, `last_pressure_true_residual()`; results bitwise
  unchanged; ctest `cg_guard_mpi`). Since A3 the failure needs the trilinear V-cycle
  (`set_pressure_vcycle_symmetric(False)`: FCG at 1e5 flagged, true residual 5e10× tol); on the
  default SPD V-cycle FCG/PCG at 1e4 stay silent (true residual ≤ 5× tol).
- **A residual norm is formed with `raiseMax`** (`max_norm.hpp`), never `if (v > acc) acc = v`: NaN loses that comparison, and a residual
  that is NaN everywhere had the norm 0, converged. Not finite: one warning per solver, or a throw under `set_pressure_strict(True)`.
- **Operator storage precision** (`MReal`; double by default, +12 % step time) covers the pressure
  hierarchy, momentum stencil, K/M/X/Nbc/R/D_rescale and the ghost overlay. Float = **invalid, not
  degraded** on a high-contrast bed (`../docs/SCALING_ISSUES.md` #1). Ctest `no_float_operator_casts`
  fails on a new `(float)` cast outside `// PRECISION-EXEMPT: <reason>`; `GpOverlay`'s two exempt
  casts are a real cross-repo gap (core's `gpFillRow` is float-hardcoded), not dead code.
- **The V-cycle precision defaults to `'auto'` (USER 2026-10-19, WO-F); the initial guess stays
  `'zero'` (opt-in, USER 2026-10-15).**
  `diagnostics.set_pressure_vcycle_precision('auto'|'fp64'|'fp32')`: an FP32 V-cycle preconditioner
  below the exact FP64 PCG/FCG (face weights, derived diagonal, flux form; projection −19 % on the
  RTX 5080, −11 % on host, bubble column). `diagnostics.set_pressure_initial_guess('zero'|'projected'|
  'auto')`: the A-norm projected guess (−0.83…−0.87 PCG iterations/step). The forced value raises
  where ineligible. Since 2026-10-17 (`doc/vof_projection_distributed_design.md`) both run
  **distributed** too (np = 1 memcmp-equal to single rank; FP32 down to the first telescope point,
  FP64 below), and `'auto'` for the V-cycle = FP32 where eligible **on device backends only** (host
  `'auto'` ≡ `'fp64'`) **with an FP64 restart**: an FP32 attempt that misses its stop test (cap,
  non-finite, pAp breakdown) is re-solved cold in FP64 (bitwise the `'fp64'` solve) and FP64 is
  latched for the run until the setter is called again; forced `'fp32'` never restarts. The default
  became `'auto'` on 2026-10-19 (gates F-1…F-7, design §9; S-4: auto/fp64 ≤ 1 at np 1/2/4/8 on H100),
  so CUDA results moved (class "recorded"; host `'auto'` ≡ `'fp64'`, host results bitwise); pass
  `'fp64'` for an FP64-only device run (`units_scale_invariance` does: FP32 weight rounding is not
  covariant under a non-power-of-two unit change). E's default stays `'zero'` (E1 failed its own gate). `'auto'` at np > 1 keeps FP64 + FP32 level data (≈ +30 % MG memory). Host CutcellMG sums use 4 x-lanes (`ccReduce3Lanes`, C0: host pressure
  results moved once, ≤ 6.5e-14 relative); the fused host Krylov reductions (C1–C4) run
  single-rank; the distributed host PCG/FCG runs C2–C4 with the SAME MPI calls (bitwise per np; C1 not: the box
  matvec splits rows). **Distributed host communication** (`doc/vof_distributed_host_comm_design.md`, 2026-10-19):
  the smoother, residual and matvec exchange on a faces-only halo (`Level::sdev`/`sdevf`) with rank-local periodic
  axes read in-kernel (`wrapMask`; np 1 has no stencil exchange and one smoother launch per colour); core's GridHalo
  adds the fused gather, persistent requests and an on-node shared-memory transport. All bitwise per np (gate
  `mg_stencil_halo_np*`).
- `set_pressure_bottom("auto")` (default) agglomerates the coarsest level into a global operator solved
  exactly when it exceeds `set_pressure_bottom_extent` (4) cells on an axis; porous and variable-ρ
  rebuild it every step — avoid `auto` with a badly-factored grid there (the derived depth keeps
  the bottom inside the direct engine's admission, so wherever that engine is eligible the GraphAMG
  rebuild is a fallback only). Engines: the exact `'direct'` factor (`src/mg_bottom_direct.hpp`,
  design `doc/vof_step_performance_design.md` §13, H-1, H-6) on host — single-rank, and since
  2026-10-18 distributed, redundantly on every rank from the allgathered
  bottom openness (np 1 bitwise to single-rank; np > 1 within G-NUM-H) — and on an eligible
  single-rank GPU; GraphAMG (`'algebraic'`) otherwise (outflow, above the size caps, distributed GPU).
  The host solve (B1, `doc/vof_distributed_partition_design.md` §5.3) runs on ONE thread
  (`kBottomHostTeam` = 1) with M lane-scheduled (`BottomDirect::laneSubstitute`, rows as SIMD lanes,
  bitwise to the team schedule, which stays the device path and the host oracle: ctest
  `bottom_direct` U9). It halves the 1-thread solve (genoa 24×1: 0.70 ms per bottom solve with the
  team schedule) but no more: 0.25–0.40 ms per solve on genoa against ≤ 0.08 designed
  (`doc/vof_distributed_partition_design.md` §13.2), so it gains only at T = 1. `'auto'` does not choose
  by thread count (results would then depend on `OMP_NUM_THREADS`). A/B with
  `diagnostics.set_pressure_bottom_solver`.
- **On device, `step()` holds no global synchronization** (2026-10-19, design `doc/vof_gpu_coarse_tail_design.md`):
  copies, fills and fences are instance-scoped (`CCExec().fence()`, never bare `Kokkos::fence()` or an exec-less
  `deep_copy` in the step); host reads go through pinned packets. The ctest `device_sync_budget` pins 0 global
  fences and 0 View allocations per step, and allows combined-reducer fences only for `vmg_resid_max`, `rho_minmax`
  and `overlap_census`. Variable-ρ single-rank device: the bottom `'direct'` factor runs on a side execution
  instance right after `updateProperties()`, joined before the first bottom solve (`joinPrefactor()` also before
  any `lv_.clear()`); `prefactor_hoist_bitwise` proves hoist on = off. Consequence: a driver that writes
  `field_view` arrays from its own non-blocking stream must sync that stream before `step()`.
- **The depth is derived** (`set_pressure_multigrid(on, levels=0)`, the default since 2026-10-25,
  `doc/mg_depth_policy.md`): the shallowest D ≥ 4 whose GLOBAL coarsest grid the exact bottom admits
  (≤ 8192 cells and a plane ≤ 192; or every axis ≤ the bottom extent), else where coarsening ends.
  Global dims only, so the hierarchy does not depend on np or backend. Grids whose depth-4 bottom was
  already admissible (≤ 96³, the bubble column 128×96×64, every `state_hash` case) keep 4 bit for
  bit; an operator with an outflow face keeps 4. `levels ≥ 1` is exact; the resolved depth is
  `len(diagnostics.pressure_mg_level_ratios())`. Never "deeper is safer": past the first admitted
  level high-contrast iterations grow (+65 % on the bubble column, register N1).
- **Depth follows the factors of two, per axis**: an odd dimension never coarsens; under MPI only if
  every rank's block is even. **Telescoping is the default** (`set_pressure_telescope`); the in-place
  requirement on intermediate levels is the top open item at scale
  (`../docs/DECOMPOSITION_AND_MULTIGRID.md` §2.8).
- **An axis that stops coarsening gets zebra LINE relaxation** (`doc/mg_depth_policy.md` A2, WO-7,
  default on; register N5): on a smoothed level whose unique finest axis s is globally blocked with
  coarse-cell aspect A' > θ (2) and no outflow face on s, the smoother solves each column along s
  exactly (Thomas; Sherman–Morrison when s is periodic), FP64 and FP32, instead of point RB-GS,
  which damps those modes by only 1 − 2/(2 + A'²) per sweep (M10 128×128×25 MG-PCG iterations/step:
  AUTO 16.1 → 8.1, explicit depth 4 without LR 10.1). The depth rule does NOT count the blocked axis
  (rejected: an aspect cap, more sweeps, lagged periodic wraps, Galerkin coarse operators). A split
  s under MPI keeps point RB-GS on that level. `diagnostics.set_pressure_line_relaxation(False)` is
  the point smoother bit for bit; a grid without a triggered level is bitwise unchanged either way.
- **The stage machinery is core's** (`chooseStageTarget`, `makeStageComm`, `RedistributeTopology`;
  proved byte-identical): **do not re-inline any of it**. `Telescope`, the scatter's ADD and the WO-R2
  outflow ghost-plane gather stay here.
- **A weighted level-0 decomposition gets Repartition stages** (gate `test_telescope_mpi` D), not a
  collapse onto one rank. `nLevels = 1` and the GraphAMG bottom do not escape it — do not
  re-recommend them.
- **`rebalance_by_weights` builds the ALIGNED weighted ORB and RETURNS `2^a`; a co-decomposing code
  must use the same weights AND that alignment** (dem `migrate_to_weights(w, align=…)`, as
  `CfdDem.rebalance()` does). Forecast: `flow.predict_hierarchy(..., weights=w)`.
- **`redistribute` must carry all cross-step state and seed derived state AFTER the scatter**
  (gate `test_porous_redistribute_mpi`; a size-preserving rebalance hides a miss).
- Decomposition (`doc/vof_distributed_partition_design.md`, 2026-10): `set_decomposition(0)` (default)
  = AUTO — the legacy aligned ORB when exactly balanced (bit-identical partitions there), else
  coarse-first at depth 5/4 with core's `SplitAxis::Balanced`, else the balance-aware aligned ORB
  if better (coarse-first must nest >= legacy's depth, the aligned one >= min(legacy, 3); depth
  counts blocks >= 4 cells); never cuts an axis the legacy ORB leaves whole, and changes legacy's
  set of cut axes only when legacy max/mean >= 5/4 (WO-D guard, §13.4(2): the uncut axes are the
  levels' wrap axes, which pick the host code paths; 12×2 lost 9 % to them). `set_decomposition(1)` = the legacy
  aligned ORB (pre-2026-10 np > 1 partitions); `L >= 2` the legacy coarse-first search (longest-axis
  split, unchanged: blocks nest for the full depth). Census ctest `decomposition_policy`. Check a combination with
  `scripts/check_decomposition.py` first.

## Velocity solve

Per-component backward-Euler diffusion, RB-GS or a V-cycle, both distributed; operator modes
IBM-periodic (staircase), all-fluid domain-BC, and **mixed**. `bcStencilPath()` and `implicitAdv()`
must agree with the solver in use (unenforced; a mismatch silently made advection explicit).

- `set_velocity_residual_tolerance`: default follows the pressure driver's rtol. **No early return
  for a converged warm start** (it drifts the hydrostatic acid test by 1e-8).
- **The solver is chosen by the PHYSICS, not the configuration** (2026-09-15): `kappa = 1 +
  4·dt·mu·(w_x+w_y+w_z)/rho ≥ 13` (D ≳ 1) → the 3-level V-cycle, else RB-GS. A **correctness**
  threshold (above D≈4 RB-GS stops meeting its tolerance); geometry-independent. Decided at the
  **first `step()`** (`set_solid` resets it). `set_velocity_multigrid_auto(65536, 1 << 23)` = the
  1.0.0 rule, `(0)` disables. Rationale, numbers, exceptions: `doc/velocity_mg_plan.md` (last section).
- **Variable μ: `set_viscous_stress("auto" | "full" | "laplacian")`**, default `"auto"` (WO-7, USER
  2026-10-23): full on the staggered `Solver` when μ is variable, arithmetic, not porous, not moving, else laplacian with a one-time stderr notice; `"laplacian"` reproduces the earlier numbers. Static immersed solids: full stress with the near-wall excess rule (`doc/vof_viscous_stress_solids.md`) (cut-cell solids only; a staircase solid, `cutcell_pressure=False`, keeps main's operator and AUTO = laplacian). The Laplacian form ∇·(μ∇u) imposes the wrong tangential
  stress condition at a μ jump, an h-independent interface force: case A (bubble array, μ ratio 0.1)
  rose about 20 % too fast, Re 24.08 at d/h 10 (Basilisk 23.05 at d/h 10, 21.275 at d/h 40). `"full"` adds
  ∇·(μ(∇u)ᵀ) as conservative MAC stress elements with the bands' own face μ, explicit on uⁿ. Case A at
  d/h 10 then gives Re 21.36 (host). The term is skipped exactly when μ is globally uniform. It refuses
  harmonic face μ, porous momentum, moving scenes and `SolverColocated`. **Never** use the product form
  (∇μ)·(∇u)ᵀ, and never put the term on the Picard iterate. Design `doc/full_viscous_stress.md`; ctests
  `full_stress_operator{,_np2,_np4}`, `ghost_edges_mpi_np{2,4}`; large dt `tests/study/full_stress_large_dt.py`.
  At a VoF interface the face μ itself is the sharp operator by default (Geometric VoF, below).

## Collocated solver (`SolverColocated`)

Read [`doc/collocated_invisible_subspace.md`](doc/collocated_invisible_subspace.md) (mechanism)
before touching this path; `doc/collocated_paper_plan.md` tracks results,
`doc/fluid_only_constraint_plan.md` is the production plan. **The default is AUTO = `"ghost"`** (the
fluid-only scheme, since 2026-08-25). AUTO falls back to `"gauge-exact"` with a stderr notice where
ghost v1 is unsupported: porous, variable-ρ, domain BCs, Chebyshev, exact-crossing / openness
overrides, a fluid-only instrument mode, VoF, and variable density enabled after the geometry; once
taken, the fallback is kept at later geometry builds and rebalances.
Any explicit `set_collocated_scheme` / `diagnostics.set_face_interp` / `set_ghost_projection` /
`set_fluid_only_constraint` disables AUTO; tests and baselines pin schemes explicitly.

- Schemes: `"ghost"` (family-free, no stabilizer; BiCGStab ~2.3–2.7× the pressure stage, ~1.6 KB/cell
  overlay), `"gauge-exact"` (converges, carries an attractor family), `"plain"` (first order, legacy),
  `"embed"` (the Basilisk embed.h port — the accuracy-ceiling candidate; Stokes flow only,
  `step()` raises with advection on). Internals: ref §7.
- **Moving bodies are refused** (`refuseUnsupportedMotion`, ValueError in `set_instance_motion` and `set_scene`): the
  collocated operators have no wall velocity, and the flow near a moving body was wrong with every scheme. The same for
  `Solver` with `diagnostics.set_ghost_projection(True)`, in either order.
- **A scalar without `cutcell=True`, and VoF, beside a solid are refused with the ghost projection** (`ghostTransportPrecheck`,
  ValueError in `step()`, `advance_scalars()`, `advect_vof()`, `advect_vof_blocks()` unless the fluid is at rest): their flux lacks
  the closure terms. A uniform 1 became 0.70 to 1.24, the smallest liquid fraction 0.48 instead of 0.86. A new transport must refuse it too.
- **A scalar without `cutcell=True` needs the openness and a projected face field** (`requireScalarOpenness`,
  `requireScalarFaceField`, RuntimeError): both used to leave it where it was, silently.
- **The face velocities of the ghost projection carry nothing after a change of scheme** (`refuseGhostFaceField`, `ghostFaceField_`):
  every transport that starts from the stored face velocities refuses until the next projection. A new one must call it too.
- MPI validated np = 1, 2, 4 (**np ≥ 16 unresolved**). The mixed `(matrix_order=1, rhs_order=2)` ghost
  mode is **do-not-use**.
- Variable density + surface tension (V8) run **all-fluid** through the mass-adjoint ABC pair
  (`doc/collocated_varrho_forces.md`); immersed solids on that path are the next package
  (`doc/collocated_multiphase_solids_plan.md`). The balanced-force projection defaults ON there.

## Domain boundary conditions

`set_domain_bc(face, type, velocity=…)`, faces `'-x' … '+z'`, types `'periodic'` (default), `'wall'`,
`'inflow'`, `'outflow'`, `'slip'` (mirrors the SDF ghost band; other non-periodic faces get the
constant normal extension). `set_domain_bc_profile(face, profile[Nb,Nc,3])` prescribes an inlet. Only
a TYPE change must precede the geometry; a VALUE update is allowed any time. No immersed solid → use
`set_pressure_geometry(all_fluid_sdf)`. Detail: ref §8 and `doc/cutcell_openbc_convergence.md`.

- **Outlet reversal** is the one conditionally-stable regime: `set_backflow_stabilization` (β = 0.2
  default; β ≥ ½ unconditional), census `diagnostics.outflow_backflow()`, `step()` warns once at β = 0.
- **Rank-aware:** every per-face application is guarded by `touchesGlobalFace`; a multi-rank inlet
  profile goes to each rank as its own slice (no scatter helper).
- `step()` fills the cell body-force and `drag_beta` ghosts right after `updateProperties()` — skip
  either and the first inner plane of every block silently carries half.
- **A solid cutting an open face** (`e144a00`, `test_openbc_solid{,_mpi}`, both grids): SDF ghosts are
  extended, not wrapped; outlet rows carry the aperture; fluid SEALED against an inlet is rejected.
- **The two ends of an axis are ASYMMETRIC and the halo knows nothing about domain BCs**: the high
  boundary plane comes back from an exchange with the OPPOSITE boundary's value. The openness
  (`buildOpennessHighFace`) and the outflow face velocity (`fillVelGhostsTo(..., doOutflow=false)`)
  must both handle it — **fixing either alone makes things worse**. Gate: `test_vof_bc_mpi`'s
  composed budget (`../docs/SCALING_ISSUES.md` #8).
- `max_open_divergence()` measures zero-gradient extrapolation and does NOT decay at a partly blocked
  outlet; `max_open_divergence_projected()` is the residual the projection solved.

## Geometric VoF (`src/vof/`)

PLIC (SZ2000 / Lehmann–Gekle, MYC normals), Weymouth–Yue split advection on its own g=3 block (face
**CFL cap 0.25** and the fixed limit **S ≤ 1/2** on the axis sum near the interface; the sum is what keeps C in [0,1],
1/6 per face in 3-D), height-function curvature, balanced-force CSF, transport through an SDF
solid, contact angles, open boundaries, a per-bubble block container, phase change. `"C"` is an
ordinary `G=2` registered cell field. Entry points: `enable_vof()`, `set_vof`/`get_vof`,
`advect_vof`, `compute_vof_curvature`, `set_surface_tension`, `enable_vof_momentum`,
`set_contact_angle*`, `set_vof_inflow*`, `enable_vof_blocks*`, `enable_phase_change`; censuses and
ablations on `s.diagnostics`. Ref §9; rung record `doc/history/vof_workorders*.md`.

- **`enable_vof()` turns on** the exact level-0 pressure operator and the wisp guard
  `diagnostics.set_vof_wisp_eps` at 1e-8. A gate comparing against a standalone `WyAdvector` must
  copy the knob (`IbmSolver::defaultVofWispEps()`). **`enable_phase_change` sets the wisp eps back to
  0** (incompatible on a curved interface); setting it afterwards is the deliberate override.
- **The capillary step** `capillary_dt()` is **enforced by `step()`** (`set_capillary_cfl`).
- **The WY dilation flag is frozen once per step** (per sweep, exact conservation silently dies); so
  is the momentum-consistency coefficient, which uses donor-cell upwind (MUSCL amplifies density
  ratio). `enable_vof_momentum`: variable ρ, staggered, explicit advection, no solid, not porous.
- **The VoF momentum flux is `'muscl_phase'` by default** (since 2026-10-31,
  `diagnostics.set_vof_momentum_scheme`): per-phase interface-biased MC slopes + a mass-aware cap,
  second order, bounded at any ratio; `'upwind'` is first order. **NEVER a slope of the mixed CV
  velocity without the cap** (`'muscl_mixed'`: wrong limit +3 % at ratio 1e3; why is OPEN, the note's
  emptying-CV diagnosis was refuted by G-D). `doc/vof_momentum_second_order.md` §12.
- **The VoF interface viscous stress is SHARP by default** (`set_vof_viscous_interface("auto" |
  "sharp" | "averaged")`, default `"auto"`, USER 2026-11-04; `doc/vof_sharp_viscous_stress.md`):
  band edges take the row's own PLIC face-fraction μ (implicit band and explicit transpose), plus a
  per-link interface-traction term from a kinked LS fit (τ̂, D̂_nn per interfacial cell) and the
  cell-midsection force of the normal-stress jump, explicit on uⁿ: second order where every average
  (arithmetic, harmonic, 4-cell, sub-cell) is first order on an oblique interface. AUTO = sharp on the
  staggered `Solver` with VoF, μ = LinearMix(C) varying and the full stress active, and no porous
  momentum, moving scene or phase change (static immersed solids: sharp with a 2-cell clearance,
  `doc/vof_viscous_stress_solids.md`); else `"averaged"` (= the earlier operator, bitwise)
  with a one-time stderr notice. `SolverColocated` stays averaged (an explicit `"sharp"` raises
  there, and at `step()` outside the scope or with the harmonic face μ). Read-outs
  `diagnostics.vof_viscous_interface_census()` / `vof_viscous_interface_fit()`. **Edge-owner ties
  are averaged, never broken** (note §5.8–§5.9): each band edge's outputs are the weighted mean over
  the candidate cells whose plane lies within τ₁ = 1e-5 cells of the closest — weight 1 on the
  plateau g ≤ τ₀ = 1e-6, a C¹ smoothstep to 0 at τ₁, the closest always 1 (also at a NaN distance).
  That makes the operator reflection-equivariant (`mirror_symmetry` ≤ 1e-12) and continuous in the
  distances; a single-owner tie-break or a sharp set edge lets round-off switch the operator. Census
  keys `tied_edges` / `blended_edges` / `max_tie_spread` / `min_untied_gap` are INFO. Host cost
  1.11–1.15× a step (band worklists); the owner set adds 1.4 % GPU kernel time on P1 d/h 24 (WO-9e). Not proven: the predictor+projection composite (a layered
  periodic case is unstable at D_hi ≥ 100 sharp, ≥ 1 averaged; note §6.5) and the steady along-mode
  order (§6.8 D, open). Gates `sharp_viscous`, `sharp_viscous_mpi_np{1,2,4}`,
  `vof_viscous_interface_auto`; instruments `tests/study/sharp_viscous/`.
- **Scope — say it to users:** staggered is the reference; collocated is all-fluid, ratio ~10 with
  motion (exact at rest at 1000). Colliding markers are rated since 2026-09-25
  (`doc/vof_overlap_design.md`). **Never assemble the block force from the union colour** (it
  re-creates numerical coalescence); the parked `vof-w4` branch is superseded.

## Cut-cell scalar transport (`add_scalar(..., cutcell=True)`)

Opt-in per scalar, landed on main 2026-10-04. Contract
[`doc/scalar_ibm_design.md`](doc/scalar_ibm_design.md) (Amendments A1–A4, open questions §13); numbers and rulings (D-WO*) in `doc/scalar_ibm_log.md`; state
`doc/scalar_ibm_STATE.md`; the full user-facing summary (method, setters, refusals, traps) is ref
§10. Legacy scalars are untouched (dispatch on the first line of the `advanceScalars` loop; the 12
state hashes are the gate). Second order for every BC, Robin number and conjugate contrast (G1–G8).
`cutcell=` is kept and opt-in in 1.4.0 (§13 Q5/Q7, USER 2026-10-22); making it the default is a new decision after 1.4.0.

- **Refused** (RuntimeError naming the remedy): the collocated `'ghost'` scheme — the
  `SolverColocated` default; collocated open faces; a moving fluid without the cut-cell projection;
  porous continuity; moving scenes; and the rest listed in ref §10.
- **Traps:** Koren bounded only at Courant ≤ ½; steady backflow through `'outflow'` enters at c_i —
  give the fluid an `'inflow'` face; unknowns follow the snapped apertures, not κ; the iteration count
  measures the MG table — **gate and benchmark on boxes with factors of two**; MPI parity gated at
  rtol 1e-13, Koren at 1e-7; steady advection is FOU, Pe_h ≤ 10; contacts/sub-cell gaps unresolved;
  a sample within 1e-9 h of the wall is solid (A4, scalar geometry only); no solids one cell thick with flow.
- **Do not reverse** (register `../docs/decisions/flow.md`, cut-cell scalar entries of 2026-10-04): a
  short or κ-dependent probe; unit storage; the series-resistance / GFM wall flux; coarse wall terms at
  the level's own probe distance or Galerkin RAP; a symmetric surrogate for steady advection; a
  post-solve mass fix-up; Peters' directional one-field conjugate scheme.

## Steady marches (`march_to_steady`)

`peclet.flow.march_to_steady(solver, monitor, rtol=1e-4, max_steps=5000, accelerate=True, …)` returns
a frozen `MarchResult` (`converged`, `steps`, `reason` ∈ {"certified", "max_steps", "diverged"}, …).
Design and numbers: [`doc/steady_acceleration.md`](doc/steady_acceleration.md); full API notes ref §11.
`converged=True` certifies stationarity at this dt, not that a plain march would reach that state.

- The stop instrument is the study's; `accelerate=False` reproduces that march step for step (ctest
  `march_to_steady`). Under MPI `monitor()` must return the same value on every rank.
- Type-II Anderson (`src/anderson_accelerator.hpp`, control `packaging/flow_steady.py`), certified
  on PLAIN steps; deliberately **no instability guard** (a Ritz radius is no stability test here).
- **Scope:** staggered, or collocated `'ghost'`; the rest is refused by name — pass
  `accelerate=False`. Memory 416 B per inner cell at window 5.
- **Checkpoint with `get_field`/`set_field` of u, v, w, p** — not `set_state` (loses P).
- `diagnostics.steady_residual(u, v, w, p)` returns the residual r = K z − b of the steady equations
  the march solves (internal units; staggered Stokes, periodic, single phase; ctest `steady_residual`).

## Steady region solve (`SteadyStokes`; guide and method: `doc/steady_stokes.md`)

`st = peclet.flow.SteadyStokes(s); st.set_region(mask); u, v, w, p, res = st.solve(u, v, w, p)`: the
steady Stokes equations of `steady_residual` on a region's unknowns, every other DoF held at its input
(physical units). FGMRES(40) (`src/fgmres.hpp`, generic) with the lower block-triangular preconditioner of
`src/steady_preconditioner.hpp` (velocity V-cycles at κ ≈ 2e6 on the ALIASED stencil, Darcy-weighted
Schur V-cycle); per-component stop rule and pressure offset in `src/steady_stokes.hpp`. `converged` accepts a component
with tiny data at 1e-13 of the whole right-hand side: read `rtol_met`, `rtol_residual` (components held to
rtol), `floor_residual` and `num_floor_segments` before trusting a small component, or judge the components
yourself from `st.diagnostics.data_norms` and `residual_norms` (last solve, per segment:
`get_component_ids()`, then the faces of none). Tuning, the set-up record and every internal-unit value
live on `st.diagnostics` (`SteadyStokesDiagnostics`, a view as `Solver.diagnostics`).
Refuses, until `set_region` is called again, after set_rho/set_mu/set_dt and after any change of the geometry,
wall slip, partition or momentum stencil: the Solver counts those in `operatorStamp_` (a host integer) — **a new
setter that changes the operator must bump it** and gets a row in `test_steady_stokes_guard.py`. The steady
solver's files: `src/steady_*.hpp`, `src/flow_ibm_steady.hpp`, `src/fgmres.hpp`. Ctests
`steady_stokes`, `steady_stokes_guard`, `steady_stokes*_mpi_np*`.

**The Schur block** (method: `doc/steady_stokes.md`; rejected alternatives: register, "Steady Stokes is
solved directly ..."). Model `'darcy'` (default;
`diagnostics.set_schur_approximation`, `'simple'` = τ = 1, the ablation): D_s⁻¹ plus CutcellMG on the network weights ω
from a set-up probe solve of the velocity block (`probe_cycles`, `probe_residual`). Its inverse is k FCG
iterations (`set_schur_cycles`, default **8**; k = 1 is one V-cycle) with **pocket deflation**
(`src/steady_deflation.hpp`, `set_schur_deflation(threshold θ)`, default **0.1**, 0 = off): pieces of the unknown
pressures over faces w^S ≥ θ·min(D_s), every non-gauge piece a pocket, a Galerkin coarse solve per pocket
group (dense Cholesky factored on the host at set-up and solved on the device, one thread per group, on a
device a team above 32 pockets; a
group > 4096 pockets throws) balanced around the V-cycle; pockets are
identical for every rank count and the apply is bitwise on rerun (`num_deflation_pockets`,
`num_deflation_cells`, `deflation_group_max`, `num_inner_breakdowns`). With one V-cycle and no deflation a 64³ cube-bed region stalled at 400
iterations; at the defaults it takes 46. The CutcellMG coarsening stays the average rule. The IBM rule above holds here
too: **never un-scale by `1/D_rescale`**.

## Open items

**Cut-cell scalar transport — pending FRANK** (evidence `doc/scalar_ibm_STATE.md`):
1. **The conjugate contact model** (§13 Q4): particles in contact do not converge at R/h 8–32 (G13
   conjugate row INFO). Recommended: a body-aware geometry record + a contact conductance.
2. ~~Naming~~ DECIDED 2026-10-22: `set_scalar_residual_tolerance`, `max_iter`, census `num_mg_levels`;
   `cutcell=` kept (Q5), opt-in in 1.4.0 (Q7); the default is a new decision after that release.
3. ~~`uf-outlet-diag`~~ MERGED for 1.4.0 (`doc/uf_outlet_fix.md`, register 2026-10-22): the high-side face
   plane is kept across every face-field ghost fill; the scalar inflow upwinds the prescribed state. Follow-up:
   impose F = u_n·v at the Dirichlet inflow face (the first interior face is gh/6 off on a smooth profile).
   Unchecked (review note): `sadv::koren` (`src/staggered_advection.hpp:17-25`) may be the κ = −1/3 scheme, not κ = 1/3.
4. Also: collocated open faces for cut-cell scalars; the test-battery cadence; tagging core; the
   ScalarMG agglomerated exact bottom (follow-up WO — only a warning exists today); host advance ÷
   projection ≈ 1.05.

**Solver:** intermediate-level MG repartitioning at scale (Repartition fires only for a weighted
`dec0`); coefficient-aware coarsening for high contrast; collocated np ≥ 16; the −9 % drag vs van
Wachem (above); `vof-w4` (superseded, but still holds `quality.yml`'s six clang-format exclusions);
**the collocated face field `uf_` is re-seeded from the cell velocity, not migrated, by
`redistribute`** — a rebalanced collocated run with advection drifts 5.0e-8 in u at np = 1 (so
`balanced_force_mpi`'s rebalance case is Stokes).

**PLANNED — a consistent wall traction** (2026-09-30): the wall shear from the momentum operator's
Robust-Scaled wall reconstruction instead of the central difference in `hydroForceTorque()`
(`src/flow_ibm_hydro.hpp`), so traction → reaction under refinement (M3 paper, `~/Codes/peclet-papers`
PLAN.md D8). Dead end: the one-sided difference over θ (17× too large). Gate and detail: ref §12.
