# Cut-cell walls on the coarse levels of the velocity multigrid: design

**Status:** design, 27 Dec 2026, branch `vmg-sw`, line numbers at `d719ddd`. Not implemented. Off by default. Landing needs a Desk card and a user decision (section 9).
**Evidence:** a numpy model of the V-cycle that gives the rates of flow 1.4.0, with the staircase, within 8e-4 (187 cases, x component, periodic, cubic cells). It is **not the solver**; the first work order tests it against the solver.
Rates and cycles: `tests/study/velocity_mg_sw_model.json`. Model scripts: `scratch/vmg_sw/` of this worktree (not committed), on top of `model/mg.py` of the M3 study.

**Design in five lines.**
1. On levels l >= 1 the staircase is replaced by the Shortley-Weller (SW) stencil: the wall-distance closure of level 0, divided by its row factor D, with the signed distance sampled at the coarse velocity points.
2. Level 0 does not change: stencil, solid pin, clean-fluid mask in both transfers, residual not divided by D, stop test. **Neither registered rejection is reversed.** Largest model rate in the 64 cases: 0.217.
3. The number of levels follows from beta = mu dt/(rho h^2) and from the solid. For beta <= 16 the present three-level staircase runs, bit for bit.
4. A level that does more harm than good is dropped during the solve, on the residual that the stop test computes anyway.
5. Dropping the mask would give 0.103 and a third fewer cycles. It is one mask field, prepared and measured, and left to the user.

## 1. Problem and scope
The release (three levels, staircase) has rates up to 0.97 (measured in the solver, sphere 0.216, N 192), and diverges for a simple cubic sphere at solid fraction 0.216 with five levels. Wanted: at most 0.35 for beta 1 to 1e4 in dense 3-D geometry, on CPU, CUDA and several ranks.
In scope: staggered grid, static or moving immersed solid, constant mu and rho; periodic box first, then domain walls, implicit first-order advection and stretched cells (WO-5).
Out of scope: pressure multigrid, removal of the staircase, the default, AMR, `SteadyStokes` (it keeps its own staircase hierarchy), the message at an early stop (roadmap 1.5).

## 2. Invariants
- Option off: every result bit-identical on CPU and CUDA. FP64. No environment variable.
- Level 0 sets the solution; coarse levels set the rate only. Pinned points are exactly 0. The stop test reads the true level-0 residual, `r = b - A x` with rows scaled by D.
- Convention: `A = idiag I - mu L`, `idiag = rho/dt`; `b_a^l = mu w_a / cfac_a^2` (`w_a` metric weight, `cfac_a` cells of level 0 per coarse cell); W/S/B is the minus side. Distance positive in the fluid; pinned when `s <= 0`.
- Red-black parity on global indices. All decisions (levels, drops) from globally reduced numbers, so every rank takes the same one.

## 3. The design
### 3.1 Coarse signed distance
For component c with offset `off` (staggered: -1/2 on axis c) the coarse point I of level l lies, in level-0 index coordinates of the block, at
`p_a = G + m_a I_a + (m_a - 1)/2 + off_a`, `m_a = cfac_a`. The value is `s_l(I) = ccSampleExt(sdf_, ext0, p)`: one trilinear sample of the solver's cell-centred field, directly from level 0.
- **p is the mean position of the m^3 child points, not the face of the coarse cell.** The transfers average and copy children, so each component is a cell-centred lattice of its own. On the staggered axis `p = G + m I + m/2 - 1`; the coarse face would be `G + m I - 1/2`, half a cell too low for m = 2, and wrong.
- Weights are 0, 1/2 or 1, so the value does not depend on the partition. Inner points need only the ghosts that `sdf_` has. For `m_a = 1` the formula is the level-0 velocity point.
- Then `fill(level, s_l)` once (periodic wrap or halo). On a non-periodic face, afterwards, `fillBcGhost(s_l, ext, G, a, s, 0)`: copy of the inner value, so a fluid point never sees a solid ghost through a domain face; the domain wall has its own rule (3.4).
- Not the average over the block (`restrictAvg` level by level): it adds about `(m^2-1) h^2/(12 R)` at a sphere of radius R and so shrinks the solid; not the coarse volume fraction, which is the staircase.
- A distance that is clipped or not exact still has the right sign; theta then becomes rough and the row falls back towards a staircase with the wall in the middle.

### 3.2 Coarse rows (stored divided by D; no row factor on coarse levels)
```
if s <= 0:  pin = 1, AC = 1, all off-diagonals 0
else:       pin = 0, AC = idiag; per axis a with b = b_a^l, neighbours s-, s+, theta(s') = clamp(s/(s - s'), 1e-4, 1):
  no solid neighbour   AC += 2 b                off- = off+ = -b
  s+ < 0 only          AC += 2 b / th+          off+ = 0,  off- = -2 b/(1 + th+)        (mirrored for s- < 0 only)
  both < 0             AC += 2 b / (th- th+)    off- = off+ = 0
```
This is `ibmFillEntry<0>` + `ibmModifyStencil` divided by `D_rescale` (claim C1); write it directly, without an overlay, and test it against them (U1). `s' == 0` counts as no crossing, as on level 0; the neighbour is pinned.
With implicit advection the row to start from is `buildAdvCoarse`'s (`o-`, `o+` differ). The same closure on a general row, per axis:
`s+ < 0`: `AC -= o+ 2(1-th)/th`, `o- += o+ (1-th)/(1+th)`, `o+ = 0`; both: `AC += o+ (th-+1)(th+-1)/(th- th+) + o- (th++1)(th--1)/(th- th+)`, both 0. Write the kernel in this form from the start; for `o = -b` it gives the table.
The minimum theta is the 1e-4 of level 0. Raising it to 1/2 widens the pores again: 0.276 instead of 0.217.

### 3.3 Transfers
Unchanged code. Level 0: `mulMask` before `restrictAvg`, `prolongMasked`, with `resMask` = clean-fluid mask. Levels l >= 1: plain `restrictAvg` and `prolongAdd`; rows of 3.2 have no coupling to solid points, and the next sweep resets what `prolongAdd` leaves there.
Mask dropped (only if the user decides so): pass `resMask` = 1 - pin instead of the clean mask (still 0 on the held domain face). No other change, no division by D.

### 3.4 Domain walls (WO-5; refused before)
- Tangential components: the wall lies at half a coarse cell on every level; keep today's fold (`+b`), outflow (`-b`) and free-slip rules of `setStaircaseBc` (610).
- **Normal component** at a wall, inflow or free-slip face (types 1, 2, 4): today the coarse zero is at the ghost point, which widens the box by one coarse cell. With the SW rows and that rule the sphere *diverges* on five levels; with the true position the rate is 0.198.
  So treat the face as a crossing in 3.2, with `th- = (m-1)/(2m)` for the first coarse point and `th+ = (m+1)/(2m)` for the last (`m = cfac_c`), on the rank that owns the face (`touches`). For `m = 1` the first point lies on the wall: pin it.

### 3.5 Number of levels, coarsest level, guard
- **Table:** coarsen as `init`/`initMpi` do, but an axis only while at least 4 points remain globally (now 2) and, distributed, every block keeps at least 2. Build the full table once; `nActive` says how many levels a solve uses.
- **From beta:** `plan` = smallest number of levels >= 2 whose coarsest level has `max b_a^l <= idiag` over the coarsened axes (then eight sweeps solve it), or the whole table. 64^3: 3 levels for beta <= 16, 4 for <= 64, then 5.
- **beta <= 16 (plan <= 3) with the mask kept:** run `setStaircase` with 3 levels, the release. There, at N 64, the staircase needs 7 to 12 cycles, the SW rows with mask 7 to 14.
- **Unresolved solid, before the solve:** count the pinned points per component and level (one `MPI_Allreduce` per geometry). If level 0 has solid, remove *trailing* levels without a pinned point. A level without solid above one with solid may stay.
- **Coarsest sweeps:** `min(32, 8 * 4^k)`, k = levels missing against `plan` on the global grid (removed, dropped, or refused by the block rule).
- **Drop during the solve** (residual mode only), after cycle k with `r_k > max(resTol, 1e-12) * bnorm` and `nActive > 2`: if `r_k >= r_{k-1}`, or `r_k > 0.7 r_{k-1}` in two consecutive cycles, then `nActive -= 1`, sweeps as above, continue with the current x.
  The existing stagnation stop is evaluated only in a cycle without a drop, so roadmap 1.5 can put its message there. The lower count is kept per component until the hierarchy is rebuilt or the option is set again. One line on stderr (rank 0) at the first drop.
  Threshold 0.7, not 0.5: at 0.5 a dilute sphere loses levels that it needs (0.97 instead of 0.60).

| Model, beta 1e4, N 64, mask kept, rule above | rate / cycles | without the drop |
|---|---|---|
| 64 random spheres, phi 0.05 (radius 3.7 cells) | 0.13 / 18, two levels dropped | diverges |
| 64 random spheres, phi 0.15 | 0.32 / 26, one dropped | 0.76 / 94 |
| plate, 2 cells thick | 0.48 / 36 | 0.95 / >200 (five levels) |
| one sphere, phi 0.05 / 0.01 | 0.29 / 23, 0.60 / 53 | same |

### 3.6 What the option does with other settings
| Setting | Behaviour |
|---|---|
| components x, y, z | same formulas through `off`; model y, z in the beds: at most 0.195 |
| stretched cells, semi-coarsening | formulas hold (theta is a ratio along one axis, `b_a` per axis); **not in the model**: refused until gate G13 passes |
| domain walls; implicit first-order advection | refused until WO-5; advection has no model evidence, G10 decides |
| moving solid | distance and counts are recomputed when `sdf_` changes; wall velocity enters the right-hand side only |
| collocated grid, variable mu or rho, drag, porous, wall slip length > 0, Chebyshev smoother | refused: `std::invalid_argument` that names the setting, at the first `step()` before any field changes |

### 3.7 Cost
Exchanges per cycle: 10 per level plus 16 on the coarsest, so 56 with 5 levels against 36 now. Nothing else is added per cycle. Per geometry: 3 (levels - 1) exchanges and one reduction. Memory: `s_l` for three components, 0.43 values per cell.
Per solve the rows of l >= 1 are rebuilt (1/7 of the points of level 0, no trilinear sample), but `ibmVolfrac` and the copy of theta on level 0 are not needed. Rows cannot be kept: the three components share the seven arrays.

## 4. The two registered rejections
Largest rate / sum of cycles over the 64 cases (two spheres, two beds; beta 10, 100, 640, 1e4; N 64, 128; from rest and random), SW rows, down to 4^3. Release with three levels: 0.94 / more than 2100.

| Level-0 residual at cut points | correction into cut points | true distance | distance >= 1/2 cell |
|---|---|---|---|
| **masked** | **masked** (reverses nothing) | **0.217 / 888** | 0.276 / 855 |
| masked | added | 0.170 / 726 | 0.270 / 709 |
| passed as it is (scaled by D) | masked | 0.154 / 740 | 0.277 / 681 |
| passed as it is | added (**mask dropped**) | **0.103 / 609** | 0.287 / 627 |
| divided by D | masked | 0.156 / 745 | 0.277 / 708 |
| divided by D | added (reverses both) | 0.099 / 601 | 0.286 / 626 |

**The design takes the first row with the true distance.** It meets 0.35 with a margin; its price is 46 % more cycles than with the mask dropped. The rate grows slowly with N: 0.200, 0.217, 0.227, 0.245 at N 64, 128, 192, 256 (not every case at 192 and 256).

**(a) "Never un-scale the residual by 1/D"** (register: *IBM velocity-MG must NEVER un-scale...*). *Old reason:* D goes to 0 for slivers, so the division amplifies rows at the wall; it came from an attempt to cure a 2-4 % drag bias that unmasked transfers caused.
*Does it hold here?* The amplification does not occur after a red-black sweep (C6). Measured in the model: walls 1e-6 cells beside a lattice plane, so that D = 1e-4 in every wall row: 0.113 with and 0.122 without division. *But the division gains nothing* (0.099 against 0.103), and with the mask kept it has no effect at all, because D = 1 outside the mask.
**Not reversed, no request.**

**(b) "The mask is required; without it the cycle diverges at dt = 200 even at one coarsening level"** (register: *Clean-fluid-interior mask required...*, *Couple-partial-cells...*; `doc/velocity_mg_plan.md`, dead end (b)).
*Old reason, checked in git:* the test is in `4210407` (17 June 2026, 01:56), with area fractions as coarse coefficients. In that code the V-cycle had no pin: solid points of level 0 were live rows `1 + 6 beta`, while solid coarse cells were identity rows whose value is the restricted residual.
`694ea7d` had pinned the solid in the plain sweeps only. The pin entered the V-cycle with the staircase in `20b91e9`, seven hours later. That commit reports all its variants with the mask on, and repeats the sentence about dropping it as a general rule. The switch still existed until `5edc8fa`, so a test without the mask may have been made; I found no record of one.
*The old configuration in the model* (N 64, no mask, rate of the residual in the fluid rows):

| | two levels, beta 20 / 40 / 320 | four levels, beta 20 / 40 / 320 |
|---|---|---|
| phi 0.52, area fractions, solid rows live (June) | **1.52 / 2.14 / 3.15** | 1.57 / 2.37 / 5.96 |
| the same, solid pinned | 0.73 / 0.87 / 1.02 | 1.12 / 1.82 / 4.89 |
| phi 0.52, staircase, solid pinned | 0.49 / 0.65 / 0.84 | 0.20 / 0.25 / 0.40 |
| phi 0.216, area fractions, solid rows live (June) | 0.91 / **1.07 / 1.26** | 1.10 / 1.68 / 4.02 |
| the same, solid pinned | 0.45 / 0.70 / 0.90 | 0.80 / 1.30 / 3.26 |
| phi 0.216, staircase, solid pinned | 0.52 / 0.70 / 0.90 | 0.16 / 0.20 / 0.34 |
| phi 0.216, SW rows, solid pinned | 0.50 / 0.69 / 0.91 | 0.08 / 0.08 / 0.23; 0.39 at beta 1e4 |

dt = 200 of June is beta 20. The model reproduces "diverges at one level" there for phi 0.52; for phi 0.216 it diverges at one level only from beta 40.

So the model shows two causes. Live solid rows against identity rows diverge at one level, whatever the depth (C7). The area-fraction operator has no wall resistance and diverges also when pinned: on four levels from beta 20 to 320, on two levels only marginally (1.02). Both are absent today. This is model evidence; the solver itself was not run without the mask, which is what G11 does.
*How flow carries solid points today:* pinned to 0 in the smoother (`ibmRbgsStencilColor`, `pin`) and in the residual (`residualVarPin`, 38) on all levels, in the periodic and the mixed staircase path. The model does the same. Exception: `buildUpwindCoarse` (periodic, implicit advection) switches pin and mask off, with live rows on all levels; the option does not use it.
**Not reversed in this design.** If the user wants the faster version, this section and gate G11 are the basis for the new decision.

## 5. Derivation, claim by claim
Assumptions A1: the distance is linear along a coarse edge that crosses the wall. A2: mu, rho constant, no advection. A3: exact arithmetic, unless stated.
- **C1 Rows.** The parabola through (-1, u-), (0, u), (th, 0) has second derivative `2 u-/(1+th) - 2u/th`; through (-th-, 0), (0, u), (th+, 0) it is `-2u/(th- th+)`. With A1 this gives 3.2, equal to level 0's closure divided by D. *Check:* U1. Confirmed independently (`peclet-papers/work/M3/DERIVATION_CHECK_2026-12-27.md`, items 1, 2, 5).
- **C2 Sign and dominance** (A2). Off-diagonals are <= 0; the row sum is `idiag` plus, per axis, 0, `2b/(th(1+th)) >= b` or `2b/(th- th+) >= 2b`. So every level is a strictly dominant M-matrix: `A_l^-1 >= 0`, `|A_l^-1|_inf <= dt/rho`, red-black sweeps converge. It is not symmetric. Confirmed independently (same file, items 3, 4), also for unequal cells. *Without A2:* with implicit upwind fluxes dominance also depends on the discrete divergence of the coarse advecting velocity (item 8), so WO-5 must count the non-dominant rows.
- **C3 Solution.** If r = 0 at all unpinned points, the correction is 0 for any coarse operator, mask or depth. Changing `nActive` during a solve only changes the iteration that starts from the current x.
- **C4 Correction factor.** Let phi be an eigenvector of the unscaled level-0 operator with eigenvalue lam_0, smooth enough that the transfers reproduce it, with eigenvalue lam_l on level l, solved exactly. The correction is `(lam_0/lam_l) phi`, so the error is multiplied by `1 - lam_0/lam_l`; above lam_0/lam_l = 2 it grows. *Check:* the study's `spectrum.py`, `slowmode.py`.
- **C5 Staircase against SW.** For a gap W and large beta, lam ~ W^-2. The staircase puts the zero at the first solid *point*, on average H/2 behind each wall: lam_0/lam_l ~ (1 + H/W)^2, equal to 2 at H = 0.41 W. SW leaves an error O((H/W)^2) with no shift. Measured on 32^3 to 4^3, sphere 0.216: staircase 1.07, 1.15, 1.46, 3.37; SW 1.00, 1.01, 1.05, 1.22.
- **C6 Residual and D.** The coarse rows approximate the unscaled equation, so the consistent coarse right-hand side is the average of r/D. After a red-black sweep the second colour has r = 0 and at the first colour `r_i/D_i = -sum off_ij dx_j` with `|off_ij| <= 2b/(1+th)`, so `|r_i/D_i| <= 6b max|dx|`: no factor 1/D. This needs Gauss-Seidel; it fails for Jacobi or Chebyshev. Passing r instead weights cut points by D <= 2: a rate effect only.
- **C7 June 2026.** On an identity row the coarse value is the restricted residual, lam e for an error e of the live solid block. The error becomes `(1 - lam) e` with lam up to 1 + 12 beta, and four sweeps do not remove the middle of that spectrum. No coarser level enters. *Check:* `fluidonly.py`: at one level and beta 20 and 40, pinning alone removes the divergence.
- **C8 Pores lost on a coarse grid** (heuristic). A mode confined to pores n points wide in one direction has the Jacobi factor `(2 + cos(pi/(n+1)))/3` for large beta; four red-black sweeps multiply it by the 8th power: 0.23 for n = 2, 0.04 for n = 1. A coarser level that misses the pore (lam_0/lam_l = 5.8 on 4^3 in bed 0.45) acts on that remainder only. *Check:* beds down to 4^3 with an exact coarsest solve: at most 0.10 (study, mask dropped).
- **C9 Bodies lost on a coarse grid.** Around isolated bodies the slow mode fills the box and no smoother damps it. Without a pinned point lam_l = idiag, so the cycle diverges once lam_0 > 2 idiag. Bodies hit by chance give too little drag as well (random spheres, phi 0.05, R/H = 0.23), so a count of pinned points is not enough: hence the drop. *Check:* table in 3.5.
- **C10 Mask kept** (heuristic). Cut points keep the error that the smoother leaves, next to corrected neighbours: a rough band that the next sweeps reduce by a factor that does not depend on beta. Measured 0.15 to 0.25, against 0.10 without the mask.

## 6. Changes per file
| File | Change |
|---|---|
| `src/mac_velocity_mg.hpp` | kernels `sampleCoarseDistance`, `buildCutCellRows` (writes pin as well); `Level::sd[3]`, allocated on first use; `setCoarseDistance(comp, sdf0, off)`; `setCutCell(comp, solid0, resmask0, nu_dt, idiag)`; `nActive_` in `vcycle` (912: `L + 1 == nActive_`, default all levels), kept count per component, drop in `solve`; `minPoints` (default 2) and `minBlock` (default 1) in `init`/`initMpi` |
| `src/flow_ibm.hpp`, `_core.hpp` | `vmgCoarse_`, `setVelocityMgCoarse(mode, maxLevels, keepMask)`, a function that returns the reason for a refusal; `smoothComp` 1952 (periodic), 1855 (WO-5): choose `setStaircase` or `setCutCell` |
| `src/flow_ibm_geometry.hpp` | `setSolidDevice` (134) marks the coarse distances stale; `initVelocityMg` (353) builds the full table when the option is on |
| `src/flow_bindings_tuning.hpp` | `diagnostics.set_velocity_mg_coarse("staircase" or "cut_cell", max_levels=0)`; `diagnostics.velocity_multigrid_levels()` returns the levels used per component |

`set_velocity_multigrid` keeps its signature; its `levels` belongs to the staircase. The option does not choose the solver: AUTO and explicit choice stay as they are. Do not use `bindFineStencil` (562) here: the next `setFineStencil` would copy into the solver's own arrays.

## 7. Rejected
- **W-cycle on the staircase** (0.227; 0.24 at N 192; no new operator): level l is visited 2^l times. Seven levels at N 256 mean 126 visits of coarse levels per cycle, each about ten exchanges or some forty GPU kernels.
- **Threshold 3/4 in the staircase:** 0.364, misses the gate, and empties narrow pores. **Distance >= 1/2 cell:** section 4.
- **Always down to 4^3:** wrong for small bodies (3.5), and wasted latency for small beta. **Count of pinned points as the only guard:** C9. **Exact coarsest solve:** makes an unresolved level worse (phi 0.01 on 4^3 diverges in 2 of 8 cases).
- **GMRES around the cycle, now:** 0.05 to 0.06 in the model down to 4^3, also at phi 0.01, but ten more vectors and reductions in every cycle. Revisit when drops occur in production runs.
- **Gathering the coarse levels on one rank:** no need shown up to 8 ranks; revisit if G8 shows more than 15 % of the momentum time below 16^3.
- **Galerkin coarse operators:** 27 points, eight colours, and the rows are not symmetric.

## 8. Work orders and gates
Hours are elapsed time for one engineer agent with builds and runs; they are my judgement, not measured (known: the six long ctests alone take 20 to 35 min each).
1. **WO-1, model against solver (host, one rank, periodic; 2 h).** Kernels, `setCoarseDistance`, `setCutCell`, `nActive_`, the setter with `max_levels` and a branch-only `keep_mask`; no rule, no drop. New `tests/kokkos/test_velocitymg_cutcell.cpp` (U1, U2) and `tests/study/velocity_mg_cut_cell.py` (method of the study's `r3_case.py`: repeat the solve with 1, 2, 3... cycles; bed centres as a small JSON). *Accept:* U1, U2, G1, G3, G11. **If G1 fails, stop and report; nothing below starts.**
2. **WO-2, the rule (2 h).** 3.5 and 3.6, stale flag, refusals, read-back. *Accept:* G2, G4, G5, G9 (host), G12.
3. **WO-3, ranks (1.5 h).** Halo of `s_l`, reduction of the counts, `minBlock`. Extend `velocitymg_mpi` with a sphere. *Accept:* G6, G9 at np 2.
4. **WO-4, CUDA and cost (2 h, GPU 1 h; not before 28 December 12:00).** *Accept:* G7, G8, G9 (CUDA).
5. **WO-5, domain walls, advection, stretched cells (3 h).** 3.4 and the general row; one commit each. *Accept:* G10, G13. A case that fails stays refused; that does not block the rest.
6. **WO-6, closing (3 h, mostly ctest).** Full ctest, `reviewer` on the diff, user guide text, register entries (below), then the card. Landing is by `trs2-peclet`.

| Gate | Criterion, fixed now |
|---|---|
| U1 | rows of 3.2 against `ibmFillEntry` + `ibmModifyStencil` divided by D, 1e4 random distance sets incl. slivers and both-sided cuts: relative difference <= 1e-12; row sums as in C2 |
| U2 | coarse distance of a plane: equal to the plane's value at the p of 3.1 to 1e-13, for x, y, z and cfac (2,2,2), (4,4,4), (2,2,1); periodic ghosts equal the wrapped values |
| G1 | N 64, beta 1e4, x component, from rest / random, within **0.03** of: sphere 0.216: 3 levels 0.789 / 0.789, 5 levels **0.198 / 0.194**; bed 0.45: 3 levels 0.181 / 0.186, 5 levels 0.181 / 0.186. Mask dropped: 0.789 / 0.789, 0.101 / 0.078, 0.092 / 0.071, 0.092 / 0.071 |
| G2 | the 64 cases (`cases64`, "mask kept", for beta >= 100; beta 10 runs the staircase): each rate **<= 0.35** and within 0.03 of the model, cycles within 1; at beta 10 the option equals option off (G9) |
| G3 | sphere 0.216, 5 levels, beta 1e4: staircase diverges (1.19 in the release), the option converges to 1e-10 in <= 18 cycles |
| G4 | four geometries, N 64, beta 10 and 1e4, both solvers to residual 1e-12 (Gauss-Seidel cap 1e5 sweeps): `max abs(u - u_GS) <= 1e-10 max abs(u_GS)` |
| G5 | y and z in both beds, beta 100 to 1e4: <= 0.35 and within 0.03 of `components` |
| G6 | 1, 2, 4, 8 ranks, N 64 and 128, sphere 0.52 and bed 0.60, beta 100 and 1e4: same levels and cycles; `VelocityMG` alone as tight as `velocitymg_mpi` is now; solver velocities within 1e-11 of one rank. Where blocks forbid a level: <= 0.45 |
| G7 | CUDA against host, cases of G4: same cycles, velocities within 1e-11 relative |
| G8 | time per step, N 128 (host, 4 cores) and 256 (CUDA), sphere 0.216 and both beds: beta 1 and 10: <= 1.10 of the release (expected 1.00: same path); beta 100: momentum time <= 1.10; beta 1e4: momentum time <= 0.75 in bed 0.45 and <= 0.35 for the sphere (release with its cycle cap raised to 200) |
| G9 | option off against `d719ddd`: all hashes of `state_hash.py`, plus four new states (explicit multigrid at beta 10 and 1e4 in a periodic bed, solid with domain walls, implicit advection), host np 1, 2 and CUDA. Option on at beta 10: equal to option off |
| G10 | sphere 0.216 and bed 0.45 between walls, normal and tangential component, beta 640 and 1e4: <= 0.35, within 0.03 of `walls_*` (`K` + `sw`). With implicit advection at cell Reynolds numbers 1 and 10: <= 0.35, else refused |
| G11 | mask off, **one** coarsening level, phi 0.5236 and 0.216, beta 20 and 40: converges, rate <= 0.75 (June: divergence) |
| G12 | rule of 3.5, beta 1e4: 64 spheres at phi 0.05 end with 3 levels in <= 25 cycles; at 0.15 <= 30; plate of 2 cells <= 45; sphere 0.01 <= 60 |
| G13 | sphere 0.216 with h_z = 2 h_x and h_z = h_x/2, beta 1e4 on the smallest spacing: <= 0.35, else refused |

The gates must be able to fail: once, with theta set to 1 in the rows, G1 must miss for the sphere on 5 levels; once, with the level-0 pin removed, G11 must miss.

**Register entries at landing** (text for `docs/decisions/flow.md`): (i) *Cut-cell walls on the coarse velocity levels, optional*; supersedes "staircase is the ONLY IBM coarse op" in part; the default stays. Rejected: W-cycle, threshold 3/4, distance >= 1/2, division by D (no gain).
(ii) *Scope of the mask rule*: the divergence of June 2026 needs live solid rows or a coarse operator without wall resistance; the mask stays unless the user decides Q1 otherwise.

## 9. Risks and open questions
| | Question | Needs | Default |
|---|---|---|---|
| Q1 | Drop the mask? 0.103 instead of 0.217, 12 instead of 18 cycles at worst, one operator for all beta. It reverses rejection (b) | **user**, after G1 and G11 | keep the mask |
| Q2 | Roadmap 1.6 asks for a rate of at most 0.15; the version with the mask does not reach that (0.217) | **user** | gate 0.35 with the mask, 0.15 if Q1 is yes (N <= 128) |
| Q3 | Public name | **user** | `diagnostics.set_velocity_mg_coarse("cut_cell")` |
| Q4 | Latency of the deep levels on GPU and ranks | fact: G8 | as designed; if it misses, end at 8^3 with 32 sweeps for beta < 1e3 |
| Q5 | Rate at N >= 512 with the mask (0.245 at 256, growing) | fact: one GPU run at N 384 | accept up to 0.35 |
| Q6 | Dilute arrays, phi <= 0.01 at beta 1e4: 0.60, so the cap of 40 cycles stops at about 1e-9 | fact: direct solve on 8^3, or GMRES | documented limit; the staircase has 0.81 to 0.87 there with four or five levels |
| Q7 | C1 and C2 have an independent check; C4 to C10 do not. C8 and C10 are heuristics | fact: `derivation-checker` on C4 to C7 and C9 | start WO-1 at once: it tests the outcome directly. Have the check done before WO-2, which builds the rule on C5 and C9 |

Not modelled: unequal cells, advection, float32 rows, times, more than one bed per solid fraction, the coupling with the projection. The remaining risk is in the solver, not in the rule: that is what WO-1 is for.
