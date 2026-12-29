# Cut-cell walls on the coarse levels of the velocity multigrid: design

**Status:** implemented as `diagnostics.set_velocity_mg_coarse("cut_cell")`, off by default, 29 Dec 2026 (design: revision 3, 27 Dec). WO-1 to WO-5 are done, except implicit advection: it misses G10 and is refused (3.6). Functions are named without line numbers. Where the code differs from the design as first written, the text says so. Landing needs a Desk card and a user decision (section 9).
**Evidence:** a numpy model of the V-cycle that gives the rates of flow 1.4.0, with the staircase, within 8e-4 (187 cases, x component, periodic, cubic cells). It is **not the solver**. WO-1 found the solver equal to it within 2e-4 for the plain cycles with SW rows (16 cases); WO-2 the same for the recombined cycles (G2: the same number of cycles in 48 of 48 cases).
Rates and cycles: `tests/study/velocity_mg_sw_model.json`. Model scripts: `scratch/vmg_sw/` of this worktree (not committed), on top of `model/mg.py` of the M3 study. `check/` is `peclet-papers/work/M3/vmg_sw/check/` (independent check).

**Design in five lines.**
1. On levels l >= 1 the staircase is replaced by the Shortley-Weller (SW) stencil: the wall-distance closure of level 0, divided by its row factor D, with the signed distance sampled at the coarse velocity points.
2. Level 0 does not change: stencil, solid pin, clean-fluid mask in both transfers, residual not divided by D, stop test. **Neither registered rejection is reversed.**
3. The number of levels follows from beta = mu dt/(rho h^2) alone. For beta <= 16 the present three-level staircase runs, bit for bit.
4. Above that, the cycles are recombined: each step minimises the correction over the last few cycles. The 2-norm of the correction can then not grow, whatever the coarse levels do, but it can stand still far above the tolerance (3.6). No level is ever removed or dropped. Cost: one reduction per cycle, and 80 bytes per cell of arrays that are mostly borrowed (3.7).
5. Model, 64 cases: largest rate 0.087, at most 13 cycles to 1e-10 (plain cycles 0.217 and 18). Hold-out set of 104 other cases: all converge, at most 21 cycles; plain cycles on the same levels diverge in 30 of them. All these boxes coarsen on every axis; with an odd or thin axis it takes many more cycles, or stalls (3.6).

## 1. Problem and scope
The release (three levels, staircase) has rates up to 0.97 (measured in the solver, sphere 0.216, N 192), and diverges for a simple cubic sphere at solid fraction 0.216 with five levels. Wanted: at most 0.35 for beta 1 to 1e4 in dense 3-D geometry, on CPU, CUDA and several ranks.
In scope: staggered grid, static or moving immersed solid, constant mu and rho; periodic box first, then domain walls and stretched cells (WO-5). Implicit first-order advection was in scope too, but missed its gate.
Out of scope: pressure multigrid, removal of the staircase, the default, AMR, `SteadyStokes` (it keeps its own staircase hierarchy), the message at an early stop (roadmap 1.5).

## 2. Invariants
- Option off: every result bit-identical on CPU and CUDA. FP64. No environment variable.
- Level 0 sets the solution; coarse levels and the recombination set the rate only. Pinned points are exactly 0. The stop test reads the true level-0 residual, `r = b - A x` with rows scaled by D.
- Convention: `A = idiag I - mu L`, `idiag = rho/dt`; `b_a^l = mu w_a / cfac_a^2` (`w_a` metric weight, `cfac_a` cells of level 0 per coarse cell); W/S/B is the minus side. Distance positive in the fluid; pinned when `s <= 0`.
- Red-black parity on global indices. All decisions (levels, window, stop) from globally reduced numbers, so every rank takes the same one.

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
With implicit advection (refused, 3.6; not in the code) the row to start from would be `buildAdvCoarse`'s (`o-`, `o+` differ). The same closure on a general row, per axis:
`s+ < 0`: `AC -= o+ 2(1-th)/th`, `o- += o+ (1-th)/(1+th)`, `o+ = 0`; both: `AC += o+ (th-+1)(th+-1)/(th- th+) + o- (th++1)(th--1)/(th- th+)`, both 0. For `o = -b` it gives the table, which is what `buildCutCellRows` contains.
The minimum theta is the 1e-4 of level 0. Raising it to 1/2 widens the pores again: 0.276 instead of 0.217.

### 3.3 Transfers
Unchanged code. Level 0: `mulMask` before `restrictAvg`, `prolongMasked`, with `resMask` = clean-fluid mask. Levels l >= 1: plain `restrictAvg` and `prolongAdd`; rows of 3.2 have no coupling to solid points, except to a point exactly on the wall (`s' = 0`); what `prolongAdd` leaves there is read once before the next sweep resets it (rate only).
Mask dropped (only if the user decides so): pass `resMask` = 1 - pin instead of the clean mask (still 0 on the held domain face). No other change, no division by D.

### 3.4 Domain walls
- Tangential components: the wall lies at half a coarse cell on every level; keep today's fold (`+b`), outflow (`-b`) and free-slip rules of `setStaircaseBc` (`foldDomainFaces`).
- **Normal component** at a wall, inflow or free-slip face (types 1, 2, 4): today the coarse zero is at the ghost point, which widens the box by one coarse cell. With the SW rows and that rule the sphere *diverges* on five levels; with the true position the rate is 0.198.
  So treat the face as a crossing in 3.2, with `th- = (m-1)/(2m)` for the first coarse point and `th+ = (m+1)/(2m)` for the last (`m = cfac_c`), on the rank that owns the face (`touches`). For `m = 1` the first point lies on the wall: pin it.
  In the code (`setDistanceGhosts`) the ghost value of the coarse distance puts its zero at these places; the rows need no case of their own.

### 3.5 Number of levels, and recombination of the cycles
- **Table:** coarsen as `init`/`initMpi` do, but an axis only while at least 4 points remain globally (the release: 2) and, distributed, every block keeps at least 2 (the release: 1): `VelocityMG::CoarsestSize`. Build the full table once; `nActive` says how many levels a solve uses.
- **From beta:** the smallest number of levels >= 2 whose coarsest level has `max b_a^l <= idiag` over the axes, or the whole table (`velocityMgLevelsFromDiffusion`; on stretched cells the axes coarsen as in the hierarchy). 64^3: 3 levels for beta <= 16, 4 for <= 64, then 5. The solid plays no role: a level without a solid point stays. Coarsest level: 8 sweeps, always.
- **The rule asks for 3 levels or fewer (beta <= 16):** run `setStaircase` with 3 levels, the release, without recombination. There, at N 64, the staircase needs 7 to 12 cycles.
- **It asks for more:** SW rows, and the V-cycles G are recombined, also when the decomposition allows only 2 or 3 levels. `f(x) = G(x) - x` is zero only at the solution. State: a point `xb`, its correction `f`, and up to M = 4 stored pairs `(p_j, y_j)` with `c_j = <y_j,y_j>`.

```
x0 = x;  window empty;  count = 0 (cycles since the last new minimum of max|r|, updated with r)
cycle k = 1, 2, ...:
  x = V-cycle(x);  r = b - A x;  stop test on r (below)          as now; the result of a solve is always the output of a cycle
  k == 1:  xb = x0;  f = x - x0;  continue
  y = f - (x - (xb + f))                                          the change of the correction over the step p = f
  one reduction over the owned inner cells:  a_j = <y,y_j>,  s = <y,y>,  t = <f,y>
  if s == 0 or count == 4:
      if this branch was already taken since the last new minimum:  end the solve, not converged
      xb = xb + f;  f = x - xb;  window empty;  count = 0;  continue        the state of k = 1 for the cycle just run; no extra cycle
  if this was the last allowed cycle: continue                     (x stays the output of the cycle)
  s' = s - sum a_j (a_j/c_j);   if s' < 1e-12 s:  empty the window, s' = s
  p = f - sum (a_j/c_j) p_j;   y = y - sum (a_j/c_j) y_j;   alpha = t / s'
  xb += alpha p;   f -= alpha y;   x = xb + f
  if the window holds M pairs: empty it;   store (p, y, s')
```
- **Why it is safe** (C11): `|f|_2` cannot grow in exact arithmetic. The 1e-12 is rounding of the single reduction, not a tuned value: 1e-10 to 1e-14 give the same cycles. At 1e-8 one test stalls.
- **Stop** (`VelocityMgStop`): `max|r| <= resTol m` or `<= 1e-14 m`, with `m = max(max|b|, max|A x0|)`, as now. The rule `r_k >= r_{k-1}` must not be used on this path: r rises for a cycle in good solves, and the rule then returns a wrong velocity. No new minimum of `max|r|` in 4 cycles: restart once as at k = 1; if 4 more cycles bring no new minimum, end the solve as not converged. The longest run without one in a converging solve was 2 on the levels of this section (about 250 solves), but with 2 levels or bad coarse levels `f` drifts far enough to stand still above the tolerance, and the restart cures that (`peclet-papers/work/M3/vmg_sw/C11_CHECK_2026-12-27.md`, 4). A solve ended above the tolerance sets `lastStallResidual`; `step()` warns unless the residual is at round-off (`checkMomentumExit`). Running out of cycles is not reported, as in the release: `last_momentum_residual()` tells (3.6).
  `r` exists for `resTol > 0` only. For `resTol = 0` the solve ends as now, on the update criterion or the number of cycles; the branch is then taken for s == 0 only and never ends the solve.
- **Kernels:** two on level 0 per cycle, inner cells only (the next sweep fills the ghosts): one with the M + 2 sums, one that forms p, y, xb, f and x in one pass (read all stored values of a cell before writing the slot). Staggered components one after another, so one set of 2 + 2M = 10 arrays serves all. `CycleRecombination::begin` takes arrays that are idle during the momentum solve and allocates the rest.
- **Reproducible** like the pressure PCG: the sums depend in the last digits on the number of ranks and threads. Runs with the option off, or with beta <= 16, keep their bit identity.

| Model, beta 1e4, N 64 unless stated, from rest: cycles to 1e-10 | this design | plain cycles, same levels | release |
|---|---|---|---|
| 64 random spheres, phi 0.05 / 0.15 | 18 / 14 | diverges / 94 | 34 / 34 |
| plate of 1 / 2 / 3 cells | 14 / 14 / 13 | diverges / > 200 / 52 | 193 / 187 / 180 |
| fibres, phi 0.01 / 0.02 | 13 / 15 | 67 / > 200 | > 200 / > 200 |
| one sphere, phi 0.002 / 0.01 / 0.216 | 13 / 13 / 11 | 83 / 42 / 17 | > 200 / > 200 / 99 |
| bed 0.45 | 10 | 15 | 28 |

**Tests of the rule.** *Criterion, fixed by the coordinator before the work:* at most 1.1 times the cycles of the better of "plain, same levels" and "release", never divergence. *Tuning set* (14 geometries x 2 starts, beta 1e4): no miss, at most 18 cycles.
*Hold-out set,* listed before the first run, rule frozen: 24 other geometries (random and two-size spheres with another seed, other positions and fractions, crossing cylinders, plates, a plate with a hole, slots, a cavity) x beta 300 and 1e4 x 2 starts at N 64, and 8 at N 128: **104 of 104 converge, no miss, at most 21 cycles**, largest rate over the last five cycles 0.31 (six crossing cylinders, phi 0.03). **This holds only for boxes that coarsen on every axis**, as all boxes of both sets do (cubic, N 64 or 128); 3.6 has cases with an odd or a thin axis. Plain cycles diverge in 30 of these, the release in 4, and it does not finish in 200 cycles in 16 more.
*Deliberately bad coarse levels* (staircase to 4^3, exact coarsest solve, area fractions; 48 runs; plain cycles diverge in three quarters of them): all converge, at most 55 cycles.
*Too few levels* (a decomposition that forbids coarsening), beta 1e4, N 64: with 3 levels 10 to 26 cycles, with 2 levels 12 to 67.
**The recombination does most of the work.** With the present staircase in place of the SW rows, on the same levels, it gives at most 17 cycles and rate 0.221 in the 64 cases; the SW rows save a further 18 % of the cycles for beta >= 100. On the hold-out set at N 64 the staircase needs 1472 cycles in total against 1126, at most 30 against 21, and misses the criterion in 5 of 96.

### 3.6 What the option does with other settings
`velocityMgCoarseRefusal` decides. A refused setting raises `std::invalid_argument` (Python: `ValueError`) that names it, at the first `step()` and before any field changes.

| Setting | Behaviour |
|---|---|
| components x, y, z | same formulas through `off`; model y, z in the beds: at most 11 cycles, as x |
| moving solid | the distance is recomputed when `sdf_` changes; wall velocity enters the right-hand side only |
| stretched cells, semi-coarsening | supported (theta is a ratio along one axis, `b_a` per axis); G13 (aspect ratio 2) passes with 15 or 16 cycles. Not in the model. **At a large aspect ratio the solve can stall**: in a scan at N 16 and 32 with beta 1e4 and 1e6 on the smallest spacing, 0 of 80 cases at aspect ratio 4 (z), 24 of 80 at 16 (z) and 10 of 80 at 8 (y and z) were given up above the tolerance, some with a residual larger than at the start. The release does not converge in these 34 cases either. `step()` warns when it gives up |
| an axis that is odd or thin, also on cubic cells | runs, but **the solve can be slow or stall**: the other axes go on coarsening, so the coarse cells become stretched although the fine ones are not. Cases in the table below. All other tests and studies use boxes that coarsen on every axis |
| cap on the cycles (`set_velocity_multigrid`: 8 per component by default; `auto` and `set_velocity_solver`: 40) | **the cap can end a solve above the tolerance without a message**, as in the release; `diagnostics.last_momentum_residual()` tells. `step()` warns only when the solve gives up (3.5). In the scan geometries with cap 40, 36 to 46 of 80 stretched cases (aspect ratio 8 and 16) ended above 1e-10, 7 to 19 of them with a warning; on cubic cells 2 of 80, without one |
| periodic box in which `set_solid` was never called | runs, but does not converge (32^3, beta 1e4, random start: given up at residual 4e-2; the release 7e-2 after 600 cycles). With an all-fluid `set_solid` it converges in 27 cycles |
| solid with domain boundaries | supported, with the face rules of 3.4 (G10: 9 to 12 cycles). Not with advection: see the next row |
| implicit first-order advection | **refused**: around a sphere at a cell Reynolds number of 10 the solve does not reach 1e-10 in 20 cycles (G10); lost dominance of the coarse rows is not the main cause, the cause is not known. **With a solid and domain boundaries the first-order part of the advection is always implicit, so there the option needs `set_advection(False)`** |
| outflow on the low side of an axis | **refused**: no coarse operator reaches the tolerance there |
| domain boundaries without a solid | refused: that solve has its own constant-coefficient operator |
| drag, porous continuity, variable mu or rho, wall slip length > 0, Chebyshev smoother, collocated grid | refused. Drag: the release adds it to its staircase rows (`addCoarseDrag`), the cut-cell rows have no such term |
| recombined staircase (`mode="staircase", recombine=True`, for tests) | as above; in addition domain boundaries and stretched cells are refused |

An axis that cannot be coarsened: cubic cells, periodic box, one step from rest with body force (1, 0.7, 0.4), no projection, beta 1e4, residual tolerance 1e-10, at most 200 cycles per component. Cycles summed over the three components; residual as in `last_momentum_residual()`:

| Case (centre on a cell corner) | this option | release |
|---|---|---|
| sphere, radius 18, 64x64x64 | 33 cycles | 594 cycles |
| the same sphere, 65x64x64 | 138 cycles | gives up at residual 1.1 |
| cylinder, radius 20, 128x128x1 | 327 cycles | not converged: 600 cycles, residual 0.48 |
| cylinder, radius 20, 256x256x1 | **not converged**: 600 cycles, residual 1.4e-7 | not converged: 600 cycles, residual 0.71 |

The last cylinder is near the limit where the solve stalls: with its centre moved by 0.13 cell along x and y, or with beta 1e5, the option **gives up** at residual 0.43 (264 cycles) and 0.80 (54 cycles), and `step()` warns.

### 3.7 Cost
Exchanges per cycle: 10 per level plus 16 on the coarsest, so 56 with 5 levels against 36 now. The recombination adds no exchange and no operator application: one reduction of 6 values and two kernels per cycle, about 15 % of the memory traffic of a cycle (counted, not measured). Per geometry: 3 (levels - 1) exchanges. Memory: `s_l` for three components, 0.43 values per cell, and 10 values per cell for the recombination: 84 bytes, about 5 % of flow's 1.65 to 1.9 kB per cell. Part of the 10 are borrowed arrays (3.5): measured at N 256 on CUDA, one rank, a whole step takes 14.40 GiB; 15.22 with all 10 allocated. With `init_mpi` level 0's own two arrays are in use, so the saving is smaller.
Per solve the rows of l >= 1 are rebuilt (1/7 of the points of level 0, no trilinear sample), but `ibmVolfrac` and the copy of theta on level 0 are not needed. Rows cannot be kept: the three components share the seven arrays.

## 4. The two registered rejections
*Plain cycles, without the recombination, unless stated: the comparison of the operators.*
Largest rate / sum of cycles over the 64 cases (two spheres, two beds; beta 10, 100, 640, 1e4; N 64, 128; from rest and random), SW rows, down to 4^3. Release with three levels: 0.94 / more than 2100.

| Level-0 residual at cut points | correction into cut points | true distance | distance >= 1/2 cell |
|---|---|---|---|
| **masked** | **masked** (reverses nothing) | **0.217 / 888** | 0.276 / 855 |
| masked | added | 0.170 / 726 | 0.270 / 709 |
| passed as it is (scaled by D) | masked | 0.154 / 740 | 0.277 / 681 |
| passed as it is | added (**mask dropped**) | **0.103 / 609** | 0.287 / 627 |
| divided by D | masked | 0.156 / 745 | 0.277 / 708 |
| divided by D | added (reverses both) | 0.099 / 601 | 0.286 / 626 |

**The design takes the first row with the true distance.** With the recombination, beta >= 100 (48 cases): mask kept 475 cycles in total, at most 13, rate 0.087; mask dropped 379, at most 10, rate 0.058. So keeping the mask costs 25 % more cycles, two or three per solve.

**(a) "Never un-scale the residual by 1/D"** (register: *IBM velocity-MG must NEVER un-scale...*). *Old reason:* D goes to 0 for slivers, so the division amplifies rows at the wall; it came from an attempt to cure a 2-4 % drag bias that unmasked transfers caused.
*Does it hold here?* The amplification does not occur after a red-black sweep (C6). Measured in the model: walls 1e-6 cells beside a lattice plane, so that D = 1e-4 in every wall row: 0.113 with and 0.122 without division. *But the division gains nothing* (0.099 against 0.103), and with the mask kept it has no effect at all, because D = 1 outside the mask.
**Not reversed, no request.**

**(b) "The mask is required; without it the cycle diverges at dt = 200 even at one coarsening level"** (register: *Clean-fluid-interior mask required...*, *Couple-partial-cells...*; `doc/velocity_mg_plan.md`, dead end (b)).
*Old reason, checked in git:* the test is in `4210407` (17 June 2026, 01:56), with area fractions as coarse coefficients. In that code the V-cycle had no pin: solid points of level 0 were live rows `1 + 6 beta`, while solid coarse cells were identity rows whose value is the restricted residual.
`694ea7d` had pinned the solid in the plain sweeps only. The pin entered the V-cycle with the staircase in `20b91e9`, seven hours later. That commit reports all its variants with the mask on, and repeats the sentence about dropping it as a general rule. The switch still existed until `5edc8fa`, so a test without the mask may have been made; I found no record of one.
*The old configuration in the model* (N 64, no mask, rate of the residual in the fluid rows):

| | two levels, beta 20 / 40 / 320 | four levels, beta 20 / 40 / 320 |
|---|---|---|
| phi 0.52, area fractions, solid rows live, coarse solid rows not pinned (**June**) | **3.70 / 7.06 / 43** | 3.77 / 7.35 / 58 |
| the same, level-0 solid pinned | 0.73 / 0.87 / 1.02 | 1.14 / 1.86 / 5.94 |
| phi 0.216, area fractions, as June | **3.69 / 7.35 / 44** | 3.71 / 7.19 / 46 |
| the same, level-0 solid pinned | 0.45 / 0.70 / 0.90 | 0.81 / 1.32 / 3.83 |
| phi 0.216, SW rows, solid pinned on level 0 only | 0.52 / 0.70 / **2.83** | 0.14 / 0.32 / 2.85 |
| phi 0.216, SW rows, solid pinned on all levels (this design, mask dropped) | 0.52 / 0.70 / 0.90 | 0.07 / 0.08 / 0.21 |
| phi 0.52, the same | 0.49 / 0.65 / 0.84 | 0.07 / 0.08 / 0.08 |

dt = 200 of June is beta 20. The model reproduces the divergence at one level there, for both spheres. (Values of the independent check, `check/c7.txt`. The first version of this table pinned the coarse solid rows to 0, which June did not do.)

So the model shows two causes. Live solid rows on level 0 against coarse identity rows without a pin diverge at one level, whatever the depth (C7). The area-fraction operator has no wall resistance and diverges also when level 0 is pinned: on four levels from beta 20 to 320, on two levels only marginally (1.02).
**The condition for dropping the mask is therefore: solid pinned on level 0 and on every coarse level**, and a coarse operator with walls. Flow and this design meet it. In the solver, G11 passed without the mask (WO-1: 8 of 8 converge, largest rate 0.71).
*How flow carries solid points today:* pinned to 0 in the smoother (`ibmRbgsStencilColor`, `pin`) and in the residual (`residualVarPin`) on all levels, in the periodic and the mixed staircase path. The model does the same. Exception: `buildUpwindCoarse` (periodic, implicit advection) switches pin and mask off, with live rows on all levels; the option does not use it.
**Not reversed in this design.** If the user wants the faster version, this section and gate G11 are the basis for the new decision.

## 5. Derivation, claim by claim
Assumptions A1: the distance is linear along a coarse edge that crosses the wall. A2: mu, rho constant, no advection. A3: exact arithmetic, unless stated.
- **C1 Rows.** The parabola through (-1, u-), (0, u), (th, 0) has second derivative `2 u-/(1+th) - 2u/th`; through (-th-, 0), (0, u), (th+, 0) it is `-2u/(th- th+)`. With A1 this gives 3.2, equal to level 0's closure divided by D. *Check:* U1. Confirmed independently (`peclet-papers/work/M3/DERIVATION_CHECK_2026-12-27.md`, items 1, 2, 5).
- **C2 Sign and dominance** (A2). Off-diagonals are <= 0; the row sum is `idiag` plus, per axis, 0, `2b/(th(1+th)) >= b` or `2b/(th- th+) >= 2b`. This holds for any `b_a >= 0`, so on every level: a strictly dominant M-matrix with `A_l^-1 >= 0`, `|A_l^-1|_inf <= dt/rho` (unpinned rows), for which red-black sweeps converge. It is not symmetric. Confirmed independently (same file, items 3, 4), also for unequal cells. *Without A2:* with implicit upwind fluxes dominance also depends on the discrete divergence of the coarse advecting velocity (item 8), so WO-5 counted the non-dominant rows (up to half of the coarse rows of the sphere; advection is refused, 3.6).
- **C3 Solution.** If r = 0 at all unpinned points, the correction is 0 for any coarse operator, mask or depth. This assumes that the solve ends on the tolerance: a solve ended by the cycle cap or by the stagnation stop depends on the coarse levels.
- **C4 Correction factor.** Let phi be an eigenvector on both levels (unscaled operators, eigenvalues lam_0 and lam_l), no mask, level l solved exactly. The correction is `(lam_0/lam_l) phi`: too large when lam_0/lam_l > 1, growing above 2. In the cycle the error at the wall is not that of the mode, and the overcorrection is larger: with the staircase 1.75 for a ratio of 1.46, and divergence is seen from 1.89.
  The ratio gives the trend for the staircase; it does not predict the rate, and not for beds. Nothing in 3.5 is built on it. *Check:* `check/c4.txt`.
- **C5 Staircase against SW.** The staircase puts the zero behind the wall: on average H/2 for a flat wall normal to a grid axis, about 0.31 H for a sphere with R >= 3 H. For a flat gap lam_0/lam_l passes 2 at H = 0.36 W on average and at H = 0.23 W for the worst position. SW leaves O((H/W)^2) if the level has points in the pore and in the body.
  Measured on 32^3 to 4^3, sphere 0.216: staircase 1.07, 1.15, 1.46, 3.37; SW 1.00, 1.01, 1.05, 1.22.
- **C6 Residual and D.** The coarse rows approximate the unscaled equation, so the consistent coarse right-hand side is the average of r/D. After a red-black sweep the second colour has r = 0 and at the first colour `r_i/D_i = -sum off_ij dx_j` with `|off_ij| <= 2b/(1+th)`, so `|r_i/D_i| <= 6b max|dx|`: no factor 1/D, also for points cut in two or three directions. This needs at least one complete red-black sweep directly before the residual. It fails for damped Jacobi and Chebyshev. Passing r instead weights cut points by D <= 2: a rate effect only.
- **C7 June 2026** (rows divided by rho/dt). On an identity row *without a pin* the coarse value is the restricted residual, lam e for an error e of the live solid block. The error becomes `(1 - lam) e` with lam up to 1 + 12 beta, and four sweeps leave a factor of up to `0.043 (1 + 6 beta)`: 5.2 at beta 20. No coarser level enters. Pinning the coarse rows removes this cause. Pinning level 0 alone removes it at beta 20 and 40, but not at 320 (SW rows: 2.8 and 4.8). *Check:* `check/c7.txt`.
- **C8 Pores lost on a coarse grid** (heuristic, not used for a decision). A mode confined to pores n points wide has the Jacobi factor `(2 + cos(pi/(n+1)))/3` for large beta; four red-black sweeps multiply it by the 8th power: 0.23 for n = 2, 0.04 for n = 1. This alone does not justify "at least 4 points per axis": that limit rests on the measured rates.
- **C9 Bodies lost on a coarse grid.** Without a pinned point lam_l = idiag. If the sweeps solve that level, the cycle diverges once lam_0 > 2 idiag; if they do not, the level can still help. Both occur in the tests, and so does a level with a few points of the solid that diverges. No static count separates them, and no threshold on the rate either: a table that is needed can be as slow as 0.77.
- **C10 Mask kept.** Measured, not derived: rates 0.15 to 0.25 against 0.10 without the mask, growing with N (Q5).
- **C11 Recombination.** For a fixed table the cycle is an affine map: `G(x) = x + M (b - A x)`, so `f(x) = G(x) - x = M A (x* - x)` and `f(x + p) = f(x) - M A p`. If M is nonsingular, the solution is the only fixed point.
  In 3.5 `y = f - f(xb + f) = M A f` for `p = f`, and every stored pair keeps `y_j = M A p_j`. With y made orthogonal to the stored y_j, the step `alpha = <f,y>/<y,y>` gives `|f|^2 -> |f|^2 - alpha^2 |y|^2`.
  **In exact arithmetic `|f|_2` cannot grow between restarts, for any coarse operator, and the error stays below `|(MA)^-1| |f_1|`; the iteration can stall.** In rounding, `f` drifts from the true correction, so it is recomputed once before the solve is given up. The orthogonality `<f,y_j> = 0` that the single reduction uses is the result of the earlier steps. This is GCR with the cycle as preconditioner, in the norm of the correction, restarted; after a full window the newest pair stays. 
  *Credit:* the idea is published as *recombining iterants*; this note claims no new method.
  - A. Brandt and V. Mikulinsky, SIAM J. Sci. Comput. 16 (1995) 20-28, doi 10.1137/0916002: k usual cycles, then one step that adds weighted differences of the iterates; the weights minimise the L2 norm of the **residual** (Eq. (2), p. 21). Their subject is ours, small solids that the coarse grids do not see. **Limit they state (Section 3.3, p. 24): N small solids give N slow components and need of the order of N stored iterates; tested for N = 2 only.** So the paper gives no support for a bed with a window of 4: there only our own cycle counts do (sections 3.5 and 7).
  - U. Trottenberg, C. W. Oosterlee and A. Schueller, *Multigrid*, Academic Press, 2001, Section 7.8 (pp. 278-288): the same norm of the residual, a sliding window without restart; with a restart it is GMRES(m) preconditioned by multigrid (p. 285). (Read from page images by the session that keeps the references, not by the author of this note.)
  - Different here: the norm of the **correction**, a combination after every cycle, and a restart.
  *Why this norm:* from rest `|r_1| / |r_0|` is 2 to 57 also for good cycles, because r weighs rough errors with b/idiag; minimising |r| rejects the first cycles and stalls (section 7). *Why restarted:* a sliding Anderson window has no such bound, and diverges in the test below. *Check:* confirmed independently with the added assumptions above (M nonsingular, one fixed cycle and right-hand side per solve); two branches of the box corrected (`C11_CHECK_2026-12-27.md`).

## 6. Where it is in the code
| File | Content |
|---|---|
| `src/mac_velocity_mg_cut_cell.hpp` (new) | kernels `sampleCoarseDistance` and `buildCutCellRows` (writes pin as well) |
| `src/mac_velocity_mg.hpp` | `Level::sd[3]`, allocated on first use; `setCoarseDistance`, `setDistanceGhosts` (3.4), `markCoarseDistanceStale`; `setCutCell(comp, solid0, resmask0, nu_dt, idiag)`; `setActiveLevels`; `CoarsestSize` in `init`/`initMpi`; `recombineCycles(on)`, which every operator build switches off; in `solve`: `recombine` and `lendIdleArrays` |
| `src/mac_velocity_mg_stop.hpp` (new) | `VelocityMgStop`: the stop of 3.5, of the release and of the recombined cycles, on host numbers only |
| `src/cycle_recombination.hpp` (new) | `CycleRecombination`: `begin(x0, ...)`, `step(x)`, `restart(x)`, `release()`; no knowledge of the multigrid, so that U3 tests it alone |
| `src/flow_ibm_velocity_mg.hpp` (new) | the solver side: `setVelocityMgCoarse`, `velocityMgCoarseRefusal`, `velocityMgLevelsFromDiffusion`, `velocityMgTable`, `initVelocityMg`, and the three multigrid branches of `smoothComp`: `smoothIbmVelocityMg` (periodic), `smoothMixedVelocityMg` (solid with domain boundaries), `smoothWallsVelocityMg` |
| `src/flow_ibm_geometry.hpp` | `setSolidDevice` marks the coarse distances stale; a new table does the same |
| `src/flow_bindings_tuning.hpp` | `diagnostics.set_velocity_mg_coarse("staircase" or "cut_cell", max_levels=0)`, with `keep_mask` and `recombine` for tests; `diagnostics.velocity_multigrid_levels()` returns the levels used per component |

`set_velocity_multigrid` keeps its signature; its `levels` belongs to the staircase. The option does not choose the solver: AUTO and explicit choice stay as they are. `max_levels = 0` means the rule of 3.5; a value limits the table (tests). `bindFineStencil` is not used here: the next `setFineStencil` would copy into the solver's own arrays.

## 7. Rejected
- **W-cycle on the staircase** (0.227; 0.24 at N 192; no new operator): level l is visited 2^l times. Seven levels at N 256 mean 126 visits of coarse levels per cycle, each about ten exchanges or some forty GPU kernels.
- **Threshold 3/4 in the staircase:** 0.364, misses the gate, and empties narrow pores. **Distance >= 1/2 cell:** section 4.
- **Guards, tested on 14 geometries x 2 starts** (beta 1e4, N 64; a miss: more than 1.1 times the cycles of the better of full table and release):
  - *Dropping a level during the solve* (first version of this note): makes slow but needed tables much slower (sphere 0.002: 84 cycles to more than 200) and fires on good oscillating cycles. *Removing trailing levels without solid:* the same for fibres (67 to more than 200).
  - *One switch to the released staircase when the residual grows over two cycles:* 12 misses of 28, among them a plate of 1 cell (0.88) and fibres at phi 0.02 (0.92).
  - *Minimal-residual step length for the coarse correction on level 0* (one operator application and one reduction per cycle): 27 misses, rates of 0.8 to 1.0. Before the post-smoothing the residual is that of the rough error, so the step goes to 0.
  - *Minimising |r| over whole cycles* with 0, 1, 2, 3, 5 stored directions: 12, 8, 7, 1, 0 misses; the misses are stalls from rest.
  - *Anderson with a sliding window* (2, 3, 5; also in core's `AndersonCore`): no miss, and with window 3 slightly fewer cycles (340 in total against 352), but no bound: with bad coarse operators 9 of 117 runs fail (8 diverge). `AndersonCore` also adds a pass and a broadcast per call that a linear solve does not need.
  - *More coarsest sweeps:* 32 instead of 8 cure some tables and make others diverge. *Exact coarsest solve:* the same.
  - *GMRES as an Arnoldi process:* the same iterates up to the restart, but the cycle then runs on basis vectors, so the true residual of an iterate is not available per cycle without an extra operator application.
- **Gathering the coarse levels on one rank:** no need shown up to 8 ranks; revisit if G8 shows more than 15 % of the momentum time below 16^3.
- **Galerkin coarse operators:** 27 points, eight colours, and the rows are not symmetric.

## 8. Work orders and gates
Hours are elapsed time for one engineer agent with builds and runs; they are my judgement, not measured (known: the six long ctests alone take 20 to 35 min each).
1. **WO-1, model against solver (host, one rank, periodic; 2 h). Done:** U1, U2, G1, G3, G11 pass and both checks that a gate can fail do so (`peclet-papers/work/M3/vmg_sw/WO1_REPORT.md`). Kernels, `setCoarseDistance`, `setCutCell`, `nActive_`, the setter with `max_levels` and a branch-only `keep_mask`; no rule, no drop. New `tests/kokkos/test_velocitymg_cutcell.cpp` (U1, U2) and `tests/study/velocity_mg_cut_cell.py` (method of the study's `r3_case.py`: repeat the solve with 1, 2, 3... cycles; bed centres as a small JSON). *Accept:* U1, U2, G1, G3, G11. **If G1 fails, stop and report; nothing below starts.**
2. **WO-2, levels and recombination (host, 3 h).** 3.5 and 3.6: levels from beta, the switch to the staircase, the recombination and its stop, stale flag, read-back. Unit test U3. *Accept:* U3, G2, G4, G5, G9 (host), G12, G14.
3. **WO-3, ranks (1.5 h).** Halo of `s_l`, sum over ranks of the 6 values, `minBlock`. Extend `velocitymg_mpi` with a sphere. *Accept:* G6, G9 at np 2.
4. **WO-4, CUDA and cost (2 h, GPU 1 h; not before 28 December 12:00).** *Accept:* G7, G8, G9 (CUDA).
5. **WO-5, domain walls, advection, stretched cells (3 h).** 3.4 and the general row; one commit each. *Accept:* G10, G13. A case that fails stays refused; that does not block the rest.
6. **WO-6, closing (3 h, mostly ctest).** Full ctest, `reviewer` on the diff, user guide text, register entries (below), then the card. Landing is by `trs2-peclet`.

**Result.** WO-1 to WO-5 are done; their reports with all values are `WO1_REPORT.md` to `WO5_REPORT.md` in `peclet-papers/work/M3/vmg_sw/`. For `cut_cell` every gate passes except the advection part of G10 (5 of 12 cases of the sphere miss), which is therefore refused. For the recombined staircase, which is for tests, the bed of G6 on 3 levels needs 13 cycles against a limit of 12, and G8 gives 0.92 against 0.75 for bed 0.45 at beta 1e4 on the host.

| Gate | Criterion, fixed before the work |
|---|---|
| U1 | rows of 3.2 against `ibmFillEntry` + `ibmModifyStencil` divided by D, 1e4 random distance sets incl. slivers and both-sided cuts: relative difference <= 1e-12; row sums as in C2 |
| U2 | coarse distance of a plane: equal to the plane's value at the p of 3.1 to 1e-13, for x, y, z and cfac (2,2,2), (4,4,4), (2,2,1); periodic ghosts equal the wrapped values |
| U3 | the recombination alone, 12^3 inner points, `G(x)_i = x*_i + e_i (x_i - x*_i)`, `e_i = 0.3 cos(i)` but `e_0 = -3`, `e_1 = -1.5`, `x*_i = sin(i+1)`, i = 0..1727, x0 = 0. `max abs(G - x*)` after cycles 1 to 8: 2.524, 7.573, 16.05, 1.807, 1.133, 4.982e-2, 8.124e-4, 5.033e-5 (to the digits given); <= 1e-11 after 19 +- 1 cycles; `|f|_2` never increases. Plain cycles: 4.5e5 after 12 |
| G1 | N 64, beta 1e4, x component, from rest / random, within **0.03** of: sphere 0.216: 3 levels 0.789 / 0.789, 5 levels **0.198 / 0.194**; bed 0.45: 3 levels 0.181 / 0.186, 5 levels 0.181 / 0.186. Mask dropped: 0.789 / 0.789, 0.101 / 0.078, 0.092 / 0.071, 0.092 / 0.071 |
| G2 | the 48 cases of `recombination.cases64` ("recombined") with beta >= 100: cycles within 1 of the model, so at most 14, and rate over the last five cycles **<= 0.15**; at beta 10 the option equals option off (G9) |
| G3 | (WO-1, plain cycles) sphere 0.216, 5 levels, beta 1e4: staircase diverges (1.19 in the release), SW rows converge to 1e-10 in <= 18 cycles |
| G4 | four geometries, N 64, beta 10 and 1e4, both solvers to residual 1e-12 (Gauss-Seidel cap 1e5 sweeps): `max abs(u - u_GS) <= 1e-10 max abs(u_GS)` |
| G5 | y and z in both beds, beta 100 and 1e4: cycles within 1 of `recombination.components` (at most 11) |
| G6 | 1, 2, 4, 8 ranks, N 64 and 128, sphere 0.52 and bed 0.60, beta 100 and 1e4: same levels and cycles; solver velocities within 1e-11 of one rank (model: rounding of 1e-15 in the sums changes them by at most 2e-14). Where blocks allow only 3 levels at N 64: sphere 0.216 <= 21 cycles, bed 0.45 <= 12 (model 19 and 10) |
| G7 | CUDA against host, cases of G4: same cycles, velocities within 1e-11 relative |
| G8 | time per step, N 128 (host, 4 cores) and 256 (CUDA), sphere 0.216 and both beds: beta 1 and 10: <= 1.10 of the release (expected 1.00: same path); beta 100: momentum time <= 1.10; beta 1e4: <= 0.75 in bed 0.45 and <= 0.25 for the sphere (release with its cycle cap raised to 200). Report the share of the recombination in a cycle; expected 10 to 20 % |
| G9 | option off against `d719ddd`: all hashes of `state_hash.py`, plus four new states (explicit multigrid at beta 10 and 1e4 in a periodic bed, solid with domain walls, implicit advection), host np 1, 2 and CUDA. Option on at beta 10: equal to option off |
| G10 | sphere 0.216 and bed 0.45 between walls, normal and tangential component, beta 640 and 1e4: cycles within 1 of `recombination.walls` (at most 12). With implicit advection at cell Reynolds numbers 1 and 10: at most 20 cycles, else refused |
| G11 | mask off, **one** coarsening level, phi 0.5236 and 0.216, beta 20 and 40: converges, rate <= 0.75 (June: divergence) |
| G12 | recombination, beta 1e4, N 64, from rest, cycles within 1 of the model; geometry in `recombination.geometries`: 64 spheres phi 0.05 **18**; 27 spheres phi 0.02 **17**; six crossing cylinders **21**; plate of 2 cells **14**, of 1.5 cells **14**; plate with a hole **15**; cylinder phi 0.015 **14**; sphere phi 0.01 **13** |
| G13 | sphere 0.216 with h_z = 2 h_x and h_z = h_x/2, beta 1e4 on the smallest spacing: at most 20 cycles, else refused |
| G14 | the solve of G12 with 64 spheres and `resTol` 1e-14: ends by the new stop, at `max abs(r) <= 1e-12 max abs(b)`, within 45 cycles (model 34, floor 1.0e-13) |

The gates must be able to fail: once, with theta set to 1 in the rows, G1 must miss for the sphere on 5 levels; once, with the level-0 pin removed, G11 must miss; once, with `x = xb + f` replaced by the plain cycle output, G12 must miss for the 64 spheres (divergence).

**Register entries at landing** (text for `docs/decisions/flow.md`): (i) *Cut-cell walls on the coarse velocity levels, optional*; supersedes "staircase is the ONLY IBM coarse op" in part; the default stays. Rejected: W-cycle, threshold 3/4, distance >= 1/2, division by D (no gain).
(i-b) *V-cycles of that option are recombined (restarted GCR in the norm of the correction, window 4)*. Rejected: dropping levels, a switch to the staircase, a step length on level 0, minimising the residual, sliding Anderson (section 7).
(ii) *Scope of the mask rule*: the divergence of June 2026 needs live solid rows, unpinned coarse solid rows, or a coarse operator without wall resistance; the mask stays unless the user decides Q1 otherwise.

## 9. Risks and open questions
| | Question | Needs | Default |
|---|---|---|---|
| Q1 | Drop the mask? With the recombination it saves 2 or 3 of 10 to 13 cycles (20 % of the total) and 0.058 instead of 0.087 as largest rate. It reverses rejection (b) | **user** | **keep the mask**: the gain is now small (see below) |
| Q2 | Roadmap 1.6 asks for a rate of at most 0.15 | settled, if G2 passes | the design meets it with the mask kept (model 0.087) |
| Q3 | Public name | **user** | `diagnostics.set_velocity_mg_coarse("cut_cell")` |
| Q4 | Latency of the deep levels on GPU and ranks | fact: G8 | as designed; if it misses, use one level less: with the recombination that costs few cycles (3.5, "too few levels") |
| Q5 | Growth with N, mask kept | fact: model, below | no action |
| Q6 | Use the recombination for the staircase too (domain walls, advection, `SteadyStokes`)? In the model, on the levels of 3.5, it cures the staircase on all tested geometries (at most 30 cycles) without new rows | **user** (scope) | not in this work package; a separate card after G2 |
| Q7 | C1 to C7 and C11 have an independent check | settled 27 Dec: C11 confirmed, box and stop of 3.5 corrected | none |

**Growth with N and the mask (Q1, Q5).** Plain cycles, mask kept: 0.200, 0.217, 0.227, 0.245 at N 64, 128, 192, 256, by extrapolation about 0.29 at 512 and 0.33 to 0.37 at 1024, against a limit of 0.35. With the recombination, beta 1e4 from rest, largest number of cycles at N 64 / 128 / 192 / 256: mask kept 11 / 13 / 13 / 13, mask dropped 9 / 10 / 11 / 11 (four geometries, three at 256).
So for N up to 256 the count no longer grows from 128 on, and the largest rate stays between 0.07 and 0.09. **The growth with N is no argument for dropping the mask** at the sizes of M3 and of most users (128 to 512; 512 itself was not run). What remains is 2 or 3 cycles per solve.

Not modelled: unequal cells, advection, float32 rows, times, more than one bed per solid fraction, the coupling with the projection.
