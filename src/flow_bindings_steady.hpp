/// @file
/// @brief peclet.flow binding of the steady region solve: the public class `SteadyStokes`,
/// `diagnostics.steady_residual`, and the private class `_SteadyRegion`, the test hook through
/// which the region's masks, components, gauges, compact K apply, consistency and preconditioner
/// blocks are checked against numpy/scipy references.
///
/// Binding-only: included by src/flow_bindings.cpp alone.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "flow_bindings_common.hpp"
#include "steady_operator.hpp"
#include "steady_preconditioner.hpp"
#include "steady_region.hpp"
#include "steady_stokes.hpp"

namespace peclet::flow::bindings {

// The region and its operator on one bound Solver. It owns Kokkos Views, so it is a Releasable
// (destroyed by the module's atexit hook before Kokkos::finalize if still alive).
template <class Grid>
struct BoundSteadyRegion final : peclet::core::python::Releasable {
  BoundSteadyRegion(BoundSolver<Grid>& solver, const std::vector<std::uint8_t>& cells)
      : s(solver), region(solver, cells), op(solver, region) {}
  void release() noexcept override { peclet::core::python::destruct_bound_instance(this); }

  // The ρ/μ/dt stamp of the build.
  void requireCurrent(const char* who) const {
    region.requireCurrent(s, who, "build a new _SteadyRegion");
  }
  // The preconditioner on demand: alias = the production stencil aliasing, else the copying
  // reference.
  steady::SteadyPreconditioner<Grid>& preconditioner(bool alias) {
    auto& p = pc[alias ? 0 : 1];
    if (!p)
      p = std::make_unique<steady::SteadyPreconditioner<Grid>>(s, region, alias,
                                                               steady::kSchurPlain);
    return *p;
  }

  BoundSolver<Grid>& s;
  steady::SteadyRegion<Grid> region;
  steady::SteadyOperator<Grid> op;
  std::unique_ptr<steady::SteadyPreconditioner<Grid>> pc[2];
};

// The public steady solve (SteadyStokes, a Releasable like the accelerator).
template <class Grid>
struct BoundSteadyStokes final : peclet::flow::SteadyStokes<Grid>,
                                 peclet::core::python::Releasable {
  explicit BoundSteadyStokes(BoundSolver<Grid>& solver)
      : peclet::flow::SteadyStokes<Grid>(solver), s(solver) {}
  void release() noexcept override { peclet::core::python::destruct_bound_instance(this); }
  BoundSolver<Grid>& s;
  SteadyStokesResult last;  // of the last solve, for diagnostics
};

// Its developer tier (SteadyStokes.diagnostics): a view, no state of its own, as Diagnostics<Grid>.
template <class Grid>
struct SteadyStokesDiagnostics {
  BoundSteadyStokes<Grid>* t;
};

inline steady::SchurApproximation steady_schur(const std::string& name) {
  const int i = enum_index(name, {"darcy", "simple"}, "set_schur_approximation", "approximation");
  return i == 0 ? steady::SchurApproximation::darcy : steady::SchurApproximation::simple;
}

// A padded device field -> this rank's inner block as an (nx, ny, nz) Fortran-order array of T.
template <class T, class V>
inline nb::ndarray<nb::numpy, T> steady_inner_out(const steady::BlockIndex& b, V field) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), field);
  std::vector<T> out((std::size_t)b.inner());
  for (long n = 0; n < b.inner(); ++n)
    out[(std::size_t)n] = static_cast<T>(h(b.padded(n)));
  const auto nx = (std::size_t)(b.e.x - 2 * b.g), ny = (std::size_t)(b.e.y - 2 * b.g);
  const auto nz = (std::size_t)(b.e.z - 2 * b.g);
  return peclet::core::python::vector_to_ndarray(
      std::move(out), {nx, ny, nz},
      {1, static_cast<std::int64_t>(nx), static_cast<std::int64_t>(nx * ny)});
}

inline CCField steady_compact_in(nb::ndarray<double, nb::c_contig> a, long n, const char* who) {
  auto v = peclet::core::python::ndarray_to_vector<double>(nb::ndarray<>(a));
  if ((long)v.size() != n)
    throw std::runtime_error(std::string(who) + ": a compact vector of _SteadyRegion.size entries");
  CCField d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "steady_compact"), n);
  Kokkos::deep_copy(d, Kokkos::View<const double*, Kokkos::HostSpace>(v.data(), v.size()));
  return d;
}

inline nb::ndarray<nb::numpy, double> steady_compact_out(CCField d) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
  const std::size_t n = h.extent(0);
  std::vector<double> v(h.data(), h.data() + n);
  return peclet::core::python::vector_to_ndarray(std::move(v), {n}, {1});
}

template <class Grid>
inline void bind_steady_queries(nb::class_<BoundSteadyRegion<Grid>>& cls) {
  using R = BoundSteadyRegion<Grid>;
  cls.def_prop_ro("num_components", [](const R& r) { return r.region.numComponents(); })
      .def_prop_ro("num_segments", [](const R& r) { return r.region.numSegments(); })
      .def_prop_ro(
          "sweeps", [](const R& r) { return r.region.sweeps(); },
          "Label-propagation sweeps to the fixed point.")
      .def_prop_ro(
          "size", [](const R& r) { return r.region.size(); },
          "Compact length on this rank: unknown u, v, w faces and p cells (gauges incl.).")
      .def_prop_ro(
          "offsets", [](const R& r) { return r.region.offsets(); },
          "Compact segment bounds [0, n_u, +n_v, +n_w, +n_p].")
      .def(
          "gauge_cells",
          [](const R& r) {
            std::vector<std::int64_t> g;
            for (double v : r.region.gaugeCells())
              g.push_back((std::int64_t)v);
            return g;
          },
          "Global flat index (x + NX (y + NY z)) of each component's gauge, by component id.")
      .def(
          "component_ids",
          [](const R& r) {
            return steady_inner_out<std::int32_t>(r.region.block(), r.region.componentIds());
          },
          "int32 (nx, ny, nz): dense component id of an unknown pressure, -1 elsewhere.")
      .def(
          "unknown_masks",
          [](const R& r) {
            const auto& b = r.region.block();
            return nb::make_tuple(steady_inner_out<std::uint8_t>(b, r.region.unknownFaces(0)),
                                  steady_inner_out<std::uint8_t>(b, r.region.unknownFaces(1)),
                                  steady_inner_out<std::uint8_t>(b, r.region.unknownFaces(2)),
                                  steady_inner_out<std::uint8_t>(b, r.region.unknownCells()));
          },
          "(u, v, w, p) uint8 (nx, ny, nz): 1 = unknown (face a of cell i is i - e_a | i); "
          "p: 2 = gauge.")
      .def(
          "pin_masks",
          [](const R& r) {
            const auto& b = r.region.block();
            const auto& m = r.region.access().mom;
            return nb::make_tuple(steady_inner_out<double>(b, m[0].mask),
                                  steady_inner_out<double>(b, m[1].mask),
                                  steady_inner_out<double>(b, m[2].mask));
          },
          "The Solver's velocity pin masks (u, v, w) float64 (nx, ny, nz); > 0.5 = pinned.")
      .def(
          "segments",
          [](const R& r) {
            auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.region.segments());
            const std::size_t n = h.extent(0);
            std::vector<std::int32_t> v(h.data(), h.data() + n);
            return peclet::core::python::vector_to_ndarray(std::move(v), {n}, {1});
          },
          "int32 compact: the segment of each entry (component id; num_components = faces "
          "next to no unknown pressure).");
}

template <class Grid>
inline void bind_steady_operator(nb::class_<BoundSteadyRegion<Grid>>& cls) {
  using R = BoundSteadyRegion<Grid>;
  cls.def(
         "apply",
         [](R& r, nb::ndarray<double, nb::c_contig> x) {
           r.requireCurrent("_SteadyRegion.apply");
           CCField xd = steady_compact_in(x, r.region.size(), "_SteadyRegion.apply");
           CCField y("steady_apply", r.region.size());
           r.op.refresh();
           r.op.apply(xd, y);
           return steady_compact_out(y);
         },
         nb::arg("x"),
         "K x̄ = r(x̄) - r(0) on the rows (internal units; x̄ = x on the unknowns, 0 on the held "
         "DoF and the gauges). Overwrites the Solver's live u, v, w, p.")
      .def(
          "rhs",
          [](R& r, nb::ndarray<double, nb::f_contig> u, nb::ndarray<double, nb::f_contig> v,
             nb::ndarray<double, nb::f_contig> w, nb::ndarray<double, nb::f_contig> p) {
            r.requireCurrent("_SteadyRegion.rhs");
            const char* names[4] = {"u", "v", "w", "p"};
            const nb::ndarray<double, nb::f_contig> in[4] = {u, v, w, p};
            for (int t = 0; t < 4; ++t)
              r.s.scatterInner(r.s.fieldView(names[t]), grid_in(in[t]));
            CCField b("steady_rhs", r.region.size());
            r.op.rhs(b);
            return steady_compact_out(b);
          },
          nb::arg("u"), nb::arg("v"), nb::arg("w"), nb::arg("p"),
          "b = -r(z_H) on the rows: z_H = the input z_bc (internal units, (nx, ny, nz)) with the "
          "unknowns set to 0. Overwrites the Solver's live u, v, w, p.")
      .def(
          "consistency",
          [](R& r, nb::ndarray<double, nb::c_contig> b) {
            CCField bd = steady_compact_in(b, r.region.size(), "_SteadyRegion.consistency");
            const steady::Consistency c = r.region.consistency(bd);
            nb::dict d;
            d["delta"] = c.delta;
            d["scale"] = c.scale;
            d["rows"] = c.rows;
            nb::list data;
            for (const std::uint8_t m : c.data)
              data.append(m != 0);
            d["data"] = data;
            d["total"] = c.total;
            d["data_floor"] = steady::SteadyRegion<Grid>::dataFloor;
            return d;
          },
          nb::arg("b"),
          "The consistency measure, per segment (components, then the extra segment): "
          "delta = |sum b| / (sqrt(n) s) over a component's continuity rows on D (0 elsewhere), "
          "scale = s = ||W b|| (W = 1/mu on momentum rows, 1 on continuity rows), rows = n, "
          "data = in D (s > data_floor * total), total = S = ||W b||. Collective under MPI.");
}

// _SteadyRegion.schur_weights's dict: t (the probe, 'darcy' only), s, omega per component
// on this rank's block, ds on the compact p entries, the probe cycles/residuals and the metric.
template <class Grid>
inline nb::dict steady_schur_weights(BoundSteadyRegion<Grid>& r, const std::string& schur) {
  r.requireCurrent("_SteadyRegion.schur_weights");
  auto& pc = r.preconditioner(true);
  pc.setSchur(steady_schur(schur));
  const steady::SchurWeights w = pc.schurWeights();
  const auto& b = r.region.block();
  const auto& acc = r.region.access();
  nb::dict d;
  nb::list t, sc, om;
  for (int a = 0; a < 3; ++a) {
    if (w.t[a].extent(0) != 0)
      t.append(steady_inner_out<double>(b, w.t[a]));
    sc.append(steady_inner_out<double>(b, acc.mom[a].rscale));
    om.append(steady_inner_out<double>(b, w.omega[a]));
  }
  const steady::ProbeInfo& p = pc.probeInfo();
  d["t"] = nb::tuple(t);
  d["s"] = nb::tuple(sc);
  d["omega"] = nb::tuple(om);
  d["ds"] = steady_compact_out(w.ds);
  d["probe_cycles"] = std::vector<int>(p.cycles.begin(), p.cycles.end());
  d["probe_residual"] = std::vector<double>(p.residual.begin(), p.residual.end());
  d["metric"] = std::vector<double>(acc.units.w, acc.units.w + 3);
  return d;
}

// A device int view -> an int32 numpy vector.
inline nb::ndarray<nb::numpy, std::int32_t> steady_ids_out(Kokkos::View<const int*, CCMem> d) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
  const std::size_t n = h.extent(0);
  std::vector<std::int32_t> v(h.data(), h.data() + n);
  return peclet::core::python::vector_to_ndarray(std::move(v), {n}, {1});
}

// _SteadyRegion.schur_pockets's dict: the pockets, A_c and the set-up record at theta.
template <class Grid>
inline nb::dict steady_schur_pockets(BoundSteadyRegion<Grid>& r, double theta,
                                     const std::string& schur) {
  r.requireCurrent("_SteadyRegion.schur_pockets");
  chk::require(theta > 0.0, "_SteadyRegion.schur_pockets", "theta", "> 0", theta);
  auto& pc = r.preconditioner(true);
  pc.setSchur(steady_schur(schur));
  pc.setDeflation(theta);
  const steady::PocketDeflation& d = *pc.pocketDeflation();
  const steady::DeflationInfo& in = d.info();
  const auto m = (std::size_t)in.pockets;
  nb::dict out;
  out["pocket"] = steady_ids_out(d.pockets());
  out["piece"] = steady_ids_out(d.pieces());
  out["ac"] = peclet::core::python::vector_to_ndarray(d.coarseMatrix(), {m, m},
                                                      {static_cast<std::int64_t>(m), 1});
  out["pockets"] = in.pockets;
  out["pieces"] = in.pieces;
  out["cells"] = in.cells;
  out["groups"] = in.groups;
  out["group_max"] = in.groupMax;
  out["sweeps"] = in.sweeps;
  return out;
}

template <class Grid>
inline void bind_steady_preconditioner(nb::class_<BoundSteadyRegion<Grid>>& cls) {
  using R = BoundSteadyRegion<Grid>;
  cls.def(
         "precondition",
         [](R& r, nb::ndarray<double, nb::c_contig> v, const std::string& schur, int cycles,
            double deflation) {
           r.requireCurrent("_SteadyRegion.precondition");
           CCField vd = steady_compact_in(v, r.region.size(), "_SteadyRegion.precondition");
           CCField z("steady_precondition", r.region.size());
           auto& pc = r.preconditioner(true);
           pc.setSchur(steady_schur(schur));
           pc.setDeflation(deflation);
           pc.setCycles(cycles);
           pc.apply(vd, z);
           return steady_compact_out(z);
         },
         nb::arg("v"), nb::arg("schur") = "darcy", nb::arg("cycles") = 1,
         nb::arg("deflation") = 0.0,
         "z = M^-1 v, the lower block-triangular preconditioner of src/steady_preconditioner.hpp "
         "on a "
         "compact vector of K's rows (internal units, unscaled: no W). schur: 'darcy' or "
         "'simple' (a change rebuilds the Schur weights); cycles: k of the Schur inverse; "
         "deflation: the pocket threshold theta (0 = off; a change rebuilds it).")
      .def(
          "schur_pockets",
          [](R& r, double theta, const std::string& schur) {
            return steady_schur_pockets(r, theta, schur);
          },
          nb::arg("theta") = 0.1, nb::arg("schur") = "darcy",
          "Test view of the pocket deflation at theta: dict pocket and piece (int32 per "
          "compact p entry; pocket -1 on the anchors), ac (A_c = P^T L_P P, dense (m, m)), "
          "pockets, pieces, cells, groups, group_max, sweeps. Collective under MPI.")
      .def(
          "schur_weights",
          [](R& r, const std::string& schur) { return steady_schur_weights(r, schur); },
          nb::arg("schur") = "darcy",
          "Test view of the Schur block: dict t (the probe t_a = A_pc^-1 s_a, 'darcy' "
          "only), s (rscale), omega (the CutcellMG face weights before the metric w_a), each a "
          "3-tuple of (nx, ny, nz) fields of this rank's block; ds (D_s on the compact p entries); "
          "probe_cycles, probe_residual (per component; residual -1 when skipped); metric (w_a, "
          "so the CutcellMG weight is omega_a w_a). The probe is "
          "rerun, bitwise as the build. Collective under MPI.")
      .def(
          "velocity_vcycle",
          [](R& r, int a, nb::ndarray<double, nb::c_contig> v, bool alias) {
            chk::require(a >= 0 && a <= 2, "_SteadyRegion.velocity_vcycle", "a", "0, 1 or 2",
                         (double)a);
            r.requireCurrent("_SteadyRegion.velocity_vcycle");
            CCField vd = steady_compact_in(v, r.region.size(), "_SteadyRegion.velocity_vcycle");
            CCField z("steady_vcycle", r.region.size());
            r.preconditioner(alias).velocityVcycle(a, vd, z);
            return steady_compact_out(z);
          },
          nb::arg("a"), nb::arg("v"), nb::arg("alias") = true,
          "One V-cycle of the velocity block of component a on v's a-entries (the rest of the "
          "output is 0). alias=False copies the fine stencil (setFineStencil) instead of "
          "aliasing it (bindFineStencil); the ctest steady_stokes compares the two bitwise.")
      .def_prop_ro(
          "velocity_levels", [](R& r) { return r.preconditioner(true).velocityLevels(); },
          "L_v, the velocity block's V-cycle depth.");
}

// diagnostics.steady_residual.
template <class Grid, class C>
inline void bindDiagnosticsSteady(C& cls) {
  using D = Diagnostics<Grid>;
  cls.def(
      "steady_residual",
      [](D& diag, nb::ndarray<double, nb::f_contig> u, nb::ndarray<double, nb::f_contig> v,
         nb::ndarray<double, nb::f_contig> w, nb::ndarray<double, nb::f_contig> p) {
        auto r = diag.s->steadyResidual(grid_in(u), grid_in(v), grid_in(w), grid_in(p));
        return nb::make_tuple(
            field_out(*diag.s, std::move(r[0])), field_out(*diag.s, std::move(r[1])),
            field_out(*diag.s, std::move(r[2])), field_out(*diag.s, std::move(r[3])));
      },
      nb::arg("u"), nb::arg("v"), nb::arg("w"), nb::arg("p"),
      "(r_u, r_v, r_w, r_c): the residual r(z) = K z - b of the STEADY discrete equations that "
      "march_to_steady drives to zero, at z = (u, v, w, p) in the INTERNAL units and layout of "
      "get_field/set_field ((nx, ny, nz) arrays of this rank's block). r_u, r_v, r_w: momentum "
      "on every face -- the implicit predictor's operator without its rho/dt term, plus its "
      "pressure gradient, minus the body and cell force currently set, rows scaled as the solver "
      "scales them; 0 on a pinned (solid) face. r_c: the projection's divergence on every cell. "
      "Affine in z; at a steady state of the march both vanish. Calls the step's own kernels; "
      "every field it writes is restored. The momentum stencil and the wall velocity are rebuilt "
      "from the present settings; so a call changes the next steps when a mode switched off "
      "earlier (implicit advection, variable viscosity or density, porous continuity) or a "
      "stopped wall had left its own in place, and leaves them bitwise unchanged otherwise. Scope: "
      "the staggered Solver, cut-cell "
      "pressure, Stokes (set_advection(False)), single phase, constant rho and mu, a periodic "
      "box, static geometry, incremental pressure; the rest raises by name. Collective under "
      "MPI.");
}

inline void bind_steady_result(nb::module_& m) {
  using Res = peclet::flow::SteadyStokesResult;
  nb::class_<Res>(m, "SteadyStokesResult", "The outcome of one SteadyStokes.solve (read-only).")
      .def_ro(
          "converged", &Res::converged,
          "every segment met its threshold; a component of num_floor_segments may be above rtol "
          "(see rtol_met)")
      .def_ro("iterations", &Res::iterations, "FGMRES iterations done")
      .def_ro("num_restarts", &Res::restarts, "FGMRES cycles begun after the first")
      .def_ro("residual", &Res::residual,
              "max over the components with data of ||W r||_c / ||W b||_c (last true residual)")
      .def_ro("rtol_met", &Res::rtolMet,
              "every component with data has ||W r||_c <= rtol ||W b||_c")
      .def_ro("rtol_residual", &Res::rtolResidual,
              "residual over the components held to rtol (0 if there are none)")
      .def_ro("floor_residual", &Res::floorResidual,
              "residual over the num_floor_segments components (0 if there are none)")
      .def_ro(
          "consistency", &Res::consistency,
          "largest relative net flux of the held data into a component; above rtol the solve is "
          "refused as 'inconsistent'")
      .def_ro("reason", &Res::reason, "'converged', 'max_iterations' or 'inconsistent'")
      .def_ro("seconds", &Res::seconds, "wall time of the solve on this rank")
      .def_ro("num_floor_segments", &Res::floorSegments,
              "number of components with data held to the 1e-13 ||W b|| floor instead of rtol")
      .def_ro("num_no_data_segments", &Res::noDataSegments,
              "segments without data (the extra velocity segment included)")
      .def_ro("pressure_offset", &Res::pressureOffset,
              "the mean gauge pressure subtracted from the input during the solve (physical units)")
      .def_prop_ro(
          "has_data",
          [](const Res& r) {
            std::vector<bool> d;
            for (const std::uint8_t x : r.data)
              d.push_back(x != 0);
            return d;
          },
          "per component, then one entry for the faces next to no unknown pressure: True where the "
          "right-hand side is not round-off");
}

template <class Grid>
inline void bind_steady_stokes_solve(nb::class_<BoundSteadyStokes<Grid>>& cls) {
  using T = BoundSteadyStokes<Grid>;
  cls.def(
         "__init__", [](T* self, BoundSolver<Grid>& s) { new (self) T(s); }, nb::arg("solver"),
         nb::keep_alive<1, 2>(), "Raises by name outside the steady scope.")
      .def(
          "__init__",
          [](T*, BoundSolver<peclet::flow::Colocated>& s) {
            s.steadyRequireScope("SteadyStokes");  // names the staggered-only scope
            throw std::runtime_error("SteadyStokes: the staggered Solver only");
          },
          nb::arg("solver"), "SolverColocated: refused by name.")
      .def(
          "set_region",
          [](T& t, nb::ndarray<std::uint8_t, nb::f_contig> mask) {
            t.setRegion(peclet::core::python::ndarray_to_vector<std::uint8_t>(nb::ndarray<>(mask)));
          },
          nb::arg("mask"),
          "mask: uint8 (nx, ny, nz) mask of this rank's block, nonzero = in the region. A "
          "velocity "
          "is unknown when both cells of its face are in the region and it is not solid. Builds "
          "the "
          "unknowns, their connected components and the preconditioner. Call it again after any "
          "change of rho, mu, dt, geometry, wall slip or partition. Collective under MPI.")
      .def(
          "solve",
          [](T& t, nb::ndarray<double, nb::f_contig> u, nb::ndarray<double, nb::f_contig> v,
             nb::ndarray<double, nb::f_contig> w, nb::ndarray<double, nb::f_contig> p, double rtol,
             int max_iter, int restart) {
            chk::steadyStokesArgs(rtol, max_iter, restart);
            typename T::Fields f{grid_in(u), grid_in(v), grid_in(w), grid_in(p)};
            peclet::flow::SteadyStokesParams prm;
            prm.rtol = rtol;
            prm.maxIterations = max_iter;
            prm.restart = restart;
            t.last = {};  // a throw leaves no norms of an earlier solve
            t.last = t.solve(f, prm);
            return nb::make_tuple(field_out(t.s, std::move(f[0])), field_out(t.s, std::move(f[1])),
                                  field_out(t.s, std::move(f[2])), field_out(t.s, std::move(f[3])),
                                  t.last);
          },
          nb::arg("u"), nb::arg("v"), nb::arg("w"), nb::arg("p"), nb::arg("rtol") = 1e-10,
          nb::arg("max_iter") = 400, nb::arg("restart") = 40,
          "Solve the region with everything else held at the input. In and out: (nx, ny, nz) "
          "arrays "
          "in physical units, as get_u() and get_p(); returns (u, v, w, p, result), held entries "
          "as "
          "given. The input on the unknowns is ignored (no initial guess). The held velocities "
          "must "
          "have zero net flux through each component to rtol, else result.reason is 'inconsistent' "
          "and the input comes back. Overwrites the Solver's live fields: afterwards u, v, w "
          "are the solution on the unknowns and 0 on every held entry, and p there is the solution "
          "minus the mean input pressure over the gauge cells, 0 on held entries and gauge cells. "
          "So get_u() is the returned u "
          "only when every held velocity is 0 (the whole box from zero input); use the returned "
          "arrays, and write them back before stepping on. Raises if rho, mu, dt, the geometry, "
          "the wall "
          "closure or the partition changed since set_region. Collective under MPI.");
}

template <class Grid>
inline void bind_steady_stokes_queries(nb::class_<BoundSteadyStokes<Grid>>& cls) {
  using T = BoundSteadyStokes<Grid>;
  cls.def_prop_ro(
         "num_components", [](const T& t) { return t.region().numComponents(); },
         "Connected components of the region's unknown pressures.")
      .def(
          "get_gauge_cells",
          [](const T& t) {
            std::vector<std::int64_t> g;
            for (double v : t.region().gaugeCells())
              g.push_back((std::int64_t)v);
            return g;
          },
          "Global flat index (x + NX (y + NY z)) of each component's gauge cell.")
      .def(
          "get_component_ids",
          [](const T& t) {
            return steady_inner_out<std::int32_t>(t.region().block(), t.region().componentIds());
          },
          "int32 (nx, ny, nz): component id of an unknown pressure, -1 elsewhere.")
      .def(
          "get_unknown_masks",
          [](const T& t) {
            const auto& r = t.region();
            const auto& b = r.block();
            return nb::make_tuple(steady_inner_out<std::uint8_t>(b, r.unknownFaces(0)),
                                  steady_inner_out<std::uint8_t>(b, r.unknownFaces(1)),
                                  steady_inner_out<std::uint8_t>(b, r.unknownFaces(2)),
                                  steady_inner_out<std::uint8_t>(b, r.unknownCells()));
          },
          "(u, v, w, p) uint8 (nx, ny, nz): 1 = unknown; p: 2 = gauge.")
      .def_prop_ro(
          "diagnostics", [](T& t) { return SteadyStokesDiagnostics<Grid>{&t}; },
          nb::keep_alive<0, 1>(),
          "The developer tier of this object: tuning of the preconditioner, its set-up record, and "
          "the raw norms of the last solve. Not needed to solve a case.");
}

// SteadyStokes.diagnostics: tuning of the Schur block.
template <class Grid>
inline void bind_steady_stokes_tuning(nb::class_<SteadyStokesDiagnostics<Grid>>& cls) {
  using D = SteadyStokesDiagnostics<Grid>;
  cls.def(
         "set_schur_approximation",
         [](D& d, const std::string& name) { d.t->setSchurApproximation(steady_schur(name)); },
         nb::arg("approximation"),
         "'darcy' (default: the pressure multigrid on face weights probed from the velocity "
         "block, plus a diagonal term) or 'simple' (the weights without the probe, for "
         "comparison). After set_region a change rebuilds the weights. Collective under MPI.")
      .def(
          "set_schur_cycles", [](D& d, int cycles) { d.t->setSchurCycles(cycles); },
          nb::arg("cycles"),
          "FCG iterations of the Schur block's pressure multigrid (1 to 16, default 8; 1 = one "
          "V-cycle; from 2 on a fixed count, no stop decision). Collective under MPI.")
      .def(
          "set_schur_deflation", [](D& d, double threshold) { d.t->setSchurDeflation(threshold); },
          nb::arg("threshold"),
          "Pocket deflation of the pressure block: cells joined by faces stronger than the "
          "threshold (relative to the smaller diagonal of its two cells) form pieces; a piece "
          "other than the one that holds its component's gauge cell is a pocket, solved exactly "
          "beside the V-cycle. 0 to 1, default 0.1; 0 = off. Raises if one group exceeds 4096 "
          "pockets (lower the threshold). After set_region a change rebuilds it. Collective under "
          "MPI.");
}

// SteadyStokes.diagnostics: the preconditioner's set-up record.
template <class Grid>
inline void bind_steady_stokes_setup(nb::class_<SteadyStokesDiagnostics<Grid>>& cls) {
  using D = SteadyStokesDiagnostics<Grid>;
  cls.def_prop_ro(
         "probe_cycles",
         [](const D& d) {
           const auto& c = d.t->preconditioner().probeInfo().cycles;
           return std::vector<int>(c.begin(), c.end());
         },
         "V-cycles of the set-up probe solve per velocity component (0 for 'simple').")
      .def_prop_ro(
          "probe_residual",
          [](const D& d) {
            const auto& c = d.t->preconditioner().probeInfo().residual;
            return std::vector<double>(c.begin(), c.end());
          },
          "max|r|/max|b| of the probe solve at exit per velocity component (-1 for 'simple').")
      .def_prop_ro(
          "num_deflation_pockets",
          [](const D& d) { return d.t->preconditioner().deflationInfo().pockets; },
          "Pockets of the deflation (0 when off).")
      .def_prop_ro(
          "num_deflation_cells",
          [](const D& d) { return d.t->preconditioner().deflationInfo().cells; },
          "Unknown pressure cells in the pockets (global; 0 when off).")
      .def_prop_ro(
          "deflation_group_max",
          [](const D& d) { return d.t->preconditioner().deflationInfo().groupMax; },
          "Pockets of the largest coarse group (0 when off).")
      .def_prop_ro(
          "num_inner_breakdowns",
          [](const D& d) { return d.t->preconditioner().deflationInfo().breakdowns; },
          "Deflated FCG iterations stopped at p^T L_P p <= 0 since set_region.");
}

// SteadyStokes.diagnostics: the raw norms of the last solve, W = 1/mu on the momentum rows.
template <class Grid>
inline void bind_steady_stokes_norms(nb::class_<SteadyStokesDiagnostics<Grid>>& cls) {
  using D = SteadyStokesDiagnostics<Grid>;
  cls.def_prop_ro(
         "data_norms", [](const D& d) { return d.t->last.dataNorm; },
         "||W b|| of the last solve per segment, internal units; segment = get_component_ids() of "
         "the unknown pressures, the last one the velocity faces that belong to no component "
         "(empty before the first solve)")
      .def_prop_ro(
          "residual_norms", [](const D& d) { return d.t->last.residualNorm; },
          "||W r|| of the last solve per segment, the last true residual, internal units, ordered "
          "as data_norms (empty when 'inconsistent')")
      .def_prop_ro(
          "estimate", [](const D& d) { return d.t->last.estimate; },
          "Arnoldi residual estimate per iteration of the last solve, internal units")
      .def_prop_ro(
          "true_norm", [](const D& d) { return d.t->last.trueNorm; },
          "||W r|| at the end of every FGMRES cycle of the last solve, internal units");
}

template <class Grid>
inline void bind_steady_stokes_diagnostics(nb::module_& m, const char* name) {
  nb::class_<SteadyStokesDiagnostics<Grid>> cls(
      m, name,
      "Developer tier of a SteadyStokes, reached as `st.diagnostics`: tuning of the "
      "preconditioner (it changes the iterations, not the equations), its set-up record, and the "
      "raw norms of the last solve in internal units.");
  bind_steady_stokes_tuning<Grid>(cls);
  bind_steady_stokes_setup<Grid>(cls);
  bind_steady_stokes_norms<Grid>(cls);
}

template <class Grid>
inline void bind_steady_stokes(nb::module_& m, const char* name, const char* diag_name) {
  bind_steady_result(m);
  bind_steady_stokes_diagnostics<Grid>(m, diag_name);
  nb::class_<BoundSteadyStokes<Grid>> cls(
      m, name,
      "Direct solve of the steady Stokes equations of a Solver (those step() is stationary for), "
      "on the periodic box or on a region of it: every velocity and pressure outside the region's "
      "unknowns is held at its input value. set_region(mask), then solve(u, v, w, p) any number "
      "of times. Scope: the staggered Solver, cut-cell pressure, set_advection(False), single "
      "phase, constant rho and mu, a periodic box, static geometry; the rest raises by name. "
      "Guide: doc/steady_stokes.md. New and unreleased: names may change before the first "
      "release.");
  bind_steady_stokes_solve<Grid>(cls);
  bind_steady_stokes_queries<Grid>(cls);
}

template <class Grid>
inline void bind_steady_region(nb::module_& m, const char* name) {
  using R = BoundSteadyRegion<Grid>;
  nb::class_<R> cls(m, name,
                    "Test hook of the steady region: unknown/held "
                    "split, components, gauges, compact layout and K apply of one region on a "
                    "Solver set up as for diagnostics.steady_residual. Not a public API.");
  cls.def(
      "__init__",
      [](R* self, BoundSolver<Grid>& s, nb::ndarray<std::uint8_t, nb::f_contig> cells) {
        s.steadyRequireScope("_SteadyRegion");
        new (self)
            R(s, peclet::core::python::ndarray_to_vector<std::uint8_t>(nb::ndarray<>(cells)));
      },
      nb::arg("solver"), nb::arg("cells"), nb::keep_alive<1, 2>(),
      "cells: uint8 (nx, ny, nz) region mask of this rank's block. Collective under MPI.");
  bind_steady_queries<Grid>(cls);
  bind_steady_operator<Grid>(cls);
  bind_steady_preconditioner<Grid>(cls);
}

}  // namespace peclet::flow::bindings
