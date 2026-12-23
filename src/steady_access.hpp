/// @file
/// @brief flow — the definitions of Solver<Grid>::SteadyResidualOut and Solver<Grid>::SteadyAccess,
/// declared in flow_ibm.hpp.
///
/// Split out of flow_ibm_steady.hpp because flow's one explicit
/// instantiation (QUALITY_PLAN G.8) includes the domain headers in the instantiating TU only: a
/// consumer that holds these structs by value (steady_region.hpp, steady_operator.hpp, the
/// bindings) needs their definitions, while the member functions stay compiled once. Include after
/// flow_ibm.hpp; flow_ibm_steady.hpp and steady_region.hpp include it.
#ifndef PECLET_FLOW_STEADY_ACCESS_HPP
#define PECLET_FLOW_STEADY_ACCESS_HPP

#include <array>
#include <memory>

#include "flow_ibm.hpp"

namespace peclet::flow {

// The device residual fields of steadyResidualLive: n_ each, on the G = 2 velocity block. Only the
// inner region is written (ghosts untouched). The caller allocates them.
template <class Grid>
struct Solver<Grid>::SteadyResidualOut {
  CCField mom[3];  // r_u, r_v, r_w: momentum rows on the faces (0 on a pinned face)
  CCField con;     // r_c: the projection's divergence on the cells
};

// Read-only views of what K is made of, for a solve outside the Solver (SteadyStokes). The views
// alias the Solver's own storage (no copy), so they see every later change to it, and redistribute
// reallocates that storage: take a fresh bundle after any change of geometry, properties, dt or
// partition. The scalars are copies taken at the call.
template <class Grid>
struct Solver<Grid>::SteadyAccess {
  struct Momentum {
    FPC AC, AW, AE, AS, AN, AB, AT;  // the implicit predictor's 7-point stencil (incl. rho/dt)
    CCConst rscale;                  // its row scaling (Robust-Scaled D_rescale at cut faces)
    CCConst mask;                    // the pin mask: > 0.5 = pinned (solid) face
  } mom[3];
  CCConst ox, oy, oz;                    // face openness (the projection's B = divergOpen weights)
  CCConst sdf;                           // the sampled SDF on the cells
  double rho = 0.0, mu = 0.0, dt = 0.0;  // INTERNAL (index-unit) values
  UnitScales units;                      // the metric (hp, w) and the reference scales
  std::array<int, 3> cells{};            // this rank's inner block (nx, ny, nz)
  std::array<int, 3> globalCells{};      // the global inner grid (== cells single-rank)
  std::array<int, 3> origin{};           // global index of this rank's first inner cell
  C3 e{0, 0, 0};                         // padded block extents (inner + 2 ghost)
  int ghost = G;                         // ghost width of the velocity block
  long operatorStamp = 0;                // the Solver's operatorStamp_ at the call
  bool stencilStale = false;             // rho, mu or dt changed since the stencil was built
#ifdef PECLET_FLOW_MPI
  std::shared_ptr<const peclet::core::decomp::BlockDecomposer<3>> decomposition;  // null: 1 rank
  MPI_Comm comm = MPI_COMM_NULL;
#endif
};

}  // namespace peclet::flow

#endif  // PECLET_FLOW_STEADY_ACCESS_HPP
