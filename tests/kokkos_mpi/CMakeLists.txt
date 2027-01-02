# flow distributed (MPI) Kokkos grid-halo integration tests (the multi-rank flow foundation;
# 103 ctests at np = 1, 2, 4[, 8]). Built by the module's CMake under `-DPECLET_FLOW_BUILD_TESTS=ON
# -DPECLET_FLOW_MPI=ON` (one tree per backend; suite/docs/QUALITY_PLAN.md §3.D), which supplies
# Kokkos, MPI and the core include path already resolved for the module; the directory also still
# configures STANDALONE (Kokkos + MPI + the header-only core + the flow operator headers):
#   cmake -S tests/kokkos_mpi -B build_kmpi \
#         -DCMAKE_PREFIX_PATH="<suite>/extern/install/<backend>" \
#         -DMPIEXEC_EXECUTABLE=/usr/bin/mpirun -DPECLET_CORE_DIR=<suite>/core
#   cmake --build build_kmpi -j && ctest --test-dir build_kmpi --output-on-failure
# Every add_test passes ${MPIEXEC_PREFLAGS} after `-np N`: configure with
# -DMPIEXEC_PREFLAGS="--bind-to;none" so concurrent np<=2 ctests are not all pinned to the same
# cores by OpenMPI's default binding (seconds instead of ~30 min per test).
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  # ---- standalone project -----------------------------------------------------------------------
  project(peclet_flow_mpi_tests LANGUAGES CXX)

  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()

  find_package(Kokkos CONFIG REQUIRED)
  find_package(MPI REQUIRED)

  set(PECLET_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../core" CACHE PATH "core repo")
  set(PECLET_CORE_INCLUDE "${PECLET_CORE_DIR}/include")
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")
  enable_testing()
elseif(NOT PECLET_CORE_INCLUDE)
  message(FATAL_ERROR "flow/tests/kokkos_mpi: add_subdirectory() needs PECLET_CORE_INCLUDE from the module's CMake")
endif()
# Force -DMPIEXEC_EXECUTABLE=/usr/bin/mpirun on a host where FindMPI could pick a bundled mpiexec
# (ParaView's) that launches the OpenMPI-linked binaries as singletons (`*_np4` = 4 x np1).
if(NOT MPIEXEC_EXECUTABLE)
  set(MPIEXEC_EXECUTABLE /usr/bin/mpirun)
endif()

# The ONE compiled instantiation of Solver<Grid> (QUALITY_PLAN G.8): the tests here link it instead
# of instantiating the ~12 k-line class template themselves. PECLET_FLOW_MPI changes the class, so
# there are two variants and each test links the one matching the macro it is compiled with -- and
# since the macro is a PUBLIC property of `peclet_flow_solver_mpi`, the test no longer declares it
# itself and the two cannot drift apart. The module defines both when this is a subdirectory.
include(PecletFlowSolver)
peclet_flow_add_solver_library(peclet_flow_solver_mpi MPI)
peclet_flow_add_solver_library(peclet_flow_solver)
# Standalone distributed primitives (own halo/reduction harness; do not need the gated CutcellMG MPI path).
foreach(t distributed_diffusion distributed_pressure distributed_mg)
  add_executable(test_${t} test_${t}.cpp)
  target_include_directories(test_${t} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src
    ${PECLET_CORE_INCLUDE})
  target_link_libraries(test_${t} PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver)
  foreach(np 1 2 4)
    add_test(NAME ${t}_np${np} COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_${t}>)
  endforeach()
endforeach()

# The production CutcellMG / VelocityMG / assembled SdflowIbm distributed (gated behind PECLET_FLOW_MPI).
foreach(t cutcellmg_mpi telescope_mpi telescope_varrho_mpi velocitymg_mpi velocitymg_bc_mpi sdflow_mpi sdflow_colocated_mpi redistribute_mpi graphamg_mpi
        multiphysics_mpi ghost_projection_mpi vardensity_mpi varmu_mpi bodyforce_ghost_mpi cellforce_mpi
        dragbeta_ghost_mpi cutcellmg_aniso_mpi vof_twophase_mpi vof_momentum_mpi vof_curvature_mpi
        vof_surface_tension_mpi vof_cutcell_mpi vof_wetting_mpi vof_wetting_dynamic_mpi
        vof_band_reach_mpi
        vof_collocated_mpi vof_bc_mpi vof_phase_change_mpi movingscene_advect_mpi wall_slip_mpi
        vof_blocks_ns_mpi vof_blocks_debris_mpi vof_redistribute_mpi openbc_solid_mpi
        porous_redistribute_mpi superficial_velocity_mpi balanced_force_mpi predict_weighted_mpi
        scalar_cutcell_geometry_mpi scalar_cutcell_solve_mpi anderson_mpi projected_guess_mpi
        cg_guard_mpi steady_stokes_mpi overlay_growth_mpi)
  add_executable(test_${t} test_${t}.cpp)
  target_include_directories(test_${t} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
  target_link_libraries(test_${t} PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
  foreach(np 1 2 4)
    add_test(NAME ${t}_np${np} COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_${t}>)
  endforeach()
endforeach()

# velocitymg_mpi compares cycle counts at a tolerance of 1e-12, and the sums of the recombined cycles
# depend in the last digits on the number of threads.
foreach(np 1 2 4)
  set_tests_properties(velocitymg_mpi_np${np} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
endforeach()

# The same gates of SteadyStokes with pockets across the rank boundaries (theta 0.2) and with ranks
# that hold no unknown (a ball of radius 6 inside one block).
foreach(np 1 2 4)
  add_test(NAME steady_stokes_pockets_mpi_np${np} COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_steady_stokes_mpi> 8 0.2)
  add_test(NAME steady_stokes_local_mpi_np${np} COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_steady_stokes_mpi> 8 0.1 6)
endforeach()

# doc/full_viscous_stress.md WO-0 (gate G0): the width-1 ghost ring incl. EDGES and corners of the mu
# property fill and the time-base velocity fill, exact against the periodic-wrapped global field.
# np 4 must be a 2x2 split (two cut axes). Second case (review S1): outflow +z, distributed (np 1
# included) vs the single-rank fill, memcmp on the shell.
add_executable(test_ghost_edges_mpi test_ghost_edges_mpi.cpp)
target_include_directories(test_ghost_edges_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_ghost_edges_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2 4)
  add_test(NAME ghost_edges_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_ghost_edges_mpi>)
endforeach()

# doc/full_viscous_stress.md WO-4 (gate G4): the transpose term T_c of the full viscous stress on a
# random periodic (u, mu) field, BITWISE against the single-rank evaluation, without and with a
# random regular-node mask. np 4 must be a 2x2 split.
add_executable(test_full_stress_mpi test_full_stress_mpi.cpp)
target_include_directories(test_full_stress_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_full_stress_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 2 4)
  add_test(NAME full_stress_operator_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_full_stress_mpi>)
endforeach()

# doc/vof_distributed_partition_design.md §7: the census of the default ("auto") level-0
# decomposition against the legacy aligned ORB (levels = 1). A pure host function: no mpirun.
add_executable(test_decomposition_policy test_decomposition_policy.cpp)
target_include_directories(test_decomposition_policy PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_decomposition_policy PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
add_test(NAME decomposition_policy COMMAND test_decomposition_policy)

# doc/vof_step_performance_design.md §14.3 H-6 (WO-H6 review findings 1, 2 and note 4): the
# distributed host 'direct' bottom vs 'algebraic' -- iteration identity every step, in place, below
# a forced telescope and a Repartition stage; an ineligible explicit 'direct' raises on every rank.
# Host only (SKIP = 77 on a device build); np 1 has no gather to check.
add_executable(test_bottom_direct_mpi test_bottom_direct_mpi.cpp)
target_include_directories(test_bottom_direct_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_bottom_direct_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 2 4)
  add_test(NAME bottom_direct_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_bottom_direct_mpi>)
  set_tests_properties(bottom_direct_mpi_np${np} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

# doc/mg_depth_policy.md WO-1: the AUTO pressure-MG depth under MPI -- D and every level's global
# dims equal single rank's with telescoping ON; predict(levels=0) == built; telescoping OFF stops
# at the in-place end (np 8: D < single rank). Hierarchy only, no solve.
add_executable(test_mg_depth_policy_mpi test_mg_depth_policy_mpi.cpp)
target_include_directories(test_mg_depth_policy_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_mg_depth_policy_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2 4 8)
  add_test(NAME mg_depth_policy_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mg_depth_policy_mpi>)
endforeach()

# doc/vof_projection_distributed_design.md §5 (WO-D1 onwards): the distributed FP32 V-cycle --
# its data and FP32 ghost exchange (G-K2); shares the FP32 test problems with tests/kokkos.
add_executable(test_mg_fp32_vcycle_mpi test_mg_fp32_vcycle_mpi.cpp)
target_include_directories(test_mg_fp32_vcycle_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${CMAKE_CURRENT_SOURCE_DIR}/../kokkos ${PECLET_CORE_INCLUDE})
target_link_libraries(test_mg_fp32_vcycle_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2 4 8)
  add_test(NAME mg_fp32_vcycle_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mg_fp32_vcycle_mpi>)
endforeach()

# doc/mg_depth_policy.md Amendment A3 (WO-S1) gate G-SYM, distributed: the symmetric V-cycle's
# asymmetry measure at np 1, 2, 4 and np 1 init_mpi memcmp-equal to single rank.
add_executable(test_mg_vcycle_symmetry_mpi test_mg_vcycle_symmetry_mpi.cpp)
target_include_directories(test_mg_vcycle_symmetry_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${CMAKE_CURRENT_SOURCE_DIR}/../kokkos ${PECLET_CORE_INCLUDE})
target_link_libraries(test_mg_vcycle_symmetry_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2 4)
  add_test(NAME mg_vcycle_symmetry_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mg_vcycle_symmetry_mpi>)
endforeach()

# doc/vof_distributed_host_comm_design.md §5.2 (WO-K3): the pressure MG's stencil halo (faces only,
# rank-local periodic axes read in-kernel) against the full halo (debugSetStencilHaloOff), bitwise.
add_executable(test_mg_stencil_halo_mpi test_mg_stencil_halo_mpi.cpp)
target_include_directories(test_mg_stencil_halo_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_mg_stencil_halo_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2 4)
  add_test(NAME mg_stencil_halo_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mg_stencil_halo_mpi>)
endforeach()

# Communication-avoiding red-black pairs across a periodic axis of ODD global extent (32x32x25):
# CA is off there (the wrap ring slot has the opposite parity of its image); np 1 memcmp == single
# rank for the pressure MG-PCG and the IbmSolver step, CA on memcmp == off at every np.
add_executable(test_ca_odd_periodic_mpi test_ca_odd_periodic_mpi.cpp)
target_include_directories(test_ca_odd_periodic_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_ca_odd_periodic_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2)
  add_test(NAME ca_odd_periodic_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_ca_odd_periodic_mpi>)
endforeach()

# The CA momentum pair's stencil + mask ring after a MID-RUN operator change (set_dt / set_mu on a
# constant-property, no-advection, no-drag run): CA on memcmp == off after the change, np 1 memcmp
# == single rank, np > 1 within 1e-12; a same-operator rebuild memcmp == the uninterrupted run.
add_executable(test_ca_stale_ring_mpi test_ca_stale_ring_mpi.cpp)
target_include_directories(test_ca_stale_ring_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_ca_stale_ring_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2 4)
  add_test(NAME ca_stale_ring_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_ca_stale_ring_mpi>)
endforeach()

# DIAGNOSTIC PROBE (no ctest): the lockstep np vs single-rank colour curve of the packing case.
add_executable(probe_vof_packing EXCLUDE_FROM_ALL probe_vof_packing.cpp)
target_include_directories(probe_vof_packing PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(probe_vof_packing PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)

# VoF rung V1: distributed Weymouth-Yue advection. Standalone (its own g=3 colour halo, no
# CutcellMG), so it does NOT need PECLET_FLOW_MPI; it shares the scene builders with the
# single-rank battery in tests/kokkos.
# VoF Part III rung W0 (WO-W0): the distributed per-bubble BLOCK container. Standalone (its own
# block advectors + the block gather/scatter over the core BlockDecomposer), so it does NOT need
# PECLET_FLOW_MPI; it shares the scene builders with the single-rank battery in tests/kokkos.
add_executable(test_vof_blocks_mpi test_vof_blocks_mpi.cpp)
target_include_directories(test_vof_blocks_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${CMAKE_CURRENT_SOURCE_DIR}/../kokkos ${PECLET_CORE_INCLUDE})
target_link_libraries(test_vof_blocks_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
# np 8 as well since rung W1 (WO-W12): the 64-bubble swarm's LPT assignment and its migration are
# only exercised once there are more ranks than the few blocks the W0 scenes carry.
foreach(np 1 2 4 8)
  add_test(NAME vof_blocks_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_vof_blocks_mpi>)
endforeach()

add_executable(test_vof_advect_mpi test_vof_advect_mpi.cpp)
target_include_directories(test_vof_advect_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${CMAKE_CURRENT_SOURCE_DIR}/../kokkos ${PECLET_CORE_INCLUDE})
# No PECLET_FLOW_MPI (its own g=3 colour halo), so it links the variant compiled without it.
target_link_libraries(test_vof_advect_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver)
foreach(np 1 2 4)
  add_test(NAME vof_advect_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_vof_advect_mpi>)
endforeach()

# doc/vof_sharp_viscous_stress.md WO-5 (G-SV6, operator level): the sharp viscous interface --
# band classes, fit, tau_hat/D_nn exchange, implicit band, explicit band terms -- BITWISE against
# the single-rank evaluation, triply periodic and with y walls. np 4 must cut two axes.
add_executable(test_sharp_viscous_mpi test_sharp_viscous_mpi.cpp)
target_include_directories(test_sharp_viscous_mpi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${PECLET_CORE_INCLUDE})
target_link_libraries(test_sharp_viscous_mpi PRIVATE Kokkos::kokkos MPI::MPI_CXX peclet_flow_solver_mpi)
foreach(np 1 2 4)
  add_test(NAME sharp_viscous_mpi_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} -np ${np} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_sharp_viscous_mpi>)
endforeach()
