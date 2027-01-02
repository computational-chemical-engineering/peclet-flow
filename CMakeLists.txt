cmake_minimum_required(VERSION 3.24)

# -- Supported platform -------------------------------------------------------------------------
# Wheels exist for Linux (x86-64 and aarch64), Windows x64 and macOS arm64; anywhere else pip falls
# back to THIS source distribution, and the build dies inside project() with "No CMAKE_CXX_COMPILER
# could be found" -- a message about a missing compiler when the real answer is usually "not this
# operating system". Say the real answer first. A source build on a supported platform is fine and
# is exactly what the sdist is for; it is the unknown ones that get stopped here.
# (History: a Windows user met the CMake message on 2026-09-13; the wheel probe that followed showed
#  Windows and macOS build cleanly, so they became supported rather than rejected. Linux keeps the
#  OpenMP host backend; Windows and macOS get Serial, because AppleClang ships no OpenMP and MSVC
#  reports 2.0 whatever runtime is selected. suite/docs/RELEASE_PREP.md section 11.1.)
cmake_host_system_information(RESULT PECLET_HOST_OS QUERY OS_NAME)
if(NOT PECLET_HOST_OS MATCHES "^(Linux|Windows|macOS|Darwin)$" AND NOT PECLET_ALLOW_UNSUPPORTED_PLATFORM)
  message(FATAL_ERROR
    "peclet-flow is built and tested on Linux, Windows and macOS; this host reports ${PECLET_HOST_OS}.\n"
    "  Nothing here is known to be wrong with your platform -- it has simply never been tried.\n"
    "  To try it anyway, configure with -DPECLET_ALLOW_UNSUPPORTED_PLATFORM=ON and tell us how it\n"
    "  went: https://github.com/computational-chemical-engineering/peclet/issues\n"
    "  To run peclet right now with no install at all, open the quick start in a browser --\n"
    "    https://colab.research.google.com/github/computational-chemical-engineering/peclet/blob/main/docs/notebooks/quickstart_sphere.ipynb")
endif()

# One version source: pyproject.toml (`version = "x.y.z"`); CMake derives its project version from it
# (suite/docs/QUALITY_PLAN.md D4) so the two can never disagree.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _peclet_flow_version_line REGEX "^version = \"")
string(REGEX REPLACE "^version = \"([0-9]+\\.[0-9]+\\.[0-9]+)[^\"]*\".*$" "\\1" PECLET_FLOW_VERSION
       "${_peclet_flow_version_line}")
if(NOT PECLET_FLOW_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  message(FATAL_ERROR "flow: could not read `version = \"x.y.z\"` from pyproject.toml (got '${_peclet_flow_version_line}')")
endif()
project(peclet_flow VERSION ${PECLET_FLOW_VERSION} LANGUAGES CXX)


# MSVC: the templated Kokkos translation units blow past the COFF section limit -- measured on the
# 2026-09-13 wheel probe, flow_solver_colocated.cpp raised "C1128: number of sections exceeded
# object file format limit". /bigobj raises it; there is no downside and no other compiler needs it.
if(MSVC)
  add_compile_options(/bigobj)
endif()

# Canonical build: the Kokkos `peclet.flow` cut-cell IBM Navier-Stokes solver, as an importable
# Python module. Kokkos provides the backend (CUDA / HIP / OpenMP), selected by the install prefix
# (extern/install/<backend>, built by ../tools/bootstrap_deps.sh -- a HARD build dependency).
# (Pore-network extraction moved to its own suite project: ../pnm, peclet.pnm.)
#
# Build (single-rank Python module); nanobind is found via the active interpreter (SuiteNanobind):
#   cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/../extern/install/nvidia-cuda"
#   cmake --build build -j        ->  build/peclet/flow/_flow.*.so
#
# Tests: -DPECLET_FLOW_BUILD_TESTS=ON adds tests/kokkos (single-rank kernel ctests) and, with
# PECLET_FLOW_MPI, tests/kokkos_mpi (np = 1, 2, 4) to THIS tree, plus the Python regression suite and
# the canonical verify scripts as ctests on the built module. One tree per backend. See CLAUDE.md.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Multi-rank: -DPECLET_FLOW_MPI=ON links MPI + exposes Solver.init_mpi / rank / size + the module-level
# mpi_block() in the flow module (the distributed IbmSolver step, bit-exact to single-rank). OFF (default)
# leaves the single-rank module byte-identical.
option(PECLET_FLOW_MPI "Build the flow module with the distributed (MPI) step exposed" OFF)

# Redistributable single-GPU CUDA wheel: libcudart is provided by the `nvidia-cuda-runtime` PyPI
# dependency (installed to site-packages/nvidia/cu13/lib), not the system. ON sets each module's RPATH
# to reach that wheel from its install location so `import peclet.flow` works with no system CUDA. Used
# by the peclet-flow-cu13 packaging (packaging/pyproject-cuda.toml + the release workflow's cuda job).
option(PECLET_CUDA_RUNTIME_WHEEL "RPATH the modules to the nvidia-cuda-runtime wheel's libcudart" OFF)

# Operator storage precision (QUALITY_PLAN G.6, suite/docs/SCALING_ISSUES.md #1): OFF (default)
# keeps MReal (mac_cutcell_mg.hpp) = float -- the pressure hierarchy AND, via IbmSolver::FV /
# IbmOverlay, the momentum + cut-cell overlay storage. ON makes the whole operator double end to
# end (+~12% step time); float rounding breaks the singular row-sum identity A.1 = 0 and a dense
# cut-cell bed's residual floors then REBOUNDS -- the run is invalid, not merely degraded. This
# used to be reachable only via a raw, untested `-DCMAKE_CXX_FLAGS=-DPECLET_FLOW_OPERATOR_DOUBLE`
# (renamed from PECLET_FLOW_MREAL_DOUBLE); it is now `pip install . -C
# cmake.define.PECLET_FLOW_OPERATOR_DOUBLE=ON` like every other option here. Directory-scoped so
# every target in this tree (the module, tests/kokkos, tests/kokkos_mpi) sees the same macro.
# DEFAULT ON since 2026-09-11 (SCALING_ISSUES #1, maintainer decision). Float operator storage
# silently breaks A*1 = 0 at high multigrid contrast: it fails with no error, and the porous path's
# default MG-PCG was reporting a non-finite preconditioner on 2 of 5 steps, deterministically. P1
# (2026-09-01) measured the cost of being wrong: RCP bed, rtol 1e-8 -- float 24/33/CAPPED iterations
# with div 4.51e-06, versus 14/14/28 and div 9.51e-12 in double. ~12% step time is the price of a
# default that cannot silently invalidate a dense-bed run.
#
# NOT the double-DIAGONAL fallback, which is a different thing and stays retired: it converges to the
# float-face operator rather than the true one and separated 65x on divergence (P1, DIAGRESUM vs
# exact). See docs/decisions/flow.md.
#
# Opt out with -DPECLET_FLOW_OPERATOR_DOUBLE=OFF for the float operator and its ~12%.
option(PECLET_FLOW_OPERATOR_DOUBLE "Operator (pressure + momentum + cut-cell overlay) storage in double, not float" ON)
if(PECLET_FLOW_OPERATOR_DOUBLE)
  add_compile_definitions(PECLET_FLOW_OPERATOR_DOUBLE=1)
  message(STATUS "flow: operator storage precision = DOUBLE (default since 2026-09-11; +~12% step time)")
else()
  message(WARNING "flow: operator storage precision = FLOAT. A*1 = 0 can break SILENTLY at high MG "
                  "contrast (SCALING_ISSUES #1); dense-bed results from this build are not trustworthy.")
endif()

# Test suites in this tree (suite/docs/QUALITY_PLAN.md §3.D): OFF by default so a wheel build is
# unaffected; ON in CI and in the CLAUDE.md dev recipe. tests/kokkos and tests/kokkos_mpi remain
# configurable standalone as well (their project() is guarded).
option(PECLET_FLOW_BUILD_TESTS "Build the ctest suites (tests/kokkos; + tests/kokkos_mpi with PECLET_FLOW_MPI; regression + verify scripts)" OFF)

# Dependencies via the vendored PecletDeps helper: an installed Kokkos prefix + sibling checkout for the
# dev/suite build, or FetchContent-built Kokkos + fetched core headers for a self-contained
# sdist/wheel (cibuildwheel). See cmake/PecletDeps.cmake.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PecletDeps)
peclet_require_kokkos()
peclet_require_nanobind()
peclet_sibling_include(peclet-core "${PECLET_CORE_TAG}" "../core" PECLET_CORE_INCLUDE)

# Host floating-point contraction (doc/vof_step_performance_design.md §4.5 item 6 / §5.1, A1): on a
# HOST Kokkos backend (no CUDA, no HIP) every flow target -- the solver library, the module and the
# tests, which is why this is directory-scoped and precedes them -- compiles with -ffp-contract=off,
# so no compiler default can fuse a*b+c into an FMA. Inert on today's x86-64 baseline (SSE2 has no
# FMA instruction, so nothing is contracted either way; proved bit-identical on the state hashes and
# the bubble-column dumps); it is what keeps a host result independent of the ISA once
# PECLET_FLOW_HOST_ARCH (below) enables one with FMA, and it CHANGES bits on aarch64, whose GCC
# default contracts. Device builds are untouched: nvcc keeps --fmad=true for device code.
set(_peclet_flow_host_backend OFF)
if(NOT Kokkos_ENABLE_CUDA AND NOT Kokkos_ENABLE_HIP)
  set(_peclet_flow_host_backend ON)
endif()
if(_peclet_flow_host_backend AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  message(STATUS "flow: host backend -> -ffp-contract=off")
endif()
# Opt-in host ISA (§5.1, A1): -march=${PECLET_FLOW_HOST_ARCH} on the same targets, host backends
# only. Empty (default) keeps the generic x86-64 baseline, which is what the PyPI wheels ship (§9
# Q6); site packages and dev trees set it -- `native` on a dev box, `znver4` for Snellius genoa,
# `znver3` for the workstation. With contraction off (above) the wider ISA vectorizes but does not
# fuse, so the results stay bit-identical to the generic build. Never applied to a CUDA/HIP build,
# and the shared Kokkos prefix is not touched (its own objects stay generic).
set(PECLET_FLOW_HOST_ARCH "" CACHE STRING
    "Host backends only: -march value for flow's targets (empty = generic; e.g. native, znver4)")
if(PECLET_FLOW_HOST_ARCH AND _peclet_flow_host_backend AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=${PECLET_FLOW_HOST_ARCH}>)
  message(STATUS "flow: host backend -> -march=${PECLET_FLOW_HOST_ARCH}")
elseif(PECLET_FLOW_HOST_ARCH AND NOT _peclet_flow_host_backend)
  message(STATUS "flow: PECLET_FLOW_HOST_ARCH=${PECLET_FLOW_HOST_ARCH} ignored on a device backend")
endif()

# The ONE compiled instantiation of Solver<Staggered> / Solver<Colocated> (QUALITY_PLAN G.8): the
# module and every test link it instead of instantiating the ~12 k-line class template themselves.
# PECLET_FLOW_MPI changes the class, so there is one library per configuration and each consumer
# links the matching one -- PUBLIC on the library, so the macro cannot disagree with the
# instantiation. The MPI variant is built when the option is on (the module and tests/kokkos_mpi
# need it); the plain variant when the module is single-rank or when tests/kokkos is configured.
include(PecletFlowSolver)

# ccache (QUALITY_PLAN G.8) is opt-in, via the standard -DCMAKE_CXX_COMPILER_LAUNCHER=ccache; nothing
# here turns it on. It works on the host backends. It CANNOT work on a Kokkos CUDA/HIP prefix, and
# the failure is otherwise baffling, so fail here with the reason instead: Kokkos routes device
# compilation by putting `kokkos_launch_compiler <nvcc_wrapper> <c++>` in the global
# RULE_LAUNCH_COMPILE, and that script redirects only when the executable that FOLLOWS it is the
# very compiler it was given. A compiler launcher is expanded between the two, so the launcher --
# not the compiler -- is what the script sees, it declines to redirect, and plain `c++` is handed
# nvcc's flags ("unrecognized command-line option '-arch=sm_120'") after a long build.
get_property(_peclet_flow_rule_launch GLOBAL PROPERTY RULE_LAUNCH_COMPILE)
if(CMAKE_CXX_COMPILER_LAUNCHER AND _peclet_flow_rule_launch MATCHES "kokkos_launch_compiler")
  message(FATAL_ERROR
    "flow: CMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER} cannot be combined with this "
    "Kokkos prefix -- Kokkos already owns the compile rule's launcher slot with kokkos_launch_compiler "
    "(device backend), and a second launcher breaks its redirect. Configure this tree without the "
    "launcher; ccache is available on the host-openmp / host-serial prefixes.")
endif()

if(PECLET_FLOW_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  peclet_flow_add_solver_library(peclet_flow_solver_mpi MPI)
endif()
if(PECLET_FLOW_BUILD_TESTS OR NOT PECLET_FLOW_MPI)
  peclet_flow_add_solver_library(peclet_flow_solver)
endif()

# peclet_flow -- the cut-cell IBM Navier-Stokes solver module (target; imports as peclet.flow).
# NB_STATIC: bundle nanobind's runtime into the module (no shared libnanobind to ship); the Kokkos
# device path is routed by the launch compiler regardless.
# NOMINSIZE: nanobind's default -Os size optimization is rejected by nvcc ("'s': expected a number")
# since the Kokkos device sources compile as CXX through the launch compiler.
# The extension is assembled into the PEP-420 peclet namespace as `peclet.flow` (the private `_flow`
# extension re-exported by peclet/flow/__init__.py). The package __init__.py is kept as a plain file
# under packaging/ (OUTSIDE any importable peclet/ dir, so an incomplete source package can never
# shadow the installed one) and staged into <build>/peclet/... so `PYTHONPATH=<build> python …`
# (`import peclet.flow`) works in the dev loop too. The SKBUILD install rules (guarded below) place
# it into the wheel.
nanobind_add_module(peclet_flow NB_STATIC NOMINSIZE src/flow_bindings.cpp)
set_target_properties(peclet_flow PROPERTIES OUTPUT_NAME _flow   # -> peclet.flow._flow (NB_MODULE(_flow))
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/peclet/flow")
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/packaging/flow_init.py
               ${CMAKE_CURRENT_BINARY_DIR}/peclet/flow/__init__.py COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/packaging/flow_steady.py
               ${CMAKE_CURRENT_BINARY_DIR}/peclet/flow/steady.py COPYONLY)   # march_to_steady
# Type stub of the extension (packaging/_flow.pyi), staged beside it with the PEP 561 marker. It is
# generated against an MPI-enabled host build, so it also lists the distributed names -- after
# changing a binding, regenerate it and drop the two build-specific constant values:
#   PYTHONPATH=<build> python -m nanobind.stubgen -m peclet.flow._flow -o packaging/_flow.pyi
#   then append the two private accelerator classes that public methods return (generate once with -P and copy
#   the `_AndersonAccelerator` and `_AndersonAcceleratorColocated` class blocks); tests/python/test_stub_sync.py checks them.
#   sed -i "s/^execution_space: str = .*/execution_space: str/; s/^has_mpi: bool = .*/has_mpi: bool/" \
#       packaging/_flow.pyi
# tests/python/test_stub_sync.py (ctest stub_sync) fails when a public name is missing from it.
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/packaging/_flow.pyi
               ${CMAKE_CURRENT_BINARY_DIR}/peclet/flow/_flow.pyi COPYONLY)
file(TOUCH ${CMAKE_CURRENT_BINARY_DIR}/peclet/flow/py.typed)
target_include_directories(peclet_flow PRIVATE src "${PECLET_CORE_INCLUDE}")
target_link_libraries(peclet_flow PRIVATE Kokkos::kokkos)
# G.8: the solver instantiation. STATIC, so its objects land INSIDE _flow.so -- nothing extra to
# ship in the wheel. PIC and hidden visibility on the library match what nanobind_add_module puts
# on this target, so the module's code generation is what it was before the split.
if(PECLET_FLOW_MPI)
  target_link_libraries(peclet_flow PRIVATE peclet_flow_solver_mpi)
else()
  target_link_libraries(peclet_flow PRIVATE peclet_flow_solver)
endif()
# HIP/lld strictness: nanobind's --gc-sections can drop Kokkos SharedAllocationRecord<HIPSpace> vtables
# it only later finds referenced -> "undefined hidden symbol: vtable". Keep sections on HIP (nvcc/ld is lenient).
if(Kokkos_ENABLE_HIP)
  target_link_options(peclet_flow PRIVATE -Wl,--no-gc-sections)
  # HIP/lld experiment 1 (docs/RELEASE.md §8): nanobind sets CXX_VISIBILITY_PRESET hidden, and under hipcc
  # the host objects then reference the Kokkos SharedAllocationRecord / shared_ptr control-block vtables
  # as hidden symbols that nothing defines ("undefined hidden symbol: vtable for ..."). Default visibility
  # on the HIP path only; CUDA/OpenMP builds are untouched.
  set_target_properties(peclet_flow PROPERTIES CXX_VISIBILITY_PRESET default)
endif()

# Distributed (MPI) flow: compile the binding TU with the halo-gating flag + link MPI (the core grid
# halo lives in the header-only PECLET_CORE_INCLUDE). Mirrors dem's PECLET_DEM_MPI wiring; OFF keeps the module untouched.
if(PECLET_FLOW_MPI)
  # PECLET_FLOW_MPI=1 and MPI::MPI_CXX arrive PUBLIC from peclet_flow_solver_mpi (G.8), which is
  # what guarantees the module's binding TU sees the same class the instantiation compiled.
  message(STATUS "flow: distributed step ENABLED (MPI)")
endif()

# Redistributable CUDA wheel: point the module at the nvidia-cuda-runtime wheel's libcudart via a
# relative $ORIGIN RPATH (up to site-packages, then into nvidia/cu13/lib).
if(PECLET_CUDA_RUNTIME_WHEEL)
  set_target_properties(peclet_flow PROPERTIES
    INSTALL_RPATH "$ORIGIN/../../nvidia/cu13/lib" INSTALL_RPATH_USE_LINK_PATH OFF)
endif()

# --- test suites (PECLET_FLOW_BUILD_TESTS) -------------------------------------------------------
if(PECLET_FLOW_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/kokkos)          # 44 kernel ctests (+ the `bench`-labelled instruments)
  if(PECLET_FLOW_MPI)
    add_subdirectory(tests/kokkos_mpi)    # 103 distributed ctests, np = 1, 2, 4[, 8]
  endif()

  # Python gates on the module built HERE (PYTHONPATH = this tree). Run from the repo root so the
  # scripts' relative data paths resolve. `python_*` tests exit 77 -> ctest SKIPPED, never green-by-no-op.
  # (scripts/_bootstrap.py's ensure_flow(): PYTHONPATH already makes peclet.flow importable here, so
  # this is belt-and-suspenders -- but PECLET_FLOW_BUILD is what a stale-tree-free run relies on when
  # PYTHONPATH is not the whole story, so keep it pointed at the SAME tree, never a stale sibling)
  set(_flow_py_env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR};PECLET_FLOW_BUILD=${CMAKE_CURRENT_BINARY_DIR}")
  # The single-GPU accuracy + efficiency regression suite (tests/regression/README.md): Z&H sphere,
  # random-sphere bed, hollow-ring bed on the grid ladder, checked against the recorded baseline.
  add_test(NAME regression_staggered
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/sdflow_regression.py
                   --build ${CMAKE_CURRENT_BINARY_DIR}
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(regression_staggered PROPERTIES ENVIRONMENT "${_flow_py_env}" LABELS regression
                       SKIP_RETURN_CODE 77)
  # The three smallest canonical verify scripts (CLAUDE.md "Running Tests and Verification").
  foreach(v poiseuille_flow lid_cavity_sdflow colocated_taylor_green)
    add_test(NAME verify_${v}
             COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_${v}.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(verify_${v} PROPERTIES ENVIRONMENT "${_flow_py_env}" LABELS verify
                         SKIP_RETURN_CODE 77)
  endforeach()
  # The collocated OPEN BOUNDARY: stability + mass conservation + the developed profile on one
  # coarse developing channel. Registered 2026-09-21 because nothing here covered that
  # configuration -- every other collocated ctest is Stokes or periodic/walled -- and the
  # advecting-velocity change (doc/uf_advection.md) took the channel and the BFS to NaN while all
  # 161 ctests passed. The full-fidelity studies (scripts/verify_colocated_channel.py,
  # verify_colocated_bfs.py) stay hand-run: ~20 min each is past what CI can carry.
  add_test(NAME colocated_open_boundary
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_colocated_open_boundary.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(colocated_open_boundary PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The HIGH-side domain face of a MAC face field survives the ghost fills (doc/uf_outlet_fix.md):
  # the backflow census equals the divergence-consistent outlet flux, a c = 1 scalar stays 1 in the
  # outlet column, and a high-side inflow is not handed the outlet's plane. Both grids.
  add_test(NAME open_face_plane
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_open_face_plane.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(open_face_plane PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # A scalar enters through a Dirichlet inflow face with the prescribed flux u_n * v: the inlet
  # column of a c = 1 field stays 1, and a 1-D plug's inventory is exactly U t (doc/uf_outlet_fix.md
  # section B: stale cOld ghosts, and the reflection ghost that carried u_n (2v - c_inner)).
  add_test(NAME scalar_inflow
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_inflow.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(scalar_inflow PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Block VoF + CSF in a physical domain equals the same case in cell units (u, v, w, p, C to
  # 1e-12 over 30 steps): the block advector once took the internal dt as physical, and the block
  # CSF kept a sigma from before tRef was pinned (ac09b68). Nothing else runs this combination.
  add_test(NAME vof_blocks_physical_units
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vof_blocks_physical_units.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(vof_blocks_physical_units PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # enable_vof_momentum(rho_c0, rho_c1): positional, canonical-keyword and former-keyword
  # (rho_gas/rho_liquid) calls are bitwise identical; mixed keywords raise TypeError; the swapped-pair
  # error names rho_c0 / rho_c1 (NAMING.md 0.1; the old names misled a C = 1 = gas caller).
  add_test(NAME vof_momentum_rho_names
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vof_momentum_rho_names.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(vof_momentum_rho_names PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # diagnostics.set_vof_momentum_scheme: every name round-trips, an unknown one raises ValueError,
  # set_vof_momentum_muscl stays the former spelling (doc/vof_momentum_second_order.md §7).
  add_test(NAME vof_momentum_scheme_names
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vof_momentum_scheme_names.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(vof_momentum_scheme_names PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # set_vof_viscous_interface('auto' | 'sharp' | 'averaged') resolves per
  # doc/vof_sharp_viscous_stress.md §9: AUTO = sharp on the staggered Solver with VoF, mu =
  # LinearMix(C) and the full stress; averaged + one notice with the Laplacian stress, a solid, porous
  # momentum, phase change, the harmonic face mu or SolverColocated; an explicit 'sharp' raises there.
  add_test(NAME vof_viscous_interface_auto
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vof_viscous_interface_auto.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(vof_viscous_interface_auto PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # step_adaptive(cfl_target, capillary_cfl, dt_max) is the hand-written adaptive loop BIT FOR BIT on
  # the host (min of the two vof_step_limits() products and dt_max, set_dt, step), dt is re-picked every
  # step, dt_max binds exactly, and the refusals raise. Its only other ctest is device-only (exit 77 on host).
  add_test(NAME step_adaptive
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_step_adaptive.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(step_adaptive PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # vof_step_limits(): 'courant_sum' / 'cfl_sum_dt' equal a numpy loop over the interface cells; a dt above
  # cfl_sum_dt is refused at the head of step() with every field unchanged, whatever set_vof_cfl_limit is.
  add_test(NAME vof_step_limits
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vof_step_limits.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(vof_step_limits PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The binding refuses a NaN/Inf or inadmissible setter argument with ValueError naming the
  # parameter, and a valid one still passes, on both solvers (src/flow_bindings_checks.hpp).
  add_test(NAME input_validation
           COMMAND ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_input_validation.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(input_validation PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The collocated 'embed' scheme has no advection term: step() refuses momentum advection.
  add_test(NAME embed_stokes_only
           COMMAND ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_embed_stokes_only.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(embed_stokes_only PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Variable density with implicit advection: the x-mirrored drop gives the mirrored flow, on both grids.
  add_test(NAME density_mirror
           COMMAND ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_density_mirror.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(density_mirror PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The shipped type stub packaging/_flow.pyi lists every public name of the extension.
  add_test(NAME stub_sync
           COMMAND ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_stub_sync.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(stub_sync PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS quality SKIP_RETURN_CODE 77)
  # The same face plane under MPI: an x-only split at np = 3, so the +x face has one owning rank
  # and the middle rank touches neither open face; distributed == serial to 1e-12 for the outlet
  # scalar, the backflow census and a high-side inflow, both grids (doc/uf_outlet_fix.md).
  if(PECLET_FLOW_MPI)
    add_test(NAME open_face_plane_mpi_np3
             COMMAND ${MPIEXEC_EXECUTABLE} -np 3 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_open_face_plane_mpi.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(open_face_plane_mpi_np3 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 3 SKIP_RETURN_CODE 77)
    # Gate G-B6 of doc/vof_viscous_stress_solids.md at np 8 (review S2c): the G-B3 sphere array
    # rolled so that the 8-block corner of the default partition sits on the slug's interface plane,
    # 0.2 cells from the sphere; the per-step sharp census (summed over ranks) equals np 1 and the
    # state meets G-B6's rule. The script runs np 1 and np 8 itself, one thread per rank.
    add_test(NAME sharp_viscous_solids_corner_np8
             COMMAND ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/study/sharp_viscous_solids.py gb6c
                     --mpiexec ${MPIEXEC_EXECUTABLE} --dump-dir ${CMAKE_CURRENT_BINARY_DIR}/gb6c
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(sharp_viscous_solids_corner_np8 PROPERTIES
                         ENVIRONMENT "${_flow_py_env};OMP_NUM_THREADS=1;OMP_PROC_BIND=false"
                         LABELS verify PROCESSORS 8 SKIP_RETURN_CODE 77)
    # Cut-cell scalar read-outs after a rebalance or a new geometry refuse instead of returning the
    # old operator's values (np 2: 75 % off in the wall flux and a heap overrun before the fix).
    foreach(_np 1 2 4)
      add_test(NAME scalar_cutcell_stale_mpi_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_cutcell_stale_mpi.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(scalar_cutcell_stale_mpi_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77)
      # A conjugate body keeps its solid material after a rebalance, also when a block keeps its size and
      # moves (before the fix: solid mass 26 % off).
      add_test(NAME scalar_cutcell_body_mpi_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_cutcell_body_mpi.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(scalar_cutcell_body_mpi_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77)
    endforeach()
    # The force on touching bodies: contacts on a rank boundary, a block edge and the periodic faces
    # do not feel a pressure constant, and the same stored fields give the single-rank force.
    foreach(_np 1 2 4)
      add_test(NAME hydro_force_touching_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_hydro_force_touching.py mpi
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(hydro_force_touching_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77)
    endforeach()
    foreach(_np 2 4)  # np 2: a wall on the rank boundary; np 4: both walls
      add_test(NAME scalar_cutcell_face_walls_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_cutcell_face_walls.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(scalar_cutcell_face_walls_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
  endif()
  # The per-cell body force and drag coefficient are placed where the velocity lives (face mean on
  # the MAC grid, cell value collocated) on every density model; second-order steady Stokes.
  add_test(NAME cell_force_placement
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_cell_force_placement.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(cell_force_placement PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Wall-normal mirror symmetry of the step (single phase, structured VoF + CSF, block VoF) and the
  # second-order placement of the variable viscosity on the MAC grid: the staggered unknowns once
  # read mu half a cell off, which sent a bubble column's bubbles to the LOW wall either way round.
  add_test(NAME mirror_symmetry
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_mirror_symmetry.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(mirror_symmetry PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The velocity multigrid takes a scalar mu: an explicit request with a variable viscosity raises
  # (either order), and AUTO keeps a variable viscosity on the red-black smoother.
  add_test(NAME velocity_solver_variable_mu
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_velocity_solver_variable_mu.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(velocity_solver_variable_mu PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Switching an operator mode (variable mu / rho, porous momentum, implicit advection) OFF: the
  # constant-coefficient steps that follow equal, bitwise, a solver that never had the mode.
  add_test(NAME operator_mode_switch_off
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_operator_mode_switch_off.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(operator_mode_switch_off PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME operator_mode_switch_off_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_operator_mode_switch_off.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(operator_mode_switch_off_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # The same for the PRESSURE operator (variable density, porous continuity), on flows whose
  # predictor is not solenoidal, over 20 steps; every driver, open faces, serial and np 2.
  add_test(NAME pressure_operator_switch_off
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_pressure_operator_switch_off.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(pressure_operator_switch_off PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME pressure_operator_switch_off_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_pressure_operator_switch_off.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(pressure_operator_switch_off_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # set_mu (or, in a physical domain, the first set_dt) after the geometry reaches the stored wall
  # fold of the constant-coefficient domain-BC operator: bitwise the run that set it before.
  add_test(NAME late_viscosity_wall_fold
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_late_viscosity_wall_fold.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(late_viscosity_wall_fold PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The outflow backflow term enters the momentum diagonal once per Picard iteration, also where the
  # stencil is stored (Stokes past a solid): bitwise the run that rebuilds it; steady outlet value.
  add_test(NAME backflow_term_once
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_backflow_term_once.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(backflow_term_once PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The implicit drag enters the momentum equation whichever velocity solver is selected (walls + solid
  # + advection + an explicit velocity multigrid used to drop it): 'multigrid' = 'gauss_seidel'.
  add_test(NAME drag_velocity_solver
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_drag_velocity_solver.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(drag_velocity_solver PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The implicit drag has its full weight in the cut cells of an immersed solid (it acted as beta / D, D
  # the cut-cell row scale): Brinkman flow between plates, its order, walls and particles that co-move.
  add_test(NAME drag_cut_cells
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_drag_cut_cells.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(drag_cut_cells PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The pressure loop of the porous mode at an immersed wall: one step removes a pressure disturbance to
  # 1e-9 of it (0.06 to 0.42 were left while the drag had the wrong weight in cut cells).
  add_test(NAME drag_pressure_loop
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_drag_pressure_loop.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(drag_pressure_loop PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME drag_pressure_loop_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_drag_pressure_loop.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(drag_pressure_loop_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # The outflow backflow term in the cut cells of a solid that reaches the outlet: equal to an implicit drag
  # with the same coefficient, to round-off (it acted as beta / D, D the cut-cell row scale).
  add_test(NAME backflow_cut_cells
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_backflow_cut_cells.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(backflow_cut_cells PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # No default time step: step() and every other call that uses dt raises until set_dt (or step_adaptive);
  # dt, rho and mu read back; an initial velocity in physical units needs the time step first.
  add_test(NAME time_step_required
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_time_step_required.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(time_step_required PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # A momentum solve that the stagnation guard ends above its tolerance warns once and is counted; the
  # guard's round-off exits (hydrostatic balance) do not.
  add_test(NAME momentum_stall_warning
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_momentum_stall_warning.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(momentum_stall_warning PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Under MPI every rank gets that warning at the same point (a filter that makes it an error stops all of
  # them, not rank 0 alone); the default filters print it on rank 0 only.
  if(PECLET_FLOW_MPI)
    add_test(NAME momentum_stall_warning_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_momentum_stall_warning_mpi.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(momentum_stall_warning_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 TIMEOUT 300 SKIP_RETURN_CODE 77)
  endif()
  # A momentum solve that ends at its cap is counted and leaves its residual; the Chebyshev fallback.
  add_test(NAME momentum_capped_solves
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_momentum_capped_solves.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(momentum_capped_solves PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # 1, 2 or 3 cells along a periodic axis give the velocity of 4 (every ghost layer filled).
  add_test(NAME thin_periodic_box
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_thin_periodic_box.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(thin_periodic_box PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME thin_periodic_box_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_thin_periodic_box.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(thin_periodic_box_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  if(PECLET_FLOW_MPI)
    # One cell on a rank at a wall: refused where the next rank would read behind the wall, else right.
    add_test(NAME one_cell_block_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_one_cell_block_mpi.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(one_cell_block_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # An outflow on the low side of an axis gives the mirror image of one on the high side.
  add_test(NAME low_side_outflow
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_low_side_outflow.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(low_side_outflow PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME low_side_outflow_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_low_side_outflow.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(low_side_outflow_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # Several outer iterations per step: uniform along z, fully implicit once converged, d(eps)/dt kept; ranks agree.
  add_test(NAME outer_iterations
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_outer_iterations.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(outer_iterations PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME outer_iterations_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_outer_iterations.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(outer_iterations_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()
  # A scalar without cutcell=True beside a solid: the ghost projection refuses it, the other schemes keep it uniform.
  add_test(NAME ghost_scalar_refused
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_scalar_refused.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(ghost_scalar_refused PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME ghost_scalar_refused_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_scalar_refused.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(ghost_scalar_refused_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # The same face velocities after the ghost projection was switched off: refused until the next step().
  add_test(NAME ghost_face_field_stale
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_face_field_stale.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(ghost_face_field_stale PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME ghost_face_field_stale_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_face_field_stale.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(ghost_face_field_stale_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # VoF beside a solid with the ghost projection switched on: refused in a moving fluid.
  add_test(NAME ghost_vof_refused
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_vof_refused.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(ghost_vof_refused PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME ghost_vof_refused_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_vof_refused.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(ghost_vof_refused_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # A scalar without cutcell=True that nothing would transport (no openness, no face velocities yet): refused.
  add_test(NAME scalar_not_transported
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_not_transported.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(scalar_not_transported PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME scalar_not_transported_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_not_transported.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(scalar_not_transported_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # A NaN in the velocity, the pressure or a force is reported by the momentum and pressure solves.
  add_test(NAME not_finite
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_not_finite.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(not_finite PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME not_finite_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_not_finite.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(not_finite_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # Dynamic contact angle and hysteresis with a wetting domain wall: refused, they act on an immersed solid only.
  add_test(NAME dynamic_angle_domain_wall
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_dynamic_angle_domain_wall.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(dynamic_angle_domain_wall PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME dynamic_angle_domain_wall_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_dynamic_angle_domain_wall.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(dynamic_angle_domain_wall_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # A contact angle on a wall of the domain has no effect on VoF blocks: refused in every order of the calls.
  add_test(NAME blocks_wetting_wall
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_blocks_wetting_wall.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(blocks_wetting_wall PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME blocks_wetting_wall_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_blocks_wetting_wall.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(blocks_wetting_wall_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # Collocated momentum advection: mirrored flows give mirrored results, past a solid and with variable density.
  add_test(NAME colocated_advection_symmetry
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_colocated_advection_symmetry.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(colocated_advection_symmetry PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME colocated_advection_symmetry_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_colocated_advection_symmetry.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(colocated_advection_symmetry_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # Walls without a solid: a selected velocity multigrid gives way to 'gauss_seidel' under drag, variable
  # density or implicit advection (its folded operator holds none of them): bitwise.
  add_test(NAME velocity_mg_walls_fallback
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_velocity_mg_walls_fallback.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(velocity_mg_walls_fallback PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The coarse-level option of the velocity multigrid: inert at mu dt/(rho h^2) <= 16, its levels, and
  # that it follows the time step and the geometry.
  add_test(NAME velocity_mg_coarse
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_velocity_mg_coarse.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(velocity_mg_coarse PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME velocity_mg_coarse_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_velocity_mg_coarse_mpi.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(velocity_mg_coarse_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # The velocity multigrid is rebuilt after a late set_velocity_solver, a new geometry or a rebalance
  # (np 2, also with the default solver); it used to crash.
  add_test(NAME velocity_mg_rebuild
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_velocity_mg_rebuild.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(velocity_mg_rebuild PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME velocity_mg_rebuild_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_velocity_mg_rebuild.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(velocity_mg_rebuild_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # Physical domain: the fields stored in internal units follow the first set_dt, which fixes the time
  # unit: bitwise the run that called set_dt first.
  add_test(NAME late_time_unit
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_late_time_unit.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(late_time_unit PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The AUTO scheme's fallback ghost -> gauge-exact (variable density, VoF) puts the cut-cell openness
  # back into the pressure operator: equal to an explicit 'gauge-exact' solver.
  add_test(NAME ghost_fallback_openness
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_fallback_openness.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(ghost_fallback_openness PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Porous continuity with walls, without a solid and without drag: the momentum operator holds the porosity,
  # equal to the run with a zero drag field.
  add_test(NAME porous_walls_momentum
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_porous_walls_momentum.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(porous_walls_momentum PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # set_mu after set_property_mode('variable') reaches the default viscosity field; a field that the user or
  # a closure wrote is kept. Bitwise.
  add_test(NAME late_scalar_viscosity
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_late_scalar_viscosity.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(late_scalar_viscosity PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # A rebalance evaluates the exact wall crossings of a scene again on the new block (np 3: the middle rank
  # moves but keeps its cell count).
  if(PECLET_FLOW_MPI)
    foreach(_np 2 3)
      add_test(NAME exact_crossings_rebalance_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_exact_crossings_rebalance.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(exact_crossings_rebalance_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77)
    endforeach()
  endif()
  # diagnostics.velocity_solver() names the solver that runs, and a selected multigrid that is replaced is
  # reported once.
  add_test(NAME velocity_solver_name
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_velocity_solver_name.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(velocity_solver_name PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The moving-wall term of the right-hand side is the one of the operator of the same iteration: rebuilding
  # the wall velocity or the geometry before every step, or a rebalance, changes nothing.
  add_test(NAME moving_wall_term
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_moving_wall_term.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(moving_wall_term PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    foreach(_np 2)
      add_test(NAME moving_wall_term_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_moving_wall_term.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(moving_wall_term_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77)
    endforeach()
  endif()
  # A closed domain face is not surface of a moving body: no flux through a closed box, the area of the body
  # and the traction as without domain walls.
  add_test(NAME moving_body_domain_walls
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_moving_body_domain_walls.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(moving_body_domain_walls PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    add_test(NAME moving_body_domain_walls_np2
             COMMAND ${MPIEXEC_EXECUTABLE} -np 2 ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_moving_body_domain_walls.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(moving_body_domain_walls_np2 PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify PROCESSORS 2 SKIP_RETURN_CODE 77)
  endif()
  # The sharp viscous stress next to an outflow face: undivided and through init_mpi, the same flow.
  if(PECLET_FLOW_MPI)
    foreach(_np 1 2)
      add_test(NAME sharp_stress_outflow_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_sharp_stress_outflow.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(sharp_stress_outflow_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77)
    endforeach()
  endif()
  # The AUTO scheme's fallback to gauge-exact is kept at the next geometry build and after a rebalance (np 2),
  # and VoF counts also when it is enabled before the geometry: bitwise an explicit 'gauge-exact'.
  add_test(NAME collocated_auto_kept
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_collocated_auto_kept.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(collocated_auto_kept PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  if(PECLET_FLOW_MPI)
    foreach(_np 2)
      add_test(NAME collocated_auto_kept_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} -np ${_np} ${MPIEXEC_PREFLAGS} ${Python_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_collocated_auto_kept.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(collocated_auto_kept_np${_np} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                           LABELS verify PROCESSORS ${_np} SKIP_RETURN_CODE 77)
    endforeach()
  endif()
  # Leaving the ghost projection after the geometry puts the cut-cell openness back into the pressure
  # operator: equal to a solver that never had it.
  add_test(NAME ghost_projection_off
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_ghost_projection_off.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(ghost_projection_off PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Full viscous stress at large dt (doc/full_viscous_stress.md WO-3, G3 (ii) short form): the
  # rotating-core Stokes problem at mu ratio 100, D = 1e4: no growth as design Amendment A3 states it
  # (d_n = max|u^n - u^N| <= 2 d_0, d_{N-1} <= 1e-8 d_0). The full G3 set:
  # tests/study/full_stress_large_dt.py couette rotcore spheres.
  add_test(NAME full_stress_large_dt
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/study/full_stress_large_dt.py ctest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(full_stress_large_dt PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Review S2: an OPEN face (plug inflow -x, outflow +x, walls in y, 10x mu(x, y)) is outside the
  # §6 stability proof; steady Stokes at dt 20 and 1000 (D up to 1000), full and laplacian.
  add_test(NAME full_stress_large_dt_outflow
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/study/full_stress_large_dt.py outflow
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(full_stress_large_dt_outflow PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The guard against the collocated face-acceleration kick (doc/collocated_varrho_forces.md §7.6;
  # suite-wide register "Collocated forces stay in the implicit predictor"): every collocated
  # density path is stable at mu*dt/(rho h^2) up to 100 (seeded-checkerboard growth, G2) and has a
  # dt-independent steady state (G3). A gate, not a grep: the defect has no token.
  add_test(NAME collocated_stability_guard
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_collocated_stability_guard.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(collocated_stability_guard PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # The balanced-force projection's pressure split never counts the balanced pressure twice: a
  # restart without "p_balanced" and an OFF -> ON switch re-split (doc/collocated_varrho_forces.md
  # §4.6.2), on both grids.
  add_test(NAME balanced_force_restart
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_balanced_force_restart.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(balanced_force_restart PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The projected initial guess of the projection solve (opt-in E, doc/vof_projection_cost_design.md
  # §5.3): the cold first step and the step after a state write are bitwise 'zero', every guessed
  # solve meets the stop bound (G-E2), x0 = 0 on solids, the Chebyshev driver raises.
  add_test(NAME projected_guess
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_projected_guess.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(projected_guess PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # The hydro force/torque getters (reaction AND traction) are unit-covariant: one periodic sphere,
  # translating and spinning, in cell units and two physical systems gives the same dimensionless
  # drag, torque and traction/reaction ratio. The traction once converted twice under a physical
  # domain (identity in cell units, so every cell-unit gate passed). Also gates the names (the
  # deprecated hydro_force_torque() == diagnostics.hydro_force_torque_traction()) and the public
  # reaction torque's accuracy (steady spinning sphere; zero on a translating one).
  add_test(NAME hydro_force_units
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_hydro_force_units.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(hydro_force_units PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # A constant added to the pressure changes no force or torque on any body: touching and overlapping
  # spheres, a sphere on a wall, one cell apart, cubic and unequal cells. And the buoyancy of a sphere
  # one cell above the floor of a closed tank (0.86 of it while the regions of two close bodies were open).
  add_test(NAME hydro_force_touching
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_hydro_force_touching.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(hydro_force_touching PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77)
  # Cut-cell scalar transport (doc/scalar_ibm_design.md §11, WO-3): the accuracy gates G1, G2, G3a,
  # G3b (+ its budget identity) and G7, one ctest each, and the API refusals; WO-5 G9, G9b, WO-5b G9c, WO-5c G-adv, WO-6 G8, G5b. The steady ones run on the two coarsest rungs
  # (ruling D-WO3-1: the level-0 preconditioner needs O(N) iterations until ScalarMG, WO-4).
  # WO-7 (conjugate): the k_s = k_f unit checks, G4, G5a, G6 (one ctest per case), and the
  # conducting-sphere G-adv(b) row. WO-8: G13 (sphere pairs at a gap / in contact, Dirichlet and
  # conjugate; the thin-plate warning).
  foreach(g api g1 g2 g3a g3b g7 giter g9 g9b g9c gadv g8 g5b conj_unit g4 g5a g6_1 g6_2 g6_3 g6_4
            g6_5 g6_6 gadv_conj g13)
    add_test(NAME scalar_cutcell_${g}
             COMMAND ${Python_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_cutcell_gates.py ${g}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(scalar_cutcell_${g} PROPERTIES ENVIRONMENT "${_flow_py_env}"
                         LABELS verify SKIP_RETURN_CODE 77 TIMEOUT 7200)
  endforeach()
  # An immersed wall on, or within round-off of, a plane of cell faces is never lost (design A4).
  add_test(NAME scalar_cutcell_face_walls
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scalar_cutcell_face_walls.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(scalar_cutcell_face_walls PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # Steady marches (doc/steady_acceleration.md WO-4): march_to_steady(accelerate=False) is the
  # study's march bit for bit (G0(b)), the accelerated and plain fixed points agree to 1e-8 (a small
  # G1), a march-unstable case is not certified by either driver (G7a), and the driver's
  # certification on scripted monitor sequences ("pass" / "slow" / "budget").
  add_test(NAME march_to_steady
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_march_to_steady.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(march_to_steady PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # diagnostics.steady_residual: the residual of the steady discrete equations march_to_steady
  # drives to zero -- exact operator identities, affine in z, no effect on later
  # steps unless a mode left its stencil behind, zero at a march's fixed point, refusals.
  add_test(NAME steady_residual
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_steady_residual.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(steady_residual PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # SteadyStokes: the region solve = spsolve on the probed K, two regions in one
  # mask, rerun bitwise, refusals, the aliased velocity stencil bitwise to the copied one.
  add_test(NAME steady_stokes
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_steady_stokes.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(steady_stokes PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # The same solve's refusals after set_region (one per Solver call that changes the operator), its
  # data edge cases, and 100 steps of the Solver from the direct solution.
  add_test(NAME steady_stokes_guard
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_steady_stokes_guard.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(steady_stokes_guard PROPERTIES ENVIRONMENT "${_flow_py_env}"
                       LABELS verify SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # QUALITY_PLAN D3: `src/` carries no environment variable that can change a result (package E).
  add_test(NAME no_env_knobs
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_no_env_knobs.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(no_env_knobs PROPERTIES LABELS quality)
  # QUALITY_PLAN G.6: no hard (float) cast / float-typed view on the operator-storage path outside
  # the allow-list (mreal/MReal must be used, or the line carries a PRECISION-EXEMPT reason).
  add_test(NAME no_float_operator_casts
           COMMAND ${Python_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_no_float_operator_casts.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(no_float_operator_casts PROPERTIES LABELS quality)
  # Iteration order follows storage (suite/docs/CONVENTIONS.md): every MDRange kernel uses the
  # x-fastest aliases of src/policy.hpp, never Kokkos' backend-default order (z-fastest on host).
  add_test(NAME iteration_order
           COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_iteration_order.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(iteration_order PROPERTIES LABELS quality)
endif()

# --- pip / scikit-build-core install rule -------------------------------------------------------
if(DEFINED SKBUILD)
  install(TARGETS peclet_flow LIBRARY DESTINATION peclet/flow COMPONENT python)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/flow_init.py
          DESTINATION peclet/flow RENAME __init__.py COMPONENT python)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/flow_steady.py
          DESTINATION peclet/flow RENAME steady.py COMPONENT python)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/_flow.pyi
                ${CMAKE_CURRENT_BINARY_DIR}/peclet/flow/py.typed
          DESTINATION peclet/flow COMPONENT python)
endif()
