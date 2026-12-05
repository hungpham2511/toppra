# Changelog

## Unreleased

- [cpp] Add CartesianAccelerationNorm, a limit on the acceleration norm of a frame along the path
- [cpp] Seidel: optionally enforce norm constraints exactly, by a scalar quadratic with x fixed and cutting planes otherwise

## 0.6.11 (November 2 2026)

- [cpp] ConstAccel uses the segment that starts at a gridpoint when evaluated at the gridpoint's time (#230)
- [cpp] Seidel: remove parallel constraint rows before solving, fixing failures at degenerate stages
- [cpp] Forward pass: use the control found for the controllable set's upper bound when solving there again fails

## 0.6.10 (August 25 2026)

- [python] Avoid importing optional solvers when checking their availability (#298)
- [python] Fix cvxpy matrix multiplication warnings (#300)
- [ros] Fix ordering of find_package for ament_cmake (#299)

## 0.6.9 (July 23 2026)

- [cpp] Add exports to fix Windows builds (#294)
- [ci] Update Python/Ubuntu and cibuildwheel action versions (#295)
- [cpp] Simplify vector typedefs by removing allocators and drop support for Eigen 3.3 and lower

## 0.6.8 (April 23 2026)

- [cpp] fix: pinocchio v4 compatibility
- [cpp] Fix gtest target_link_libraries usage when fetching from source (#286)
- [cpp] Fix missing cassert includes in headers

## 0.6.7 (April 9 2026)

- [cpp] Modernize googletest CMake usage (#283)

## 0.6.6 (Mar 31 2026)

- [ros] Add python3-dev and eigen as a dependency in package.xml (#278)
- [cpp] Update CMake syntax for Eigen3 version checking (#279)
- [cpp] Add missing cassert includes (#280)

## 0.6.5 (Mar 28 2026)

- [python]: Go back to master branch of hungpham2511 qpOASES repo (#273)
- Prepare for ROS build farm (#277)

## 0.6.4 (Jan 26 2026)

- [cpp]: fix: Update parametrizer test comparisons (#264)
- [cpp]: fix: Seidel LP 1D: incoherent bounds (#244)
- [cpp]: fix: Cannot convert from 'initializer list' to 'toppra::BoundaryCond' (#245)
- Move Python library to its own subfolder to support building as ROS 2 package (#266)
- Fix Python and C++ CI, disable ECOS solver in tests (#270)
- Update path for building wheels in CI (#272)

## 0.6.2 (Sept 19 2023)

### Changed

- [cpp]: warn when solver fails. (#241)

## 0.6.1

### Changed

- [cpp]: fix numerical issue in Seidel solver for 1D problems. (#232)

## 0.6.0 (Mar 08 2023)

### Added
- [python] seidelWrapper solves 1d LP instead of 2d LP when x_min == x_max and solve_1d > 0
- [python] Fixed planning_utils.py to follow the latest api of toppra.algorithm.ParameterizationAlgorithm
- [cpp] add initial gridpoints to proposeGridpoints method.

### Changed
- fix: the f-string bug when hot_qpoases solver failed (#208)
- feat(solver): Make seidel solver(cython) solves 1D LP when possible (#223)
- feat(cpp,constraint): Make Interpolation the default method (#225)
- fix(util): toppra.compute_trajectory() does not return aux data. (#224)

## 0.5.2 (Nov 19 2022)
- [cpp] always define all installed symbols.

## 0.5.0 (July 08 2021)

- [cpp] Minor PR to make the cpp part compiles on windows64 (msvc). Thanks @ahoarau.
- [cpp] Fixed out of bounds issue in parametrizer::ConstAccel.
- [cpp] Fixed incorrect variable bug in seidel solver.
- [cpp] [#187] Expose waypoint times in parametizers.
- [python] Fix linting error that causes CI failure
- [ci] Do integration testing in gh action instead of circle CI
- [ci] Remove Circle CI and use Github Action for all testings

## 0.4.2 (Aug 08 2021)
- [cpp] Replace for loop in piecewise poly path to find index by std::lower_bound.


## 0.4.1 (May 06 2021)

### Added
- [python] Fixed build error for numpy versions <= 1.20
- [cpp] Implement spline parametrizer

## 0.4.0 (Mar 16 2021)

### Added
- [python] Fixed build error when cython and numpy were not pre-installed
- [python] Fix a bug that prevent user from using the ConstAccelParametrizer
- [python] Allow specifying minimum nb of grid-points during automatic selection
- [python] Minor performance tweak in reachability_algorithm.py
- [ci] Fix python2.7 dependencies
- [python] Minor bug fixed in the SimplePath class
- [cpp] [#129][#129] Implement constant-acceleration trajectory parametrizer
- [cpp] [#143][#143] Add PathParametrizationAlgorithm::setGridpoints
- [cpp] [#146][#146] Add constraint::CartesianVelocityNorm
- [cpp] [#158][#158] Add Seidel solver.
- [cpp] Enhance Seidel solver numerical behaviour.
- [cpp] [#161] Enable to construct spline from 1st and 2nd order derivatives at the curve endpoints

### Changed
- [cpp] [#153] Fix variable mismatch in constraint::CartesianVelocityNorm

### Improved Documentation

- Switch to furo theme for better readability.

## 0.3.1 (Aug 23 2020)

### Added
- [docs] Use example gallery to show examples.
- [cpp] Implement serialization/deserialization for piecewise poly trajectory.
- [cpp] Provide Python bindings for PiecewisePolyPath, TOPPRA and constraint classes.
- [cpp] Construct piecewise poly as a hermite spline.
- [cpp] Add varying joint velocity limits.
- [python] [#117] Provide an option to allow Python 2.7 usage
- [python] [#117] Post-processing is now done via parametrizer classes.

### Changed
- [python]Add some type annotations to parameterizer.py
- [python]Support older interpolation method.
- [cpp] Minor improvement to PiecewisePolyPath.
- [python] Implement `ParametrizeConstAccel` to allow reparametrize path.
- [python] Parametrization output accessible via ParameterizationData class.
- [python] Remove useless `scaling` in parameter computation.
- [cpp] Clamp velocities to be within controllable sets.
- [ci] [#117] Improve CI pipeline to test on several python versions
- [ci] [#139] Automate publish to PyPI server


## 0.3.0 (May 3 2020)

Major release! Implement TOPPRA in C++ and several improvements to Python codebase.

### Added

- [cpp] Add solver wrapper based on GLPK.
- [cpp] Initial cpp TOPPRA implementation: compute parametrization, feasible sets, qpOASES solver wrapper.
- [python] Implement a new trajectory class for specified velocities.

### Changed

- [python] Improve documentation for `toppra.constraint`
- [python] #98: Eliminate use of deprecated method.
- [cpp] Bug fixes in solver wrapper.
- [python] Simplify TOPPRA class interface.
- [python] [0e022c][cm-0e022c] Update README.md to reflect development roadmap.
- [python] Format some source files with black.
- [python] [#78][gh-78] Improve documentation structure.
- [python] [#79][gh-79] Improve documentation structure.

### Removed

- Dropping support for Python2.7. Adding type annotation compatible to Python 3.

## 0.2.3 (Jan 25 2020)

- Auto-gridpoints feature (#73)

## <0.2.3
- Many commits and features.

[gh-78]: https://github.com/hungpham2511/toppra/pull/78
[gh-79]: https://github.com/hungpham2511/toppra/pull/79
[#117]: https://github.com/hungpham2511/toppra/pull/117
[#129]: https://github.com/hungpham2511/toppra/pull/129
[#143]: https://github.com/hungpham2511/toppra/pull/143
[#146]: https://github.com/hungpham2511/toppra/pull/146
[#158]: https://github.com/hungpham2511/toppra/pull/158
[cm-0e022c]: https://github.com/hungpham2511/toppra/commit/0e022c53ab9db473485bd9fb6b8f34a7364efdf8
