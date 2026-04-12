# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-04-12

### Added
- Core total derivative solver using coupled adjoint with DAG-based dependency tracking
- `System` class: public API for registering disciplines, connections, design variables, responses
- `Graph`: directed graph from discipline I/O connections
- `SccComputer`: Tarjan's algorithm for strongly connected component detection
- `CondensedGraph`: SCC condensation with Kahn's topological sort
- `RelevanceFilter`: bidirectional BFS pruning of irrelevant disciplines
- `AdjointEngine`: backward sweep with chain rule (feed-forward) and SparseLU (coupled groups)
- Dual API for partial derivatives: Eigen sparse matrices and raw triplet data
- Black-box adjoint solver callback support for disciplines with custom linear solves
- `compute_totals()` and `compute_totals_for_response()` for total derivative queries
- Forward mode total derivative engine with `compute_totals_forward()` and `compute_totals_for_design_var()`
- `ForwardCallback` support for black-box forward Jacobian-vector products via `set_forward_solver()`
- `CondensedGraph::forward_topo_order()` for forward sweep ordering
- Feed-forward and Sellar coupled examples
- 75 unit tests achieving 100% code coverage (line and function)

### Changed
- Removed `adjoint.h` and `forward.h` includes from `system.h` to reduce header coupling
- Renamed `system.h`/`system.cpp` to `derivative_system.h`/`derivative_system.cpp` to avoid conflicts with platform system headers
- Improved example programs with educational output and MDO context

### Deprecated

### Removed

### Fixed
- Fixed adjoint callback crash when routing contributions to upstream connected inputs
- Removed dead code branches for pre-initialized total derivative accumulators
- Validate that design variables are not connected inputs during `setup()` (fixes #8)
- Updated CLAUDE.md project description from template placeholder (#2)
- Fixed README.md template leftovers and added missing content (#3)
- Added Eigen3 3.4+ to CLAUDE.md requirements (#4)
- Added `[[nodiscard]]` attributes to all const accessor methods to satisfy clang-tidy
- Replaced `std::reverse`/`std::sort` with `std::ranges` equivalents in SCC computation
- Used designated initializers for `PartialKey` construction in adjoint and forward engines

### Security
[Unreleased]: https://github.com/chrislupp/Vinculum/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/chrislupp/Vinculum/releases/tag/v0.1.0
