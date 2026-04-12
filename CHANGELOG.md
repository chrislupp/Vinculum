# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
- 40 unit tests covering graph algorithms, adjoint correctness, and API validation

### Changed
- Removed `adjoint.h` and `forward.h` includes from `system.h` to reduce header coupling
- Renamed `system.h`/`system.cpp` to `derivative_system.h`/`derivative_system.cpp` to avoid conflicts with platform system headers

### Deprecated

### Removed

### Fixed

### Security
