# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Block-product graph sweeps: large partials use cache-friendly sparse kernels or dense GEMM, and small cross-group partials are merged into one sparse product per group
- Block-triangular decomposition of coupled groups with per-block dense/sparse LU selection (`vinculum::Options::local_lu`, `LuMethod`) driven by symbolic fill prediction, parallel block factorization, and reusable `BlockStructure`/`SparseSymbolic` analyses
- Benchmark results comparing develop and this branch, single- and multi-threaded (`benchmarks/results/2026-12-02-block-products.md`)
- Separate structural and value revisions: value-only partial updates keep query plans, colorings, and symbolic analyses, and refactor only affected groups
- Partial handles (`partial_id`, `partial_structure`, `set_partial_values`) for allocation- and lookup-free value updates, plus `set_partial_column_major`
- `Options::threads` for both solvers, with faer parallel kernels, parallel independent factorizations, and column-split block products
- Concurrent graph queries: `vinculum::System` is `Send + Sync` and every query takes `&self`
- Batched block callbacks (`set_forward_block_solver`, `set_adjoint_block_solver`) processing all seeds per query
- `compute_totals_into` and `DenseMatrix::{get, to_row_major}`
- UDE `Linearization::analyze` / `prepare_with` and `Options::reuse_symbolic` for reusing coloring and symbolic LU across operating points
- Reciprocal one-norm condition estimates for every factorization, singular-matrix rejection below machine epsilon, and `Stats::reciprocal_condition`
- Structured errors (`Error::kind`, `ErrorKind`)
- Bitset condensation-based sparsity inference processing 64 seeds per word, with chunked memory use
- `refactor-query` benchmark scope, `--threads` benchmark option, and Criterion `refactor` entries
- Coverage and minimum-supported-Rust-version CI jobs; `rust-version = "1.87"`
- Public-release review packet (`.papercut.yaml`) for Papercut 1.2.0, following Prelude's: an overview of the derivative methods (`public_release/report.md`), the Distribution A statement with the case number, left as `AFRL-2026-XXXX`, on the cover and in every page footer, and an explicit manifest of the first-party source, tests, examples, benchmarks, documentation, and build and release configuration
- Two-dimensional discipline/coupling-width benchmark sweep with matched coloring, cold/cached scaling plots, speedup heatmaps, and reproducible CSV results
- Scalable feed-forward chains with a cycle confined to the final two disciplines, independent derivative validation, and matched graph/UDE runtime comparisons
- Optional forward/reverse/automatic coloring for the graph solver, using the same conservative structural reachability and greedy seed compression as the UDE
- Large coupling benchmarks with independent state and seed dimensions, dense mixing blocks, cyclic rings, SCC-size reporting, and matched colored/uncolored timing scopes
- Scalable Rust benchmark example with independent discipline/input/output dimensions, chain and coupled-pair workloads, analytic derivative checks, CSV timings, and UDE optimization ablations
- Independent global UDE crate with naive and optimized presets, optional coloring, LU reuse, batched RHS, and operation counts
- Shared indexed Rust model and sparse CSC matrix storage with faer dense/sparse LU
- Reusable UDE workspaces and independent control of benchmark optimizations
- Rust graph solver with iterative SCC condensation, relevance filtering, batched sweeps, callbacks for acyclic disciplines, and cached local factorizations
- Rust tests for numerical agreement, sparse storage scaling, deep graph chains, callback routing, cache invalidation, and workspace reuse
- Cargo workspace, locked dependencies, cross-platform Rust CI, and thin LTO release profile
- Comparison benchmarks that separately report cold numeric assembly, cached queries, preparation, and buffer reuse

### Changed
- Variable sizes and sparse indices are `usize`; `set_partial_dense` is replaced by explicit `set_partial_row_major` / `set_partial_column_major`
- `vinculum_core::Model` fields are private behind accessors; `Partial` stores CSC matrices
- Graph `cold` benchmark scopes now also rebuild symbolic analyses; the previous numeric-only scope is `refactor`
- Graph and UDE `Stats` are `#[non_exhaustive]`; `vinculum::Options` gains `local_lu` and `threads`, and UDE `Options` gains `reuse_symbolic` and `threads`
- `vinculum` is a development-only dependency of `vinculum-ude`
- Replaced the original C++ graph implementation and Rust FFI bindings with Rust
- Migrated build, examples, documentation, and release versioning from CMake to Cargo

### Removed
- C++ sources/headers, C API, Eigen dependencies, native build scripts, CMake files (including the stale `cmake/VinculumConfig.cmake.in`), and C++ CI jobs

### Fixed
- Cargo `unused_dependencies` warning for `vinculum-ude`
- Coverage reporting, configured in `.codecov.yml` but not generated by CI
- Graph coupled-group dense/sparse selection by density alone, which chose dense LU for a reducible 25%-dense group where sparse elimination was 2.7× faster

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
