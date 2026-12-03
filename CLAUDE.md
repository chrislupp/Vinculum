# Agent Guidelines for Vinculum

Vinculum is a Rust workspace. Implement numerical code in Rust; do not add
C/C++ sources, native bindings, Eigen dependencies, or CMake builds.

- `crates/vinculum`: graph-enhanced forward/adjoint solver, SCC condensation,
  relevance filtering, optional seed coloring, block-product sweeps, callbacks
  for acyclic disciplines, and cached block-triangular local LU. Query plans,
  symbolic analyses, and numeric factors are cached separately; keep value
  updates from invalidating structural caches.
- `crates/vinculum-ude`: independent global residual solves and comparison
  benchmarks, with optional coloring, batched seeds, symbolic/factor reuse,
  and reusable `Analysis` across operating points.
- `crates/vinculum-core`: shared indexed models, sparse CSC storage, Rust
  dense/sparse/block-triangular LU with condition estimates, and shared
  structural coloring. Keep string lookups out of numerical kernels.

Use `cargo fmt --all`, `cargo clippy --locked --workspace --all-targets
--all-features -- -D warnings`, and `cargo test --locked --workspace
--all-features`. For numerical or performance changes, run benchmark correctness
with `cargo bench --locked -p vinculum-ude --all-features --bench comparison
-- --test`. Validate numerical methods independently and keep cached, refactor, and cold
solve costs separate in benchmark descriptions. Benchmarks default to one
thread; report `--threads` whenever it differs.

Record changes under `[Unreleased]` in CHANGELOG.md. Target `develop` for
feature PRs. Do not publish or push unless instructed. Releases retain the
existing PR label workflow, using the shared Cargo workspace version.
