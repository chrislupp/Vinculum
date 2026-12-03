# Vinculum

[![Build and Tests](https://github.com/chrislupp/Vinculum/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/chrislupp/Vinculum/actions/workflows/build.yml)

A Rust workspace for total derivatives of coupled multidisciplinary systems.
All numerical implementations and dependencies are Rust. No C/C++ compiler,
Eigen installation, native bindings, or CMake build is required.

| Crate | Method |
| --- | --- |
| `vinculum` | Graph-enhanced forward and adjoint sweeps with SCC condensation and relevance filtering |
| `vinculum-ude` | Global unified derivative equations, with independently optional coloring, factor reuse, and batched solves |
| `vinculum-core` | Shared indexed model, sparse CSC matrices, and faer dense/sparse LU kernels |

The graph solver handles acyclic disciplines with block products and solves
coupled SCCs locally. Large partials are applied with cache-friendly sparse
kernels or dense GEMM; small partials feeding a group are merged into one
sparse product. Each coupled group is further split into irreducible
block-triangular blocks, each factored with dense or sparse LU
(`Options::local_lu`). Query plans, cross-group product structure, symbolic
factor analysis, and numeric LU factors are cached separately: value updates
refactor only affected groups, while structural changes also rebuild plans and
symbolic analyses. The SCC searches are iterative, so deep chains do not
consume the call stack. Optional coloring compresses forward or reverse seeds
using the same conservative sparsity inference and greedy coloring kernels as
the UDE. `compute_totals_with_options(..., vinculum::Options { .. })` returns
totals and operation counts; `compute_totals_into` reuses a caller-owned
result. Queries take `&self`, so one `System` can serve concurrent threads, and
`Options::threads` parallelizes factorization and block products.

The UDE solver retains every discipline in one global residual system. Its model
adapter assembles directly into sparse CSC storage. `Options::default()` is a
naive dense, scalar-seed baseline; `Options::optimized()` selects sparse LU,
automatic direction, coloring, batched seeds, symbolic reuse, and factor
reuse. All options are independent. `Linearization::analyze` captures the
structural work (coloring and sparse symbolic LU) once for reuse at later
operating points via `prepare_with`. A prepared plan with `solve_into` reuses
caller-owned workspaces. See the
[UDE API and benchmarking guide](crates/vinculum-ude/README.md).

## Build and test

Install a current stable Rust toolchain (Rust 1.87 or later).

```sh
cargo test --locked --workspace --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo fmt --all -- --check
cargo run -p vinculum --example sellar --release
```

Both solvers share the model-building API. Variable sizes are `usize`; dense
partials state their layout explicitly with `set_partial_row_major` or
`set_partial_column_major` (returned totals are column-major), and
`set_partial_sparse` accepts `(row, col, value)` triplets:

```rust
use vinculum::System;

let mut sys = System::new();
sys.add_discipline("D1", &[("x", 1)], &[("y", 1)])?;
sys.add_discipline("D2", &[("y", 1)], &[("f", 1)])?;
sys.connect("D1", "y", "D2", "y")?;
sys.add_design_variable("D1", "x")?;
sys.add_response("D2", "f")?;
sys.setup()?;
sys.set_partial_row_major("D1", "y", "x", 1, 1, &[3.0])?;
sys.set_partial_row_major("D2", "f", "y", 1, 1, &[2.0])?;
let totals = sys.compute_totals("D2", "f", "D1", "x")?;
assert_eq!(totals.data, vec![6.0]);
# Ok::<(), vinculum::VinculumError>(())
```

Inputs not designated as design variables are held constant. Missing partials
are zero. Matrices returned by the graph API are column-major, with `get`,
`to_row_major()`, and `to_ndarray()` accessors. Both solvers expect partial
derivatives at an already converged operating point; neither evaluates the
nonlinear model.

### Repeated operating points

In an optimization loop the partial values change but their sparsity usually
does not. Resolve each partial once and update values in place:

```rust
# use vinculum::System;
# let mut sys = System::new();
# sys.add_discipline("D", &[("x", 2)], &[("y", 2)])?;
# sys.add_design_variable("D", "x")?;
# sys.add_response("D", "y")?;
# sys.setup()?;
sys.set_partial_row_major("D", "y", "x", 2, 2, &[1.0, 2.0, 0.0, 4.0])?;
let id = sys.partial_id("D", "y", "x")?;
// Values follow `partial_structure(id)`: column-major over stored entries.
assert_eq!(sys.partial_structure(id)?, vec![(0, 0), (0, 1), (1, 1)]);
sys.set_partial_values(id, &[5.0, 6.0, 7.0])?;
assert_eq!(sys.compute_totals("D", "y", "D", "x")?.to_row_major(), vec![5.0, 6.0, 0.0, 7.0]);
# Ok::<(), vinculum::VinculumError>(())
```

`set_partial_values` performs no name lookup or sorting and keeps query plans,
colorings, and symbolic analyses valid. Setting a partial whose stored pattern
is unchanged is also detected as a value-only update. Dense setters do not
store exact zeros, so a value crossing zero changes the structure (correctly,
at the cost of a rebuild); declare such entries with `set_partial_sparse`,
which keeps explicit zeros structural.

### Callbacks, errors, and diagnostics

Acyclic disciplines may provide Jacobian products instead of partials.
`set_forward_block_solver` / `set_adjoint_block_solver` receive every seed
column of a query in one call; the single-vector `set_forward_solver` /
`set_adjoint_solver` remain available. Errors carry a `VinculumErrorKind`
(for example `Singular`, `UnknownName`, `Callback`) and a message. Every
factorization estimates its reciprocal one-norm condition number; matrices
below machine epsilon are rejected as singular, and `Stats` reports the
smallest estimate used by a query.

## Benchmarks

Both methods use identical model data and the same Rust factorization kernels.
Every benchmark configuration checks its derivatives before timing.

The [scalable benchmark example](benchmarks/README.md) independently varies
discipline count and input/output width, with feed-forward chains, coupled
pairs, and separable or dense local derivatives. It records CSV timings for
colored/uncolored graph sweeps and seven UDE approaches. Independent coupling
width can make the state solve much larger than the requested total Jacobian:

```sh
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 8,32,128 --inputs 8 --outputs 8 --csv depth.csv

cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 8 --inputs 32 --outputs 32 \
  --coupling-width 2048,4096 --coupling-block 512 \
  --topologies pairs --patterns dense \
  --methods graph,graph-colored,sparse-batch,sparse-colored \
  --graph-directions forward --scopes cold-query,cached-query \
  --samples 5 --sample-ms 100 --csv large-coupling.csv
```

```sh
# Validate every benchmark without collecting timing samples.
cargo bench --locked -p vinculum-ude --all-features --bench comparison -- --test

# Short pilot comparison at 16 independent coupled components.
cargo bench --locked -p vinculum-ude --all-features --bench comparison -- \
  'separable_coupled/16/(graph|ude-query/SparseLu/Forward/(None|Greedy)/reuse=(false|true)/batch=false|ude-workspace/SparseLu/Auto/Greedy/reuse=true/batch=true)' \
  --warm-up-time 0.1 --measurement-time 0.2

# Full option matrix (long run).
cargo bench --locked -p vinculum-ude --all-features --bench comparison
```

Graph `cold` timings rebuild symbolic analysis (cross-group product
structure, block-triangular structure, sparse orderings) and numeric LU
factors; colored cold timings also rebuild coloring, as colored UDE queries
do. Graph `refactor` timings rebuild only numeric factors, as at a new
operating point with unchanged sparsity. Graph `query` timings reuse cached
factors. UDE `query` includes global assembly and preparation; `linearized`
excludes assembly; `prepared` excludes preparation; `workspace` also reuses
output/scratch allocations. Compare cold with cold, refactor with refactor,
and cached with prepared, rather than treating their different costs as
interchangeable. Criterion reports are written to `target/criterion`.

Benchmarks default to one thread for like-for-like comparisons; the scaling
example's `--threads` option applies the same thread count to both methods.

Release builds use thin LTO and one code generation unit. Backend performance
depends on problem size and sparsity; the optimized UDE preset is a useful
starting point, while the benchmark controls let you measure alternatives.

## References

Graph-based SCC condensation and coupled residual differentiation follow the
architecture described in Gallard et al., “GEMS: A Python Library for Automation
of Multidisciplinary Design Optimization Process Generation,” AIAA 2018-0657,
[doi:10.2514/6.2018-0657](https://doi.org/10.2514/6.2018-0657).
