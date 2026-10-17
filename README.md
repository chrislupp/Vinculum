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

The graph solver handles acyclic disciplines with sparse partial products and
solves coupled SCCs locally. It batches derivative seeds, caches query plans,
reuses scratch buffers, and shares cached LU factors between forward and reverse
queries. Updating partials invalidates factors for affected groups. The SCC
search is iterative, so deep discipline chains do not consume the call stack.
Optional coloring compresses forward or reverse seeds using the same
conservative sparsity inference and greedy coloring kernels as the UDE.
`compute_totals_with_options(..., vinculum::Options { direction, coloring })`
returns totals and operation counts. Existing forward/adjoint calls remain
uncolored; automatic direction is available through the options API.

The UDE solver retains every discipline in one global residual system. Its model
adapter assembles directly into sparse CSC storage. `Options::default()` is a
naive dense, scalar-seed baseline; `Options::optimized()` selects sparse LU,
automatic direction, coloring, batched seeds, and factor reuse. All options are
independent. A prepared plan with `solve_into` reuses caller-owned workspaces.
See the [UDE API and benchmarking guide](crates/vinculum-ude/README.md).

## Build and test

Install a current stable Rust toolchain (Rust 1.87 or later).

```sh
cargo test --locked --workspace --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo fmt --all -- --check
cargo run -p vinculum --example sellar --release
```

The graph crate keeps the existing Rust model-building API:

```rust
use vinculum::System;

let mut sys = System::new();
sys.add_discipline("D1", &[("x", 1)], &[("y", 1)])?;
sys.add_discipline("D2", &[("y", 1)], &[("f", 1)])?;
sys.connect("D1", "y", "D2", "y")?;
sys.add_design_variable("D1", "x")?;
sys.add_response("D2", "f")?;
sys.setup()?;
sys.set_partial_dense("D1", "y", "x", 1, 1, &[3.0])?;
sys.set_partial_dense("D2", "f", "y", 1, 1, &[2.0])?;
let totals = sys.compute_totals("D2", "f", "D1", "x")?;
assert_eq!(totals.data, vec![6.0]);
# Ok::<(), vinculum::VinculumError>(())
```

Inputs not designated as design variables are held constant. Missing partials
are zero. Matrices returned by the graph API are column-major, with
`to_ndarray()` for an owned ndarray copy. Both solvers expect partial derivatives at
an already converged operating point; neither evaluates the nonlinear model.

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

Graph `cold` timings rebuild numeric LU factors; graph `query` timings reuse
cached factors. Colored graph cold timings also rebuild coloring, as colored
UDE queries do. UDE `query` includes global assembly and preparation;
`linearized` excludes assembly; `prepared` excludes preparation;
`workspace` also reuses output/scratch allocations. Compare cold with cold,
and cached with prepared, rather than treating their different costs as
interchangeable. Criterion reports are written to `target/criterion`.

Release builds use thin LTO and one code generation unit. Backend performance
depends on problem size and sparsity; the optimized UDE preset is a useful
starting point, while the benchmark controls let you measure alternatives.

## References

Graph-based SCC condensation and coupled residual differentiation follow the
architecture described in Gallard et al., “GEMS: A Python Library for Automation
of Multidisciplinary Design Optimization Process Generation,” AIAA 2018-0657,
[doi:10.2514/6.2018-0657](https://doi.org/10.2514/6.2018-0657).
