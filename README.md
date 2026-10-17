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

## Implicit residual derivatives

Register native residual equations with `add_implicit_discipline`, then provide
`set_residual_partial_dense` or `set_residual_partial_sparse` blocks. The residual
name identifies an output equation; the differentiation variable can be an input
or an unknown output of that discipline. Dense input blocks are row-major, just
like `set_partial_dense`. Missing blocks are zero, including output derivatives:
implicit equations have no automatic identity term.

The graph solver assembles each relevant coupled residual system and solves it
in forward or adjoint mode. An acyclic implicit discipline also requires a residual
solve. Explicit disciplines retain their usual output/input partials and contribute
`R = y - F(inputs)` equations. No per-discipline inverse is required inside a coupled
group; only the assembled system must be nonsingular.

Coloring remains correct for arbitrary residual row order. The graph solver
currently uses a conservative dense total-derivative pattern for models containing
implicit disciplines, so coloring does not compress their seeds. The UDE infers
conservative matrix connectivity when residual rows lack nonzero diagonal entries.

For example, the first component below has a zero local output Jacobian, but the
coupled equations `z - x = 0` and `y - 2z = 0` give `dy/dx = 2`:

```rust
use vinculum::System;

let mut sys = System::new();
sys.add_implicit_discipline("a", &[("x", 1), ("z", 1)], &[("y", 1)])?;
sys.add_implicit_discipline("b", &[("y", 1)], &[("z", 1)])?;
sys.connect("a", "y", "b", "y")?;
sys.connect("b", "z", "a", "z")?;
sys.add_design_variable("a", "x")?;
sys.add_response("a", "y")?;
sys.setup()?;
sys.set_residual_partial_dense("a", "y", "x", 1, 1, &[-1.0])?;
sys.set_residual_partial_dense("a", "y", "z", 1, 1, &[1.0])?;
sys.set_residual_partial_dense("b", "z", "y", 1, 1, &[1.0])?;
sys.set_residual_partial_dense("b", "z", "z", 1, 1, &[-2.0])?;
let totals = sys.compute_totals("a", "y", "a", "x")?;
assert!((totals.data[0] - 2.0).abs() < 1e-12);
# Ok::<(), vinculum::VinculumError>(())
```

Implicit input and output names must be distinct so residual derivative endpoints
are unambiguous. The UDE model adapter accepts the same registrations and assembles
the full residual system. Its direct `Linearization` API remains available for
general `A = R_y`, `B = -R_x`, `C = f_y`, and `D = f_x` matrices.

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
