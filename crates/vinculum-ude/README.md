# vinculum-ude

Global unified derivative equations in Rust, independent of Vinculum's SCC
sweeps. Both the graph and UDE solvers use the same Rust faer factorization
kernels through `vinculum-core`.

For a converged system `R(u,x)=0` with responses `f(u,x)`, supply:

| Matrix | Meaning | Shape |
| --- | --- | --- |
| `A` | `R_u` | states × states |
| `B` | `-R_x` | states × design scalars |
| `C` | `f_u` | response scalars × states |
| `D` | `f_x` | response scalars × design scalars |

Forward solves `A S = B` and returns `C S + D`. Reverse solves `Aᵀ L = Cᵀ`
and returns `Lᵀ B + D`, the residual formulation of the
[unified derivative equations](https://openmdao.org/newdocs/versions/latest/theory_manual/total_derivs_theory.html).
The nonlinear model must already be converged; this crate does not evaluate it.

## Use

```rust
use vinculum_ude::{DMatrix, Linearization, Options};

let lin = Linearization::new(
    DMatrix::from_diagonal_element(2, 2, 2.0),
    DMatrix::identity(2, 2),
    DMatrix::identity(2, 2),
    DMatrix::zeros(2, 2),
)?;
let naive = lin.solve(Options::default())?;
let plan = lin.prepare(Options::optimized())?;
let mut workspace = plan.workspace();
let stats = plan.solve_into(&mut workspace)?;
assert_eq!(naive.totals, workspace.totals);
assert_eq!(stats.seed_count, 1);
assert_eq!(stats.factorizations, 0); // LU was built during preparation
# Ok::<(), vinculum_ude::Error>(())
```

`System` supports the same discipline-building vocabulary as `vinculum`:
`add_discipline`, `connect`, `add_design_variable`, `add_response`, `setup`,
`set_partial_row_major`, `set_partial_column_major`, `set_partial_sparse`, and
the handle-based `partial_id` / `set_partial_values`. It assembles `R=u-F`,
retaining every discipline output in the global state vector. Inputs not
registered as design variables are held constant; missing partials are zero.

`assemble()` produces all registered derivatives; `assemble_for(...)` selects
one response/design block while retaining all global states.
`compute_totals(..., options)` and `compute_all_totals(options)` also include
assembly. Result blocks follow registration order, available through
`response_variables()` and `design_variables()`.

## Options and performance

| Option | Naive default | Optimized preset / alternatives |
| --- | --- | --- |
| `direction` | `Forward` | `Auto`, or explicitly `Reverse` |
| `coloring` | `None` | `Greedy` |
| `reuse_factorization` | `false` | Cache LU once per prepared plan |
| `batch_rhs` | `false` | One multi-RHS solve call |
| `backend` | `DenseLu` | `SparseLu` |
| `reuse_symbolic` | `false` | Share one sparse symbolic analysis across factorizations and operating points |
| `threads` | `1` | `0` for all cores, or an explicit count (the preset stays sequential) |

`Options::default()` deliberately refactorizes for each scalar seed, retaining
an unoptimized reference for ablation studies. `Options::optimized()` enables
all listed optimizations. Any field can be changed independently.
`Auto` selects the direction with fewer seed groups, with forward as the tie
breaker. It avoids computing reverse coloring when forward has one group,
already the minimum. It does not implement bidirectional coloring.

The model adapter assembles A, B, C, and D directly into sparse CSC storage.
Sparse solves and response projection touch sparse entries without allocating
square dense matrices. Dense LU intentionally materializes a dense matrix for
factorization; large sparse models should use `SparseLu`. For a general
residual, `Linearization::from_matrices` accepts `Matrix::sparse(...)` inputs.
`Linearization::new` accepts explicit dense matrices for compatibility.
`state_jacobian()` and the other dense accessors materialize a dense view only
when requested; `state_storage()` inspects storage without that conversion.

A `Prepared` plan compresses seeds and optionally factors A once. The same
factorization implementation handles either A or Aᵀ without constructing a
transposed state matrix. `solve_into` reuses a `Workspace` containing the
RHS solution, compressed projection, and final totals. `solve()` is the
convenience API that allocates its result and workspace per call.
Rebuild the immutable linearization and plan when partials change. When only
values change, reuse the structural work:

```rust
use vinculum_ude::{DMatrix, Linearization, Options};

let at = |scale: f64| {
    Linearization::new(
        DMatrix::from_row_slice(2, 2, &[2.0, -0.5 * scale, 0.0, 4.0]),
        DMatrix::identity(2, 2),
        DMatrix::identity(2, 2),
        DMatrix::zeros(2, 2),
    )
};
let analysis = at(1.0)?.analyze(Options::optimized())?;
for scale in [0.5, 2.0] {
    let lin = at(scale)?;
    // Coloring and symbolic LU are reused; only numeric LU is rebuilt.
    let totals = lin.prepare_with(&analysis)?.solve()?.totals;
    assert_eq!(totals, lin.solve(Options::optimized())?.totals);
}
# Ok::<(), vinculum_ude::Error>(())
```

`prepare_with` verifies that A, B, C, and D have exactly the analyzed
structure and returns an `InvalidInput` error otherwise.

Greedy coloring uses conservative structural reachability and bitset conflict
checks, following the
[simultaneous derivative coloring principle](https://openmdao.org/newdocs/versions/latest/features/core_features/working_with_derivatives/simul_derivs.html).
Explicit zeros in sparse partial blocks retain structural dependencies.
Dense inputs infer structure from exact nonzeros at that operating point;
numerical cancellation does not remove a declared dependency. Coloring does
not prune state variables or partition the global residual solve.

`Stats` reports direction, seed count, solve call count, numerical LU
builds, and the smallest reciprocal condition estimate among the factors
used; factorizations below machine epsilon fail with `ErrorKind::Singular`. Coloring reduces seeds; batching reduces calls. Batching naturally
shares one LU across its RHS columns even when cross-call reuse is disabled.
`Linearization::solve` includes preparation's LU in its counts;
`Prepared::solve` / `solve_into` count only work after preparation.

## Tests and benchmarks

For configurable discipline counts and independent input/output widths, run
the [scalable benchmark example](../../benchmarks/README.md):

```sh
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 8,32,128 --inputs 8 --outputs 8 --csv depth.csv
```

It covers chains and coupled pairs with separable/dense local derivatives,
checks results using independent analytic elimination, and records CSV
timings for seven UDE approaches plus colored/uncolored graph sweeps. Use
`--help` to select methods, scopes, sample settings, and larger sizes.
`--coupling-width` scales internal coupling states independently of the
design/response seed counts. Dense mixing blocks and cyclic rings provide
larger coupled systems; both methods use the same structural coloring code.

Every configuration checks its derivatives against the naive UDE baseline,
which is also checked against the independent Rust graph implementation when
`graph-comparison` is enabled. That feature is enabled by default; it can be
disabled for UDE-only benchmarks. The graph crate is a development dependency
only; the library itself does not depend on it. The `sparse` feature retains compatibility
with earlier commands and enables including both backends in the benchmark
matrix; sparse LU is always available in the public API.

```sh
cargo test --locked --workspace --all-features
cargo bench --locked -p vinculum-ude --all-features --bench comparison -- --test

# Short pilot; prefer longer samples when publishing measurements.
cargo bench --locked -p vinculum-ude --all-features --bench comparison -- \
  'separable_coupled/16/(graph|ude-query/SparseLu/Forward/(None|Greedy)/reuse=(false|true)/batch=false|ude-workspace/SparseLu/Auto/Greedy/reuse=true/batch=true)' \
  --warm-up-time 0.1 --measurement-time 0.2

# Full independent option matrix (long run).
cargo bench --locked -p vinculum-ude --all-features --bench comparison

# UDE-only benchmarks, still including dense and sparse backends.
cargo bench --locked -p vinculum-ude --no-default-features --features sparse --bench comparison
```

Fixtures cover sizes 4, 16, and 32 in feed-forward chains, separable coupled
groups, dense coupled groups, and irrelevant branches. Both solvers get the
same connectivity and partial values. Supplying partials, nonlinear model
solves, and initial model setup are outside the timed region for both.

| Label | Timed work |
| --- | --- |
| `graph/{Forward,Reverse}/cold` | Symbolic analysis, local numeric assembly, LU, batched sweeps; symbolic and numeric factors cleared per query |
| `graph/{Forward,Reverse}/refactor` | Local numeric assembly, LU, batched sweeps; symbolic analysis reused |
| `graph/{Forward,Reverse}/query` | Cached LU, cached relevance, batched sweeps, result allocation |
| `graph-colored/{Forward,Reverse}/cold` | Coloring preparation, symbolic analysis, local numeric assembly/LU, compressed sweeps and recovery |
| `graph-colored/{Forward,Reverse}/refactor` | Local numeric assembly/LU with cached coloring and symbolic analysis, compressed sweeps and recovery |
| `graph-colored/{Forward,Reverse}/query` | Cached coloring/LU, compressed sweeps and recovery, result allocation |
| `ude-query/...` | Global sparse assembly, preparation, solves, result allocation |
| `ude-linearized/...` | Preparation and solves; global assembly excluded |
| `ude-prepared/...` | Solves and recovery; preparation excluded; buffers allocated per solve |
| `ude-workspace/...` | Solves and recovery; preparation and buffer allocation excluded |

Compare graph `cold` to UDE `query` for numeric assembly/factorization costs;
compare graph `query` to UDE `prepared` for cached solves. `workspace` measures
the UDE's buffer reuse path. Graph scratch buffers are reused by its query API;
it allocates the returned total matrix each time. Graph `cold` retains cached
topology and relevance, like the UDE model adapter retains indexed model setup.

Every ID records backend, direction, coloring, reuse, and batching. Criterion
reports are under `target/criterion`. Both Rust methods use the same release
profile with thin LTO and one code generation unit; CPU flags, sample settings,
and hardware should be held fixed when comparing measurements. To optimize
for a particular local CPU, set `RUSTFLAGS='-C target-cpu=native'` for both
methods. The sparse LU preset is a starting point, not a claim that sparse
factorization is fastest for every matrix size/density.
