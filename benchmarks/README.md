# Scalable graph/UDE benchmarks

The all-Rust [`scaling` example](../crates/vinculum-ude/examples/scaling.rs)
builds identical models for the graph solver and global UDE solvers. Set the
number of computational disciplines, scalar forward inputs, and scalar
outputs independently. Comma-separated lists run their Cartesian product.

```sh
cargo run --release --locked -p vinculum-ude --example scaling -- --help

# Depth scaling at a fixed width, including acyclic and coupled models.
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 8,32,128 --inputs 8 --outputs 8 \
  --csv depth.csv

# Independent input/output width scaling; rectangular total Jacobians.
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 32 --inputs 4,16 --outputs 4,16 \
  --csv width.csv

# Focus on cold queries and the coloring ablation at larger sizes.
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 128,512 --inputs 16 --outputs 16 \
  --methods graph,graph-colored,sparse-batch,sparse-colored,sparse-auto \
  --scopes cold-query --samples 25 --sample-ms 20 --csv large.csv
```

The default suite uses discipline counts 8 and 32, input/output widths 4 and 8,
both topologies, and both derivative patterns. It uses 15 adaptive sample
batches targeting 10 ms each. Dense global LU methods are skipped above 512
states; use `--dense-max-states 0` to explicitly remove that limit. Large naive
dense cases refactorize once per design scalar and can take a long time.
Build once, then invoke `target/release/examples/scaling` directly if desired.

## Model definitions

Two auxiliary disciplines unpack a single design vector `x` into scalar
channels and pack the final scalar outputs into a single response vector `f`.
The reported computational discipline count excludes these two; the CSV
includes both counts. Total state count is
`inputs + disciplines * outputs + outputs`. Each computational discipline has
`inputs` forward input ports and `outputs` output ports. A feedback member
also has `inputs` feedback ports, all included in the model.

| Family | Equations |
| --- | --- |
| `chain` | `y[0] = 0.9 P x`; `y[k] = H y[k-1]` |
| `pairs` | `y[2k] = 0.9 P a + K y[2k+1]`; `y[2k+1] = H y[2k]` |
| `tail-cycle` | First `N−2` disciplines follow `chain`; `y[N−2] = H y[N−3] + K y[N−1]`, `y[N−1] = H y[N−2]` |

Here `P` is an `outputs × inputs` nonnegative matrix whose rows sum to one.
For `separable`, output `r` uses input `r % inputs`; for `dense`, every input
has a deterministic positive weight, normalized by row. `R` routes input
channel `j` to prior output `j % outputs`, so `H = 0.9 P R` and `K = 0.1 P R`.
In the first pair `a = x`; later pairs use `a = R y[2k-1]`. This explicitly
defines rectangular-width behavior; repeated-channel routing can reduce
effective rank and coloring seed counts.

The pairs family has `disciplines / 2` coupled SCCs; the chain has none.
The `tail-cycle` family has exactly one coupled SCC containing only the last
two disciplines. It accepts any discipline count of at least two, including
odd counts. At count two, its first member receives `0.9 P x` instead of a
preceding discipline's output. Its equal-width separable gain is
`0.9^disciplines / 0.91`.
`||K H||∞ ≤ 0.09` guarantees invertible feedback pairs. Every derivative is
checked against an independent reference before timing: a chain recurrence
or local elimination through `(I - K H)`, using nalgebra's dense LU rather
than either solver's faer kernels. Equal-width separable models also have the
closed-form gains `0.9^disciplines` and
`(0.81 / 0.91)^(disciplines / 2)`.

## Large coupling-state systems

Use `--coupling-width` to separate the internal state dimension from the
design/response dimensions. In this mode `--inputs` and `--outputs` specify
design and response scalars, while each computational discipline has a
`coupling-width`-component output vector. All state components participate in
the coupling. Total global state count is
`disciplines * coupling-width + inputs + outputs`.

```sh
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 8 --inputs 32 --outputs 32 \
  --coupling-width 2048,4096 --coupling-block 512 \
  --topologies pairs --patterns dense \
  --methods graph,graph-colored,sparse-batch,sparse-colored \
  --graph-directions forward --scopes cold-query,cached-query \
  --samples 5 --sample-ms 100 --csv large-coupling.csv

# A single coupled SCC across all computational disciplines.
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 8 --inputs 32 --outputs 32 \
  --coupling-width 2048 --coupling-block 512 \
  --topologies ring --patterns dense \
  --methods graph,graph-colored,sparse-batch,sparse-colored \
  --graph-directions forward --scopes cold-query,cached-query \
  --samples 5 --sample-ms 100 --csv large-ring.csv

# Scale the acyclic prefix while keeping the final coupled pair fixed.
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 4,8,16 --inputs 32 --outputs 32 \
  --coupling-width 2048 --coupling-block 512 \
  --topologies tail-cycle --patterns dense \
  --methods graph,graph-colored,sparse-batch,sparse-colored \
  --graph-directions forward --scopes cold-query,cached-query \
  --samples 5 --sample-ms 100 --csv tail-cycle.csv

# Sweep both discipline count and coupling width; keep local mixing fixed.
cargo run --release --locked -p vinculum-ude --example scaling -- \
  --disciplines 2,4,8,16 --inputs 32 --outputs 32 \
  --coupling-width 512,1024,2048,4096 --coupling-block 256 \
  --topologies tail-cycle --patterns dense \
  --methods graph,graph-colored,sparse-batch,sparse-colored \
  --graph-directions forward --scopes cold-query,cached-query \
  --samples 5 --sample-ms 100 --csv tail-cycle-sweep.csv
```

Coupling blocks are independent, but every component within a dense block
depends on every other component. `coupling-width` must be divisible by
`coupling-block`; seed and response counts must be divisible by the resulting
block count and no larger than the state width. Inputs/outputs are distributed
equally across blocks. Blocks control actual local coupling density and the
number of colors, rather than padding the system with unrelated variables.

For each dense mixing block, `T = 0.6 I + 0.4 Q`, where
`Q = 11ᵀ / coupling-block`. The forward coupling is `H = 0.6 T`, feedback is
`K = 0.1 T`, and discipline `i` injects `(1 + 0.01*(i mod 5)) P x`.
`P` injects design coordinates into the first states of each block; responses
select the first response coordinates of each block. Separable pattern uses
`T = I` instead. Chains and pairs retain their connectivity; rings connect
the last discipline back to the first and have one SCC of size
`disciplines * coupling-width`. Pairs have SCC size `2 * coupling-width`.
The `tail-cycle` topology has an acyclic prefix and just one SCC of size
`2 * coupling-width`. Only the penultimate discipline receives a backward
edge, from the last discipline; all other connections follow the chain or
come from the design source. Increasing depth therefore grows the global
UDE dimension while holding the graph's coupled factorization size fixed.

References use the independent exact eigenspace decomposition into `Q` and
`I-Q`, reducing each model to two scalar recurrences. Numerical tests also
check this reference using independent nalgebra LU on the complete residual
at small sizes. With 32 designs and responses, dense blocks need
`32 / block_count` forward/reverse colors; both methods report the same seed
count. Cold colored queries rebuild color preparation for both methods.
Cached colored queries reuse it for both methods.

Naive UDE options remain available, but refactorizing a large global system
32 times per invocation can be much more expensive than batched solves. The
large commands above isolate coloring while keeping batching and cached
numeric LU within each invocation enabled for both methods.

## Methods and timing scopes

| Method | Backend | Direction | Coloring | Reuse LU | Batch seeds |
| --- | --- | --- | --- | --- | --- |
| `graph-forward` / `graph-reverse` | Block-triangular local blocks, automatic dense/sparse | Explicit | None | Cached scope only | Yes |
| `graph-colored-forward` / `graph-colored-reverse` | Block-triangular local blocks, automatic dense/sparse | Explicit | Greedy | Cached scope only | Yes |
| `dense-naive` | Global dense | Forward | None | No | No |
| `sparse-naive` | Global sparse | Forward | None | No | No |
| `sparse-reuse` | Global sparse | Forward | None | Yes | No |
| `sparse-batch` | Global sparse | Forward | None | Yes | Yes |
| `sparse-colored` | Global sparse | Forward | Greedy | Yes | Yes |
| `sparse-auto` | Global sparse | Auto | Greedy | Yes | Yes |
| `dense-batch-auto` | Global dense | Auto | None | Yes | Yes |

| Scope | Graph timed work | UDE timed work |
| --- | --- | --- |
| `cold-query` | Clear symbolic analyses, numeric factors, and colored query plans; color preparation if enabled, cross-group product and block-triangular analysis, local numeric assembly/LU, sweeps, returned totals allocation | Global sparse assembly, seed/color preparation and symbolic analysis, LU, solve/projection, returned totals allocation |
| `refactor-query` | Clear numeric factors only; local numeric assembly/LU reusing symbolic analysis and query plans, sweeps, returned totals allocation | Global sparse assembly, `prepare_with` a cached `Analysis` (coloring and symbolic LU reused), numeric LU, solve/projection, returned totals allocation |
| `cached-query` | Cached query plan/LU, sweeps, returned totals allocation | Prepared plan, solves/projection, fresh scratch and totals allocation; LU remains per seed if reuse is disabled |
| `workspace` | No separate graph entry | Prepared plan, solves/projection, reused scratch/totals buffers |

Initial model registration, setup, insertion of partials, nonlinear solves,
and the reference calculation are excluded throughout. Graph topology and
uncolored relevance plans persist even in cold queries. No partial
derivatives change between repetitions. The cached results describe repeated
solves at a fixed operating point. The refactor scope models a changing
operating point with unchanged sparsity, where only numeric LU (and, for the
UDE, assembly and numeric preparation) is rebuilt.

Before the 2026-12-02 update, the graph `cold-query` scope cleared only numeric factors
and color plans, which corresponds to today's `refactor-query` plus color
preparation. Compare older graph cold results with `refactor-query`.

`--threads N` applies the same thread count to both methods (`0` uses every
core). The default of one thread keeps comparisons sequential; the `threads`
CSV column records the setting. Graph scratch buffers are reused by its query API, but
it allocates returned totals. The UDE `workspace` scope also reuses totals,
so show that scope separately when comparing allocation costs.

## CSV and reproducibility

CSV output includes dimensions, topology, sparsity pattern, state count and
stored entries in `A`, method/options, selected direction, seed count, solve
calls, numeric factorizations per invocation, maximum absolute derivative
error, and median/p10/p90 nanoseconds per invocation. Factorization counts
exclude preparation in cached/workspace scopes. Graph solve calls count its
local coupled SCC solves, while UDE calls count global residual solves. The
final `threads` column records `--threads`.

The timer first calibrates an iteration batch, then measures each sample
batch with `Instant`. Quantiles describe observed batch means; they are not
statistical confidence intervals. Slow methods may take more than the target
sample duration even at one iteration. Models and methods run sequentially;
hold CPU load, power state, compiler, release flags, and sample settings fixed
when comparing runs. No hardware counters, memory peaks, or nonlinear model
costs are measured. These are synthetic linear derivative workloads.

For comprehensive independent option combinations, the existing Criterion
suite remains available:

```sh
cargo bench --locked -p vinculum-ude --all-features --bench comparison -- --test
cargo bench --locked -p vinculum-ude --all-features --bench comparison
```

Measured results from this workspace are recorded in
the [block-product and caching update](results/2026-12-02-block-products.md),
the [discipline/coupling-width sweep](results/2026-09-30-tail-cycle-sweep.md),
the [feed-forward chain with a final cycle comparison](results/2026-09-30-tail-cycle.md)
and the [large-coupling comparison](results/2026-09-30-large-coupling.md), which
matches coloring on both methods. The
[earlier small-model baseline](results/2026-09-30.md) predates graph coloring.
