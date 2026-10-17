# Large coupling benchmarks with coloring on both methods

Added optional coloring to the graph solver and reran the comparison on **5 large models and 40 timing entries**, with **8,192–32,768 coupling states**. Both methods use the same shared conservative reachability and greedy coloring implementation. Colored configurations have matching seed counts in every model.

The graph method was faster for cold queries in this run. Cached colored solves were closer, with the UDE faster on the 4-discipline pairs and the graph faster on the 8-discipline pairs and ring. Coloring helps both methods, so the previous colored-UDE/uncolored-graph result cannot establish which solving method is faster.

![Matched colored and uncolored large coupling comparison](2026-09-30-large-coupling.png)

Bars are medians of five sample batches; error bars show observed p10/p90 batch means, not confidence intervals. The first four models are coupled pairs. Both cold and cached scopes include returned-total allocation. All runs use forward mode; reverse and auto modes are covered by numerical tests and available in the benchmark CLI.

## Workloads

| Topology | Disciplines | Coupling width per discipline | Total coupling states | Global UDE states | Coupled SCCs | Largest coupled SCC | Structural A entries | Uncolored / colored seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pairs | 4 | 2,048 | 8,192 | 8,256 | 2 | 4,096 | 5,251,296 | 32 / 8 |
| pairs | 4 | 4,096 | 16,384 | 16,448 | 2 | 8,192 | 10,502,368 | 32 / 4 |
| pairs | 8 | 2,048 | 16,384 | 16,448 | 4 | 4,096 | 11,551,072 | 32 / 8 |
| pairs | 8 | 4,096 | 32,768 | 32,832 | 4 | 8,192 | 23,101,792 | 32 / 4 |
| ring | 8 | 2,048 | 16,384 | 16,448 | 1 | 16,384 | 8,405,344 | 32 / 8 |

All models have 32 design scalars and 32 response scalars, held fixed as coupling width grows. Every coupling component participates in dense mixing within a 512-state block. Coupling states are not unrelated padding. The number of blocks is coupling-width / 512; this gives 8 colors at width 2,048 and 4 at width 4,096. Total Jacobians are block dense rather than fully dense, making compression useful while retaining expensive state factorization.

The UDE retains all discipline outputs: coupling states plus 32 design-distribution and 32 response outputs. The graph handles the latter two disciplines by acyclic sweeps and factors coupled SCCs only. All coupled graph matrices in these measured models select sparse LU; both methods use Rust faer sparse LU. The ring is one coupled SCC in both methods; its timing difference also reflects assembly, state ordering, and inclusion of auxiliary equations, and cannot be attributed solely to SCC partitioning.

## Cold queries — seconds

Each invocation rebuilds numeric factors. Both colored variants also rebuild their sparsity/color preparation. Both methods retain initial indexed model setup; graph topology and uncolored query relevance are cached. No model registration, partial insertion, nonlinear evaluation, or reference construction is timed.

| Topology | Disciplines | Coupling width | Graph uncolored | Graph colored | UDE uncolored | UDE colored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pairs | 4 | 2,048 | 0.724 | 0.463 | 0.886 | 0.903 |
| pairs | 4 | 4,096 | 1.524 | 0.927 | 1.833 | 1.926 |
| pairs | 8 | 2,048 | 1.521 | 0.958 | 5.047 | 5.062 |
| pairs | 8 | 4,096 | 2.952 | 1.849 | 15.067 | 10.144 |
| ring | 8 | 2,048 | 1.150 | 1.181 | 4.920 | 4.950 |

The 32,768-coupling-state pairs model takes **1.849 s** for colored graph versus **10.144 s** for colored UDE. The uncolored versions take **2.952 s** and **15.067 s**. This achieves seconds per actual solve/query rather than making the timer long by repeating microsecond solves.

The largest uncolored UDE cold measurement has substantial spread: **p10 10.487 s, median 15.067 s, p90 16.045 s**. Treat that median as an observed result on this interactive host, not a precise speedup caused by coloring. The corresponding colored UDE range is 10.121–10.510 s. Coloring compresses RHS work; it does not change the state matrix or reduce its LU dimension.

## Cached queries — milliseconds

Topology, color plans, and numeric factors are reused at a fixed operating point. Both methods allocate returned totals. The UDE also allocates its solve scratch through `Prepared::solve`; the graph reuses its scratch matrices. UDE workspace reuse remains an optional additional scope but was excluded from this matched cached-query run.

| Topology | Disciplines | Coupling width | Graph uncolored | Graph colored | UDE uncolored | UDE colored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pairs | 4 | 2,048 | 339.8 | 33.3 | 40.5 | 17.4 |
| pairs | 4 | 4,096 | 702.9 | 38.3 | 78.9 | 24.7 |
| pairs | 8 | 2,048 | 652.6 | 71.8 | 165.6 | 74.1 |
| pairs | 8 | 4,096 | 1327.4 | 80.6 | 487.0 | 90.0 |
| ring | 8 | 2,048 | 60.8 | 25.0 | 162.3 | 72.1 |

On the largest paired model, coloring changes graph cached queries from **1,327.4 ms to 80.6 ms** and UDE cached queries from **487.0 ms to 90.0 ms**. The benefit applies to both methods. In the single-SCC ring, colored cached times are **25.0 ms graph** and **72.1 ms UDE**.

## Numerical validation and controls

- All 40 entries passed independent analytic projector checks before timing; maximum absolute derivative error was **1.05 × 10⁻¹³**.
- The reference uses `T = 0.6 I + 0.4 Q`, with orthogonal eigenspaces `Q` and `I-Q`, reducing the model to two scalar recurrences. It uses neither solver’s state assembly nor faer factorization.
- Small numerical tests additionally verify the same reference against independent nalgebra LU of the full global residual, including rectangular seed/response dimensions, all three topologies, both patterns, both coloring options, and all directions.
- Cold graph counts are one LU per SCC; cold UDE counts are one global LU. All cached entries report zero new LU builds and zero color preparations. Both colored cold entries report one color preparation.
- Naive UDE scalar-seed/refactor-per-seed configurations remain independently selectable. They were excluded from these heavy runs to isolate coloring on already batched/reused-LU solves; their 32 factorizations per invocation would multiply the workload.

## Reproduce

Apple M1 Pro, 10 logical CPUs, 16 GiB RAM, AC power; macOS 27.0; rustc 1.97.1 / LLVM 22.1.8, aarch64-apple-darwin. Release profile uses thin LTO and one code generation unit. No custom `RUSTFLAGS` or native CPU flags. Methods ran sequentially without CPU pinning. Five timed sample batches target 100 ms, after two warm-up invocations and adaptive calibration; slow queries use one iteration per batch and naturally exceed 100 ms. These are synthetic linear derivative workloads, without nonlinear model costs or hardware/memory profiling.

```sh
CC=false CXX=false cargo build --locked --release -p vinculum-ude --example scaling --all-features
target/release/examples/scaling --disciplines 4,8 --inputs 32 --outputs 32 --coupling-width 2048,4096 --coupling-block 512 --topologies pairs --patterns dense --methods graph,graph-colored,sparse-batch,sparse-colored --graph-directions forward --scopes cold-query,cached-query --samples 5 --sample-ms 100 --csv benchmarks/results/2026-09-30-large-pairs.csv
target/release/examples/scaling --disciplines 8 --inputs 32 --outputs 32 --coupling-width 2048 --coupling-block 512 --topologies ring --patterns dense --methods graph,graph-colored,sparse-batch,sparse-colored --graph-directions forward --scopes cold-query,cached-query --samples 5 --sample-ms 100 --csv benchmarks/results/2026-09-30-large-ring.csv
```

The API addition is `vinculum::System::compute_totals_with_options(..., vinculum::Options { direction, coloring })`, returning totals and operation counts. Existing graph forward/adjoint APIs remain uncolored. Color plans invalidate on partial or callback updates; opaque callbacks use conservative dense dependencies.

Artifacts:

- [Coupled-pairs CSV](2026-09-30-large-pairs.csv): 32 timing entries.
- [Single-SCC ring CSV](2026-09-30-large-ring.csv): 8 timing entries.
- [Environment/configuration metadata](2026-09-30-large-metadata.json).
- [SVG plot](2026-09-30-large-coupling.svg) / [PNG plot](2026-09-30-large-coupling.png).
- [CLI and model guide](../README.md).

The [earlier small-model results](2026-09-30.md) are retained as historical measurements predating graph coloring, not as a matched coloring comparison.

Validation: 37 Rust tests and 2 doctests passed. Clippy and formatting passed; 2,400 Criterion correctness entries passed, including colored and uncolored graph sweeps. Scalable and large-coupling smoke commands are in CI.
