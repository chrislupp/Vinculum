# Discipline and coupling-width sweeps: final two disciplines cycle

Ran **16 fresh models and 128 timing entries**, sweeping 2/4/8/16 computational disciplines against 512/1,024/2,048/4,096 coupling variables per discipline. The largest has **65,536 coupling variables**, **65,600 global UDE states**, and an **8,192-state final coupled SCC**.

On the largest model, colored cold queries take **0.316 s graph** versus **18.333 s UDE** (**57.9×** faster for graph). With factors cached, colored times are **62.8 ms graph** and **142.8 ms UDE**. Graph wins 9/16 uncolored and 12/16 colored cold cases, and 0/16 uncolored and 4/16 colored cached cases. These are observed synthetic forward derivative-query results.

## Speedup across both sweep axes

![UDE/graph runtime across both axes](2026-09-30-tail-cycle-sweep-speedup.png)

Each cell shows **UDE median / graph median**: above 1 means graph is faster; below 1 means UDE is faster. Compare matching coloring settings within each panel. Cold and cached scopes differ and must be assessed separately. At N=2 there is no acyclic prefix, and colored UDE wins every cold case in this sweep. As the prefix grows, graph cold times scale more favorably. Cached outcomes depend on both depth and width; a cold-query advantage does not establish a cached-query advantage.

## Discipline scaling at fixed coupling widths

![Depth sweeps](2026-09-30-tail-cycle-sweep-depth.png)

Columns hold per-discipline width fixed; moving along a curve grows the feed-forward prefix. The final cycle's dimension stays fixed within each panel. The global UDE dimension grows with depth. Runtime axes and sweep axes are logarithmic. Error bars show observed p10/p90 batch means, not confidence intervals.

## Coupling-width scaling at fixed discipline counts

![Width sweeps](2026-09-30-tail-cycle-sweep-width.png)

Columns hold discipline count fixed. Increasing width enlarges both the global residual and the final coupled SCC. The 256-state mixing-block size stays fixed, so larger widths add independent dense blocks. With 32 designs/responses, both solvers use 16/8/4/2 colors at widths 512/1,024/2,048/4,096. Uncolored solves always use 32 seeds. Thus the colored-width curves include the changing compression ratio; they do not hold seed count fixed.

## Controls and timing

The topology is `D0 → … → D(N−3) → D(N−2) ⇄ D(N−1) → Response`. Only the final pair has feedback. N=2 has no acyclic prefix. All models have 32 design variables and 32 responses, dense mixing within 256-state blocks, and the same analytic fixture as the [previous final-cycle benchmark](2026-09-30-tail-cycle.md). This is a fresh sweep at block size 256; previous block-size-512 timings are not merged into it.

Both methods use forward mode and batched RHS with Rust faer LU. Graph retains its existing automatic local backend: width 512 selects dense LU; widths 1,024/2,048/4,096 select sparse LU. UDE uses sparse global LU throughout. The narrowest-width comparison therefore includes the backend-policy difference, while all wider comparisons use sparse LU for both methods. Coloring is shared and seed counts match. Cold invocations rebuild numeric factors and, if enabled, coloring plans. Graph factors only the final SCC; UDE factors the complete residual including 32 design-distribution and 32 response outputs. Initial registration, partial insertion, topology setup, reference calculation, and nonlinear evaluations are excluded. Graph topology and uncolored relevance plans persist between cold repetitions.

Cached queries reuse numeric factors/coloring at a fixed operating point. Both allocate returned totals; graph reuses scratch while UDE `Prepared::solve()` allocates scratch. Optional UDE workspace reuse is excluded from this comparison. Naive refactor-per-seed UDE remains selectable but was excluded from this large sweep to isolate topology and coloring with batched solvers.

## Cold medians — seconds

| Disciplines | Coupling width | Graph uncolored | Graph colored | UDE uncolored | UDE colored |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 512 | 0.049 | 0.037 | 0.018 | 0.020 |
| 2 | 1,024 | 0.081 | 0.045 | 0.037 | 0.039 |
| 2 | 2,048 | 0.165 | 0.086 | 0.075 | 0.077 |
| 2 | 4,096 | 0.336 | 0.171 | 0.154 | 0.156 |
| 4 | 512 | 0.060 | 0.046 | 0.065 | 0.068 |
| 4 | 1,024 | 0.141 | 0.056 | 0.134 | 0.135 |
| 4 | 2,048 | 0.305 | 0.100 | 0.268 | 0.265 |
| 4 | 4,096 | 0.624 | 0.193 | 0.561 | 0.538 |
| 8 | 512 | 0.098 | 0.067 | 0.338 | 0.341 |
| 8 | 1,024 | 0.262 | 0.080 | 0.691 | 0.679 |
| 8 | 2,048 | 0.585 | 0.129 | 1.374 | 1.344 |
| 8 | 4,096 | 1.187 | 0.232 | 2.812 | 2.710 |
| 16 | 512 | 0.169 | 0.110 | 2.222 | 2.231 |
| 16 | 1,024 | 0.505 | 0.129 | 4.513 | 4.478 |
| 16 | 2,048 | 1.147 | 0.190 | 9.116 | 8.949 |
| 16 | 4,096 | 2.316 | 0.316 | 18.693 | 18.333 |

## Cached medians — milliseconds

| Disciplines | Coupling width | Graph uncolored | Graph colored | UDE uncolored | UDE colored |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 512 | 19.9 | 4.1 | 1.0 | 0.5 |
| 2 | 1,024 | 45.9 | 3.2 | 2.0 | 0.6 |
| 2 | 2,048 | 90.5 | 3.6 | 4.3 | 1.2 |
| 2 | 4,096 | 181.9 | 4.9 | 9.8 | 2.3 |
| 4 | 512 | 30.8 | 10.9 | 3.9 | 2.2 |
| 4 | 1,024 | 104.8 | 10.5 | 9.0 | 3.7 |
| 4 | 2,048 | 230.9 | 11.3 | 18.5 | 5.9 |
| 4 | 4,096 | 467.5 | 13.0 | 47.8 | 9.1 |
| 8 | 512 | 67.1 | 24.9 | 18.6 | 11.2 |
| 8 | 1,024 | 226.9 | 24.8 | 39.7 | 17.4 |
| 8 | 2,048 | 510.3 | 26.1 | 74.9 | 21.3 |
| 8 | 4,096 | 1032.3 | 29.8 | 154.9 | 33.9 |
| 16 | 512 | 141.0 | 52.7 | 80.1 | 48.5 |
| 16 | 1,024 | 469.5 | 53.8 | 160.0 | 69.8 |
| 16 | 2,048 | 1072.5 | 56.7 | 313.4 | 88.5 |
| 16 | 4,096 | 2160.1 | 62.8 | 666.1 | 142.8 |

## Validation and reproducibility

All **128 entries** passed the independent analytic projector reference before timing; maximum absolute derivative error is **5.995e-14**. The reference reduces block mixing into two scalar recurrences through Q and I−Q, without either solver's factorization. Existing numerical tests also verify small full residuals through independent nalgebra LU and cover both coloring options, directions, and odd/even depths. This sweep changed no Rust numerical code.

The results CSV was checked for a complete 4×4×4×2 grid, matching seed counts, exactly one coupled SCC, expected state dimensions, one new LU in every cold query, zero new LU in cached queries, and matched cold/cached coloring preparation counts. All quantiles are ordered.

Apple M1 Pro, 10 logical CPUs, 16 GiB RAM, AC attached; macOS 27.0; rustc 1.97.1 / LLVM 22.1.8, aarch64-apple-darwin. Release uses thin LTO and one code generation unit; no custom Rust/native CPU flags. The measured binary hash and full configuration are in the [metadata](2026-09-30-tail-cycle-sweep-metadata.json). Models and methods ran sequentially on an unpinned interactive host. Five sample batches target 100 ms following two warm-ups and adaptive calibration. Slow queries use one invocation per sample and naturally exceed the target. This measures linear derivative queries, without nonlinear evaluations or memory/hardware profiling.

```sh
CC=false CXX=false cargo build --locked --release -p vinculum-ude --example scaling --all-features
target/release/examples/scaling --disciplines 2,4,8,16 --inputs 32 --outputs 32 --coupling-width 512,1024,2048,4096 --coupling-block 256 --topologies tail-cycle --patterns dense --methods graph,graph-colored,sparse-batch,sparse-colored --graph-directions forward --scopes cold-query,cached-query --samples 5 --sample-ms 100 --csv benchmarks/results/2026-09-30-tail-cycle-sweep.csv
```

Artifacts:

- [Raw CSV with median/p10/p90 and operation counts](2026-09-30-tail-cycle-sweep.csv)
- [Environment/configuration metadata](2026-09-30-tail-cycle-sweep-metadata.json)
- Depth sweep: [PNG](2026-09-30-tail-cycle-sweep-depth.png) / [SVG](2026-09-30-tail-cycle-sweep-depth.svg)
- Width sweep: [PNG](2026-09-30-tail-cycle-sweep-width.png) / [SVG](2026-09-30-tail-cycle-sweep-width.svg)
- Speedup heatmaps: [PNG](2026-09-30-tail-cycle-sweep-speedup.png) / [SVG](2026-09-30-tail-cycle-sweep-speedup.svg)
- [CLI/model guide](../README.md)
