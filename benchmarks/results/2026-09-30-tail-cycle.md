# Feed-forward chain with a cycle in the final two disciplines

The graph's colored cold-query time grows from **0.263 s to 0.550 s** as
depth increases from 4 to 16 disciplines; colored global UDE grows from
**0.808 s to 34.684 s**. The graph is **63.1× faster** on the largest cold
case. With factors cached, colored UDE is faster at depths 4 and 8; the
graph is faster at depth 16 (**217 ms versus 298 ms**). These results apply
to the synthetic forward derivative workload measured below.

Implemented `--topologies tail-cycle` in the all-Rust scalable benchmark. The topology is:

```text
D0 → D1 → … → D(N−3) → D(N−2) ⇄ D(N−1) → Response
```

Only the final two computational disciplines form a coupled SCC. At N=2 there is no acyclic prefix. Odd discipline counts are supported. Two auxiliary disciplines distribute the design vector and collect the response; the reported computational discipline count excludes them.

This run scales the acyclic prefix at a fixed coupling width. Both methods use matching forward directions, batched RHS, sparse LU, and coloring on/off. There are 32 design variables and 32 responses throughout. Coloring compresses 32 seeds to 8 for **both** methods.

![Runtime scaling with only a final coupled pair](2026-09-30-tail-cycle.png)

Points are medians of five adaptive sample batches; error bars are observed p10/p90 batch means, not confidence intervals. The runtime axes are logarithmic.

## Model sizes

| Computational disciplines | Acyclic prefix length | Coupling variables | Global UDE states | Stored A entries | Coupled SCCs | Coupled SCC states |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 8,192 | 8,256 | 4,202,720 | 1 | 4,096 |
| 8 | 6 | 16,384 | 16,448 | 8,405,344 | 1 | 4,096 |
| 16 | 14 | 32,768 | 32,832 | 16,810,592 | 1 | 4,096 |

Each discipline has 2,048 output states. Four independent 512-state blocks mix densely; every component participates in coupling. Within a block, `T = 0.6 I + 0.4 Q` with `Q = 11ᵀ / 512`, `H = 0.6 T`, and `K = 0.1 T`. Every discipline receives a design forcing `w_i P x`, where `w_i = 1 + 0.01*(i mod 5)` and P injects design components into the block states.

The prefix follows `y_i = H y_(i−1) + w_i P x` with zero incoming state at D0. The final pair follows:

```text
y_(N−2) = H y_(N−3) + w_(N−2) P x + K y_(N−1)
y_(N−1) = H y_(N−2) + w_(N−1) P x
```

The graph sweeps the acyclic prefix and factors only the final pair. The UDE factors the complete global residual, including the design-distribution and response outputs. Increasing discipline count therefore grows the global matrix while keeping the graph's coupled factorization dimension fixed. Acyclic graph sweeps still incur costs that grow with depth.

## Cold queries — seconds

Numeric assembly and factorization are included. Both colored configurations rebuild color preparation on every invocation. Initial registration, topology setup, partial insertion, nonlinear model evaluation, and reference construction are excluded. Graph topology and uncolored relevance plans persist between repetitions.

| Disciplines | Graph uncolored | Graph colored | UDE uncolored | UDE colored | Colored UDE / graph |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.650 | 0.263 | 0.803 | 0.808 | 3.1× |
| 8 | 1.216 | 0.358 | 4.767 | 4.741 | 13.2× |
| 16 | 2.335 | 0.550 | 34.855 | 34.684 | 63.1× |

## Cached queries — milliseconds

Prepared numeric factors and color plans are reused at a fixed operating point. Both methods allocate returned totals. Graph reuses its scratch buffers; UDE `Prepared::solve()` allocates scratch. The optional UDE `workspace` scope is available but excluded from this table. Changing partial derivatives requires renewed numeric preparation.

| Disciplines | Graph uncolored | Graph colored | UDE uncolored | UDE colored |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 461.9 | 43.8 | 39.6 | 17.3 |
| 8 | 1027.4 | 102.6 | 159.7 | 70.7 |
| 16 | 2139.4 | 217.1 | 655.8 | 297.9 |

Cached results should be assessed separately: factorization size alone does not determine sweep/solve performance. The matching uncolored variants use 32 seeds, while both colored variants use 8.

## Numerical validation

All **24 timing entries** passed the independent analytic reference; maximum absolute derivative error was **1.046e-13**. The reference splits T into the orthogonal Q and I−Q eigenspaces and computes two scalar recurrences; it does not use either solver's factorization. Small models also match independent nalgebra LU of the complete residual. Tests cover even/odd depth, rectangular input/output widths, coloring on/off, and forward/reverse/auto directions. Graph tests confirm exactly one local factorization and one local solve for the final pair, independent of prefix length.

Formatting and clippy passed, **39 tests and 2 doctests** passed, the UDE fixture tests also passed without the graph feature, and **2,400 Criterion correctness entries** passed. Scalar-tail and all-three-cyclic-topology CLI smoke runs passed. CI includes the new topology in its coupling smoke command.

## Reproduce

Apple M1 Pro, 10 logical CPUs, 16 GiB RAM, AC attached; macOS 27.0; rustc 1.97.1 / LLVM 22.1.8, aarch64-apple-darwin. Release uses thin LTO and one code generation unit, without custom Rust/native CPU flags. Models and methods ran sequentially on an interactive host without CPU pinning. Five timed sample batches target 100 ms after two warm-ups and adaptive calibration. Slow queries run one invocation per sample and exceed that target naturally. These are synthetic linear derivative queries, without nonlinear evaluations or memory/hardware profiling.

```sh
CC=false CXX=false cargo build --locked --release -p vinculum-ude --example scaling --all-features
target/release/examples/scaling --disciplines 4,8,16 --inputs 32 --outputs 32 --coupling-width 2048 --coupling-block 512 --topologies tail-cycle --patterns dense --methods graph,graph-colored,sparse-batch,sparse-colored --graph-directions forward --scopes cold-query,cached-query --samples 5 --sample-ms 100 --csv benchmarks/results/2026-09-30-tail-cycle.csv
```

Naive UDE solves, factor reuse, batching, coloring, automatic direction, dense/sparse LU, and workspace reuse remain selectable independently. This heavy run compares batched UDE with factor reuse inside each invocation against batched graph sweeps, isolating the effects of topology and coloring. Refactor-per-seed naive variants are covered by tests and the scalar smoke run; they were excluded from this large timing sweep.

Artifacts: [CSV](2026-09-30-tail-cycle.csv), [environment metadata](2026-09-30-tail-cycle-metadata.json), [SVG plot](2026-09-30-tail-cycle.svg), and [model/CLI guide](../README.md).
