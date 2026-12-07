# Block products, structural caching, and threads — 2026-12-02

Comparison of `develop` (ab14ca1) with `feature/performance-and-maturity` on
the same host, run back to back with no other load. Every entry passed its
independent derivative check before timing (maximum absolute error
5.9 × 10⁻¹⁴). Times are medians of sample-batch means. These are synthetic
linear derivative workloads; absolute times on this older AVX-only Xeon are
roughly 3–4× slower than on the M1 Pro used for the 2026-09-30 results.

## Read the scopes carefully

`develop`'s graph `cold-query` cleared numeric factors and color plans only.
On the branch that work is `refactor-query`; branch `cold-query` additionally
rebuilds symbolic analyses (cross-group product structure, block-triangular
structure, fill prediction, sparse orderings), matching what a UDE cold query
redoes. So:

- **develop cold → branch refactor** is the like-for-like numeric rebuild.
- **branch cold** is the cost of the first query after a structural change.
- **cached → cached** is a fixed operating point.

## Large coupled systems (8 disciplines × 1,024 coupling states, 32 seeds)

Forward mode, one thread unless stated; graph times.

| Topology | Scope | develop | branch | Speedup | branch, 8 threads |
| --- | --- | ---: | ---: | ---: | ---: |
| pairs | cached | 1,172 ms | 337 ms | 3.5× | 152 ms |
| pairs | refactor (develop: cold) | 5,845 ms | 1,459 ms | 4.0× | 351 ms |
| pairs | cold | 5,845 ms | 1,995 ms | 2.9× | 566 ms |
| pairs, colored | cached | 589 ms | 176 ms | 3.3× | 97 ms |
| pairs, colored | refactor | 5,463 ms | 1,316 ms | 4.2× | 243 ms |
| ring | cached | 274 ms | 274 ms | 1.0× | 155 ms |
| ring | refactor | 3,352 ms | 2,678 ms | 1.3× | 823 ms |
| ring | cold | 3,352 ms | 4,158 ms | 0.81× | 2,552 ms |

Pair groups split into independent dense 1,024-state blocks, which dense LU
factors far faster than the whole 2,048-state group, and the cross-pair dense
partials now run as GEMM. The ring's single 8,192-state group is
block-cyclic: the fill predictor keeps it on sparse LU, so cached solves match
`develop`; ring cold pays for the predictor and symbolic analyses once.

The global sparse UDE is unchanged at one thread (17.2–17.8 s cold/refactor,
308 ms colored cached) and gains 3.5–4.0× from 8 threads (4.3–4.9 s
cold/refactor, 87–93 ms colored cached).

## Wide disciplines (32 disciplines, 64 inputs/outputs)

| Model | Scope | develop | branch | Speedup |
| --- | --- | ---: | ---: | ---: |
| chain, dense | cached | 61.8 ms | 4.2 ms | 14.8× |
| chain, dense | refactor | 61.9 ms | 3.6 ms | 17.0× |
| chain, dense | cold | 61.9 ms | 31.3 ms | 2.0× |
| chain, separable | cached | 1.36 ms | 0.96 ms | 1.4× |
| pairs, dense | cached | 41.0 ms | 11.2 ms | 3.7× |
| pairs, dense | refactor | 57.8 ms | 24.2 ms | 2.4× |
| pairs, separable | cached | 1.61 ms | 1.33 ms | 1.2× |
| pairs, separable | refactor | 2.50 ms | 1.86 ms | 1.3× |
| pairs, separable | cold | 2.50 ms | 3.76 ms | 0.67× |

Graph forward, uncolored. Dense 64×64 partials previously ran as per-entry
loops over strided seed columns; they now run as GEMM.

## Many small disciplines (8 scalar inputs/outputs per discipline)

| Model | Disciplines | Scope | develop | branch | Speedup |
| --- | ---: | --- | ---: | ---: | ---: |
| chain, dense | 128 | cached | 554 µs | 180 µs | 3.1× |
| chain, dense | 128 | refactor | 556 µs | 183 µs | 3.0× |
| chain, dense, colored | 128 | refactor | 923 µs | 180 µs | 5.1× |
| pairs, dense | 128 | cached | 507 µs | 297 µs | 1.7× |
| pairs, separable | 128 | cached | 248 µs | 151 µs | 1.6× |
| chain, separable | 128 | cached | 97 µs | 106 µs | 0.91× |
| chain, separable, colored | 128 | cached | 24.9 µs | 36.9 µs | 0.67× |
| chain, separable | 128 | cold | 97.5 µs | 469 µs | 0.21× |

Small partials feeding a group are merged into one sparse product. Remaining
slowdowns are fixed per-group costs of roughly 0.1 µs for cache lookups that
make queries thread-safe and structure-reusing. They show only when each
group does almost no arithmetic: 1×1 partials, one compressed seed. Branch
cold includes a few microseconds of symbolic analysis per group; it is paid
once per structural change, not per operating point.

## Threads

`--threads 8` speeds up large factorizations and products (pairs refactor
4.2×, ring refactor 3.3×, global sparse UDE 3.5–4.0×). On small and mid-sized
models it is slower than one thread, by up to about 3× on microsecond
queries, because of scheduling overhead. The default stays at one thread.

## UDE

UDE cached queries are unchanged. UDE cold and refactor queries now include a
reciprocal condition estimate (about four extra single-vector solves per
factorization): within ±3% on the large systems, and between 16% slower and
17% faster on mid-sized ones, where this cost overlaps run-to-run noise. The new `refactor-query` scope (`Linearization::analyze` +
`prepare_with`) reuses coloring and the sparse symbolic analysis. Here it
saves only the colored analysis, because numeric sparse LU dominates.

## Data

- `2026-12-02-develop-{depth,wide,coupling}.csv`
- `2026-12-02-branch-{depth,wide,coupling}.csv`
- `2026-12-02-branch-threads8-{depth,wide,coupling}.csv`
- [Environment and commands](2026-12-02-metadata.json)
