/*
    Vinculum: Graph-enhanced total derivatives for coupled multidisciplinary
    systems

    SPDX-License-Identifier: Apache-2.0
    Copyright 2026 Christopher Lupp

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    Distribution A: This work has been cleared for public release, distribution
    unlimited, case number: AFRL-2026-2486.

    The views expressed are those of the authors and do not reflect the
    official guidance or position of the United States Government, the
    Department of Defense or of the United States Air Force.

    Statement from DoD: The Appearance of external hyperlinks does not
    constitute endorsement by the United States Department of Defense (DoD) of
    the linked websites, of the information, products, or services contained
    therein. The DoD does not exercise any editorial, security, or other
    control over the information you may find at these locations.
*/

#[path = "../tests/support/mod.rs"]
mod support;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use support::Fixture;
use vinculum_ude::{Backend, Coloring, Direction, Options};

fn comparison(c: &mut Criterion) {
    // Full independent option matrix; filter Criterion IDs to run an ablation.
    #[cfg(feature = "sparse")]
    let backends = [Backend::DenseLu, Backend::SparseLu];
    #[cfg(not(feature = "sparse"))]
    let backends = [Backend::DenseLu];
    for size in [4, 16, 32] {
        for (case, fixture) in [
            ("chain", Fixture::chain(size, 4)),
            ("separable_coupled", Fixture::coupled(size, false)),
            ("dense_coupled", Fixture::coupled(size, true)),
            ("irrelevant", Fixture::irrelevant(size, 4)),
        ] {
            let linearization = fixture.linearization();
            let expected = linearization.solve(Options::default()).unwrap().totals;
            #[cfg(feature = "graph-comparison")]
            let mut fixture = fixture;
            #[cfg(feature = "graph-comparison")]
            {
                let graph_result = fixture.graph_totals(Direction::Reverse);
                for col in 0..graph_result.cols {
                    for row in 0..graph_result.rows {
                        assert!(
                            (expected[(row, col)]
                                - graph_result.data[col * graph_result.rows + row])
                                .abs()
                                < 1e-10
                        );
                    }
                }
            }
            let mut group = c.benchmark_group(format!("{case}/{size}"));
            group.sample_size(10);
            #[cfg(feature = "graph-comparison")]
            for coloring in [Coloring::None, Coloring::Greedy] {
                for direction in [Direction::Forward, Direction::Reverse] {
                    let prefix = if coloring == Coloring::None {
                        "graph"
                    } else {
                        "graph-colored"
                    };
                    let options = vinculum::Options {
                        direction,
                        coloring,
                    };
                    let query = |fixture: &mut Fixture| {
                        fixture
                            .graph
                            .compute_totals_with_options(
                                &fixture.response.0,
                                &fixture.response.1,
                                &fixture.design.0,
                                &fixture.design.1,
                                options,
                            )
                            .unwrap()
                    };
                    let check = query(&mut fixture);
                    for (a, e) in check.totals.data.iter().zip(expected.iter()) {
                        assert!((a - e).abs() < 1e-10);
                    }
                    group.bench_function(format!("{prefix}/{direction:?}/cold"), |b| {
                        b.iter(|| {
                            fixture.graph.clear_factorizations();
                            fixture.graph.clear_coloring_plans();
                            black_box(query(&mut fixture))
                        })
                    });
                    query(&mut fixture);
                    group.bench_function(format!("{prefix}/{direction:?}/query"), |b| {
                        b.iter(|| black_box(query(&mut fixture)))
                    });
                }
            }
            for &backend in &backends {
                for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
                    for coloring in [Coloring::None, Coloring::Greedy] {
                        for reuse_factorization in [false, true] {
                            for batch_rhs in [false, true] {
                                let options = Options {
                                    backend,
                                    direction,
                                    coloring,
                                    reuse_factorization,
                                    batch_rhs,
                                };
                                let name = format!("{backend:?}/{direction:?}/{coloring:?}/reuse={reuse_factorization}/batch={batch_rhs}");
                                // Validate every timed configuration before timing.
                                let result = linearization.solve(options).unwrap();
                                assert_eq!(result.totals.shape(), expected.shape());
                                for (actual, value) in result.totals.iter().zip(expected.iter()) {
                                    assert!((actual - value).abs() < 1e-10);
                                }
                                // Comparable per-query work: residual assembly,
                                // coloring, LU, solves, recovery, and allocation.
                                group.bench_with_input(
                                    BenchmarkId::new("ude-query", &name),
                                    &options,
                                    |b, &opts| b.iter(|| black_box(fixture.ude_totals(opts))),
                                );
                                // Assembly excluded; preparation is still timed.
                                group.bench_with_input(
                                    BenchmarkId::new("ude-linearized", &name),
                                    &options,
                                    |b, &opts| {
                                        b.iter(|| black_box(linearization.solve(opts).unwrap()))
                                    },
                                );
                                // Preparation and optional cached LU excluded.
                                let prepared = linearization.prepare(options).unwrap();
                                let mut workspace = prepared.workspace();
                                group.bench_function(
                                    BenchmarkId::new("ude-workspace", &name),
                                    |b| {
                                        b.iter(|| {
                                            let stats =
                                                prepared.solve_into(&mut workspace).unwrap();
                                            black_box(&workspace.totals);
                                            black_box(stats)
                                        })
                                    },
                                );
                                group
                                    .bench_function(BenchmarkId::new("ude-prepared", &name), |b| {
                                        b.iter(|| black_box(prepared.solve().unwrap()))
                                    });
                            }
                        }
                    }
                }
            }
            group.finish();
        }
    }
}

criterion_group!(benches, comparison);
criterion_main!(benches);
