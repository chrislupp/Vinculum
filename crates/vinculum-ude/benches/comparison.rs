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
            let fixture = fixture;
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
                        ..Default::default()
                    };
                    let query = |fixture: &Fixture| {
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
                    let check = query(&fixture);
                    for (a, e) in check.totals.data.iter().zip(expected.iter()) {
                        assert!((a - e).abs() < 1e-10);
                    }
                    // Cold: structural analysis, coloring, and numeric LU.
                    group.bench_function(format!("{prefix}/{direction:?}/cold"), |b| {
                        b.iter(|| {
                            fixture.graph.clear_symbolic_analyses();
                            fixture.graph.clear_coloring_plans();
                            black_box(query(&fixture))
                        })
                    });
                    // Refactor: numeric LU only, structure reused.
                    group.bench_function(format!("{prefix}/{direction:?}/refactor"), |b| {
                        b.iter(|| {
                            fixture.graph.clear_factorizations();
                            black_box(query(&fixture))
                        })
                    });
                    query(&fixture);
                    group.bench_function(format!("{prefix}/{direction:?}/query"), |b| {
                        b.iter(|| black_box(query(&fixture)))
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
                                    ..Default::default()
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
