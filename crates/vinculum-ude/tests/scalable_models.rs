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

mod support;

use support::scalable::{approaches, build, check, Config, Pattern, Topology};
#[cfg(feature = "graph-comparison")]
use vinculum_ude::Direction;

#[test]
fn rectangular_scalable_models_match_independent_pair_elimination() {
    for topology in [Topology::Chain, Topology::Pairs, Topology::TailCycle] {
        for pattern in [Pattern::Separable, Pattern::Dense] {
            for (inputs, outputs) in [(1, 1), (2, 5), (5, 2), (4, 4)] {
                let (fixture, expected) = build(Config {
                    disciplines: 6,
                    inputs,
                    outputs,
                    topology,
                    pattern,
                    coupling: None,
                });
                #[cfg(feature = "graph-comparison")]
                let mut fixture = fixture;
                #[cfg(feature = "graph-comparison")]
                for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
                    for coloring in [vinculum_ude::Coloring::None, vinculum_ude::Coloring::Greedy] {
                        fixture.graph.clear_factorizations();
                        let options = vinculum::Options {
                            direction,
                            coloring,
                        };
                        let result = fixture
                            .graph
                            .compute_totals_with_options("Response", "f", "Design", "x", options)
                            .unwrap();
                        check(&result.totals.data, &expected);
                        let cached = fixture
                            .graph
                            .compute_totals_with_options("Response", "f", "Design", "x", options)
                            .unwrap();
                        check(&cached.totals.data, &expected);
                        assert_eq!(cached.stats.coloring_preparations, 0);
                        assert_eq!(cached.stats.factorizations, 0);
                    }
                }
                for (_, options) in approaches() {
                    let result = fixture.ude_totals(options);
                    check(result.totals.as_slice(), &expected);
                    let lin = fixture.linearization();
                    let plan = lin.prepare(options).unwrap();
                    check(plan.solve().unwrap().totals.as_slice(), &expected);
                    let mut workspace = plan.workspace();
                    plan.solve_into(&mut workspace).unwrap();
                    check(workspace.totals.as_slice(), &expected);
                }
            }
        }
    }
}

#[test]
fn large_block_coupling_matches_projector_reference_and_independent_dense_lu() {
    use support::large_coupling::Coupling;
    use vinculum_ude::{Coloring, Direction, Options};
    for topology in [
        Topology::Chain,
        Topology::Pairs,
        Topology::TailCycle,
        Topology::Ring,
    ] {
        for pattern in [Pattern::Separable, Pattern::Dense] {
            for (inputs, outputs) in [(3, 6), (6, 3), (6, 6), (9, 12)] {
                let config = Config {
                    disciplines: 4,
                    inputs,
                    outputs,
                    topology,
                    pattern,
                    coupling: Some(Coupling {
                        width: 12,
                        block_size: 4,
                    }),
                };
                let (fixture, reference) = build(config);
                #[cfg(feature = "graph-comparison")]
                let mut fixture = fixture;
                let lin = fixture.linearization();
                let states = lin
                    .state_jacobian()
                    .clone()
                    .lu()
                    .solve(lin.design_rhs())
                    .unwrap();
                let independent = lin.response_jacobian() * states + lin.direct_jacobian();
                check(independent.as_slice(), &reference);
                for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
                    for coloring in [Coloring::None, Coloring::Greedy] {
                        let options = Options {
                            direction,
                            coloring,
                            ..Options::optimized()
                        };
                        let ude = lin.solve(options).unwrap();
                        check(ude.totals.as_slice(), &reference);
                        #[cfg(feature = "graph-comparison")]
                        {
                            let graph = fixture
                                .graph
                                .compute_totals_with_options(
                                    "Response",
                                    "f",
                                    "Design",
                                    "x",
                                    vinculum::Options {
                                        direction,
                                        coloring,
                                    },
                                )
                                .unwrap();
                            check(&graph.totals.data, &reference);
                            assert_eq!(graph.stats.seed_count, ude.stats.seed_count);
                            assert_eq!(graph.stats.direction, ude.stats.direction);
                        }
                        if coloring == Coloring::Greedy {
                            let count = if pattern == Pattern::Separable {
                                1
                            } else {
                                match ude.stats.direction {
                                    Direction::Forward => inputs / 3,
                                    _ => outputs / 3,
                                }
                            };
                            assert_eq!(ude.stats.seed_count, count);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn separable_width_scaling_has_one_color_and_expected_gain() {
    for topology in [Topology::Chain, Topology::Pairs, Topology::TailCycle] {
        let (fixture, reference) = build(Config {
            disciplines: 8,
            inputs: 4,
            outputs: 4,
            topology,
            pattern: Pattern::Separable,
            coupling: None,
        });
        let expected_gain = if topology == Topology::Chain {
            0.9_f64.powi(8)
        } else if topology == Topology::TailCycle {
            0.9_f64.powi(8) / 0.91
        } else {
            (0.81_f64 / 0.91).powi(4)
        };
        for r in 0..4 {
            for c in 0..4 {
                let expected = if r == c { expected_gain } else { 0.0 };
                assert!((reference[(r, c)] - expected).abs() < 1e-12);
            }
        }
        let result = fixture.ude_totals(vinculum_ude::Options::optimized());
        assert_eq!(result.stats.seed_count, 1);
        check(result.totals.as_slice(), &reference);
    }
}

#[test]
fn invalid_scaling_dimensions_are_rejected() {
    let valid = Config {
        disciplines: 2,
        inputs: 2,
        outputs: 3,
        topology: Topology::Pairs,
        pattern: Pattern::Dense,
        coupling: None,
    };
    for config in [
        Config {
            disciplines: 0,
            ..valid
        },
        Config { inputs: 0, ..valid },
        Config {
            outputs: 0,
            ..valid
        },
        Config {
            disciplines: 3,
            ..valid
        },
        Config {
            inputs: usize::MAX,
            ..valid
        },
    ] {
        assert!(config.validate().is_err());
    }
}

#[test]
fn tail_cycle_has_one_local_solve_for_even_and_odd_depths() {
    use support::large_coupling::Coupling;
    use vinculum_ude::{Coloring, Direction, Options};
    for disciplines in [2, 3, 8, 9] {
        for coupling in [
            None,
            Some(Coupling {
                width: 12,
                block_size: 4,
            }),
        ] {
            let (fixture, reference) = build(Config {
                disciplines,
                inputs: 3,
                outputs: 6,
                topology: Topology::TailCycle,
                pattern: Pattern::Dense,
                coupling,
            });
            #[cfg(feature = "graph-comparison")]
            let mut fixture = fixture;
            let lin = fixture.linearization();
            let states = lin
                .state_jacobian()
                .clone()
                .lu()
                .solve(lin.design_rhs())
                .unwrap();
            let independent = lin.response_jacobian() * states + lin.direct_jacobian();
            check(independent.as_slice(), &reference);
            for direction in [Direction::Forward, Direction::Reverse] {
                for coloring in [Coloring::None, Coloring::Greedy] {
                    check(
                        lin.solve(Options {
                            direction,
                            coloring,
                            ..Options::optimized()
                        })
                        .unwrap()
                        .totals
                        .as_slice(),
                        &reference,
                    );
                    #[cfg(feature = "graph-comparison")]
                    {
                        fixture.graph.clear_factorizations();
                        let graph = fixture
                            .graph
                            .compute_totals_with_options(
                                "Response",
                                "f",
                                "Design",
                                "x",
                                vinculum::Options {
                                    direction,
                                    coloring,
                                },
                            )
                            .unwrap();
                        check(&graph.totals.data, &reference);
                        assert_eq!(graph.stats.factorizations, 1);
                        assert_eq!(graph.stats.linear_solve_calls, 1);
                    }
                }
            }
        }
    }
}

#[test]
fn feedback_topology_validation_applies_to_both_model_modes() {
    use support::large_coupling::Coupling;
    for coupling in [
        None,
        Some(Coupling {
            width: 12,
            block_size: 4,
        }),
    ] {
        for (topology, disciplines) in [(Topology::TailCycle, 1), (Topology::Pairs, 3)] {
            assert!(Config {
                disciplines,
                inputs: 3,
                outputs: 6,
                topology,
                pattern: Pattern::Dense,
                coupling
            }
            .validate()
            .is_err());
        }
    }
}
