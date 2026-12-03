use vinculum::{Coloring, Direction, Options, System};

#[test]
fn color_plans_invalidate_when_partial_structure_changes() {
    let mut system = System::new();
    system
        .add_discipline("D", &[("x", 2)], &[("y", 2)])
        .unwrap();
    system.add_design_variable("D", "x").unwrap();
    system.add_response("D", "y").unwrap();
    system.setup().unwrap();
    system
        .set_partial_row_major("D", "y", "x", 2, 2, &[2.0, 0.0, 0.0, 3.0])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse] {
        let options = Options {
            direction,
            coloring: Coloring::Greedy,
            ..Default::default()
        };
        let result = system
            .compute_totals_with_options("D", "y", "D", "x", options)
            .unwrap();
        assert_eq!(result.stats.seed_count, 1);
        assert_eq!(result.stats.coloring_preparations, 1);
        assert_eq!(result.totals.data, [2.0, 0.0, 0.0, 3.0]);
    }
    system
        .set_partial_row_major("D", "y", "x", 2, 2, &[2.0, 4.0, 5.0, 3.0])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse] {
        let result = system
            .compute_totals_with_options(
                "D",
                "y",
                "D",
                "x",
                Options {
                    direction,
                    coloring: Coloring::Greedy,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(result.stats.seed_count, 2);
        assert_eq!(result.stats.coloring_preparations, 1);
        assert_eq!(result.totals.data, [2.0, 5.0, 4.0, 3.0]);
    }
    // An explicitly declared zero must still prevent incompatible compression.
    system
        .set_partial_sparse(
            "D",
            "y",
            "x",
            2,
            2,
            &[0, 0, 1],
            &[0, 1, 1],
            &[2.0, 0.0, 3.0],
        )
        .unwrap();
    let result = system
        .compute_totals_with_options(
            "D",
            "y",
            "D",
            "x",
            Options {
                direction: Direction::Forward,
                coloring: Coloring::Greedy,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(result.stats.seed_count, 2);
    assert_eq!(result.totals.data, [2.0, 0.0, 0.0, 3.0]);
}

#[test]
fn opaque_callbacks_conservatively_disable_incompatible_colors() {
    let mut system = System::new();
    system
        .add_discipline("D", &[("x", 2)], &[("y", 2)])
        .unwrap();
    system.add_design_variable("D", "x").unwrap();
    system.add_response("D", "y").unwrap();
    system.setup().unwrap();
    system
        .set_partial_row_major("D", "y", "x", 2, 2, &[1.0, 0.0, 0.0, 1.0])
        .unwrap();
    let options = Options {
        direction: Direction::Forward,
        coloring: Coloring::Greedy,
        ..Default::default()
    };
    assert_eq!(
        system
            .compute_totals_with_options("D", "y", "D", "x", options)
            .unwrap()
            .stats
            .seed_count,
        1
    );
    system
        .set_forward_solver("D", |v| {
            vec![2.0 * v[0] + 4.0 * v[1], 5.0 * v[0] + 3.0 * v[1]]
        })
        .unwrap();
    system
        .set_adjoint_solver("D", |v| {
            vec![2.0 * v[0] + 5.0 * v[1], 4.0 * v[0] + 3.0 * v[1]]
        })
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
        let result = system
            .compute_totals_with_options(
                "D",
                "y",
                "D",
                "x",
                Options {
                    direction,
                    ..options
                },
            )
            .unwrap();
        assert_eq!(result.stats.seed_count, 2);
        assert_eq!(result.totals.data, [2.0, 5.0, 4.0, 3.0]);
    }
}
