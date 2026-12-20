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

use vinculum::System;

fn coupled() -> System {
    let mut s = System::new();
    s.add_discipline("D", &[("x", 2), ("loop", 2)], &[("y", 2)])
        .unwrap();
    s.connect("D", "y", "D", "loop").unwrap();
    s.add_design_variable("D", "x").unwrap();
    s.add_response("D", "y").unwrap();
    s.setup().unwrap();
    s.set_partial_dense("D", "y", "x", 2, 2, &[1., 0., 0., 1.])
        .unwrap();
    s.set_partial_dense("D", "y", "loop", 2, 2, &[0.2, 0.1, -0.1, 0.3])
        .unwrap();
    s
}

#[test]
fn lu_cache_is_shared_between_directions_and_invalidated_on_update() {
    let mut s = coupled();
    let a = s.compute_totals("D", "y", "D", "x").unwrap();
    assert_eq!(s.factorization_count(), 1);
    let b = s.compute_totals_forward("D", "y", "D", "x").unwrap();
    assert_eq!(s.factorization_count(), 1);
    for (a, b) in a.data.iter().zip(&b.data) {
        assert!((a - b).abs() < 1e-12);
    }
    s.set_partial_dense("D", "y", "loop", 2, 2, &[0.5, 0., 0., 0.5])
        .unwrap();
    let updated = s.compute_totals("D", "y", "D", "x").unwrap();
    assert_eq!(s.factorization_count(), 2);
    assert_eq!(updated.data, vec![2., 0., 0., 2.]);
    s.clear_factorizations();
    s.compute_totals("D", "y", "D", "x").unwrap();
    assert_eq!(s.factorization_count(), 3);
}

#[test]
fn unrelated_partial_updates_do_not_rebuild_cached_group_factors() {
    let mut s = System::new();
    for name in ["A", "B"] {
        s.add_discipline(name, &[("x", 1), ("loop", 1)], &[("y", 1)])
            .unwrap();
        s.connect(name, "y", name, "loop").unwrap();
        s.add_design_variable(name, "x").unwrap();
        s.add_response(name, "y").unwrap();
    }
    s.setup().unwrap();
    for name in ["A", "B"] {
        s.set_partial_dense(name, "y", "x", 1, 1, &[1.]).unwrap();
        s.set_partial_dense(name, "y", "loop", 1, 1, &[0.5])
            .unwrap();
    }
    assert_eq!(s.compute_totals("A", "y", "A", "x").unwrap().data, vec![2.]);
    s.compute_totals_forward("A", "y", "A", "x").unwrap();
    assert_eq!(s.factorization_count(), 1);
    s.set_partial_dense("B", "y", "loop", 1, 1, &[0.25])
        .unwrap();
    s.compute_totals("A", "y", "A", "x").unwrap();
    assert_eq!(s.factorization_count(), 1);
    s.compute_totals("B", "y", "B", "x").unwrap();
    assert_eq!(s.factorization_count(), 2);
}

#[test]
fn relevance_skips_an_unrelated_singular_group() {
    let mut s = System::new();
    s.add_discipline("Main", &[("x", 1)], &[("f", 1)]).unwrap();
    s.add_discipline("Side", &[("loop", 1)], &[("y", 1)])
        .unwrap();
    s.connect("Side", "y", "Side", "loop").unwrap();
    s.add_design_variable("Main", "x").unwrap();
    s.add_response("Main", "f").unwrap();
    s.setup().unwrap();
    s.set_partial_dense("Main", "f", "x", 1, 1, &[3.]).unwrap();
    s.set_partial_dense("Side", "y", "loop", 1, 1, &[1.])
        .unwrap();
    assert_eq!(
        s.compute_totals("Main", "f", "Main", "x").unwrap().data,
        vec![3.]
    );
    assert_eq!(
        s.compute_totals_forward("Main", "f", "Main", "x")
            .unwrap()
            .data,
        vec![3.]
    );
    assert_eq!(s.factorization_count(), 0);
}

#[test]
fn callbacks_route_shared_inputs_and_validate_dimensions() {
    let mut s = System::new();
    s.add_discipline("A", &[("x", 1)], &[("y", 1)]).unwrap();
    s.add_discipline("B", &[("left", 1), ("right", 1)], &[("f", 1)])
        .unwrap();
    s.connect("A", "y", "B", "left").unwrap();
    s.connect("A", "y", "B", "right").unwrap();
    s.add_design_variable("A", "x").unwrap();
    s.add_response("B", "f").unwrap();
    s.setup().unwrap();
    s.set_partial_dense("A", "y", "x", 1, 1, &[3.]).unwrap();
    s.set_forward_solver("B", |x| vec![2. * x[0] + 4. * x[1]])
        .unwrap();
    s.set_adjoint_solver("B", |x| vec![2. * x[0], 4. * x[0]])
        .unwrap();
    assert_eq!(
        s.compute_totals("B", "f", "A", "x").unwrap().data,
        vec![18.]
    );
    assert_eq!(
        s.compute_totals_forward("B", "f", "A", "x").unwrap().data,
        vec![18.]
    );
    s.set_forward_solver("B", |_| vec![]).unwrap();
    assert!(s.compute_totals_forward("B", "f", "A", "x").is_err());
    let mut coupled = coupled();
    assert!(coupled.set_adjoint_solver("D", |x| x.to_vec()).is_err());
}

#[test]
fn all_designs_and_responses_keep_registration_order() {
    let mut s = System::new();
    s.add_discipline("D", &[("x", 2), ("z", 1)], &[("f", 2), ("g", 1)])
        .unwrap();
    s.add_design_variable("D", "z").unwrap();
    s.add_design_variable("D", "x").unwrap();
    s.add_response("D", "g").unwrap();
    s.add_response("D", "f").unwrap();
    s.setup().unwrap();
    s.set_partial_dense("D", "f", "x", 2, 2, &[1., 2., 3., 4.])
        .unwrap();
    s.set_partial_dense("D", "f", "z", 2, 1, &[5., 6.]).unwrap();
    s.set_partial_dense("D", "g", "x", 1, 2, &[7., 8.]).unwrap();
    let by_response = s.compute_totals_for_response("D", "f").unwrap();
    assert_eq!(
        by_response[&("D".into(), "x".into())].data,
        vec![1., 3., 2., 4.]
    );
    assert_eq!(by_response[&("D".into(), "z".into())].data, vec![5., 6.]);
    let by_design = s.compute_totals_for_design_var("D", "x").unwrap();
    assert_eq!(
        by_design[&("D".into(), "f".into())].data,
        vec![1., 3., 2., 4.]
    );
    assert_eq!(by_design[&("D".into(), "g".into())].data, vec![7., 8.]);
}

#[test]
fn deep_chain_uses_no_recursive_scc_search() {
    let mut s = System::new();
    let depth = 10_000;
    for i in 0..depth {
        s.add_discipline(&format!("D{i}"), &[("x", 1)], &[("y", 1)])
            .unwrap();
    }
    for i in 1..depth {
        s.connect(&format!("D{}", i - 1), "y", &format!("D{i}"), "x")
            .unwrap();
    }
    s.add_design_variable("D0", "x").unwrap();
    let end = format!("D{}", depth - 1);
    s.add_response(&end, "y").unwrap();
    s.setup().unwrap();
    for i in 0..depth {
        s.set_partial_dense(&format!("D{i}"), "y", "x", 1, 1, &[1.])
            .unwrap();
    }
    assert_eq!(
        s.compute_totals(&end, "y", "D0", "x").unwrap().data,
        vec![1.]
    );
    assert_eq!(
        s.compute_totals_forward(&end, "y", "D0", "x").unwrap().data,
        vec![1.]
    );
    assert_eq!(s.factorization_count(), 0);
}

#[test]
fn graph_rejects_singular_groups_and_invalid_model_mutations() {
    let mut s = coupled();
    s.set_partial_dense("D", "y", "loop", 2, 2, &[1., 0., 0., 1.])
        .unwrap();
    assert!(s.compute_totals("D", "y", "D", "x").is_err());
    assert!(s.setup().is_err());
    assert!(s.add_discipline("Late", &[], &[]).is_err());
    assert!(s.connect("D", "y", "D", "x").is_err());
    assert!(s.set_partial_dense("D", "y", "x", 2, 2, &[1.]).is_err());
    assert!(s
        .set_partial_sparse("D", "y", "x", 2, 2, &[3], &[0], &[1.])
        .is_err());
}
