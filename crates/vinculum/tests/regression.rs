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

mod tests {
    use vinculum::*;

    #[test]
    fn feedforward_scalar() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 1)], &[("y", 1)]).unwrap();
        sys.add_discipline("D2", &[("y", 1)], &[("f", 1)]).unwrap();
        sys.connect("D1", "y", "D2", "y").unwrap();
        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("D2", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_sparse("D1", "y", "x", 1, 1, &[0], &[0], &[3.0])
            .unwrap();
        sys.set_partial_sparse("D2", "f", "y", 1, 1, &[0], &[0], &[2.0])
            .unwrap();

        let result = sys.compute_totals("D2", "f", "D1", "x").unwrap();
        assert_eq!(result.rows, 1);
        assert_eq!(result.cols, 1);
        assert!((result.data[0] - 6.0).abs() < 1e-12);

        let arr = result.to_ndarray();
        assert!((arr[[0, 0]] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn feedforward_vector() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 2)], &[("y", 3)]).unwrap();
        sys.add_discipline("D2", &[("y", 3)], &[("f", 1)]).unwrap();
        sys.connect("D1", "y", "D2", "y").unwrap();
        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("D2", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_dense("D1", "y", "x", 3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        sys.set_partial_dense("D2", "f", "y", 1, 3, &[1.0, 0.5, 0.25])
            .unwrap();

        let result = sys.compute_totals("D2", "f", "D1", "x").unwrap();
        let arr = result.to_ndarray();
        assert!((arr[[0, 0]] - 3.75).abs() < 1e-12);
        assert!((arr[[0, 1]] - 5.5).abs() < 1e-12);
    }

    #[test]
    fn coupled_sellar() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 1), ("y2", 1)], &[("y1", 1)])
            .unwrap();
        sys.add_discipline("D2", &[("y1", 1)], &[("y2", 1)])
            .unwrap();
        sys.add_discipline("Obj", &[("y1", 1), ("y2", 1)], &[("f", 1)])
            .unwrap();

        sys.connect("D1", "y1", "D2", "y1").unwrap();
        sys.connect("D2", "y2", "D1", "y2").unwrap();
        sys.connect("D1", "y1", "Obj", "y1").unwrap();
        sys.connect("D2", "y2", "Obj", "y2").unwrap();

        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("Obj", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_sparse("D1", "y1", "x", 1, 1, &[0], &[0], &[1.0])
            .unwrap();
        sys.set_partial_sparse("D1", "y1", "y2", 1, 1, &[0], &[0], &[0.5])
            .unwrap();
        sys.set_partial_sparse("D2", "y2", "y1", 1, 1, &[0], &[0], &[0.3])
            .unwrap();
        sys.set_partial_sparse("Obj", "f", "y1", 1, 1, &[0], &[0], &[1.0])
            .unwrap();
        sys.set_partial_sparse("Obj", "f", "y2", 1, 1, &[0], &[0], &[1.0])
            .unwrap();

        let result = sys.compute_totals("Obj", "f", "D1", "x").unwrap();
        let expected = 1.3 / 0.85;
        assert!((result.data[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn forward_mode() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 1)], &[("y", 1)]).unwrap();
        sys.add_discipline("D2", &[("y", 1)], &[("f", 1)]).unwrap();
        sys.connect("D1", "y", "D2", "y").unwrap();
        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("D2", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_sparse("D1", "y", "x", 1, 1, &[0], &[0], &[3.0])
            .unwrap();
        sys.set_partial_sparse("D2", "f", "y", 1, 1, &[0], &[0], &[2.0])
            .unwrap();

        let result = sys.compute_totals_forward("D2", "f", "D1", "x").unwrap();
        assert!((result.data[0] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn cached_dimensions_handle_rectangular_blocks_and_failed_registration() {
        let mut sys = System::new();
        sys.add_discipline("D", &[("x", 2)], &[("y", 3)]).unwrap();
        // A failed registration must leave the native model and cached
        // dimensions in agreement, or the output buffer could be mis-sized.
        assert!(sys.add_discipline("D", &[("x", 1)], &[("y", 1)]).is_err());
        sys.add_design_variable("D", "x").unwrap();
        sys.add_response("D", "y").unwrap();
        sys.setup().unwrap();
        sys.set_partial_dense("D", "y", "x", 3, 2, &[1., 2., 3., 4., 5., 6.])
            .unwrap();
        let reverse = sys.compute_totals("D", "y", "D", "x").unwrap();
        let forward = sys.compute_totals_forward("D", "y", "D", "x").unwrap();
        assert_eq!((reverse.rows, reverse.cols), (3, 2));
        assert_eq!((forward.rows, forward.cols), (3, 2));
        assert_eq!(reverse.data, vec![1., 3., 5., 2., 4., 6.]);
        assert_eq!(forward.data, reverse.data);
    }

    #[test]
    fn sized_queries_preserve_validation_errors() {
        let mut sys = System::new();
        sys.add_discipline("D", &[("x", 1)], &[("y", 1)]).unwrap();
        assert!(sys.compute_totals("D", "y", "D", "x").is_err());
        assert!(sys.compute_totals_forward("D", "y", "D", "x").is_err());
        sys.add_design_variable("D", "x").unwrap();
        sys.add_response("D", "y").unwrap();
        sys.setup().unwrap();
        assert!(sys.compute_totals("D", "missing", "D", "x").is_err());
        assert!(sys
            .compute_totals_forward("D", "y", "D", "missing")
            .is_err());
    }
}
