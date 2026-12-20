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

#![allow(dead_code)]

pub mod large_coupling;
pub mod scalable;

#[cfg(feature = "graph-comparison")]
use vinculum_ude::Direction;
use vinculum_ude::{Options, System};

/// Each operation is applied to both solvers with identical numerical data.
pub struct Fixture {
    pub ude: System,
    #[cfg(feature = "graph-comparison")]
    pub graph: vinculum::System,
    pub response: (String, String),
    pub design: (String, String),
}

impl Fixture {
    pub fn new(response: (&str, &str), design: (&str, &str)) -> Self {
        Self {
            ude: System::new(),
            #[cfg(feature = "graph-comparison")]
            graph: vinculum::System::new(),
            response: (response.0.into(), response.1.into()),
            design: (design.0.into(), design.1.into()),
        }
    }

    pub fn add(&mut self, name: &str, inputs: &[(&str, i32)], outputs: &[(&str, i32)]) {
        self.ude.add_discipline(name, inputs, outputs).unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph.add_discipline(name, inputs, outputs).unwrap();
    }
    pub fn connect(&mut self, sd: &str, sv: &str, td: &str, tv: &str) {
        self.ude.connect(sd, sv, td, tv).unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph.connect(sd, sv, td, tv).unwrap();
    }
    pub fn design(&mut self, disc: &str, var: &str) {
        self.ude.add_design_variable(disc, var).unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph.add_design_variable(disc, var).unwrap();
    }
    pub fn response(&mut self, disc: &str, var: &str) {
        self.ude.add_response(disc, var).unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph.add_response(disc, var).unwrap();
    }
    pub fn setup(&mut self) {
        self.ude.setup().unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph.setup().unwrap();
    }
    pub fn partial(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) {
        self.ude
            .set_partial_dense(disc, out, input, rows, cols, data)
            .unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph
            .set_partial_dense(disc, out, input, rows, cols, data)
            .unwrap();
    }
    pub fn diag(&mut self, disc: &str, out: &str, input: &str, n: usize, value: f64) {
        let indices: Vec<i32> = (0..n as i32).collect();
        let values = vec![value; n];
        self.ude
            .set_partial_sparse(
                disc, out, input, n as i32, n as i32, &indices, &indices, &values,
            )
            .unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph
            .set_partial_sparse(
                disc, out, input, n as i32, n as i32, &indices, &indices, &values,
            )
            .unwrap();
    }
    #[allow(clippy::too_many_arguments)]
    pub fn sparse(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: usize,
        cols: usize,
        ri: &[i32],
        ci: &[i32],
        values: &[f64],
    ) {
        self.ude
            .set_partial_sparse(disc, out, input, rows as i32, cols as i32, ri, ci, values)
            .unwrap();
        #[cfg(feature = "graph-comparison")]
        self.graph
            .set_partial_sparse(disc, out, input, rows as i32, cols as i32, ri, ci, values)
            .unwrap();
    }
    pub fn linearization(&self) -> vinculum_ude::Linearization {
        self.ude
            .assemble_for(
                &self.response.0,
                &self.response.1,
                &self.design.0,
                &self.design.1,
            )
            .unwrap()
    }
    #[cfg(feature = "graph-comparison")]
    pub fn graph_totals(&mut self, direction: Direction) -> vinculum::DenseMatrix {
        if direction == Direction::Forward {
            #[cfg(feature = "graph-comparison")]
            self.graph
                .compute_totals_forward(
                    &self.response.0,
                    &self.response.1,
                    &self.design.0,
                    &self.design.1,
                )
                .unwrap()
        } else {
            #[cfg(feature = "graph-comparison")]
            self.graph
                .compute_totals(
                    &self.response.0,
                    &self.response.1,
                    &self.design.0,
                    &self.design.1,
                )
                .unwrap()
        }
    }
    pub fn ude_totals(&self, options: Options) -> vinculum_ude::SolveResult {
        self.ude
            .compute_totals(
                &self.response.0,
                &self.response.1,
                &self.design.0,
                &self.design.1,
                options,
            )
            .unwrap()
    }

    pub fn chain(n: usize, depth: usize) -> Self {
        let end = format!("D{}", depth - 1);
        let mut fixture = Self::new((&end, "y"), ("D0", "x"));
        for level in 0..depth {
            let name = format!("D{level}");
            fixture.add(&name, &[("x", n as i32)], &[("y", n as i32)]);
            if level > 0 {
                fixture.connect(&format!("D{}", level - 1), "y", &name, "x");
            }
        }
        fixture.design("D0", "x");
        fixture.response(&end, "y");
        fixture.setup();
        for level in 0..depth {
            fixture.diag(&format!("D{level}"), "y", "x", n, 0.9);
        }
        fixture
    }

    pub fn coupled(n: usize, dense: bool) -> Self {
        let mut fixture = Self::new(("Obj", "f"), ("D1", "x"));
        fixture.add(
            "D1",
            &[("x", n as i32), ("y2", n as i32)],
            &[("y1", n as i32)],
        );
        fixture.add("D2", &[("y1", n as i32)], &[("y2", n as i32)]);
        fixture.add(
            "Obj",
            &[("y1", n as i32), ("y2", n as i32)],
            &[("f", n as i32)],
        );
        fixture.connect("D1", "y1", "D2", "y1");
        fixture.connect("D2", "y2", "D1", "y2");
        fixture.connect("D1", "y1", "Obj", "y1");
        fixture.connect("D2", "y2", "Obj", "y2");
        fixture.design("D1", "x");
        fixture.response("Obj", "f");
        fixture.setup();
        fixture.diag("D1", "y1", "x", n, 1.0);
        for (disc, out, input, value) in [("D1", "y1", "y2", 0.5), ("D2", "y2", "y1", 0.3)] {
            if dense {
                let data: Vec<_> = (0..n * n)
                    .map(|index| {
                        if index / n == index % n {
                            value
                        } else {
                            0.1 / n as f64
                        }
                    })
                    .collect();
                fixture.partial(disc, out, input, n, n, &data);
            } else {
                fixture.diag(disc, out, input, n, value);
            }
        }
        fixture.diag("Obj", "f", "y1", n, 1.0);
        fixture.diag("Obj", "f", "y2", n, 1.0);
        fixture
    }

    pub fn irrelevant(n: usize, depth: usize) -> Self {
        let mut fixture = Self::new(("Main", "f"), ("Main", "x"));
        fixture.add("Main", &[("x", n as i32)], &[("f", n as i32)]);
        for level in 0..depth {
            fixture.add(
                &format!("Side{level}"),
                &[("x", n as i32)],
                &[("y", n as i32)],
            );
            if level > 0 {
                fixture.connect(
                    &format!("Side{}", level - 1),
                    "y",
                    &format!("Side{level}"),
                    "x",
                );
            }
        }
        fixture.design("Main", "x");
        fixture.response("Main", "f");
        fixture.setup();
        fixture.diag("Main", "f", "x", n, 2.0);
        for level in 0..depth {
            fixture.diag(&format!("Side{level}"), "y", "x", n, 0.8);
        }
        fixture
    }
}
