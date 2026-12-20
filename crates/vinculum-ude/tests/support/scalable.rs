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

//! Scalable linear disciplines, shared by the example and numerical tests.

use super::Fixture;
use vinculum_ude::{Backend, Coloring, DMatrix, Direction, Options};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Topology {
    Chain,
    Pairs,
    TailCycle,
    Ring,
}
impl Topology {
    /// Only the first member of a coupled pair receives a backward edge.
    pub fn has_feedback(self, index: usize, disciplines: usize) -> bool {
        match self {
            Self::Pairs => index.is_multiple_of(2),
            Self::TailCycle => index + 2 == disciplines,
            _ => false,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Chain => "chain",
            Self::Pairs => "pairs",
            Self::TailCycle => "tail-cycle",
            Self::Ring => "ring",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pattern {
    Separable,
    Dense,
}
impl Pattern {
    pub fn name(self) -> &'static str {
        match self {
            Self::Separable => "separable",
            Self::Dense => "dense",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub disciplines: usize,
    pub inputs: usize,
    pub outputs: usize,
    pub topology: Topology,
    pub pattern: Pattern,
    /// Independent coupling-state width; None retains scalar-port models.
    pub coupling: Option<super::large_coupling::Coupling>,
}
impl Config {
    pub fn validate(self) -> Result<(), String> {
        if self.disciplines == 0 || self.inputs == 0 || self.outputs == 0 {
            return Err("disciplines, inputs, and outputs must be positive".into());
        }
        if self.topology == Topology::Pairs && !self.disciplines.is_multiple_of(2) {
            return Err("pairs topology requires an even discipline count".into());
        }
        if self.topology == Topology::TailCycle && self.disciplines < 2 {
            return Err("tail-cycle topology requires at least two disciplines".into());
        }
        if let Some(coupling) = self.coupling {
            return coupling.validate(self);
        }
        if self.topology == Topology::Ring {
            return Err("ring topology requires --coupling-width".into());
        }
        for size in [self.disciplines, self.inputs, self.outputs] {
            if i32::try_from(size).is_err() {
                return Err("model dimensions exceed the supported i32 range".into());
            }
        }
        self.disciplines
            .checked_mul(self.outputs)
            .and_then(|n| n.checked_add(self.inputs))
            .and_then(|n| n.checked_add(self.outputs))
            .ok_or("global state count overflow")?;
        Ok(())
    }
}

/// Exactly n computational disciplines plus two pack/unpack disciplines.
/// Each computational discipline has `inputs` scalar forward ports and
/// `outputs` scalar output ports. In a coupled pair, the first member also
/// has `inputs` scalar feedback ports from the second member.
///
/// Ports of different widths connect by channel j -> j % outputs. This is
/// deliberate repeated-channel wiring, not a dense interpolation adapter.
pub fn build(config: Config) -> (Fixture, DMatrix<f64>) {
    config
        .validate()
        .expect("invalid scalable model configuration");
    if let Some(coupling) = config.coupling {
        return super::large_coupling::build(config, coupling);
    }
    let Config {
        disciplines,
        inputs,
        outputs,
        topology,
        pattern,
        ..
    } = config;
    let x_names: Vec<_> = (0..inputs).map(|i| format!("x{i}")).collect();
    let in_names: Vec<_> = (0..inputs).map(|i| format!("in{i}")).collect();
    let back_names: Vec<_> = (0..inputs).map(|i| format!("back{i}")).collect();
    let out_names: Vec<_> = (0..outputs).map(|i| format!("y{i}")).collect();
    let nodes: Vec<_> = (0..disciplines).map(|i| format!("D{i}")).collect();
    let mut fixture = Fixture::new(("Response", "f"), ("Design", "x"));
    fixture.add("Design", &[("x", inputs as i32)], &ports(&x_names));
    for (index, name) in nodes.iter().enumerate() {
        let mut local_inputs = ports(&in_names);
        if topology.has_feedback(index, disciplines) {
            local_inputs.extend(ports(&back_names));
        }
        fixture.add(name, &local_inputs, &ports(&out_names));
    }
    fixture.add("Response", &ports(&out_names), &[("f", outputs as i32)]);
    for (index, name) in nodes.iter().enumerate() {
        for input in 0..inputs {
            if index == 0 {
                fixture.connect("Design", &x_names[input], name, &in_names[input]);
            } else {
                fixture.connect(
                    &nodes[index - 1],
                    &out_names[input % outputs],
                    name,
                    &in_names[input],
                );
            }
            if topology.has_feedback(index, disciplines) {
                fixture.connect(
                    &nodes[index + 1],
                    &out_names[input % outputs],
                    name,
                    &back_names[input],
                );
            }
        }
    }
    for out in &out_names {
        fixture.connect(&nodes[disciplines - 1], out, "Response", out);
    }
    fixture.design("Design", "x");
    fixture.response("Response", "f");
    fixture.setup();
    for (input, name) in x_names.iter().enumerate() {
        let mut row = vec![0.0; inputs];
        row[input] = 1.0;
        fixture.partial("Design", name, "x", 1, inputs, &row);
    }
    for (output, name) in out_names.iter().enumerate() {
        let mut col = vec![0.0; outputs];
        col[output] = 1.0;
        fixture.partial("Response", "f", name, outputs, 1, &col);
    }

    // Nonnegative row-normalized derivatives guarantee stable, invertible
    // feedback pairs: ||K H||_infinity <= 0.1 * 0.9 = 0.09.
    let weights = DMatrix::from_fn(outputs, inputs, |r, c| match pattern {
        Pattern::Separable => f64::from(c == r % inputs),
        Pattern::Dense => (1 + (r * 7 + c * 3) % 5) as f64,
    });
    let sums: Vec<_> = (0..outputs).map(|r| weights.row(r).sum()).collect();
    let p = DMatrix::from_fn(outputs, inputs, |r, c| weights[(r, c)] / sums[r]);
    for (index, name) in nodes.iter().enumerate() {
        for (output, out) in out_names.iter().enumerate() {
            for input in 0..inputs {
                if p[(output, input)] == 0.0 {
                    continue;
                }
                fixture.partial(
                    name,
                    out,
                    &in_names[input],
                    1,
                    1,
                    &[0.9 * p[(output, input)]],
                );
                if topology.has_feedback(index, disciplines) {
                    fixture.partial(
                        name,
                        out,
                        &back_names[input],
                        1,
                        1,
                        &[0.1 * p[(output, input)]],
                    );
                }
            }
        }
    }

    // Independent reference: eliminate each feedback pair using a small
    // nalgebra LU, never either solver's global assembly or faer kernels.
    let routing = DMatrix::from_fn(inputs, outputs, |r, c| f64::from(c == r % outputs));
    let forward = &p * 0.9;
    let h = &forward * &routing;
    let k = (&p * 0.1) * &routing;
    let pair_lu = (DMatrix::identity(outputs, outputs) - k * &h).lu();
    let mut reference = DMatrix::zeros(outputs, inputs);
    let mut index = 0;
    while index < disciplines {
        let rhs = if index == 0 {
            forward.clone()
        } else {
            &h * &reference
        };
        if topology.has_feedback(index, disciplines) {
            reference = &h * pair_lu.solve(&rhs).expect("stable feedback pair");
            index += 2;
        } else {
            reference = rhs;
            index += 1;
        }
    }
    (fixture, reference)
}

fn ports(names: &[String]) -> Vec<(&str, i32)> {
    names.iter().map(|s| (s.as_str(), 1)).collect()
}

/// Incremental ablation, plus automatic direction selection and dense LU.
pub fn approaches() -> Vec<(&'static str, Options)> {
    let naive_sparse = Options {
        backend: Backend::SparseLu,
        ..Options::default()
    };
    let reuse = Options {
        reuse_factorization: true,
        ..naive_sparse
    };
    let batch = Options {
        batch_rhs: true,
        ..reuse
    };
    let colored = Options {
        coloring: Coloring::Greedy,
        ..batch
    };
    vec![
        ("dense-naive", Options::default()),
        ("sparse-naive", naive_sparse),
        ("sparse-reuse", reuse),
        ("sparse-batch", batch),
        ("sparse-colored", colored),
        ("sparse-auto", Options::optimized()),
        (
            "dense-batch-auto",
            Options {
                backend: Backend::DenseLu,
                direction: Direction::Auto,
                ..batch
            },
        ),
    ]
}

/// Check every entry with both absolute and relative tolerance. Reject NaNs.
pub fn check(actual: &[f64], expected: &DMatrix<f64>) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut max_error: f64 = 0.0;
    for (&a, &e) in actual.iter().zip(expected.as_slice()) {
        let error = (a - e).abs();
        assert!(
            a.is_finite() && error <= 1e-12 + 1e-9 * e.abs(),
            "derivative {a} != reference {e}"
        );
        max_error = max_error.max(error);
    }
    max_error
}
