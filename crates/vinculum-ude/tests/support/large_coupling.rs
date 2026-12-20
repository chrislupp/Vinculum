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

//! Dense mixing within blocks, with coupling dimensions independent of seeds.
use super::{
    scalable::{Config, Pattern, Topology},
    Fixture,
};
use vinculum_ude::DMatrix;

#[derive(Debug, Clone, Copy)]
pub struct Coupling {
    pub width: usize,
    pub block_size: usize,
}
impl Coupling {
    pub fn validate(self, config: Config) -> Result<(), String> {
        if self.width == 0 || self.block_size == 0 || !self.width.is_multiple_of(self.block_size) {
            return Err("coupling-width must be positive and divisible by coupling-block".into());
        }
        let blocks = self.width / self.block_size;
        if !config.inputs.is_multiple_of(blocks)
            || !config.outputs.is_multiple_of(blocks)
            || config.inputs > self.width
            || config.outputs > self.width
        {
            return Err("inputs and outputs must be divisible by the coupling block count and <= coupling-width".into());
        }
        if config.disciplines > i32::MAX as usize || self.width > i32::MAX as usize {
            return Err("coupling dimensions exceed supported i32 range".into());
        }
        config
            .disciplines
            .checked_mul(self.width)
            .and_then(|n| n.checked_add(config.inputs))
            .and_then(|n| n.checked_add(config.outputs))
            .ok_or("global state count overflow")?;
        self.width
            .checked_mul(self.block_size)
            .ok_or("coupling nonzero count overflow")?;
        Ok(())
    }
}

pub fn build(config: Config, coupling: Coupling) -> (Fixture, DMatrix<f64>) {
    let Coupling { width, block_size } = coupling;
    let blocks = width / block_size;
    let nx = config.inputs;
    let nf = config.outputs;
    let seeds_per_block = nx / blocks;
    let outputs_per_block = nf / blocks;
    let names: Vec<_> = (0..config.disciplines).map(|i| format!("D{i}")).collect();
    let mut fixture = Fixture::new(("Response", "f"), ("Design", "x"));
    fixture.add("Design", &[("x", nx as i32)], &[("drive", nx as i32)]);
    for (i, name) in names.iter().enumerate() {
        let mut inputs = vec![("prev", width as i32), ("drive", nx as i32)];
        if config.topology.has_feedback(i, config.disciplines) {
            inputs.push(("back", width as i32));
        }
        fixture.add(name, &inputs, &[("y", width as i32)]);
    }
    fixture.add("Response", &[("y", width as i32)], &[("f", nf as i32)]);
    for (i, name) in names.iter().enumerate() {
        fixture.connect("Design", "drive", name, "drive");
        if i > 0 {
            fixture.connect(&names[i - 1], "y", name, "prev");
        } else if config.topology == Topology::Ring {
            fixture.connect(names.last().unwrap(), "y", name, "prev");
        }
        if config.topology.has_feedback(i, config.disciplines) {
            fixture.connect(&names[i + 1], "y", name, "back");
        }
    }
    fixture.connect(names.last().unwrap(), "y", "Response", "y");
    fixture.design("Design", "x");
    fixture.response("Response", "f");
    fixture.setup();
    fixture.diag("Design", "drive", "x", nx, 1.0);

    let capacity = if config.pattern == Pattern::Dense {
        width * block_size
    } else {
        width
    };
    let mut ri = Vec::with_capacity(capacity);
    let mut ci = Vec::with_capacity(capacity);
    let mut forward = Vec::with_capacity(capacity);
    let mut feedback = Vec::with_capacity(capacity);
    for block in 0..blocks {
        for c in 0..block_size {
            for r in 0..block_size {
                // T = 0.6 I + 0.4 Q, Q = 11^T / block_size.
                let t = if config.pattern == Pattern::Dense {
                    0.4 / block_size as f64 + if r == c { 0.6 } else { 0.0 }
                } else {
                    f64::from(r == c)
                };
                if t == 0.0 {
                    continue;
                }
                ri.push((block * block_size + r) as i32);
                ci.push((block * block_size + c) as i32);
                forward.push(0.6 * t);
                feedback.push(0.1 * t);
            }
        }
    }
    let drive_rows: Vec<_> = (0..nx)
        .map(|c| (c / seeds_per_block * block_size + c % seeds_per_block) as i32)
        .collect();
    let drive_cols: Vec<_> = (0..nx as i32).collect();
    for (i, name) in names.iter().enumerate() {
        fixture.sparse(name, "y", "prev", width, width, &ri, &ci, &forward);
        let drive = vec![weight(i); nx];
        fixture.sparse(
            name,
            "y",
            "drive",
            width,
            nx,
            &drive_rows,
            &drive_cols,
            &drive,
        );
        if config.topology.has_feedback(i, config.disciplines) {
            fixture.sparse(name, "y", "back", width, width, &ri, &ci, &feedback);
        }
    }
    let response_rows: Vec<_> = (0..nf as i32).collect();
    let response_cols: Vec<_> = (0..nf)
        .map(|r| (r / outputs_per_block * block_size + r % outputs_per_block) as i32)
        .collect();
    fixture.sparse(
        "Response",
        "f",
        "y",
        nf,
        width,
        &response_rows,
        &response_cols,
        &vec![1.0; nf],
    );

    // Independent analytic reference: Q and I-Q are orthogonal projectors.
    // Their T eigenvalues are 1 and 0.6, so each large matrix recurrence is
    // exactly two scalar recurrences, without forming or factoring any A.
    let common = gain(config, 1.0);
    let contrast = gain(
        config,
        if config.pattern == Pattern::Dense {
            0.6
        } else {
            1.0
        },
    );
    let reference = DMatrix::from_fn(nf, nx, |r, c| {
        if r / outputs_per_block != c / seeds_per_block {
            return 0.0;
        }
        (common - contrast) / block_size as f64
            + if r % outputs_per_block == c % seeds_per_block {
                contrast
            } else {
                0.0
            }
    });
    (fixture, reference)
}

fn weight(i: usize) -> f64 {
    1.0 + 0.01 * (i % 5) as f64
}
fn gain(config: Config, eigenvalue: f64) -> f64 {
    let h = 0.6 * eigenvalue;
    let k = 0.1 * eigenvalue;
    let mut value = 0.0;
    let mut i = 0;
    while i < config.disciplines {
        if config.topology.has_feedback(i, config.disciplines) {
            let first = (h * value + weight(i) + k * weight(i + 1)) / (1.0 - k * h);
            value = h * first + weight(i + 1);
            i += 2;
        } else {
            value = h * value + weight(i);
            i += 1;
        }
    }
    if config.topology == Topology::Ring {
        value /= 1.0 - h.powi(config.disciplines as i32);
    }
    value
}
