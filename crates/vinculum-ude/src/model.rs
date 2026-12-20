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

use crate::{Error, Linearization, Matrix, Options, SolveResult};
pub use vinculum_core::Variable;
use vinculum_core::{require, Model};

/// Builds a full global residual u-F. Assembly is sparse and uses indexed
/// state offsets shared with the graph solver, without SCC decomposition.
#[derive(Debug, Clone, Default)]
pub struct System {
    model: Model,
}
impl System {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, i32)],
        outputs: &[(&str, i32)],
    ) -> Result<(), Error> {
        self.model.add_discipline(name, inputs, outputs)
    }
    pub fn connect(&mut self, sd: &str, sv: &str, td: &str, tv: &str) -> Result<(), Error> {
        self.model.connect(sd, sv, td, tv)
    }
    pub fn add_design_variable(&mut self, d: &str, v: &str) -> Result<(), Error> {
        self.model.add_design_variable(d, v)
    }
    pub fn add_response(&mut self, d: &str, v: &str) -> Result<(), Error> {
        self.model.add_response(d, v)
    }
    pub fn setup(&mut self) -> Result<(), Error> {
        self.model.setup()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn set_partial_sparse(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        r: i32,
        c: i32,
        ri: &[i32],
        ci: &[i32],
        v: &[f64],
    ) -> Result<(), Error> {
        self.model.set_partial_sparse(d, o, i, r, c, ri, ci, v)
    }
    pub fn set_partial_dense(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        r: usize,
        c: usize,
        v: &[f64],
    ) -> Result<(), Error> {
        self.model.set_partial_dense(d, o, i, r, c, v)
    }
    pub fn response_variables(&self) -> Vec<Variable> {
        self.model
            .responses
            .iter()
            .map(|&id| self.model.variables[id].clone())
            .collect()
    }
    pub fn design_variables(&self) -> Vec<Variable> {
        self.model
            .designs
            .iter()
            .map(|&id| self.model.variables[id].clone())
            .collect()
    }
    pub fn assemble(&self) -> Result<Linearization, Error> {
        self.assemble_selected(&self.model.responses, &self.model.designs)
    }
    pub fn assemble_for(
        &self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
    ) -> Result<Linearization, Error> {
        let response = self.model.id(rd, rv, true)?;
        let design = self.model.id(dd, dv, false)?;
        require(
            self.model.responses.contains(&response) && self.model.designs.contains(&design),
            "query variables must be registered",
        )?;
        self.assemble_selected(&[response], &[design])
    }
    fn assemble_selected(
        &self,
        responses: &[usize],
        designs: &[usize],
    ) -> Result<Linearization, Error> {
        let model = &self.model;
        let (response_offsets, design_offsets, nf, nx) = model.selection(responses, designs)?;
        let n = model.states;
        let capacity = model
            .partials
            .iter()
            .flatten()
            .map(|p| p.entries.len())
            .sum::<usize>();
        let mut a = Vec::with_capacity(n + capacity);
        let mut b = Vec::new();
        let mut c = Vec::with_capacity(nf);
        for i in 0..n {
            a.push((i, i, 1.0));
        }
        for p in model.partials.iter().flatten() {
            let row_offset = model.variables[p.output].state_offset.unwrap();
            if let Some(source) = model.source[p.input] {
                let col_offset = model.variables[source].state_offset.unwrap();
                a.extend(
                    p.entries
                        .iter()
                        .map(|&(r, c, v)| (row_offset + r, col_offset + c, -v)),
                );
            } else if design_offsets[p.input] != usize::MAX {
                let offset = design_offsets[p.input];
                b.extend(
                    p.entries
                        .iter()
                        .map(|&(r, c, v)| (row_offset + r, offset + c, v)),
                );
            }
        }
        for &id in responses {
            for i in 0..model.variables[id].size {
                c.push((
                    response_offsets[id] + i,
                    model.variables[id].state_offset.unwrap() + i,
                    1.0,
                ));
            }
        }
        Linearization::from_matrices(
            Matrix::sparse(n, n, a)?,
            Matrix::sparse(n, nx, b)?,
            Matrix::sparse(nf, n, c)?,
            Matrix::sparse(nf, nx, Vec::new())?,
        )
    }
    pub fn compute_all_totals(&self, options: Options) -> Result<SolveResult, Error> {
        self.assemble()?.solve(options)
    }
    pub fn compute_totals(
        &self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
        options: Options,
    ) -> Result<SolveResult, Error> {
        self.assemble_for(rd, rv, dd, dv)?.solve(options)
    }
}
