use crate::{Error, ErrorKind, Layout, Linearization, Matrix, Options, PartialId, SolveResult};
pub use vinculum_core::Variable;
use vinculum_core::{require, Model};

/// Builds a full global residual u-F. Assembly is sparse and uses indexed
/// state offsets shared with the graph solver, without SCC decomposition.
#[derive(Debug, Clone, Default)]
pub struct System {
    model: Model,
}
impl System {
    /// Empty system.
    pub fn new() -> Self {
        Self::default()
    }
    /// Read-only access to the indexed model.
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// Register a discipline with `(name, size)` inputs and outputs.
    pub fn add_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, usize)],
        outputs: &[(&str, usize)],
    ) -> Result<(), Error> {
        self.model.add_discipline(name, inputs, outputs)
    }
    /// Connect output `sd.sv` to input `td.tv`.
    pub fn connect(&mut self, sd: &str, sv: &str, td: &str, tv: &str) -> Result<(), Error> {
        self.model.connect(sd, sv, td, tv)
    }
    /// Register a free input as a design variable.
    pub fn add_design_variable(&mut self, d: &str, v: &str) -> Result<(), Error> {
        self.model.add_design_variable(d, v)
    }
    /// Register an output as a response.
    pub fn add_response(&mut self, d: &str, v: &str) -> Result<(), Error> {
        self.model.add_response(d, v)
    }
    /// Freeze structure and assign global state offsets.
    pub fn setup(&mut self) -> Result<(), Error> {
        self.model.setup()
    }
    /// Set a partial from `(row, col, value)` triplets. Duplicates sum and
    /// explicit zeros remain structural.
    #[allow(clippy::too_many_arguments)]
    pub fn set_partial_sparse(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        rows: usize,
        cols: usize,
        row_indices: &[usize],
        col_indices: &[usize],
        values: &[f64],
    ) -> Result<(), Error> {
        self.model
            .set_partial_sparse(d, o, i, rows, cols, row_indices, col_indices, values)
    }
    /// Set a partial from a row-major dense slice (`data[r * cols + c]`).
    /// Exact zeros are not structural.
    pub fn set_partial_row_major(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), Error> {
        self.model
            .set_partial_dense(d, o, i, rows, cols, Layout::RowMajor, data)
    }
    /// Set a partial from a column-major dense slice (`data[c * rows + r]`).
    /// Exact zeros are not structural.
    pub fn set_partial_column_major(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), Error> {
        self.model
            .set_partial_dense(d, o, i, rows, cols, Layout::ColumnMajor, data)
    }
    /// Resolve names once into a reusable partial handle.
    pub fn partial_id(&mut self, d: &str, o: &str, i: &str) -> Result<PartialId, Error> {
        self.model.partial_id(d, o, i)
    }
    /// Stored `(row, col)` structure of a partial, in value order.
    pub fn partial_structure(&self, id: PartialId) -> Result<Vec<(usize, usize)>, Error> {
        self.model.partial_structure(id)
    }
    /// Replace values in an unchanged structure (no name lookup or sorting).
    pub fn set_partial_values(&mut self, id: PartialId, values: &[f64]) -> Result<(), Error> {
        self.model.set_partial_values(id, values)
    }
    /// Registered responses in registration (total-row) order.
    pub fn response_variables(&self) -> Vec<Variable> {
        self.model
            .responses()
            .iter()
            .map(|&id| self.model.variables()[id].clone())
            .collect()
    }
    /// Registered designs in registration (total-column) order.
    pub fn design_variables(&self) -> Vec<Variable> {
        self.model
            .designs()
            .iter()
            .map(|&id| self.model.variables()[id].clone())
            .collect()
    }
    /// Assemble the global linearization for all registered totals.
    pub fn assemble(&self) -> Result<Linearization, Error> {
        self.assemble_selected(self.model.responses(), self.model.designs())
    }
    /// Assemble the global linearization for one response/design block.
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
            self.model.responses().contains(&response) && self.model.designs().contains(&design),
            ErrorKind::InvalidInput,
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
        let n = model.states();
        let variables = model.variables();
        let capacity = (0..model.disciplines().len())
            .flat_map(|d| model.partials(d))
            .map(|p| p.matrix().stored_entries())
            .sum::<usize>();
        let mut a = Vec::with_capacity(n + capacity);
        let mut b = Vec::new();
        let mut c = Vec::with_capacity(nf);
        for i in 0..n {
            a.push((i, i, 1.0));
        }
        for p in (0..model.disciplines().len()).flat_map(|d| model.partials(d)) {
            let row_offset = variables[p.output()].state_offset.unwrap();
            if let Some(source) = model.source(p.input()) {
                let col_offset = variables[source].state_offset.unwrap();
                p.matrix()
                    .for_each(|r, c, v| a.push((row_offset + r, col_offset + c, -v)));
            } else if design_offsets[p.input()] != usize::MAX {
                let offset = design_offsets[p.input()];
                p.matrix()
                    .for_each(|r, c, v| b.push((row_offset + r, offset + c, v)));
            }
        }
        for &id in responses {
            for i in 0..variables[id].size {
                c.push((
                    response_offsets[id] + i,
                    variables[id].state_offset.unwrap() + i,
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
    /// Assemble and solve all registered totals.
    pub fn compute_all_totals(&self, options: Options) -> Result<SolveResult, Error> {
        self.assemble()?.solve(options)
    }
    /// Assemble and solve one response/design block.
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
