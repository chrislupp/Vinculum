//! Indexed multidisciplinary model shared by the graph and UDE solvers.
use crate::{require, Error, ErrorKind, Layout, Matrix};
use std::collections::{HashMap, HashSet};

/// A discipline input or output variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variable {
    /// Owning discipline name.
    pub discipline: String,
    /// Variable name within the discipline.
    pub name: String,
    /// Number of scalar components.
    pub size: usize,
    /// Owning discipline index.
    pub owner: usize,
    /// Offset of an output in the global state vector after setup.
    pub state_offset: Option<usize>,
}

/// A registered discipline with its input and output variable ids.
#[derive(Debug, Clone)]
pub struct Discipline {
    name: String,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    input_names: HashMap<String, usize>,
    output_names: HashMap<String, usize>,
    partial_index: HashMap<(usize, usize), usize>,
}

impl Discipline {
    /// Discipline name.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Input variable ids in registration order.
    pub fn inputs(&self) -> &[usize] {
        &self.inputs
    }
    /// Output variable ids in registration order.
    pub fn outputs(&self) -> &[usize] {
        &self.outputs
    }
}

/// Partial derivative ∂output/∂input of one discipline, in sparse storage.
#[derive(Debug, Clone)]
pub struct Partial {
    output: usize,
    input: usize,
    matrix: Matrix,
}

impl Partial {
    /// Output variable id (rows).
    pub fn output(&self) -> usize {
        self.output
    }
    /// Input variable id (columns).
    pub fn input(&self) -> usize {
        self.input
    }
    /// Sparse CSC values and structure.
    pub fn matrix(&self) -> &Matrix {
        &self.matrix
    }
}

/// Stable handle to a discipline partial, resolving names once.
///
/// Use it with `set_partial_values` to update numerical values in an
/// unchanged structure without name lookups, sorting, or plan invalidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartialId {
    discipline: usize,
    index: usize,
    output: usize,
    input: usize,
}

/// Model names are resolved at API boundaries; numerical kernels use indices.
///
/// Two revision counters distinguish value changes from structural changes:
/// numeric factorizations depend on values, whereas coloring, query plans,
/// and symbolic analyses depend only on structure.
#[derive(Debug, Clone, Default)]
pub struct Model {
    disciplines: Vec<Discipline>,
    variables: Vec<Variable>,
    source: Vec<Option<usize>>,
    designs: Vec<usize>,
    responses: Vec<usize>,
    partials: Vec<Vec<Partial>>,
    states: usize,
    ready: bool,
    revision: u64,
    structure_revision: u64,
    discipline_revision: Vec<u64>,
    discipline_structure_revision: Vec<u64>,
    names: HashMap<String, usize>,
}

impl Model {
    /// Empty model.
    pub fn new() -> Self {
        Self::default()
    }
    fn mutable(&self) -> Result<(), Error> {
        require(
            !self.ready,
            ErrorKind::Frozen,
            "model structure is frozen after setup",
        )
    }

    /// Registered disciplines in registration order.
    pub fn disciplines(&self) -> &[Discipline] {
        &self.disciplines
    }
    /// Every input and output variable, indexed by variable id.
    pub fn variables(&self) -> &[Variable] {
        &self.variables
    }
    /// Connected source output of an input variable, if any.
    pub fn source(&self, input: usize) -> Option<usize> {
        self.source[input]
    }
    /// Registered design variable ids, in registration order.
    pub fn designs(&self) -> &[usize] {
        &self.designs
    }
    /// Registered response variable ids, in registration order.
    pub fn responses(&self) -> &[usize] {
        &self.responses
    }
    /// Partials owned by a discipline.
    pub fn partials(&self, discipline: usize) -> &[Partial] {
        &self.partials[discipline]
    }
    /// Global state dimension (sum of all outputs) after setup.
    pub fn states(&self) -> usize {
        self.states
    }
    /// Whether `setup` has frozen the structure.
    pub fn is_ready(&self) -> bool {
        self.ready
    }
    /// Increments on every partial update.
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// Increments only when a partial's sparsity structure changes.
    pub fn structure_revision(&self) -> u64 {
        self.structure_revision
    }
    /// Revision of the last value change in a discipline's partials.
    pub fn discipline_revision(&self, discipline: usize) -> u64 {
        self.discipline_revision[discipline]
    }
    /// Revision of the last structural change in a discipline's partials.
    pub fn discipline_structure_revision(&self, discipline: usize) -> u64 {
        self.discipline_structure_revision[discipline]
    }

    /// Discipline index by name.
    pub fn discipline_id(&self, name: &str) -> Result<usize, Error> {
        self.names
            .get(name)
            .copied()
            .ok_or_else(|| Error::new(ErrorKind::UnknownName, format!("unknown discipline {name}")))
    }
    /// Variable id of `disc.var`, as an output or an input.
    pub fn id(&self, disc: &str, var: &str, output: bool) -> Result<usize, Error> {
        let d = &self.disciplines[self.discipline_id(disc)?];
        let names = if output {
            &d.output_names
        } else {
            &d.input_names
        };
        names.get(var).copied().ok_or_else(|| {
            Error::new(
                ErrorKind::UnknownName,
                format!(
                    "unknown {} {disc}.{var}",
                    if output { "output" } else { "input" }
                ),
            )
        })
    }

    /// Register a discipline with `(name, size)` inputs and outputs.
    pub fn add_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, usize)],
        outputs: &[(&str, usize)],
    ) -> Result<(), Error> {
        self.mutable()?;
        require(
            !self.names.contains_key(name),
            ErrorKind::InvalidModel,
            "duplicate discipline",
        )?;
        for list in [inputs, outputs] {
            let mut seen = HashSet::new();
            for &(var, size) in list {
                require(
                    size > 0,
                    ErrorKind::InvalidModel,
                    "variable sizes must be positive",
                )?;
                require(
                    seen.insert(var),
                    ErrorKind::InvalidModel,
                    "duplicate variable",
                )?;
            }
        }
        let owner = self.disciplines.len();
        let mut d = Discipline {
            name: name.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            input_names: HashMap::new(),
            output_names: HashMap::new(),
            partial_index: HashMap::new(),
        };
        for (is_output, list) in [(false, inputs), (true, outputs)] {
            for &(var, size) in list {
                let id = self.variables.len();
                self.variables.push(Variable {
                    discipline: name.into(),
                    name: var.into(),
                    size,
                    owner,
                    state_offset: None,
                });
                self.source.push(None);
                if is_output {
                    d.outputs.push(id);
                    d.output_names.insert(var.into(), id);
                } else {
                    d.inputs.push(id);
                    d.input_names.insert(var.into(), id);
                }
            }
        }
        self.names.insert(name.into(), owner);
        self.disciplines.push(d);
        self.partials.push(Vec::new());
        self.discipline_revision.push(0);
        self.discipline_structure_revision.push(0);
        Ok(())
    }
    /// Connect source output `sd.sv` to target input `td.tv`.
    pub fn connect(&mut self, sd: &str, sv: &str, td: &str, tv: &str) -> Result<(), Error> {
        self.mutable()?;
        let source = self.id(sd, sv, true)?;
        let target = self.id(td, tv, false)?;
        require(
            self.variables[source].size == self.variables[target].size,
            ErrorKind::InvalidModel,
            "connection size mismatch",
        )?;
        require(
            self.source[target].is_none(),
            ErrorKind::InvalidModel,
            "input already connected",
        )?;
        self.source[target] = Some(source);
        Ok(())
    }
    /// Register a free input as a design variable.
    pub fn add_design_variable(&mut self, disc: &str, var: &str) -> Result<(), Error> {
        self.mutable()?;
        let id = self.id(disc, var, false)?;
        require(
            !self.designs.contains(&id),
            ErrorKind::InvalidModel,
            "duplicate design variable",
        )?;
        self.designs.push(id);
        Ok(())
    }
    /// Register an output as a response.
    pub fn add_response(&mut self, disc: &str, var: &str) -> Result<(), Error> {
        self.mutable()?;
        let id = self.id(disc, var, true)?;
        require(
            !self.responses.contains(&id),
            ErrorKind::InvalidModel,
            "duplicate response",
        )?;
        self.responses.push(id);
        Ok(())
    }
    /// Validate registrations, assign state offsets, and freeze structure.
    pub fn setup(&mut self) -> Result<(), Error> {
        self.mutable()?;
        require(
            !self.designs.is_empty() && !self.responses.is_empty(),
            ErrorKind::InvalidModel,
            "register at least one design variable and response",
        )?;
        require(
            self.designs.iter().all(|&id| self.source[id].is_none()),
            ErrorKind::InvalidModel,
            "design variables must be free inputs",
        )?;
        let mut offset: usize = 0;
        for d in &self.disciplines {
            for &id in &d.outputs {
                self.variables[id].state_offset = Some(offset);
                offset = offset
                    .checked_add(self.variables[id].size)
                    .ok_or_else(|| Error::new(ErrorKind::InvalidModel, "state size overflow"))?;
            }
        }
        self.states = offset;
        self.ready = true;
        Ok(())
    }

    /// Resolve (and create if needed) the handle of `∂disc.out/∂disc.input`.
    /// A newly created partial is structurally empty (zero).
    pub fn partial_id(&mut self, disc: &str, out: &str, input: &str) -> Result<PartialId, Error> {
        let ov = self.id(disc, out, true)?;
        let iv = self.id(disc, input, false)?;
        let owner = self.variables[ov].owner;
        let index = match self.disciplines[owner].partial_index.get(&(ov, iv)) {
            Some(&index) => index,
            None => {
                let index = self.partials[owner].len();
                let (rows, cols) = (self.variables[ov].size, self.variables[iv].size);
                self.partials[owner].push(Partial {
                    output: ov,
                    input: iv,
                    matrix: Matrix::from_csc(
                        rows,
                        cols,
                        vec![0; cols + 1],
                        Vec::new(),
                        Vec::new(),
                    )?,
                });
                self.disciplines[owner]
                    .partial_index
                    .insert((ov, iv), index);
                index
            }
        };
        Ok(PartialId {
            discipline: owner,
            index,
            output: ov,
            input: iv,
        })
    }

    fn partial_mut(&mut self, id: PartialId) -> Result<&mut Partial, Error> {
        let partial = self
            .partials
            .get_mut(id.discipline)
            .and_then(|p| p.get_mut(id.index))
            .filter(|p| p.output == id.output && p.input == id.input);
        partial.ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "partial handle does not belong to this model",
            )
        })
    }

    /// Partial referenced by a handle.
    pub fn partial(&self, id: PartialId) -> Result<&Partial, Error> {
        self.partials
            .get(id.discipline)
            .and_then(|p| p.get(id.index))
            .filter(|p| p.output == id.output && p.input == id.input)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "partial handle does not belong to this model",
                )
            })
    }

    /// Stored structure of a partial as `(row, col)` pairs, in the order
    /// expected by [`Model::set_partial_values`] (column-major).
    pub fn partial_structure(&self, id: PartialId) -> Result<Vec<(usize, usize)>, Error> {
        let mut entries = Vec::new();
        self.partial(id)?
            .matrix
            .for_each(|r, c, _| entries.push((r, c)));
        Ok(entries)
    }

    /// Replace a partial; structure changes are detected and tracked.
    pub fn set_partial_matrix(&mut self, id: PartialId, matrix: Matrix) -> Result<(), Error> {
        let (rows, cols) = (
            self.variables[id.output].size,
            self.variables[id.input].size,
        );
        require(
            matrix.shape() == (rows, cols),
            ErrorKind::InvalidInput,
            "partial shape mismatch",
        )?;
        let matrix = if matrix.is_sparse() {
            matrix
        } else {
            matrix.to_sparse()
        };
        let partial = self.partial_mut(id)?;
        let structural = !partial.matrix.same_structure(&matrix);
        partial.matrix = matrix;
        self.bump(id.discipline, structural);
        Ok(())
    }

    /// Update values only, keeping the stored structure (including explicit
    /// zeros). `values` follow [`Model::partial_structure`] order. This does
    /// not invalidate structural plans, colorings, or symbolic analyses.
    pub fn set_partial_values(&mut self, id: PartialId, values: &[f64]) -> Result<(), Error> {
        self.partial_mut(id)?.matrix.set_values(values)?;
        self.bump(id.discipline, false);
        Ok(())
    }

    /// Set a partial from a dense slice; exact zeros are not structural.
    pub fn set_partial_dense_by_id(
        &mut self,
        id: PartialId,
        layout: Layout,
        data: &[f64],
    ) -> Result<(), Error> {
        let (rows, cols) = (
            self.variables[id.output].size,
            self.variables[id.input].size,
        );
        self.set_partial_matrix(id, Matrix::from_slice(rows, cols, layout, data, true)?)
    }

    /// Set a partial from triplets; duplicates sum and explicit zeros are
    /// retained as structural entries.
    pub fn set_partial_triplets_by_id(
        &mut self,
        id: PartialId,
        row_indices: &[usize],
        col_indices: &[usize],
        values: &[f64],
    ) -> Result<(), Error> {
        let (rows, cols) = (
            self.variables[id.output].size,
            self.variables[id.input].size,
        );
        require(
            row_indices.len() == values.len() && col_indices.len() == values.len(),
            ErrorKind::InvalidInput,
            "triplet length mismatch",
        )?;
        require(
            row_indices.iter().all(|&r| r < rows) && col_indices.iter().all(|&c| c < cols),
            ErrorKind::InvalidInput,
            "partial index out of bounds",
        )?;
        let entries = (0..values.len())
            .map(|i| (row_indices[i], col_indices[i], values[i]))
            .collect();
        self.set_partial_matrix(id, Matrix::sparse(rows, cols, entries)?)
    }

    fn checked_id(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: usize,
        cols: usize,
    ) -> Result<PartialId, Error> {
        let ov = self.id(disc, out, true)?;
        let iv = self.id(disc, input, false)?;
        require(
            self.variables[ov].size == rows && self.variables[iv].size == cols,
            ErrorKind::InvalidInput,
            "partial shape mismatch",
        )?;
        self.partial_id(disc, out, input)
    }

    /// Set `∂disc.out/∂disc.input` from a dense slice in the given layout.
    #[allow(clippy::too_many_arguments)]
    pub fn set_partial_dense(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: usize,
        cols: usize,
        layout: Layout,
        data: &[f64],
    ) -> Result<(), Error> {
        require(
            rows.checked_mul(cols) == Some(data.len()),
            ErrorKind::InvalidInput,
            "partial data length mismatch",
        )?;
        let id = self.checked_id(disc, out, input, rows, cols)?;
        self.set_partial_dense_by_id(id, layout, data)
    }

    /// Set `∂disc.out/∂disc.input` from `(row, col, value)` triplets.
    #[allow(clippy::too_many_arguments)]
    pub fn set_partial_sparse(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: usize,
        cols: usize,
        row_indices: &[usize],
        col_indices: &[usize],
        values: &[f64],
    ) -> Result<(), Error> {
        require(
            rows > 0 && cols > 0,
            ErrorKind::InvalidInput,
            "partial dimensions must be positive",
        )?;
        let id = self.checked_id(disc, out, input, rows, cols)?;
        self.set_partial_triplets_by_id(id, row_indices, col_indices, values)
    }

    fn bump(&mut self, discipline: usize, structural: bool) {
        self.revision += 1;
        self.discipline_revision[discipline] = self.revision;
        if structural {
            self.structure_revision += 1;
            self.discipline_structure_revision[discipline] = self.revision;
        }
    }

    /// Offsets of the selected responses and designs in a total Jacobian:
    /// `(response_offsets, design_offsets, nf, nx)`, with `usize::MAX` for
    /// unselected variables.
    pub fn selection(
        &self,
        responses: &[usize],
        designs: &[usize],
    ) -> Result<(Vec<usize>, Vec<usize>, usize, usize), Error> {
        require(
            self.ready,
            ErrorKind::NotReady,
            "call setup before assembly",
        )?;
        let mut design_offsets = vec![usize::MAX; self.variables.len()];
        let mut nx = 0;
        for &id in designs {
            design_offsets[id] = nx;
            nx += self.variables[id].size;
        }
        let mut response_offsets = vec![usize::MAX; self.variables.len()];
        let mut nf = 0;
        for &id in responses {
            response_offsets[id] = nf;
            nf += self.variables[id].size;
        }
        Ok((response_offsets, design_offsets, nf, nx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        let mut m = Model::new();
        m.add_discipline("D", &[("x", 2)], &[("y", 2)]).unwrap();
        m.add_design_variable("D", "x").unwrap();
        m.add_response("D", "y").unwrap();
        m.setup().unwrap();
        m
    }

    #[test]
    fn value_updates_keep_structure_revision() {
        let mut m = model();
        let id = m.partial_id("D", "y", "x").unwrap();
        m.set_partial_dense("D", "y", "x", 2, 2, Layout::RowMajor, &[1., 2., 0., 4.])
            .unwrap();
        let structure = m.structure_revision();
        assert_eq!(
            m.partial_structure(id).unwrap(),
            vec![(0, 0), (0, 1), (1, 1)]
        );
        m.set_partial_values(id, &[5., 6., 7.]).unwrap();
        m.set_partial_dense("D", "y", "x", 2, 2, Layout::ColumnMajor, &[1., 0., 2., 4.])
            .unwrap();
        assert_eq!(m.structure_revision(), structure);
        assert!(m.revision() > structure);
        m.set_partial_dense("D", "y", "x", 2, 2, Layout::RowMajor, &[1., 2., 3., 4.])
            .unwrap();
        assert_eq!(m.structure_revision(), structure + 1);
        assert!(m.set_partial_values(id, &[1.]).is_err());
        let mut other = model();
        other.add_discipline("E", &[], &[]).unwrap_err();
        let foreign = PartialId {
            discipline: 0,
            index: 7,
            output: 1,
            input: 0,
        };
        assert_eq!(
            other.set_partial_values(foreign, &[]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}
