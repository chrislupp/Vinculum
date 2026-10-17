use crate::{require, Error};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variable {
    pub discipline: String,
    pub name: String,
    pub size: usize,
    pub owner: usize,
    pub state_offset: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Discipline {
    pub name: String,
    /// Residual equations R(inputs, outputs)=0 instead of outputs=F(inputs).
    pub implicit: bool,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    input_names: HashMap<String, usize>,
    output_names: HashMap<String, usize>,
    partial_index: HashMap<(usize, usize), usize>,
}

#[derive(Debug, Clone)]
pub struct Partial {
    pub output: usize,
    /// Input or (for implicit residuals) unknown output differentiated against.
    pub input: usize,
    pub entries: Vec<(usize, usize, f64)>,
}

/// Model names are resolved at API boundaries; numerical kernels use indices.
#[derive(Debug, Clone, Default)]
pub struct Model {
    pub disciplines: Vec<Discipline>,
    pub variables: Vec<Variable>,
    pub source: Vec<Option<usize>>,
    pub designs: Vec<usize>,
    pub responses: Vec<usize>,
    pub partials: Vec<Vec<Partial>>,
    pub states: usize,
    pub ready: bool,
    pub revision: u64,
    pub discipline_revision: Vec<u64>,
    names: HashMap<String, usize>,
}

impl Model {
    pub fn new() -> Self {
        Self::default()
    }
    fn mutable(&self) -> Result<(), Error> {
        require(!self.ready, "model structure is frozen after setup")
    }
    pub fn discipline_id(&self, name: &str) -> Result<usize, Error> {
        self.names
            .get(name)
            .copied()
            .ok_or_else(|| Error(format!("unknown discipline {name}")))
    }
    pub fn id(&self, disc: &str, var: &str, output: bool) -> Result<usize, Error> {
        let d = &self.disciplines[self.discipline_id(disc)?];
        let names = if output {
            &d.output_names
        } else {
            &d.input_names
        };
        names.get(var).copied().ok_or_else(|| {
            Error(format!(
                "unknown {} {disc}.{var}",
                if output { "output" } else { "input" }
            ))
        })
    }
    pub fn add_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, i32)],
        outputs: &[(&str, i32)],
    ) -> Result<(), Error> {
        self.mutable()?;
        require(!self.names.contains_key(name), "duplicate discipline")?;
        for list in [inputs, outputs] {
            let mut seen = HashSet::new();
            for &(var, size) in list {
                require(size > 0, "variable sizes must be positive")?;
                require(seen.insert(var), "duplicate variable")?;
            }
        }
        let owner = self.disciplines.len();
        let mut d = Discipline {
            name: name.into(),
            implicit: false,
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
                    size: size as usize,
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
        Ok(())
    }
    /// Register one residual equation per output element. Residual derivatives
    /// may reference either inputs or unknown outputs, without local inversion.
    pub fn add_implicit_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, i32)],
        outputs: &[(&str, i32)],
    ) -> Result<(), Error> {
        require(
            !inputs
                .iter()
                .any(|(input, _)| outputs.iter().any(|(output, _)| input == output)),
            "implicit input and output names must be distinct",
        )?;
        self.add_discipline(name, inputs, outputs)?;
        self.disciplines.last_mut().unwrap().implicit = true;
        Ok(())
    }
    /// Resolve an input connection or an implicit unknown-output derivative.
    pub fn state_source(&self, variable: usize) -> Option<usize> {
        if self.disciplines[self.variables[variable].owner]
            .outputs
            .contains(&variable)
        {
            Some(variable)
        } else {
            self.source[variable]
        }
    }
    pub fn connect(&mut self, sd: &str, sv: &str, td: &str, tv: &str) -> Result<(), Error> {
        self.mutable()?;
        let source = self.id(sd, sv, true)?;
        let target = self.id(td, tv, false)?;
        require(
            self.variables[source].size == self.variables[target].size,
            "connection size mismatch",
        )?;
        require(self.source[target].is_none(), "input already connected")?;
        self.source[target] = Some(source);
        Ok(())
    }
    pub fn add_design_variable(&mut self, disc: &str, var: &str) -> Result<(), Error> {
        self.mutable()?;
        let id = self.id(disc, var, false)?;
        require(!self.designs.contains(&id), "duplicate design variable")?;
        self.designs.push(id);
        Ok(())
    }
    pub fn add_response(&mut self, disc: &str, var: &str) -> Result<(), Error> {
        self.mutable()?;
        let id = self.id(disc, var, true)?;
        require(!self.responses.contains(&id), "duplicate response")?;
        self.responses.push(id);
        Ok(())
    }
    pub fn setup(&mut self) -> Result<(), Error> {
        self.mutable()?;
        require(
            !self.designs.is_empty() && !self.responses.is_empty(),
            "register at least one design variable and response",
        )?;
        require(
            self.designs.iter().all(|&id| self.source[id].is_none()),
            "design variables must be free inputs",
        )?;
        let mut offset: usize = 0;
        for d in &self.disciplines {
            for &id in &d.outputs {
                self.variables[id].state_offset = Some(offset);
                offset = offset
                    .checked_add(self.variables[id].size)
                    .ok_or_else(|| Error("state size overflow".into()))?;
            }
        }
        self.states = offset;
        self.ready = true;
        Ok(())
    }
    pub fn set_partial_dense(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), Error> {
        require(
            rows.checked_mul(cols) == Some(data.len()),
            "partial data length mismatch",
        )?;
        let entries = (0..cols)
            .flat_map(|c| (0..rows).map(move |r| (r, c, data[r * cols + c])))
            .filter(|e| e.2 != 0.0)
            .collect();
        self.set_entries(disc, out, input, rows, cols, entries, false)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn set_partial_sparse(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: i32,
        cols: i32,
        ri: &[i32],
        ci: &[i32],
        values: &[f64],
    ) -> Result<(), Error> {
        require(rows > 0 && cols > 0, "partial dimensions must be positive")?;
        require(
            ri.len() == values.len() && ci.len() == values.len(),
            "triplet length mismatch",
        )?;
        require(
            ri.iter().all(|&r| r >= 0 && r < rows) && ci.iter().all(|&c| c >= 0 && c < cols),
            "partial index out of bounds",
        )?;
        let entries = (0..values.len())
            .map(|i| (ri[i] as usize, ci[i] as usize, values[i]))
            .collect();
        self.set_entries(
            disc,
            out,
            input,
            rows as usize,
            cols as usize,
            entries,
            false,
        )
    }
    pub fn set_residual_partial_dense(
        &mut self,
        disc: &str,
        out: &str,
        wrt: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), Error> {
        require(
            rows.checked_mul(cols) == Some(data.len()),
            "partial data length mismatch",
        )?;
        let entries = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c, data[r * cols + c])))
            .filter(|e| e.2 != 0.0)
            .collect();
        self.set_entries(disc, out, wrt, rows, cols, entries, true)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn set_residual_partial_sparse(
        &mut self,
        disc: &str,
        out: &str,
        wrt: &str,
        rows: i32,
        cols: i32,
        ri: &[i32],
        ci: &[i32],
        values: &[f64],
    ) -> Result<(), Error> {
        require(rows > 0 && cols > 0, "partial dimensions must be positive")?;
        require(
            ri.len() == values.len() && ci.len() == values.len(),
            "triplet length mismatch",
        )?;
        require(
            ri.iter().all(|&r| r >= 0 && r < rows) && ci.iter().all(|&c| c >= 0 && c < cols),
            "partial index out of bounds",
        )?;
        let entries = (0..values.len())
            .map(|i| (ri[i] as usize, ci[i] as usize, values[i]))
            .collect();
        self.set_entries(disc, out, wrt, rows as usize, cols as usize, entries, true)
    }
    #[allow(clippy::too_many_arguments)]
    fn set_entries(
        &mut self,
        disc: &str,
        out: &str,
        input: &str,
        rows: usize,
        cols: usize,
        mut entries: Vec<(usize, usize, f64)>,
        residual: bool,
    ) -> Result<(), Error> {
        let ov = self.id(disc, out, true)?;
        let owner = self.variables[ov].owner;
        require(self.disciplines[owner].implicit == residual, "use residual partial registration for implicit disciplines and output partial registration for explicit disciplines")?;
        let iv = if residual {
            self.id(disc, input, false)
                .or_else(|_| self.id(disc, input, true))?
        } else {
            self.id(disc, input, false)?
        };
        require(
            self.variables[ov].size == rows && self.variables[iv].size == cols,
            "partial shape mismatch",
        )?;
        require(
            entries.iter().all(|e| e.2.is_finite()),
            "derivatives must be finite",
        )?;
        entries.sort_unstable_by_key(|&(r, c, _)| (c, r));
        let mut unique: Vec<(usize, usize, f64)> = Vec::with_capacity(entries.len());
        for e in entries {
            if unique
                .last()
                .is_some_and(|last| (last.0, last.1) == (e.0, e.1))
            {
                unique.last_mut().unwrap().2 += e.2;
            } else {
                unique.push(e);
            }
        }
        require(
            unique.iter().all(|e| e.2.is_finite()),
            "partial sum overflow",
        )?;
        let owner = self.variables[ov].owner;
        let partial = Partial {
            output: ov,
            input: iv,
            entries: unique,
        };
        if let Some(&index) = self.disciplines[owner].partial_index.get(&(ov, iv)) {
            self.partials[owner][index] = partial;
        } else {
            let index = self.partials[owner].len();
            self.partials[owner].push(partial);
            self.disciplines[owner]
                .partial_index
                .insert((ov, iv), index);
        }
        self.revision += 1;
        self.discipline_revision[owner] = self.revision;
        Ok(())
    }
    pub fn selection(
        &self,
        responses: &[usize],
        designs: &[usize],
    ) -> Result<(Vec<usize>, Vec<usize>, usize, usize), Error> {
        require(self.ready, "call setup before assembly")?;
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
