//! Shared conservative sparsity inference and derivative seed coloring.
use crate::{scc, Matrix, Model};

/// Derivative propagation direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Forward (tangent) mode: one solve per design seed group.
    Forward,
    /// Reverse (adjoint) mode: one solve per response seed group.
    Reverse,
    /// Choose the direction with fewer seed groups.
    Auto,
}

/// Seed compression strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Coloring {
    /// One seed per scalar design variable (forward) or response (reverse).
    #[default]
    None,
    /// Greedy largest-support-first coloring of structurally orthogonal
    /// seeds.
    Greedy,
}

/// Dense bitset sparsity pattern of a total Jacobian (`rows × cols`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pattern {
    rows: usize,
    cols: usize,
    words: usize,
    bits: Vec<u64>,
}

impl Pattern {
    /// Empty pattern.
    pub fn new(rows: usize, cols: usize) -> Self {
        let words = cols.div_ceil(64);
        Self {
            rows,
            cols,
            words,
            bits: vec![0; rows * words],
        }
    }
    /// Number of rows (responses).
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Number of columns (designs).
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Whether `(r, c)` is structurally nonzero.
    pub fn get(&self, r: usize, c: usize) -> bool {
        self.bits[r * self.words + c / 64] >> (c % 64) & 1 == 1
    }
    /// Mark `(r, c)` as structurally nonzero.
    pub fn set(&mut self, r: usize, c: usize) {
        self.bits[r * self.words + c / 64] |= 1 << (c % 64);
    }
    /// Number of structural nonzeros.
    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
    fn row_words(&self, r: usize) -> &[u64] {
        &self.bits[r * self.words..(r + 1) * self.words]
    }
}

/// Seed groups and their direction for one query.
#[derive(Debug, Clone)]
pub struct SeedPlan {
    /// Resolved direction (never `Auto`).
    pub direction: Direction,
    /// Seeds sharing each solve.
    pub groups: Vec<Vec<usize>>,
    /// Group index of each seed.
    pub colors: Vec<usize>,
}

impl SeedPlan {
    /// Build seed groups, optionally compressed by a structural pattern.
    pub fn new(pattern: Option<&Pattern>, nf: usize, nx: usize, direction: Direction) -> Self {
        let make = |direction| match pattern {
            Some(pattern) => groups(pattern, direction),
            None => (0..if direction == Direction::Forward {
                nx
            } else {
                nf
            })
                .map(|i| vec![i])
                .collect(),
        };
        let (direction, groups) = if direction == Direction::Auto {
            let forward = make(Direction::Forward);
            if forward.len() <= 1 {
                (Direction::Forward, forward)
            } else {
                let reverse = make(Direction::Reverse);
                if forward.len() <= reverse.len() {
                    (Direction::Forward, forward)
                } else {
                    (Direction::Reverse, reverse)
                }
            }
        } else {
            (direction, make(direction))
        };
        let mut colors = vec![
            0;
            if direction == Direction::Forward {
                nx
            } else {
                nf
            }
        ];
        for (color, group) in groups.iter().enumerate() {
            for &seed in group {
                colors[seed] = color;
            }
        }
        Self {
            direction,
            groups,
            colors,
        }
    }
}

/// Upper bound on propagation bitset memory, in 64-bit words. Seeds are
/// processed in chunks so that `components × chunk_words` stays below it.
const BITSET_BUDGET_WORDS: usize = 1 << 23;

/// Reachability of response rows from seed columns through a directed state
/// dependency graph, OR-ed into `pattern`.
///
/// The graph is condensed into strongly connected components once; seed
/// bitsets then propagate along the condensation in topological order,
/// 64 seeds per machine word. Cost is O((states + edges) · seeds / 64)
/// rather than one graph search per seed.
fn reachability(
    states: usize,
    edges: impl Iterator<Item = (usize, usize)> + Clone,
    starts: &[Vec<usize>],
    responses: &[Vec<usize>],
    mut pattern: Pattern,
) -> Pattern {
    let (offsets, targets) = scc::compress(states, edges);
    let (component, count) = scc::strongly_connected(&offsets, &targets);
    // Members grouped by component, for a single pass per component.
    let (comp_offsets, members) = scc::compress(count, (0..states).map(|s| (component[s], s)));
    let total_words = pattern.words;
    let chunk = (BITSET_BUDGET_WORDS / count.max(1)).clamp(1, total_words.max(1));
    let mut bits = Vec::new();
    for first_word in (0..total_words).step_by(chunk) {
        let words = chunk.min(total_words - first_word);
        bits.clear();
        bits.resize(count * words, 0u64);
        for (seed, roots) in starts.iter().enumerate() {
            let word = seed / 64;
            if word < first_word || word >= first_word + words {
                continue;
            }
            let bit = 1u64 << (seed % 64);
            for &root in roots {
                bits[component[root] * words + word - first_word] |= bit;
            }
        }
        // Higher component numbers precede lower ones topologically.
        for comp in (0..count).rev() {
            let source = comp * words;
            if bits[source..source + words].iter().all(|&w| w == 0) {
                continue;
            }
            for &state in &members[comp_offsets[comp]..comp_offsets[comp + 1]] {
                for &target in &targets[offsets[state]..offsets[state + 1]] {
                    let tc = component[target];
                    if tc != comp {
                        for w in 0..words {
                            let value = bits[source + w];
                            bits[tc * words + w] |= value;
                        }
                    }
                }
            }
        }
        for (row, states) in responses.iter().enumerate() {
            let out = row * pattern.words + first_word;
            for &state in states {
                let source = component[state] * words;
                for w in 0..words {
                    pattern.bits[out + w] |= bits[source + w];
                }
            }
        }
    }
    pattern
}

/// General residual dependency inference; explicit structural zeros count.
pub fn residual_pattern(a: &Matrix, b: &Matrix, c: &Matrix, d: &Matrix) -> Pattern {
    let mut edges = Vec::with_capacity(a.stored_entries());
    a.for_each(|r, c, _| edges.push((c, r)));
    let mut starts = vec![Vec::new(); b.ncols()];
    b.for_each(|r, c, _| starts[c].push(r));
    let mut responses = vec![Vec::new(); c.nrows()];
    c.for_each(|r, c, _| responses[r].push(c));
    let mut pattern = Pattern::new(c.nrows(), b.ncols());
    d.for_each(|r, c, _| pattern.set(r, c));
    reachability(
        a.nrows(),
        edges.iter().copied(),
        &starts,
        &responses,
        pattern,
    )
}

/// Infer graph total sparsity from indexed partials without assembling a
/// global residual matrix. Opaque callback disciplines conservatively connect
/// every input component to every output component.
pub fn model_pattern(
    model: &Model,
    response_ids: &[usize],
    response_offsets: &[usize],
    design_offsets: &[usize],
    nf: usize,
    nx: usize,
    opaque_discs: &[usize],
) -> Pattern {
    let variables = model.variables();
    let mut edges = Vec::new();
    let mut starts = vec![Vec::new(); nx];
    let mut add = |output: usize, input: usize, r: usize, c: usize| {
        let row = variables[output].state_offset.unwrap() + r;
        if let Some(source) = model.source(input) {
            edges.push((variables[source].state_offset.unwrap() + c, row));
        } else if design_offsets[input] != usize::MAX {
            starts[design_offsets[input] + c].push(row);
        }
    };
    for (d, _) in model.disciplines().iter().enumerate() {
        if opaque_discs.binary_search(&d).is_ok() {
            continue;
        }
        for partial in model.partials(d) {
            partial
                .matrix()
                .for_each(|r, c, _| add(partial.output(), partial.input(), r, c));
        }
    }
    for &disc in opaque_discs {
        let discipline = &model.disciplines()[disc];
        for &out in discipline.outputs() {
            for &input in discipline.inputs() {
                for r in 0..variables[out].size {
                    for c in 0..variables[input].size {
                        add(out, input, r, c);
                    }
                }
            }
        }
    }
    let mut responses = vec![Vec::new(); nf];
    for &id in response_ids {
        for r in 0..variables[id].size {
            responses[response_offsets[id] + r].push(variables[id].state_offset.unwrap() + r);
        }
    }
    reachability(
        model.states(),
        edges.iter().copied(),
        &starts,
        &responses,
        Pattern::new(nf, nx),
    )
}

/// Largest-support-first greedy coloring, shared by graph and UDE methods.
pub fn groups(pattern: &Pattern, direction: Direction) -> Vec<Vec<usize>> {
    let (rows, cols) = (pattern.rows, pattern.cols);
    let (count, width) = if direction == Direction::Forward {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let words = width.div_ceil(64);
    let masks: Vec<Vec<u64>> = if direction == Direction::Forward {
        let mut masks = vec![vec![0u64; words]; count];
        for r in 0..rows {
            for (w, &word) in pattern.row_words(r).iter().enumerate() {
                let mut word = word;
                while word != 0 {
                    let c = w * 64 + word.trailing_zeros() as usize;
                    masks[c][r / 64] |= 1u64 << (r % 64);
                    word &= word - 1;
                }
            }
        }
        masks
    } else {
        (0..rows).map(|r| pattern.row_words(r).to_vec()).collect()
    };
    let mut order: Vec<_> = (0..count).collect();
    order.sort_by_key(|&i| {
        (
            std::cmp::Reverse(masks[i].iter().map(|w| w.count_ones()).sum::<u32>()),
            i,
        )
    });
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut occupied: Vec<Vec<u64>> = Vec::new();
    for seed in order {
        let color = occupied
            .iter()
            .position(|used| used.iter().zip(&masks[seed]).all(|(a, b)| a & b == 0))
            .unwrap_or(groups.len());
        if color == groups.len() {
            groups.push(Vec::new());
            occupied.push(vec![0; words]);
        }
        groups[color].push(seed);
        for (used, mask) in occupied[color].iter_mut().zip(&masks[seed]) {
            *used |= mask;
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force reference: one depth-first search per seed.
    fn reference(
        states: usize,
        edges: &[(usize, usize)],
        starts: &[Vec<usize>],
        responses: &[Vec<usize>],
    ) -> Vec<Vec<bool>> {
        let mut adjacency = vec![Vec::new(); states];
        for &(u, v) in edges {
            adjacency[u].push(v);
        }
        let mut result = vec![vec![false; starts.len()]; responses.len()];
        for (j, roots) in starts.iter().enumerate() {
            let mut seen = vec![false; states];
            let mut stack = roots.clone();
            while let Some(u) = stack.pop() {
                if !std::mem::replace(&mut seen[u], true) {
                    stack.extend(&adjacency[u]);
                }
            }
            for (i, rs) in responses.iter().enumerate() {
                result[i][j] = rs.iter().any(|&s| seen[s]);
            }
        }
        result
    }

    #[test]
    fn bitset_condensation_matches_per_seed_search() {
        let states = 300;
        let mut seed = 12345u64;
        let mut next = |m: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize % m
        };
        let edges: Vec<_> = (0..700).map(|_| (next(states), next(states))).collect();
        let starts: Vec<Vec<usize>> = (0..130)
            .map(|_| (0..2).map(|_| next(states)).collect())
            .collect();
        let responses: Vec<Vec<usize>> = (0..70)
            .map(|_| (0..3).map(|_| next(states)).collect())
            .collect();
        let fast = reachability(
            states,
            edges.iter().copied(),
            &starts,
            &responses,
            Pattern::new(70, 130),
        );
        let slow = reference(states, &edges, &starts, &responses);
        for (i, row) in slow.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert_eq!(fast.get(i, j), v, "{i} {j}");
            }
        }
    }

    #[test]
    fn coloring_groups_are_structurally_orthogonal() {
        let mut pattern = Pattern::new(5, 70);
        for c in 0..70 {
            pattern.set(c % 5, c);
            pattern.set((c + 1) % 5, c);
        }
        for direction in [Direction::Forward, Direction::Reverse] {
            let groups = groups(&pattern, direction);
            for group in &groups {
                for (a, &x) in group.iter().enumerate() {
                    for &y in &group[a + 1..] {
                        let overlap = if direction == Direction::Forward {
                            (0..5).any(|r| pattern.get(r, x) && pattern.get(r, y))
                        } else {
                            (0..70).any(|c| pattern.get(x, c) && pattern.get(y, c))
                        };
                        assert!(!overlap);
                    }
                }
            }
        }
    }
}
