//! Iterative strongly connected components on compressed adjacency lists.

/// Strongly connected components of a directed graph in compressed form:
/// node `u` has edges to `targets[offsets[u]..offsets[u + 1]]`.
///
/// Returns `(component, count)`. Components are numbered in reverse
/// topological order: an edge `u → v` between different components implies
/// `component[u] > component[v]`. The search is iterative, so deep graphs do
/// not consume the call stack.
pub fn strongly_connected(offsets: &[usize], targets: &[usize]) -> (Vec<usize>, usize) {
    const UNVISITED: usize = usize::MAX;
    let n = offsets.len().saturating_sub(1);
    let mut index = vec![UNVISITED; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut component = vec![UNVISITED; n];
    let mut stack = Vec::new();
    let mut calls: Vec<(usize, usize)> = Vec::new();
    let mut counter = 0;
    let mut count = 0;
    for root in 0..n {
        if index[root] != UNVISITED {
            continue;
        }
        index[root] = counter;
        low[root] = counter;
        counter += 1;
        stack.push(root);
        on_stack[root] = true;
        calls.push((root, offsets[root]));
        while let Some(&mut (v, ref mut next)) = calls.last_mut() {
            if *next < offsets[v + 1] {
                let w = targets[*next];
                *next += 1;
                if index[w] == UNVISITED {
                    index[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    calls.push((w, offsets[w]));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                calls.pop();
                if let Some(&(u, _)) = calls.last() {
                    low[u] = low[u].min(low[v]);
                }
                if low[v] == index[v] {
                    loop {
                        let w = stack.pop().expect("Tarjan stack holds the root");
                        on_stack[w] = false;
                        component[w] = count;
                        if w == v {
                            break;
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    (component, count)
}

/// Build compressed adjacency from `(source, target)` edges on `n` nodes.
pub fn compress(
    n: usize,
    edges: impl Iterator<Item = (usize, usize)> + Clone,
) -> (Vec<usize>, Vec<usize>) {
    let mut offsets = vec![0usize; n + 1];
    for (u, _) in edges.clone() {
        offsets[u + 1] += 1;
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut fill = offsets.clone();
    let mut targets = vec![0usize; offsets[n]];
    for (u, v) in edges {
        targets[fill[u]] = v;
        fill[u] += 1;
    }
    (offsets, targets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_are_reverse_topological() {
        // 0 -> 1 <-> 2 -> 3, plus isolated 4 and a self loop on 3.
        let edges = [(0, 1), (1, 2), (2, 1), (2, 3), (3, 3)];
        let (o, t) = compress(5, edges.iter().copied());
        let (c, count) = strongly_connected(&o, &t);
        assert_eq!(count, 4);
        assert_eq!(c[1], c[2]);
        for &(u, v) in &edges {
            if c[u] != c[v] {
                assert!(c[u] > c[v]);
            }
        }
    }

    #[test]
    fn long_chains_do_not_recurse() {
        let n = 200_000;
        let (o, t) = compress(n, (1..n).map(|i| (i - 1, i)));
        let (_, count) = strongly_connected(&o, &t);
        assert_eq!(count, n);
    }
}
