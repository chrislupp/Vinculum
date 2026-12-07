# Vinculum Overview

Vinculum is a Rust library that computes total derivatives of coupled
multidisciplinary design optimization (MDO) problems. An MDO problem joins
several analyses, called disciplines (for example aerodynamics and
structures), that pass data to one another. A gradient-based optimizer
needs the total derivative of each response, such as drag or mass, with
respect to each design variable, accounting for every path the data takes
through the coupled disciplines.

The user supplies each discipline's partial derivatives at a converged
operating point. Vinculum assembles them and returns the matrix of total
derivatives. It does not evaluate the disciplines themselves and contains no
discipline models, data, or optimizer. It is a numerical library with no
user interface, network access, or file input or output.

The library is a Cargo workspace of three crates, all written in Rust with
no native code:

- `vinculum`: the graph-enhanced solver, the main method of the library.
- `vinculum-ude`: an independent solver that treats the whole problem as one
  global linear system. It serves as a reference for checking and
  benchmarking the graph solver.
- `vinculum-core`: the model storage, sparse matrices, linear algebra, and
  seed coloring shared by both.

## Problem Formulation

Each discipline computes its outputs from the design variables and from the
outputs of other disciplines. At a converged operating point, every output
equals the value its discipline computes from the current values of its
inputs. Written as a residual, each discipline's output minus the value it
computes is zero.

Differentiating these residual equations with respect to the design
variables (the implicit function theorem) gives a linear system, the unified
derivative equations. Its matrix holds the derivatives of the residuals with
respect to the discipline outputs: the identity, minus each discipline's
partial derivatives with respect to the outputs it reads from other
disciplines. Its right-hand side holds the partial derivatives of the
disciplines with respect to the design variables. Solving the system gives
the derivatives of every discipline output with respect to the design
variables, and the total derivatives of the responses are read from the
rows that belong to the responses.

The system can be solved in two directions:

- **Forward mode** solves the system once for each design variable and
  yields one column of the total derivative matrix per solve. It is
  efficient when there are fewer design variables than responses.
- **Reverse (adjoint) mode** solves the transposed system once for each
  response and yields one row per solve. It is efficient when there are
  fewer responses than design variables, the usual case in design
  optimization.

One LU factorization of the matrix serves every solve in both directions,
since the factors of the transpose follow directly from the factors of the
matrix.

## Global Solver

The `vinculum-ude` crate solves the unified derivative equations as one
global system, with every discipline output as an unknown. It accepts a
general residual formulation, not only the explicit discipline form above,
and assembles the matrix directly in compressed sparse column storage. It
factors the matrix with a dense or sparse LU decomposition from the `faer`
linear algebra library. Each of its optimizations can be enabled
independently, so that their effects can be measured separately: sparse
rather than dense factorization, reuse of one factorization across all
solves, solving all right-hand sides in one batched call, seed coloring
(described below), and automatic choice of direction.

The global solver uses none of the problem's graph structure. Its cost is
governed by the size of the full system, which grows with the total number
of discipline outputs even when most disciplines are not coupled to one
another.

## Graph-Enhanced Solver

The `vinculum` crate exploits the structure of the problem. It represents
disciplines as the nodes of a directed graph, with an edge from each
discipline to every discipline that reads one of its outputs. A block of the
global matrix is nonzero only where such an edge exists, so the matrix has
the sparsity of the graph.

**Strongly connected components.** A strongly connected component (SCC) is
a largest group of disciplines in which each can reach every other through
the graph; these are the groups bound together by feedback. Vinculum finds
the SCCs with Kosaraju's algorithm, implemented iteratively with explicit
stacks rather than recursion, so that very deep chains of disciplines
cannot exhaust the call stack. The algorithm runs in time proportional to
the number of disciplines plus connections, and produces the components
already in topological order.

**Condensation.** Collapsing each SCC to a single node leaves a graph
without cycles. Ordering the unknowns by the components in that topological
order makes the global matrix block lower-triangular: each diagonal block
belongs to one component, and every off-diagonal block lies below the
diagonal. The determinant of the matrix is then the product of the
determinants of the diagonal blocks, so the global system is solvable
exactly when each component's local system is.

**Block substitution.** A block-triangular system is solved one block at a
time. In forward mode, components are visited in topological order. Each
component first gathers the derivatives already computed for the components
it reads from, multiplied by its partial derivatives with respect to them,
and adds its own partial derivatives with respect to the design variables.
A component that is a single discipline without feedback has an identity
diagonal block, so this step is just the chain rule and needs no linear
solve. A coupled component then solves its local system, whose matrix is the
identity minus the partial derivatives among its own members. Reverse mode
visits the components in the opposite order, solves the transposed local
systems, and distributes each component's adjoint values back to the
components it reads from, using the transposed partial derivatives.

The result is the same as the global solve, but the only linear systems
factored are those of the coupled components, each of the size of that
component alone. Factorization cost grows roughly with the cube of system
size, so replacing one factorization of the whole system with several of
its coupled components can save a great deal when most of the problem is
feed-forward. Each coupled component's local system is further permuted to
block-triangular form with the same strongly connected component search
applied to its matrix entries, so only the irreducible diagonal blocks are
factored. Each block is factored with a dense LU decomposition when it is
small, dense, or predicted to fill in heavily, and otherwise with a sparse
one. The fill prediction is a symbolic Cholesky factorization of the block's
symmetrized pattern under an approximate minimum degree ordering. Every
factorization also estimates its reciprocal one-norm condition number, and a
matrix whose estimate is below machine precision is rejected as singular.
Products with partial derivatives are applied a whole block of seed columns
at a time, with dense matrix multiplication for dense partials.

**Relevance filtering.** A query asks for the derivatives of particular
responses with respect to particular design variables. Only components that
can be reached from a requested design variable and that can reach a
requested response contribute to the answer. Vinculum finds these with one
search forward from the design variables and one backward from the
responses through the condensed graph, keeps the components found by both,
and skips all others in the sweep.

**Caching.** Each coupled component's factorization is cached and reused by
later queries in either direction. Every discipline carries two revision
numbers: one that changes whenever its partial derivatives are updated, and
one that changes only when their sparsity pattern does. A cached
factorization is rebuilt only when a member of its component has changed
values. Structural analyses (the block-triangular form, the fill prediction,
the sparse ordering, and the coloring) are rebuilt only when a pattern has
changed, so the repeated queries of an optimization loop, whose values
change but whose sparsity does not, pay for them once.

**Matrix-free disciplines.** A discipline outside any feedback loop may be
supplied as a function that multiplies a block of vectors by its Jacobian
(for forward mode) or by its transpose (for reverse mode), instead of as explicit partial
derivatives. This lets a discipline with its own efficient derivative code
take part without forming its Jacobian. Coupled components require explicit
partial derivatives, because their local systems must be factored.

## Seed Coloring

Without compression, forward mode needs one solve per design variable and
reverse mode one per response. Coloring reduces this count when the total
derivative matrix is sparse. In forward mode, two design variables can share
a single solve if no response depends on both: the combined solve returns
the sum of their two columns, and since the columns have no nonzero rows in
common, each entry can be assigned back to its own column. Reverse mode
applies the same reasoning to rows and responses.

Both solvers determine which responses can depend on which design variables
from the structure of the partial derivatives alone, by tracing every path
from each design variable through the dependency graph. The result is
conservative: it assumes that derivatives along different paths never
cancel, so it may mark an entry as nonzero but never misses one. A
discipline supplied as a matrix-free function is assumed to make every
output depend on every input. A greedy algorithm then assigns the design
variables (or responses) to groups, taking those with the most dependencies
first and placing each in the first group whose existing members share no
dependency with it. The automatic direction setting builds both colorings
and chooses the direction that needs fewer solves, preferring forward mode
on a tie. The graph and global solvers share this code, so that both use
the same number of solves on the same problem.

## Verification

The graph and global solvers are checked against each other and against
references computed independently of both, by closed-form solutions or with
a separate linear algebra library (`nalgebra`), on chains, coupled pairs,
rings, and graphs ten thousand disciplines deep. Each benchmark
configuration checks its derivatives before it is timed.

## Public Release

Distribution A: This work has been cleared for public release, distribution
unlimited, case number: AFRL-2026-XXXX. The views expressed are those of the
authors and do not reflect the official guidance or position of the United
States Government, the Department of Defense or of the United States Air Force.

This work was created completely outside the author's government employment.

Statement from DoD: The Appearance of external hyperlinks does not constitute
endorsement by the United States Department of Defense (DoD) of the linked
websites, of the information, products, or services contained therein. The DoD
does not exercise any editorial, security, or other control over the
information you may find at these locations.
