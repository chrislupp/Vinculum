# Vinculum

[![Build and Tests](https://github.com/chrislupp/Vinculum/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/chrislupp/Vinculum/actions/workflows/build.yml)
[![codecov](https://codecov.io/gh/chrislupp/Vinculum/branch/main/graph/badge.svg)](https://codecov.io/gh/chrislupp/Vinculum)

A C++ library for determining efficient total derivatives of general, tightly coupled MDO systems.

## Overview

Vinculum computes total derivatives across multidisciplinary systems using coupled adjoint and forward mode solvers. It automatically constructs a directed graph from discipline I/O connections, detects strongly connected components (coupled groups) via Tarjan's algorithm, and prunes irrelevant disciplines with bidirectional BFS relevance filtering.

Key features:
- **Adjoint (reverse) mode** — backward sweep with chain rule for feed-forward groups and SparseLU for coupled groups
- **Forward mode** — forward sweep with Jacobian-vector products
- **Black-box solver callbacks** — custom linear solves for disciplines with proprietary internals
- **Dual partial derivative API** — Eigen sparse matrices or raw triplet data

## Quick Start

```bash
# Configure and build
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run tests
ctest --test-dir build
```

### Minimal Example

```cpp
#include "vinculum/system.h"

int main() {
    using namespace vinculum;

    // Two-discipline feed-forward chain: x -> y -> f
    System sys;
    sys.add_discipline("D1", {{"x", 2}}, {{"y", 3}});
    sys.add_discipline("D2", {{"y", 3}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");
    sys.setup();

    // Set partial derivatives
    DenseMat dy_dx(3, 2);
    dy_dx << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
    sys.set_partial("D1", "y", "x", dy_dx.sparseView());

    DenseMat df_dy(1, 3);
    df_dy << 1.0, 0.5, 0.25;
    sys.set_partial("D2", "f", "y", df_dy.sparseView());

    // Compute total derivative df/dx
    auto result = sys.compute_totals("D2", "f", "D1", "x");
}
```

## Requirements

- CMake 3.20+
- C++20 compatible compiler (e.g., GCC 12+, Clang 16+)
- Eigen3 3.4+
- GTest (for unit tests)

## Building

```bash
# Configure
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build build

# Run tests
ctest --test-dir build
```

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_TESTS` | `ON` | Enable/disable test building |
| `BUILD_EXAMPLES` | `ON` | Enable/disable example programs |
| `VINCULUM_NATIVE_ARCH` | `ON` | Enable native architecture optimizations |

## References

The graph-based algorithmic architecture used in Vinculum (Tarjan's SCC detection, DAG condensation, topological ordering, and implicit function theorem solves for coupled groups) follows the approach described by:

> Gallard, F., Vanaret, C., Guenot, D., Gachelin, V., Lafage, R., Pauwels, B., Barjhoux, P.-J., and Gazaix, A., "GEMS: A Python Library for Automation of Multidisciplinary Design Optimization Process Generation," *2018 AIAA/ASCE/AHS/ASC Structures, Structural Dynamics, and Materials Conference*, AIAA 2018-0657, 2018. doi: [10.2514/6.2018-0657](https://doi.org/10.2514/6.2018-0657)
