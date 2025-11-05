# Finite-Difference Methods for Numerical Differentiation

## Introduction

This project implements and compares several classic finite-difference methods for approximating derivatives of functions. We focus on one-dimensional (1D) and two-dimensional (2D) test cases, using well-known stencils and Richardson extrapolation to achieve higher-order accuracy.

The goal is to understand how step size `h` affects accuracy, and to observe the expected convergence rates (order 2 for standard methods, order 4 for Richardson extrapolation) in practice.

## Methods Implemented

### 1D First Derivatives

For a function `f(x)`, we approximate `f'(x)` at a point `x₀` using three O(h²) methods:

1. **Central Difference** (`central_diff_1d`): Uses the formula `[f(x+h) - f(x-h)] / (2h)`. This symmetric stencil provides good accuracy and is our workhorse method.

2. **Forward-2 Difference** (`forward2_diff_1d`): Uses `[-f(x+2h) + 4f(x+h) - 3f(x)] / (2h)`. This is useful when we cannot evaluate backward points.

3. **Backward-2 Difference** (`backward2_diff_1d`): Uses `[3f(x) - 4f(x-h) + f(x-2h)] / (2h)`. This is useful when we cannot evaluate forward points.

4. **Richardson Extrapolation** (`richardson_o4`): This function takes any O(h²) method (we use `central_diff_1d` as the base) and applies the formula `A = [4D(h/2) - D(h)] / 3`, where `D(h)` is the O(h²) estimate at step size `h`. This eliminates the leading error term, giving us O(h⁴) accuracy.

### 2D Partial Derivatives

For a function `g(x,y)`, we approximate partial derivatives using:

1. **Partial x** (`partial_x_central`): `[g(x+h, y) - g(x-h, y)] / (2h)`, giving `∂g/∂x`.

2. **Partial y** (`partial_y_central`): `[g(x, y+h) - g(x, y-h)] / (2h)`, giving `∂g/∂y`.

3. **Mixed Partial** (`mixed_xy_central`): Uses a 4-point stencil `[g(x+hx, y+hy) - g(x+hx, y-hy) - g(x-hx, y+hy) + g(x-hx, y-hy)] / (4hx·hy)` to compute `∂²g/∂x∂y`.

## Test Functions

We use two default test functions with known exact derivatives:

**1D Function**: `f(x) = e^(-x²)`
- Exact derivative: `f'(x) = -2x·e^(-x²)`
- This is a smooth, well-behaved function for testing.

**2D Function**: `g(x,y) = sin(x)·cos(y) + x·y²`
- Exact partials:
  - `g_x = cos(x)·cos(y) + y²`
  - `g_y = -sin(x)·sin(y) + 2xy`
  - `g_xy = -cos(x)·sin(y) + 2y`

These functions are defined in `functions.py` along with a registry system that allows easy swapping of test functions.

## Geometric Objects

We also compute tangent objects to visualize the derivative approximations:

1. **Tangent Line** (`tangent_line`): For `y = f(x)`, the tangent line at `x₀` is `y = f(x₀) + f'(x₀)·(x - x₀)`. We can use either the exact derivative or a finite-difference approximation.

2. **Tangent Plane and Normal** (`tangent_plane_and_normal`): For `z = g(x,y)`, the tangent plane at `(x₀, y₀)` is `z = g(x₀, y₀) + g_x·(x - x₀) + g_y·(y - y₀)`. The normal vector is `n = (-g_x, -g_y, 1)`, which we normalize.

## Experimental Setup

The `experiments.py` module performs systematic sweeps over step sizes. We use a geometric grid: `h ∈ {2⁻¹, 2⁻², ..., 2⁻⁸}` (8 levels by default). For each method and each `h`, we compute the absolute error compared to the exact derivative.

Results are saved to CSV files in the `results/` directory and visualized as log-log plots in the `figures/` directory. The log-log plots allow us to visually verify convergence rates: O(h²) methods should show a slope of approximately 2, while Richardson should show a slope of approximately 4.

## Results and Observations

When we run the experiments using `python -m src.main --mode 1d --func default_1d --x0 0.7 --levels 8`, we observe:

1. **Convergence Rates**: The central, forward-2, and backward-2 methods all show second-order convergence (error decreases roughly as h²). The log-log plot shows lines with slope ≈ 2.

2. **Richardson Extrapolation**: The `richardson_o4` method shows fourth-order convergence (error decreases roughly as h⁴). The log-log plot shows a steeper line with slope ≈ 4.

3. **Round-off Error**: For very small `h` (e.g., `h < 10⁻⁶`), we begin to see round-off error dominate. The error stops decreasing and may even increase slightly. This is because the finite-difference formula involves subtracting nearly equal numbers, leading to catastrophic cancellation.

4. **2D Results**: Running `python -m src.main --mode 2d --func default_2d --x0 0.8 --y0 1.1 --levels 8` shows similar second-order convergence for `g_x` and `g_y`, confirming that the 2D stencils work correctly.

## Code Structure

The project is organized as follows:

- `src/fd1d.py`: 1D finite-difference methods
- `src/richardson.py`: Richardson extrapolation
- `src/fd2d.py`: 2D partial derivatives
- `src/geometry.py`: Tangent line, plane, and normal computations
- `src/functions.py`: Default test functions and exact derivatives
- `src/experiments.py`: Sweep experiments, CSV/plot generation
- `src/main.py`: Command-line interface

All functions are typed and documented, making it easy to understand what each method does and how to use it.

## Conclusion

This project demonstrates that finite-difference methods are reliable tools for numerical differentiation, with predictable convergence rates that match theoretical expectations. Richardson extrapolation is a powerful technique for achieving higher accuracy without needing more function evaluations per step. However, care must be taken with step size selection: too large `h` gives large truncation error, while too small `h` leads to round-off error.

The code is designed to be extensible: the TA can easily swap in different test functions via the registry in `functions.py`, and all methods accept generic callables, so they work with any function.

