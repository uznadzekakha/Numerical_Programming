# Finite-Difference Numerical Differentiation

A Python project implementing classic finite-difference methods for numerical differentiation, with support for 1D and 2D functions.

## Features

- **1D Methods**: Central, forward-2, backward-2 (all O(h²)), and Richardson extrapolation (O(h⁴))
- **2D Methods**: Central differences for partial derivatives and mixed partials
- **Geometric Objects**: Tangent lines and planes with normal vectors
- **Convergence Analysis**: Systematic h-sweeps with CSV exports and log-log plots

## Requirements

- Python 3.11+
- Dependencies listed in `requirements.txt`

## Installation

1. Clone or download this repository.

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
.
├── src/
│   ├── fd1d.py            # 1D finite-difference methods
│   ├── richardson.py      # Richardson extrapolation
│   ├── fd2d.py            # 2D partial derivatives
│   ├── geometry.py        # Tangent line/plane & normals
│   ├── functions.py       # Default test functions
│   ├── experiments.py     # Sweeps, CSVs, plots
│   └── main.py            # CLI entry point
├── results/               # CSV tables (generated)
├── figures/               # PNG plots (generated)
├── paper/
│   └── paper.md           # ~3-page writeup
├── tests/
│   └── test_stencils.py   # Convergence tests
├── README.md
└── requirements.txt
```

## Usage

### Running 1D Experiments

Default test function: `f(x) = e^(-x²)` at `x₀ = 0.7`

```bash
python -m src.main --mode 1d --func default_1d --x0 0.7 --levels 8
```

This will:
- Compute derivatives using all 1D methods (central, forward-2, backward-2, Richardson)
- Sweep over h values: `2⁻¹, 2⁻², ..., 2⁻⁸`
- Save results to `results/1d_errors.csv`
- Generate log-log plot: `figures/1d_convergence.png`

### Running 2D Experiments

Default test function: `g(x,y) = sin(x)·cos(y) + x·y²` at `(x₀, y₀) = (0.8, 1.1)`

```bash
python -m src.main --mode 2d --func default_2d --x0 0.8 --y0 1.1 --levels 8
```

This will:
- Compute partial derivatives (g_x, g_y, g_xy)
- Save results to `results/2d_errors.csv`
- Generate log-log plot: `figures/2d_convergence.png`

### Custom Evaluation Points

You can specify different evaluation points:

```bash
python -m src.main --mode 1d --func default_1d --x0 1.0 --levels 8
python -m src.main --mode 2d --func default_2d --x0 0.5 --y0 0.5 --levels 8
```

### Changing Number of Levels

Adjust the number of h levels (default: 8):

```bash
python -m src.main --mode 1d --func default_1d --x0 0.7 --levels 10
```

## Adding Custom Functions

To add your own test functions, edit `src/functions.py`:

1. Define your function and its exact derivative(s):
```python
def my_function(x: float) -> float:
    return x**3 + 2*x

def my_function_prime(x: float) -> float:
    return 3*x**2 + 2
```

2. Add to the registry:
```python
REGISTRY["my_1d"] = {"f": my_function, "fprime": my_function_prime}
```

3. Run with your function:
```bash
python -m src.main --mode 1d --func my_1d --x0 1.0
```

## Running Tests

To verify convergence orders and sanity checks:

```bash
pytest tests/test_stencils.py -v
```

## Output Files

### CSV Tables

- `results/1d_errors.csv`: Columns: `h`, `error_central`, `error_forward2`, `error_backward2`, `error_richardson`
- `results/2d_errors.csv`: Columns: `h`, `error_gx`, `error_gy`, `error_gxy`

### Plots

- `figures/1d_convergence.png`: Log-log plot showing convergence of all 1D methods
- `figures/2d_convergence.png`: Log-log plot showing convergence of 2D partials

## Expected Results

- **O(h²) methods** (central, forward-2, backward-2): Should show slope ≈ 2 on log-log plots
- **Richardson (O(h⁴))**: Should show slope ≈ 4 on log-log plots
- **Round-off effects**: For very small h (e.g., h < 10⁻⁶), errors may stop decreasing due to numerical cancellation

## Paper

See `paper/paper.md` for a detailed explanation of the methods, test functions, and results. The paper references specific code functions and discusses convergence behavior.

## License

This project is provided as-is for educational purposes.

