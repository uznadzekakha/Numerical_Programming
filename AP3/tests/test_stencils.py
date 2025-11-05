"""
Tests for finite-difference stencils: convergence order verification.
"""

import pytest
import numpy as np
from src.fd1d import central_diff_1d, forward2_diff_1d, backward2_diff_1d
from src.richardson import richardson_o4
from src.fd2d import partial_x_central, partial_y_central
from src.functions import f, fprime, g, gx, gy
from src.geometry import tangent_line, tangent_plane_and_normal


def test_central_1d_order():
    """Verify central difference converges with order ~2."""
    x0 = 0.7
    exact = fprime(x0)
    
    h1, h2 = 0.1, 0.05
    err1 = abs(central_diff_1d(f, x0, h1) - exact)
    err2 = abs(central_diff_1d(f, x0, h2) - exact)
    
    # Order should be approximately 2: err2/err1 ≈ (h2/h1)² = (0.5)² = 0.25
    ratio = err2 / err1
    expected_ratio = (h2 / h1) ** 2
    
    # Allow some tolerance (order should be close to 2)
    assert abs(ratio - expected_ratio) < 0.1 * expected_ratio, \
        f"Central diff order check failed: ratio={ratio:.6f}, expected≈{expected_ratio:.6f}"


def test_forward2_1d_order():
    """Verify forward-2 difference converges with order ~2."""
    x0 = 0.7
    exact = fprime(x0)
    
    h1, h2 = 0.1, 0.05
    err1 = abs(forward2_diff_1d(f, x0, h1) - exact)
    err2 = abs(forward2_diff_1d(f, x0, h2) - exact)
    
    ratio = err2 / err1
    expected_ratio = (h2 / h1) ** 2
    
    assert abs(ratio - expected_ratio) < 0.15 * expected_ratio, \
        f"Forward-2 diff order check failed: ratio={ratio:.6f}, expected≈{expected_ratio:.6f}"


def test_backward2_1d_order():
    """Verify backward-2 difference converges with order ~2."""
    x0 = 0.7
    exact = fprime(x0)
    
    h1, h2 = 0.1, 0.05
    err1 = abs(backward2_diff_1d(f, x0, h1) - exact)
    err2 = abs(backward2_diff_1d(f, x0, h2) - exact)
    
    ratio = err2 / err1
    expected_ratio = (h2 / h1) ** 2
    
    assert abs(ratio - expected_ratio) < 0.15 * expected_ratio, \
        f"Backward-2 diff order check failed: ratio={ratio:.6f}, expected≈{expected_ratio:.6f}"


def test_richardson_order():
    """Verify Richardson extrapolation converges with order ~4."""
    x0 = 0.7
    exact = fprime(x0)
    
    h1, h2 = 0.1, 0.05
    err1 = abs(richardson_o4(central_diff_1d, f, x0, h1) - exact)
    err2 = abs(richardson_o4(central_diff_1d, f, x0, h2) - exact)
    
    # Order should be approximately 4: err2/err1 ≈ (h2/h1)⁴ = (0.5)⁴ = 0.0625
    ratio = err2 / err1
    expected_ratio = (h2 / h1) ** 4
    
    # Allow tolerance for order 4
    assert abs(ratio - expected_ratio) < 0.2 * expected_ratio, \
        f"Richardson order check failed: ratio={ratio:.6f}, expected≈{expected_ratio:.6f}"


def test_partial_x_order():
    """Verify 2D partial x converges with order ~2."""
    x0, y0 = 0.8, 1.1
    exact = gx(x0, y0)
    
    h1, h2 = 0.1, 0.05
    err1 = abs(partial_x_central(g, x0, y0, h1) - exact)
    err2 = abs(partial_x_central(g, x0, y0, h2) - exact)
    
    ratio = err2 / err1
    expected_ratio = (h2 / h1) ** 2
    
    assert abs(ratio - expected_ratio) < 0.15 * expected_ratio, \
        f"Partial x order check failed: ratio={ratio:.6f}, expected≈{expected_ratio:.6f}"


def test_partial_y_order():
    """Verify 2D partial y converges with order ~2."""
    x0, y0 = 0.8, 1.1
    exact = gy(x0, y0)
    
    h1, h2 = 0.1, 0.05
    err1 = abs(partial_y_central(g, x0, y0, h1) - exact)
    err2 = abs(partial_y_central(g, x0, y0, h2) - exact)
    
    ratio = err2 / err1
    expected_ratio = (h2 / h1) ** 2
    
    assert abs(ratio - expected_ratio) < 0.15 * expected_ratio, \
        f"Partial y order check failed: ratio={ratio:.6f}, expected≈{expected_ratio:.6f}"


def test_tangent_line():
    """Sanity check: tangent line passes through point of tangency."""
    x0 = 0.7
    dfx = fprime(x0)
    _, tangent_func = tangent_line(f, dfx, x0)
    
    # Tangent line at x0 should equal f(x0)
    assert abs(tangent_func(x0) - f(x0)) < 1e-10, \
        "Tangent line should pass through point of tangency"


def test_tangent_plane():
    """Sanity check: tangent plane passes through point of tangency."""
    x0, y0 = 0.8, 1.1
    gx_val = gx(x0, y0)
    gy_val = gy(x0, y0)
    (a, b, c), _ = tangent_plane_and_normal(g, gx_val, gy_val, x0, y0)
    
    # Plane at (x0, y0) should equal g(x0, y0)
    z_plane = a + b * x0 + c * y0
    z_func = g(x0, y0)
    
    assert abs(z_plane - z_func) < 1e-10, \
        "Tangent plane should pass through point of tangency"


def test_normal_normalized():
    """Verify normal vector is normalized."""
    x0, y0 = 0.8, 1.1
    gx_val = gx(x0, y0)
    gy_val = gy(x0, y0)
    _, normal = tangent_plane_and_normal(g, gx_val, gy_val, x0, y0)
    
    norm = np.linalg.norm(normal)
    assert abs(norm - 1.0) < 1e-10, \
        f"Normal vector should be normalized, got norm={norm}"

