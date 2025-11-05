"""
Default test functions and their exact derivatives for finite-difference testing.
"""

import math
from typing import Callable, Dict, Any


# ---- 1D default ----

def f(x: float) -> float:
    """Default 1D test function: f(x) = e^(-x²)"""
    return math.exp(-x * x)


def fprime(x: float) -> float:
    """Exact derivative of f: f'(x) = -2x * e^(-x²)"""
    return -2.0 * x * math.exp(-x * x)


# ---- 2D default ----

def g(x: float, y: float) -> float:
    """Default 2D test function: g(x,y) = sin(x)*cos(y) + x*y²"""
    return math.sin(x) * math.cos(y) + x * (y ** 2)


def gx(x: float, y: float) -> float:
    """Exact partial derivative with respect to x: g_x = cos(x)*cos(y) + y²"""
    return math.cos(x) * math.cos(y) + y * y


def gy(x: float, y: float) -> float:
    """Exact partial derivative with respect to y: g_y = -sin(x)*sin(y) + 2xy"""
    return -math.sin(x) * math.sin(y) + 2.0 * x * y


def gxy(x: float, y: float) -> float:
    """Exact mixed partial derivative: g_xy = -cos(x)*sin(y) + 2y"""
    return -math.cos(x) * math.sin(y) + 2.0 * y


# Registry for function swapping
REGISTRY: Dict[str, Dict[str, Any]] = {
    "default_1d": {"f": f, "fprime": fprime},
    "default_2d": {"g": g, "gx": gx, "gy": gy, "gxy": gxy},
}

