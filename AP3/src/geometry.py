"""
Geometric objects: tangent lines, tangent planes, and normals.
"""

from typing import Callable, Tuple
import numpy as np


def tangent_line(f: Callable[[float], float],
                 dfx: float, x0: float) -> Tuple[float, Callable[[float], float]]:
    """
    Construct the tangent line to y = f(x) at x = x0.
    
    The tangent line has equation: y = f(x0) + f'(x0) * (x - x0)
    
    Args:
        f: 1D function
        dfx: Derivative value f'(x0) (can be exact or FD approximation)
        x0: Point of tangency
        
    Returns:
        Tuple of (y-intercept, callable tangent_line(x))
        The callable returns the y-value of the tangent line at any x.
    """
    y0 = f(x0)
    slope = dfx
    
    def tangent_func(x: float) -> float:
        return y0 + slope * (x - x0)
    
    return y0 - slope * x0, tangent_func


def tangent_plane_and_normal(g: Callable[[float, float], float],
                             gx: float, gy: float,
                             x0: float, y0: float) -> Tuple[Tuple[float, float, float], np.ndarray]:
    """
    Construct the tangent plane to z = g(x,y) at (x0, y0) and compute the normal vector.
    
    The tangent plane has equation:
    z = g(x0, y0) + g_x(x0, y0) * (x - x0) + g_y(x0, y0) * (y - y0)
    
    The normal vector is: n = (-g_x, -g_y, 1), normalized.
    
    Args:
        g: 2D function
        gx: Partial derivative ∂g/∂x at (x0, y0) (exact or FD)
        gy: Partial derivative ∂g/∂y at (x0, y0) (exact or FD)
        x0: x-coordinate of point of tangency
        y0: y-coordinate of point of tangency
        
    Returns:
        Tuple of:
        - (a, b, c) where z = a + b*x + c*y is the plane equation
        - Normal vector as numpy array (normalized)
    """
    z0 = g(x0, y0)
    
    # Plane coefficients: z = z0 + gx*(x - x0) + gy*(y - y0)
    # Expanded: z = (z0 - gx*x0 - gy*y0) + gx*x + gy*y
    a = z0 - gx * x0 - gy * y0
    b = gx
    c = gy
    
    # Normal vector: n = (-g_x, -g_y, 1)
    normal = np.array([-gx, -gy, 1.0])
    normal_normalized = normal / np.linalg.norm(normal)
    
    return (a, b, c), normal_normalized

