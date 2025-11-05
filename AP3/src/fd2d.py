"""
2D finite-difference methods for partial derivatives.
"""

from typing import Callable


def partial_x_central(g: Callable[[float, float], float], x: float, y: float, h: float) -> float:
    """
    Central difference approximation (O(h²)) for ∂g/∂x.
    
    Formula: [g(x+h, y) - g(x-h, y)] / (2h)
    
    Args:
        g: 2D function to differentiate
        x: x-coordinate
        y: y-coordinate
        h: Step size
        
    Returns:
        Approximation of ∂g/∂x at (x, y)
    """
    return (g(x + h, y) - g(x - h, y)) / (2.0 * h)


def partial_y_central(g: Callable[[float, float], float], x: float, y: float, h: float) -> float:
    """
    Central difference approximation (O(h²)) for ∂g/∂y.
    
    Formula: [g(x, y+h) - g(x, y-h)] / (2h)
    
    Args:
        g: 2D function to differentiate
        x: x-coordinate
        y: y-coordinate
        h: Step size
        
    Returns:
        Approximation of ∂g/∂y at (x, y)
    """
    return (g(x, y + h) - g(x, y - h)) / (2.0 * h)


def mixed_xy_central(g: Callable[[float, float], float], x: float, y: float, hx: float, hy: float) -> float:
    """
    Central difference approximation for mixed partial ∂²g/∂x∂y.
    
    Uses a 4-point stencil:
    [g(x+hx, y+hy) - g(x+hx, y-hy) - g(x-hx, y+hy) + g(x-hx, y-hy)] / (4hx*hy)
    
    Args:
        g: 2D function to differentiate
        x: x-coordinate
        y: y-coordinate
        hx: Step size in x direction
        hy: Step size in y direction
        
    Returns:
        Approximation of ∂²g/∂x∂y at (x, y)
    """
    return (g(x + hx, y + hy) - g(x + hx, y - hy) - g(x - hx, y + hy) + g(x - hx, y - hy)) / (4.0 * hx * hy)

