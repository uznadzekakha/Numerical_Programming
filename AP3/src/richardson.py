"""
Richardson extrapolation for O(h⁴) accuracy from O(h²) estimates.
"""

from typing import Callable


def richardson_o4(D: Callable, f: Callable[[float], float], x: float, h: float) -> float:
    """
    Richardson extrapolation to O(h⁴) from an O(h²) method D.
    
    Given an O(h²) estimate D(h), computes the extrapolated value:
    A = [4*D(h/2) - D(h)] / 3
    
    This eliminates the leading error term, giving O(h⁴) accuracy.
    
    Args:
        D: An O(h²) finite-difference function taking (f, x, h) -> float
        f: Function to differentiate
        x: Evaluation point
        h: Step size
        
    Returns:
        O(h⁴) approximation of f'(x)
    """
    D_h = D(f, x, h)
    D_h2 = D(f, x, h / 2.0)
    return (4.0 * D_h2 - D_h) / 3.0

