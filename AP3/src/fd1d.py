"""
1D finite-difference methods for first derivatives.
"""

from typing import Callable


def central_diff_1d(f: Callable[[float], float], x: float, h: float) -> float:
    """
    Central difference approximation (O(h²)) for f'(x).
    
    Formula: [f(x+h) - f(x-h)] / (2h)
    
    Args:
        f: Function to differentiate
        x: Evaluation point
        h: Step size
        
    Returns:
        Approximation of f'(x)
    """
    return (f(x + h) - f(x - h)) / (2.0 * h)


def forward2_diff_1d(f: Callable[[float], float], x: float, h: float) -> float:
    """
    Forward difference approximation (O(h²)) for f'(x).
    
    Formula: [-f(x+2h) + 4f(x+h) - 3f(x)] / (2h)
    
    Args:
        f: Function to differentiate
        x: Evaluation point
        h: Step size
        
    Returns:
        Approximation of f'(x)
    """
    return (-f(x + 2.0 * h) + 4.0 * f(x + h) - 3.0 * f(x)) / (2.0 * h)


def backward2_diff_1d(f: Callable[[float], float], x: float, h: float) -> float:
    """
    Backward difference approximation (O(h²)) for f'(x).
    
    Formula: [3f(x) - 4f(x-h) + f(x-2h)] / (2h)
    
    Args:
        f: Function to differentiate
        x: Evaluation point
        h: Step size
        
    Returns:
        Approximation of f'(x)
    """
    return (3.0 * f(x) - 4.0 * f(x - h) + f(x - 2.0 * h)) / (2.0 * h)

