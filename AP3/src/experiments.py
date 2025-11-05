"""
Experiments: h-sweeps, error computation, CSV/plot generation.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Dict, List, Tuple
import csv
from pathlib import Path

from src.fd1d import central_diff_1d, forward2_diff_1d, backward2_diff_1d
from src.richardson import richardson_o4
from src.fd2d import partial_x_central, partial_y_central, mixed_xy_central


def run_1d_experiment(f: Callable[[float], float],
                     fprime: Callable[[float], float],
                     x0: float,
                     levels: int = 8,
                     base: float = 2.0) -> Dict[str, np.ndarray]:
    """
    Run 1D finite-difference experiments with geometric h-sweep.
    
    Args:
        f: Test function
        fprime: Exact derivative
        x0: Evaluation point
        levels: Number of h levels (h = base^(-1), base^(-2), ..., base^(-levels))
        base: Base for geometric grid (default 2.0)
        
    Returns:
        Dictionary with keys: 'h', 'errors_central', 'errors_forward2', 
        'errors_backward2', 'errors_richardson'
    """
    h_values = np.array([base ** (-i) for i in range(1, levels + 1)])
    exact = fprime(x0)
    
    errors_central = []
    errors_forward2 = []
    errors_backward2 = []
    errors_richardson = []
    
    for h in h_values:
        # Central
        approx_central = central_diff_1d(f, x0, h)
        errors_central.append(abs(approx_central - exact))
        
        # Forward 2nd order
        approx_forward2 = forward2_diff_1d(f, x0, h)
        errors_forward2.append(abs(approx_forward2 - exact))
        
        # Backward 2nd order
        approx_backward2 = backward2_diff_1d(f, x0, h)
        errors_backward2.append(abs(approx_backward2 - exact))
        
        # Richardson (using central as base)
        approx_richardson = richardson_o4(central_diff_1d, f, x0, h)
        errors_richardson.append(abs(approx_richardson - exact))
    
    return {
        'h': h_values,
        'errors_central': np.array(errors_central),
        'errors_forward2': np.array(errors_forward2),
        'errors_backward2': np.array(errors_backward2),
        'errors_richardson': np.array(errors_richardson),
    }


def run_2d_experiment(g: Callable[[float, float], float],
                     gx: Callable[[float, float], float],
                     gy: Callable[[float, float], float],
                     gxy: Callable[[float, float], float],
                     x0: float,
                     y0: float,
                     levels: int = 8,
                     base: float = 2.0) -> Dict[str, np.ndarray]:
    """
    Run 2D finite-difference experiments with geometric h-sweep.
    
    Args:
        g: Test function
        gx: Exact ∂g/∂x
        gy: Exact ∂g/∂y
        gxy: Exact ∂²g/∂x∂y
        x0, y0: Evaluation point
        levels: Number of h levels
        base: Base for geometric grid
        
    Returns:
        Dictionary with keys: 'h', 'errors_gx', 'errors_gy', 'errors_gxy'
    """
    h_values = np.array([base ** (-i) for i in range(1, levels + 1)])
    exact_gx = gx(x0, y0)
    exact_gy = gy(x0, y0)
    exact_gxy = gxy(x0, y0)
    
    errors_gx = []
    errors_gy = []
    errors_gxy = []
    
    for h in h_values:
        # Partial x
        approx_gx = partial_x_central(g, x0, y0, h)
        errors_gx.append(abs(approx_gx - exact_gx))
        
        # Partial y
        approx_gy = partial_y_central(g, x0, y0, h)
        errors_gy.append(abs(approx_gy - exact_gy))
        
        # Mixed (using same h for both directions)
        approx_gxy = mixed_xy_central(g, x0, y0, h, h)
        errors_gxy.append(abs(approx_gxy - exact_gxy))
    
    return {
        'h': h_values,
        'errors_gx': np.array(errors_gx),
        'errors_gy': np.array(errors_gy),
        'errors_gxy': np.array(errors_gxy),
    }


def save_1d_csv(results: Dict[str, np.ndarray], filename: str = "results/1d_errors.csv"):
    """Save 1D experiment results to CSV."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['h', 'error_central', 'error_forward2', 'error_backward2', 'error_richardson'])
        for i in range(len(results['h'])):
            writer.writerow([
                results['h'][i],
                results['errors_central'][i],
                results['errors_forward2'][i],
                results['errors_backward2'][i],
                results['errors_richardson'][i],
            ])


def save_2d_csv(results: Dict[str, np.ndarray], filename: str = "results/2d_errors.csv"):
    """Save 2D experiment results to CSV."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['h', 'error_gx', 'error_gy', 'error_gxy'])
        for i in range(len(results['h'])):
            writer.writerow([
                results['h'][i],
                results['errors_gx'][i],
                results['errors_gy'][i],
                results['errors_gxy'][i],
            ])


def plot_1d_convergence(results: Dict[str, np.ndarray], 
                        filename: str = "figures/1d_convergence.png"):
    """Generate log-log plot for 1D convergence."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    h = results['h']
    
    plt.loglog(h, results['errors_central'], 'o-', label='Central (O(h²))', markersize=6)
    plt.loglog(h, results['errors_forward2'], 's-', label='Forward-2 (O(h²))', markersize=6)
    plt.loglog(h, results['errors_backward2'], '^-', label='Backward-2 (O(h²))', markersize=6)
    plt.loglog(h, results['errors_richardson'], 'd-', label='Richardson (O(h⁴))', markersize=6)
    
    # Reference lines for visual slope comparison
    h_ref = np.array([h[0], h[-1]])
    plt.loglog(h_ref, h_ref**2 * results['errors_central'][0] / h[0]**2, 
               'k--', alpha=0.3, label='Slope 2')
    plt.loglog(h_ref, h_ref**4 * results['errors_richardson'][0] / h[0]**4, 
               'k:', alpha=0.3, label='Slope 4')
    
    plt.xlabel('Step size h', fontsize=12)
    plt.ylabel('Absolute error', fontsize=12)
    plt.title('1D Finite-Difference Convergence', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()


def plot_2d_convergence(results: Dict[str, np.ndarray],
                       filename: str = "figures/2d_convergence.png"):
    """Generate log-log plot for 2D convergence."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    h = results['h']
    
    plt.loglog(h, results['errors_gx'], 'o-', label='∂g/∂x (O(h²))', markersize=6)
    plt.loglog(h, results['errors_gy'], 's-', label='∂g/∂y (O(h²))', markersize=6)
    plt.loglog(h, results['errors_gxy'], '^-', label='∂²g/∂x∂y', markersize=6)
    
    # Reference line for slope 2
    h_ref = np.array([h[0], h[-1]])
    plt.loglog(h_ref, h_ref**2 * results['errors_gx'][0] / h[0]**2, 
               'k--', alpha=0.3, label='Slope 2')
    
    plt.xlabel('Step size h', fontsize=12)
    plt.ylabel('Absolute error', fontsize=12)
    plt.title('2D Finite-Difference Convergence', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

