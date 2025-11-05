"""
Main CLI entry point for finite-difference experiments.
"""

import argparse
from src.functions import REGISTRY
from src.experiments import (
    run_1d_experiment, run_2d_experiment,
    save_1d_csv, save_2d_csv,
    plot_1d_convergence, plot_2d_convergence
)


def main():
    parser = argparse.ArgumentParser(
        description="Finite-difference numerical experiments"
    )
    parser.add_argument('--mode', choices=['1d', '2d'], required=True,
                       help='1D or 2D mode')
    parser.add_argument('--func', type=str, default=None,
                       help='Function name from registry (default_1d or default_2d)')
    parser.add_argument('--x0', type=float, default=0.7,
                       help='Evaluation point x0 (default: 0.7)')
    parser.add_argument('--y0', type=float, default=1.1,
                       help='Evaluation point y0 (for 2D, default: 1.1)')
    parser.add_argument('--levels', type=int, default=8,
                       help='Number of h levels (default: 8)')
    
    args = parser.parse_args()
    
    if args.mode == '1d':
        func_name = args.func or 'default_1d'
        if func_name not in REGISTRY:
            print(f"Error: '{func_name}' not in registry. Available: {list(REGISTRY.keys())}")
            return
        
        funcs = REGISTRY[func_name]
        f = funcs['f']
        fprime = funcs.get('fprime')
        
        if fprime is None:
            print(f"Warning: No exact derivative for '{func_name}', skipping error computation")
            return
        
        print(f"Running 1D experiment at x0 = {args.x0}")
        results = run_1d_experiment(f, fprime, args.x0, levels=args.levels)
        
        save_1d_csv(results)
        print(f"Saved CSV to results/1d_errors.csv")
        
        plot_1d_convergence(results)
        print(f"Saved plot to figures/1d_convergence.png")
        
        print("\nSample results (first 3 rows):")
        print("h\t\tCentral\t\tForward2\tBackward2\tRichardson")
        for i in range(min(3, len(results['h']))):
            print(f"{results['h'][i]:.6f}\t{results['errors_central'][i]:.6e}\t"
                  f"{results['errors_forward2'][i]:.6e}\t{results['errors_backward2'][i]:.6e}\t"
                  f"{results['errors_richardson'][i]:.6e}")
    
    elif args.mode == '2d':
        func_name = args.func or 'default_2d'
        if func_name not in REGISTRY:
            print(f"Error: '{func_name}' not in registry. Available: {list(REGISTRY.keys())}")
            return
        
        funcs = REGISTRY[func_name]
        g = funcs['g']
        gx = funcs.get('gx')
        gy = funcs.get('gy')
        gxy = funcs.get('gxy')
        
        if gx is None or gy is None:
            print(f"Warning: Missing exact derivatives for '{func_name}'")
            return
        
        print(f"Running 2D experiment at (x0, y0) = ({args.x0}, {args.y0})")
        results = run_2d_experiment(g, gx, gy, gxy, args.x0, args.y0, levels=args.levels)
        
        save_2d_csv(results)
        print(f"Saved CSV to results/2d_errors.csv")
        
        plot_2d_convergence(results)
        print(f"Saved plot to figures/2d_convergence.png")
        
        print("\nSample results (first 3 rows):")
        print("h\t\tg_x\t\tg_y\t\tg_xy")
        for i in range(min(3, len(results['h']))):
            print(f"{results['h'][i]:.6f}\t{results['errors_gx'][i]:.6e}\t"
                  f"{results['errors_gy'][i]:.6e}\t{results['errors_gxy'][i]:.6e}")


if __name__ == '__main__':
    main()

