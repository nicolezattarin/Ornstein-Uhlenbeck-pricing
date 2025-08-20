"""
Basic example of Ornstein-Uhlenbeck process simulation and analysis.

This script demonstrates:
1. Creating an OU process
2. Simulating paths
3. Analyzing statistical properties
4. Plotting results
"""

import numpy as np
import matplotlib.pyplot as plt
from ou_pricing import OrnsteinUhlenbeck, simulate_paths, estimate_parameters

def main():
    print("=== Ornstein-Uhlenbeck Process Example ===\n")
    
    # Define OU process parameters
    lambda_ = 0.5    # Mean reversion speed
    mu = 2.0        # Long-term mean
    sigma = 0.3     # Volatility
    
    print(f"OU Process Parameters:")
    print(f"λ (mean reversion speed): {lambda_}")
    print(f"μ (long-term mean): {mu}")
    print(f"σ (volatility): {sigma}")
    print(f"Half-life: {np.log(2)/lambda_:.2f} time units\n")
    
    # Create OU process
    ou = OrnsteinUhlenbeck(lambda_, mu, sigma)
    
    # Simulation parameters
    T = 10.0        # Time horizon
    n_steps = 1000  # Number of time steps
    x0 = 0.0        # Initial value
    n_paths = 100   # Number of paths
    
    print(f"Simulation Parameters:")
    print(f"Time horizon: {T}")
    print(f"Number of steps: {n_steps}")
    print(f"Initial value: {x0}")
    print(f"Number of paths: {n_paths}\n")
    
    # Simulate paths
    times, paths = ou.simulate(T, n_steps, x0, n_paths, random_state=42)
    
    # Calculate theoretical properties
    final_time = T
    theoretical_mean = ou.mean(final_time, x0)
    theoretical_var = ou.variance(final_time)
    stationary_var = ou.stationary_variance()
    
    print("=== Theoretical Properties ===")
    print(f"Mean at t={final_time}: {theoretical_mean:.4f}")
    print(f"Variance at t={final_time}: {theoretical_var:.4f}")
    print(f"Stationary variance: {stationary_var:.4f}")
    
    # Empirical properties from simulation
    final_values = paths[-1, :]
    empirical_mean = np.mean(final_values)
    empirical_var = np.var(final_values, ddof=1)
    
    print("\n=== Empirical Properties (from simulation) ===")
    print(f"Sample mean at t={final_time}: {empirical_mean:.4f}")
    print(f"Sample variance at t={final_time}: {empirical_var:.4f}")
    print(f"Difference in means: {abs(theoretical_mean - empirical_mean):.4f}")
    print(f"Difference in variances: {abs(theoretical_var - empirical_var):.4f}")
    
    # Plot results
    fig = ou.plot_paths(times, paths, title="OU Process Simulation Example")
    # plt.show()  # Commented out for headless environment
    print("Plot generated successfully (would show in GUI environment)")
    plt.close(fig)  # Close to save memory
    
    # Parameter estimation example
    print("\n=== Parameter Estimation Example ===")
    
    # Use one path for estimation
    single_path = paths[:, 0]
    dt = T / n_steps
    
    try:
        estimated_params = estimate_parameters(single_path, dt, method='mle')
        
        print("True vs Estimated Parameters:")
        print(f"λ: {lambda_:.4f} vs {estimated_params['lambda']:.4f}")
        print(f"μ: {mu:.4f} vs {estimated_params['mu']:.4f}")
        print(f"σ: {sigma:.4f} vs {estimated_params['sigma']:.4f}")
        
        print(f"\nLog-likelihood: {estimated_params['log_likelihood']:.2f}")
        
    except Exception as e:
        print(f"Parameter estimation failed: {e}")
    
    print("\n=== Example completed ===")


if __name__ == "__main__":
    main()