"""
Stochastic Volatility Model Example

This script demonstrates a mean-reverting stochastic volatility model (CIR-type),
with comprehensive visualizations and analytics.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from dataclasses import dataclass
from typing import Optional, Tuple
import sys
sys.path.append('../')  # Adjust path to import ou_pricing
from ou_pricing import VolatilityModel
# Set visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("viridis")

@dataclass
class VolModelParameters:
    """Container for volatility model parameters with validation."""
    kappa: float   # Mean reversion speed
    theta: float   # Long-term variance
    xi: float      # Volatility of volatility
    v0: float      # Initial variance

    def __post_init__(self):
        if self.kappa <= 0:
            raise ValueError("Mean reversion speed (kappa) must be positive")
        if self.theta <= 0:
            raise ValueError("Long-term variance (theta) must be positive")
        if self.xi <= 0:
            raise ValueError("Vol-of-vol (xi) must be positive")
        if self.v0 < 0:
            raise ValueError("Initial variance (v0) must be non-negative")
        if 2 * self.kappa * self.theta <= self.xi**2:
            raise ValueError("Feller condition not satisfied: 2*kappa*theta > xi^2")



def simulate_and_visualize_variance(
    model: VolatilityModel,
    params: VolModelParameters,
    T: float = 1.0,
    n_steps: int = 250,
    n_paths: int = 50,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, plt.Figure]:
    """Simulate volatility paths and visualize percentiles."""
    print("=== Volatility Simulation ===")
    paths, times  = model.simulate(T, n_steps, params.v0, n_paths, random_state=seed)
    
    percentiles = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i in range(min(10, n_paths)):
        ax.plot(times, paths[:, i], alpha=0.3, lw=0.8)
    
    ax.fill_between(times, percentiles[0], percentiles[4], alpha=0.2, color='blue', label='90% Confidence')
    ax.fill_between(times, percentiles[1], percentiles[3], alpha=0.3, color='blue', label='50% Confidence')
    ax.plot(times, percentiles[2], 'b-', lw=2, label='Median')
    
    ax.axhline(params.theta, color='red', linestyle='--', lw=2, label=f'Long-term variance θ={params.theta:.3f}')
    
    ax.set_xlabel("Time (years)", fontsize=12)
    ax.set_ylabel("Variance σ²", fontsize=12)
    ax.set_title("Simulated Variance Paths (CIR-type Volatility)", fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    return times, paths, fig

def summarize_statistics(paths: np.ndarray, times: np.ndarray) -> pd.DataFrame:
    """Compute mean, median, std dev at each time point."""
    df = pd.DataFrame({
        'Time': times,
        'Mean': np.mean(paths, axis=1),
        'Median': np.median(paths, axis=1),
        'StdDev': np.std(paths, axis=1)
    })
    print("\n=== Variance Summary Statistics ===")
    print(df.head())
    return df

def main():
    """Main script to run the stochastic volatility simulation."""
    print("=== Stochastic Volatility Model Analysis ===")
    
    params = VolModelParameters(
        kappa=2.0,
        theta=0.04,
        xi=0.3,
        v0=0.05
    )
    
    print(f"Model Parameters: κ={params.kappa}, θ={params.theta}, ξ={params.xi}, v0={params.v0}")
    print(f"Half-life of deviations: {np.log(2)/params.kappa:.2f} years")
    print(f"Long-run std dev: {params.xi/np.sqrt(2*params.kappa):.3f}\n")
    
    vol_model = VolatilityModel(params.kappa, params.theta, params.xi)
    
    times, paths, fig = simulate_and_visualize_variance(vol_model, params, n_paths=100)
    
    stats_df = summarize_statistics(paths, times)
    
    # Export to CSV
    stats_df.to_csv("variance_paths_summary.csv", index=False)
    print("Summary statistics exported to 'variance_paths_summary.csv'")
    
    plt.show()

if __name__ == "__main__":
    main()
