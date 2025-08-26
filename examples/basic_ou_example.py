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
import sys
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
import pandas as pd
sns.set_theme(style='darkgrid', 
                palette='colorblind', 
                font_scale=1.5, 
                rc={'figure.figsize':(10, 6), 'lines.linewidth':2.5})

# Add paths to import module
sys.path.append('../')
from ou_pricing import OrnsteinUhlenbeck, simulate_paths, estimate_parameters

def plot_ou_paths(times, paths, ou, x0, sample_paths=10):
    """Create beautiful visualizations of the OU process paths and properties."""
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(2, 2, figure=fig)
    
    # Plot 1: Sample paths with mean and confidence bands
    ax1 = fig.add_subplot(gs[0, :])
    # Plot sample paths
    for i in range(min(sample_paths, paths.shape[1])):
        ax1.plot(times, paths[:, i], alpha=0.3, lw=1)
    
    # Plot mean path and theoretical mean
    empirical_mean = np.mean(paths, axis=1)
    ax1.plot(times, empirical_mean, 'r-', lw=2, label='Empirical Mean')
    
    theoretical_mean = np.array([ou.mean(t, x0) for t in times])
    ax1.plot(times, theoretical_mean, 'k--', lw=2, label='Theoretical Mean')
    
    # Add confidence bands (±2σ)
    theoretical_std = np.sqrt([ou.variance(t) for t in times])
    ax1.fill_between(times, 
                    theoretical_mean - 2*theoretical_std,
                    theoretical_mean + 2*theoretical_std,
                    color='gray', alpha=0.2, label='95% Confidence Band')
    
    ax1.set_title('Ornstein-Uhlenbeck Process Paths', fontsize=14)
    ax1.set_xlabel('Time', fontsize=12)
    ax1.set_ylabel('Value', fontsize=12)
    ax1.legend(loc='best', fontsize=10)
    
    # Plot 2: Distribution at final time
    ax2 = fig.add_subplot(gs[1, 0])
    final_values = paths[-1, :]
    sns.histplot(final_values, kde=True, ax=ax2, stat="density")

    # Add theoretical distribution
    x_range = np.linspace(min(final_values), max(final_values), 1000)
    theoretical_pdf = stats.norm.pdf(
        x_range, 
        ou.mean(times[-1], x0), 
        np.sqrt(ou.variance(times[-1]))
    )
    ax2.plot(x_range, theoretical_pdf * len(final_values) * (x_range[1]-x_range[0]), 
             'r-', lw=2, label='Theoretical PDF')
    
    ax2.set_title(f'Distribution at t={times[-1]:.1f}', fontsize=14)
    ax2.set_xlabel('Value', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.legend()
    
    # Plot 3: Variance over time
    ax3 = fig.add_subplot(gs[1, 1])
    empirical_var = np.var(paths, axis=1)
    theoretical_var = np.array([ou.variance(t) for t in times])
    
    ax3.plot(times, empirical_var, 'b-', lw=2, label='Empirical Variance')
    ax3.plot(times, theoretical_var, 'g--', lw=2, label='Theoretical Variance')
    ax3.axhline(y=ou.stationary_variance(), color='r', linestyle=':', 
                label=f'Stationary Variance: {ou.stationary_variance():.4f}')
    
    ax3.set_title('Variance Evolution', fontsize=14)
    ax3.set_xlabel('Time', fontsize=12)
    ax3.set_ylabel('Variance', fontsize=12)
    ax3.legend()
    
    plt.tight_layout()
    return fig

def analyze_ou_properties(ou, paths, times, x0, final_time):
    """Perform detailed analysis of OU process properties."""
    results = {}
    
    # Theoretical properties
    results['theoretical'] = {
        'mean': ou.mean(final_time, x0),
        'variance': ou.variance(final_time),
        'stationary_variance': ou.stationary_variance(),
        'half_life': np.log(2)/ou.lambda_
    }
    
    # Empirical properties
    final_values = paths[-1, :]
    results['empirical'] = {
        'mean': np.mean(final_values),
        'variance': np.var(final_values, ddof=1),
        'skewness': stats.skew(final_values),
        'kurtosis': stats.kurtosis(final_values)
    }
    
    # Time series properties
    results['time_series'] = {
        'autocorrelation': np.corrcoef(paths[:-1, 0], paths[1:, 0])[0, 1],
        'mean_reversion_speed': -np.log(np.corrcoef(paths[:-1, 0], paths[1:, 0])[0, 1])/(times[1]-times[0])
    }
    
    return results

def main():
    """Run a comprehensive example of Ornstein-Uhlenbeck process simulation and analysis."""
    print("✨ Advanced Ornstein-Uhlenbeck Process Analysis ✨\n")
    
    # Define OU process parameters
    lambda_ = 0.5    # Mean reversion speed
    mu = 2.0         # Long-term mean
    sigma = 0.3      # Volatility
    
    print(f"📊 OU Process Parameters:")
    print(f"  λ (mean reversion speed): {lambda_}")
    print(f"  μ (long-term mean): {mu}")
    print(f"  σ (volatility): {sigma}")
    print(f"  Half-life: {np.log(2)/lambda_:.2f} time units\n")
    
    # Create OU process
    ou = OrnsteinUhlenbeck(lambda_, mu, sigma)
    
    # Simulation parameters
    T = 10.0        # Time horizon
    n_steps = 1000  # Number of time steps
    x0 = 0.0        # Initial value
    n_paths = 500   # Increased number of paths for better statistics
    
    print(f"🔬 Simulation Parameters:")
    print(f"  Time horizon: {T}")
    print(f"  Number of steps: {n_steps}")
    print(f"  Initial value: {x0}")
    print(f"  Number of paths: {n_paths}\n")
    
    # Simulate paths with progress indicator
    print("📈 Simulating paths...")
    paths, times = ou.simulate(T, n_steps, x0, n_paths, random_state=42)
    print("  Simulation complete!\n")
    
    # Analyze properties
    results = analyze_ou_properties(ou, paths, times, x0, T)
    
    # Display theoretical vs empirical results
    print("🧮 Theoretical vs Empirical Properties:")
    comparison_df = pd.DataFrame({
        'Theoretical': [results['theoretical']['mean'], 
                        results['theoretical']['variance'], 
                        0, # Theoretical skewness for OU is 0
                        3], # Theoretical excess kurtosis for OU is 0 (total kurtosis 3)
        'Empirical': [results['empirical']['mean'], 
                     results['empirical']['variance'],
                     results['empirical']['skewness'],
                     results['empirical']['kurtosis'] + 3]  # Converting excess to total kurtosis
    }, index=['Mean', 'Variance', 'Skewness', 'Kurtosis'])
    
    print(comparison_df.to_string())
    
    # Parameter estimation with confidence intervals
    print("\n📊 Parameter Estimation:")
    
    # Use multiple paths for robust estimation
    estimation_paths = 5
    estimates = []
    
    for i in range(estimation_paths):
        single_path = paths[:, i]
        dt = T / n_steps
        try:
            est = estimate_parameters(single_path, dt, method='mle')
            estimates.append([est['lambda'], est['mu'], est['sigma']])
        except Exception as e:
            print(f"  Warning: Estimation failed for path {i}: {e}")
    
    if estimates:
        estimates = np.array(estimates)
        mean_est = np.mean(estimates, axis=0)
        std_est = np.std(estimates, axis=0, ddof=1)
        
        print("  Parameter Estimates (with 95% confidence intervals):")
        params = ['λ (lambda)', 'μ (mu)', 'σ (sigma)']
        true_values = [lambda_, mu, sigma]
        
        for i, param in enumerate(params):
            ci_lower = mean_est[i] - 1.96 * std_est[i]/np.sqrt(estimation_paths)
            ci_upper = mean_est[i] + 1.96 * std_est[i]/np.sqrt(estimation_paths)
            print(f"  {param}: {mean_est[i]:.4f} [{ci_lower:.4f}, {ci_upper:.4f}] (True: {true_values[i]:.4f})")
    
    # Create and display visualizations
    print("\n📊 Creating visualizations...")
    fig = plot_ou_paths(times, paths, ou, x0)
    plt.show()
    
    print("\n✅ Analysis complete!")

if __name__ == "__main__":
    main()