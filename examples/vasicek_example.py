"""
Vasicek interest rate model example.

This script demonstrates advanced interest rate modeling using the Vasicek model,
with comprehensive visualizations and analytics.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from tqdm import tqdm
import sys
sys.path.append("../")  # To allow imports from src folder
from ou_pricing import VasicekModel, BondPricer
import matplotlib.ticker as mtick

# Set up beautiful visualization styles
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("viridis")

@dataclass
class ModelParameters:
    """Container for Vasicek model parameters with validation."""
    kappa: float  # Mean reversion speed
    theta: float  # Long-term rate
    sigma: float  # Volatility
    r0: float     # Initial rate
    
    def __post_init__(self):
        """Validate parameters."""
        if self.kappa <= 0:
            raise ValueError("Mean reversion speed (kappa) must be positive")
        if self.sigma <= 0:
            raise ValueError("Volatility (sigma) must be positive")

def simulate_and_visualize_rates(
    model: VasicekModel, 
    params: ModelParameters,
    T: float = 20.0, 
    n_steps: int = 500, 
    n_paths: int = 50, 
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, plt.Figure]:
    """Simulate interest rate paths and create visualization."""
    print("=== Interest Rate Simulation ===")
    rates,times = model.simulate(T, n_steps, params.r0, n_paths, random_state=seed)
    
    # Calculate percentiles for confidence bands
    percentiles = np.percentile(rates, [5, 25, 50, 75, 95],axis=1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot a subset of individual paths
    for i in range(min(10, n_paths)):
        ax.plot(times, rates[:, i] * 100, alpha=0.3, linewidth=0.8)
    
    # Plot confidence bands
    ax.fill_between(times, percentiles[0] * 100, percentiles[4] * 100, 
                   alpha=0.2, color='blue', label='90% Confidence')
    ax.fill_between(times, percentiles[1] * 100, percentiles[3] * 100, 
                   alpha=0.3, color='blue', label='50% Confidence')
    ax.plot(times, percentiles[2] * 100, 'b-', linewidth=2, label='Median')
    
    # Add the long-term mean
    ax.axhline(y=params.theta * 100, color='r', linestyle='--', linewidth=2, 
              label=f'Long-term mean ({params.theta:.2%})')
    
    # Formatting
    ax.set_xlabel('Time (years)', fontsize=12)
    ax.set_ylabel('Interest Rate (%)', fontsize=12)
    ax.set_title('Simulated Interest Rate Paths with Confidence Bands', fontsize=14)
    ax.legend(loc='best')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.grid(True, alpha=0.3)
    
    return times, rates, fig

def analyze_yield_curve(
    model: VasicekModel, 
    params: ModelParameters,
    maturities: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, plt.Figure]:
    """Generate and visualize yield curves."""
    print("=== Yield Curve Analysis ===")
    
    if maturities is None:
        maturities = np.linspace(0.25, 30, 50)  # More detailed curve
    
    yields = model.yield_curve(params.r0, maturities)
    
    # Calculate theoretical bounds
    short_rate = np.full_like(maturities, params.r0)
    long_term = np.full_like(maturities, params.theta)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot yield curve with styling
    ax.plot(maturities, yields * 100, '-', linewidth=3, color='darkblue', label='Yield Curve')
    ax.plot(maturities, short_rate * 100, ':', color='green', 
           label=f'Current short rate ({params.r0:.2%})')
    ax.plot(maturities, long_term * 100, '--', color='red', 
           label=f'Long-term rate ({params.theta:.2%})')
    
    # Add annotations for key points
    for year in [1, 5, 10, 30]:
        if year in maturities:
            idx = np.where(maturities == year)[0][0]
            ax.plot(year, yields[idx] * 100, 'o', markersize=8, color='darkblue')
            ax.annotate(f"{yields[idx]:.2%}", 
                       (year, yields[idx] * 100 + 0.1), 
                       fontsize=9)
    
    # Formatting
    ax.set_xlabel('Maturity (years)', fontsize=12)
    ax.set_ylabel('Yield (%)', fontsize=12)
    ax.set_title('Vasicek Model Yield Curve', fontsize=14)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Print yield table
    print("\nYield Curve at Key Maturities:")
    key_maturities = np.array([0.25, 0.5, 1, 2, 5, 10, 20, 30])
    key_yields = model.yield_curve(params.r0, key_maturities)
    
    for mat, yld in zip(key_maturities, key_yields):
        print(f"  {mat:4.1f}Y: {yld:.3%}")
    
    return maturities, yields, fig

def analyze_bonds(
    model: VasicekModel, 
    params: ModelParameters,
    bond_maturities: Optional[List[float]] = None
) -> Tuple[List[float], List[float], List[float], plt.Figure]:
    """Analyze zero-coupon bonds with different maturities."""
    print("\n=== Bond Pricing Analysis ===")
    
    if bond_maturities is None:
        bond_maturities = [1, 2, 5, 10, 20, 30]
    
    bond_prices = []
    bond_yields = []
    
    for maturity in bond_maturities:
        price = model.zero_coupon_bond_price(params.r0, maturity)
        bond_prices.append(price)
        yld = model.bond_yield(params.r0, maturity)
        bond_yields.append(yld)
        print(f"{maturity:2.0f}-year zero-coupon bond: Price = ${price:.4f}, Yield = {yld:.3%}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create side-by-side plot with price and yield
    x = np.arange(len(bond_maturities))
    width = 0.35
    
    ax1 = ax
    ax1.bar(x - width/2, bond_prices, width, label='Bond Price', color='royalblue')
    ax1.set_ylabel('Bond Price ($)', fontsize=12, color='royalblue')
    ax1.set_ylim(0, max(bond_prices) * 1.1)
    
    ax2 = ax1.twinx()
    ax2.bar(x + width/2, np.array(bond_yields) * 100, width, label='Bond Yield', color='crimson')
    ax2.set_ylabel('Yield (%)', fontsize=12, color='crimson')
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    
    # Set x-ticks to bond maturities
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{m}Y" for m in bond_maturities])
    ax1.set_xlabel('Bond Maturity', fontsize=12)
    
    # Add legend and title
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center')
    
    ax1.set_title('Zero-Coupon Bond Prices and Yields', fontsize=14)
    
    return bond_maturities, bond_prices, bond_yields, fig

def analyze_coupon_bond(
    model: VasicekModel, 
    params: ModelParameters,
    coupon_rate: float = 0.04,
    face_value: float = 1000,
    maturity_years: float = 10,
    payment_frequency: int = 2  # Semi-annual by default
) -> dict:
    """Analyze coupon-bearing bonds in detail."""
    print("\n=== Coupon Bond Analysis ===")
    
    # Calculate payment times and amounts
    payment_interval = 1.0 / payment_frequency
    coupon_times = np.arange(payment_interval, maturity_years + payment_interval, payment_interval)
    coupon_amounts = np.full(len(coupon_times), coupon_rate * face_value / payment_frequency)
    coupon_amounts[-1] += face_value  # Add face value to final payment
    
    # Price the bond
    coupon_bond_price = BondPricer.coupon_bond_price(
        params.r0, coupon_times, coupon_amounts, 
        params.kappa, params.theta, params.sigma, 0  # Face value already in coupon_amounts
    )
    
    # Calculate duration and convexity
    duration = BondPricer.bond_duration(
        params.r0, coupon_times, coupon_amounts, 
        params.kappa, params.theta, params.sigma, 0
    )
    
    # Calculate yield to maturity (simple approximation)
    ytm = -np.log(coupon_bond_price / face_value) / maturity_years
    
    # Create cashflow visualization
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot cashflows
    coupon_only = coupon_rate * face_value / payment_frequency
    heights = np.full(len(coupon_times), coupon_only)
    heights[-1] = face_value + coupon_only
    
    ax.bar(coupon_times, heights, width=0.1, color='skyblue', edgecolor='navy')
    
    # Add labels to the bars
    for i, (t, h) in enumerate(zip(coupon_times, heights)):
        if i == len(coupon_times) - 1:  # Last payment includes principal
            ax.text(t, h/2, f"${coupon_only:.2f}\n+\n${face_value:.0f}", 
                   ha='center', va='center', fontsize=9)
        else:
            ax.text(t, h/2, f"${h:.2f}", ha='center', va='center')
    
    # Format the plot
    ax.set_xlabel('Time (years)', fontsize=12)
    ax.set_ylabel('Cash Flow ($)', fontsize=12)
    ax.set_title(f'{maturity_years}-Year Bond with {coupon_rate:.1%} Coupon', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add bond details as text box
    textstr = '\n'.join((
        f'Bond Details:',
        f'Price: ${coupon_bond_price:.2f}',
        f'Yield to Maturity: {ytm:.2%}',
        f'Duration: {duration:.2f} years',
        f'Coupon: {coupon_rate:.2%} ({payment_frequency}x per year)',
        f'Face Value: ${face_value:.0f}'
    ))
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', bbox=props)
    
    # Print results
    print(f"{maturity_years}-year, {coupon_rate:.1%} coupon bond (face value ${face_value}):")
    print(f"  Price: ${coupon_bond_price:.2f}")
    print(f"  Yield to maturity: {ytm:.3%}")
    print(f"  Duration: {duration:.2f} years")
    
    # Return results as dictionary
    results = {
        'price': coupon_bond_price,
        'ytm': ytm,
        'duration': duration,
        'fig': fig
    }
    
    return results

def main():
    """Main function to run the Vasicek model demonstration."""
    print("=== Advanced Vasicek Interest Rate Model Analysis ===\n")
    
    # Set up model parameters
    params = ModelParameters(
        kappa=0.3,     # Mean reversion speed
        theta=0.05,    # Long-term interest rate (5%)
        sigma=0.01,    # Volatility (1%)
        r0=0.03        # Initial rate (3%)
    )
    
    print(f"Vasicek Model Parameters:")
    print(f"κ (mean reversion speed): {params.kappa}")
    print(f"θ (long-term rate): {params.theta:.2%}")
    print(f"σ (volatility): {params.sigma:.2%}")
    print(f"r₀ (initial rate): {params.r0:.2%}")
    print(f"Half-life of deviations: {np.log(2)/params.kappa:.2f} years")
    print(f"Long-run std dev: {params.sigma/np.sqrt(2*params.kappa):.3%}\n")
    
    # Create Vasicek model
    vasicek = VasicekModel(params.kappa, params.theta, params.sigma)
    
    # Create a multi-page figure for all visualizations
    plt.figure(figsize=(15, 12))
    
    # Simulate interest rate paths
    times, rates, rate_fig = simulate_and_visualize_rates(
        vasicek, params, T=20.0, n_steps=500, n_paths=100
    )
    
    # Generate yield curve
    maturities, yields, yield_fig = analyze_yield_curve(vasicek, params)
    
    # Bond pricing examples
    bond_mats, bond_prices, bond_yields, bond_fig = analyze_bonds(vasicek, params)
    
    # Coupon bond example
    coupon_results = analyze_coupon_bond(
        vasicek, params, coupon_rate=0.04, face_value=1000, maturity_years=10
    )
    
    # Create a plot for rate and bond price correlation
    print("\n=== Rate-Bond Correlation Analysis ===")
    sim_horizon = 5.0
    bond_maturity = 10.0
    
    times_short, rates_paths, bond_prices = vasicek.simulate_rates_and_bonds(
        sim_horizon, 250, params.r0, bond_maturity, n_paths=20, random_state=42
    )
    
    # Calculate correlation between rates and bond prices
    corr_fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plot rates
    for i in range(min(5, rates_paths.shape[1])):
        ax1.plot(times_short, rates_paths[:, i] * 100, alpha=0.7)
    ax1.set_xlabel('Time (years)', fontsize=12)
    ax1.set_ylabel('Interest Rate (%)', fontsize=12)
    ax1.set_title('Interest Rate Evolution', fontsize=14)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax1.grid(True, alpha=0.3)
    
    # Plot bond prices
    for i in range(min(5, bond_prices.shape[1])):
        ax2.plot(times_short, bond_prices[:, i], alpha=0.7)
    ax2.set_xlabel('Time (years)', fontsize=12)
    ax2.set_ylabel('Bond Price ($)', fontsize=12)
    ax2.set_title(f'{bond_maturity}-Year Bond Price Evolution', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    # Plot correlation scatter
    sample_path = 0
    ax3.scatter(rates_paths[:, sample_path] * 100, bond_prices[:, sample_path], 
               alpha=0.7, c=times_short, cmap='viridis')
    ax3.set_xlabel('Interest Rate (%)', fontsize=12)
    ax3.set_ylabel('Bond Price ($)', fontsize=12)
    ax3.set_title('Interest Rate vs. Bond Price', fontsize=14)
    ax3.grid(True, alpha=0.3)
    
    # Calculate correlation
    correlation = np.corrcoef(rates_paths[:, 0], bond_prices[:, 0])[0, 1]
    ax3.annotate(f"Correlation: {correlation:.3f}", xy=(0.05, 0.95), 
                xycoords='axes fraction', fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
    
    plt.tight_layout()
    
    # Show all plots
    plt.show()
    
    print("\n=== Vasicek model analysis completed ===")
    
    # Export key results to CSV
    results_df = pd.DataFrame({
        'Maturity': maturities,
        'Yield': yields
    })
    results_df.to_csv("vasicek_yield_curve.csv", index=False)
    print("Yield curve data exported to 'vasicek_yield_curve.csv'")


if __name__ == "__main__":
    main()