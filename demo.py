"""
Quick demonstration of the Ornstein-Uhlenbeck pricing package functionality.

This script provides a comprehensive overview of the package capabilities
without requiring interactive plotting.
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')  # Suppress minor warnings for cleaner output

from ou_pricing import (
    OrnsteinUhlenbeck, VasicekModel, CommodityModel,
    BondPricer, OptionPricer, RiskMetrics,
    simulate_paths, estimate_parameters
)

def demo_basic_ou():
    """Demonstrate basic OU process functionality."""
    print("=" * 60)
    print("BASIC ORNSTEIN-UHLENBECK PROCESS DEMONSTRATION")
    print("=" * 60)
    
    # Create OU process
    ou = OrnsteinUhlenbeck(lambda_=0.5, mu=2.0, sigma=0.3)
    print(f"Created OU process: λ={ou.lambda_}, μ={ou.mu}, σ={ou.sigma}")
    print(f"Half-life: {np.log(2)/ou.lambda_:.2f} time units")
    print(f"Stationary variance: {ou.stationary_variance():.4f}")
    
    # Simulate paths
    times, paths = ou.simulate(T=5.0, n_steps=500, x0=0.0, n_paths=1000, random_state=42)
    
    # Compare theoretical vs empirical properties
    final_values = paths[-1, :]
    theoretical_mean = ou.mean(5.0, 0.0)
    theoretical_var = ou.variance(5.0)
    
    print(f"\nAt t=5.0:")
    print(f"  Theoretical mean: {theoretical_mean:.4f}")
    print(f"  Empirical mean:   {np.mean(final_values):.4f}")
    print(f"  Theoretical var:  {theoretical_var:.4f}")
    print(f"  Empirical var:    {np.var(final_values):.4f}")
    
    # Parameter estimation
    single_path = paths[:, 0]
    dt = 5.0 / 500
    estimated = estimate_parameters(single_path, dt, method='mle')
    
    print(f"\nParameter Estimation (MLE):")
    print(f"  True λ: {ou.lambda_:.3f}, Estimated: {estimated['lambda']:.3f}")
    print(f"  True μ: {ou.mu:.3f}, Estimated: {estimated['mu']:.3f}")
    print(f"  True σ: {ou.sigma:.3f}, Estimated: {estimated['sigma']:.3f}")
    print(f"  Log-likelihood: {estimated['log_likelihood']:.2f}")


def demo_vasicek_model():
    """Demonstrate Vasicek interest rate model."""
    print("\n" + "=" * 60)
    print("VASICEK INTEREST RATE MODEL DEMONSTRATION")
    print("=" * 60)
    
    # Create Vasicek model
    vasicek = VasicekModel(kappa=0.3, theta=0.05, sigma=0.01)
    r0 = 0.03  # Initial rate: 3%
    
    print(f"Vasicek Model: κ={vasicek.kappa}, θ={vasicek.theta:.2%}, σ={vasicek.sigma:.2%}")
    print(f"Initial rate: {r0:.2%}")
    
    # Bond pricing
    maturities = np.array([1, 2, 5, 10, 20, 30])
    bond_prices = [vasicek.zero_coupon_bond_price(r0, T) for T in maturities]
    yields = [vasicek.bond_yield(r0, T) for T in maturities]
    
    print(f"\nZero-Coupon Bonds:")
    print(f"{'Maturity':>8} {'Price':>8} {'Yield':>8}")
    print("-" * 24)
    for mat, price, yld in zip(maturities, bond_prices, yields):
        print(f"{mat:>8.0f} {price:>8.4f} {yld:>7.3%}")
    
    # Coupon bond example
    coupon_times = np.arange(0.5, 10.5, 0.5)  # Semi-annual
    coupon_rate = 0.04  # 4% annual
    face_value = 1000
    coupon_amounts = np.full(len(coupon_times), coupon_rate * face_value / 2)
    
    coupon_price = BondPricer.coupon_bond_price(
        r0, coupon_times, coupon_amounts, vasicek.kappa, vasicek.theta, vasicek.sigma, face_value
    )
    
    print(f"\n10-Year, 4% Coupon Bond (Face: ${face_value}):")
    print(f"  Price: ${coupon_price:.2f}")
    print(f"  Yield: {-np.log(coupon_price/face_value)/10:.3%}")
    
    # Simulate interest rate evolution
    times, rates = vasicek.simulate(T=10.0, n_steps=500, x0=r0, n_paths=1000, random_state=42)
    
    print(f"\n10-Year Rate Simulation (1000 paths):")
    print(f"  Final rates - Mean: {np.mean(rates[-1, :]):.3%}, Std: {np.std(rates[-1, :]):.3%}")
    print(f"  Min rate: {np.min(rates):.3%}, Max rate: {np.max(rates):.3%}")


def demo_commodity_model():
    """Demonstrate commodity price modeling."""
    print("\n" + "=" * 60)
    print("MEAN-REVERTING COMMODITY PRICING DEMONSTRATION")
    print("=" * 60)
    
    # Create commodity model (oil example)
    commodity = CommodityModel(kappa=0.8, theta=80.0, sigma=15.0)
    S0 = 75.0  # Current price: $75/barrel
    
    print(f"Commodity Model: κ={commodity.kappa}, θ=${commodity.theta:.0f}, σ=${commodity.sigma:.0f}")
    print(f"Current price: ${S0:.0f}/barrel")
    print(f"Half-life: {np.log(2)/commodity.kappa:.2f} time units")
    
    # Futures curve
    maturities = np.array([0.25, 0.5, 1, 2, 3, 5])
    futures_prices = [commodity.futures_price(S0, T) for T in maturities]
    
    print(f"\nFutures Curve:")
    print(f"{'Maturity':>8} {'Futures':>8} {'Basis':>8}")
    print("-" * 24)
    for mat, fut in zip(maturities, futures_prices):
        basis = fut - S0
        print(f"{mat:>8.2f} {fut:>8.2f} {basis:>+8.2f}")
    
    # Options pricing
    strikes = np.array([70, 75, 80, 85, 90])
    maturity = 1.0
    r = 0.03
    
    print(f"\n1-Year Options (Risk-free rate: {r:.1%}):")
    print(f"{'Strike':>6} {'Call':>8} {'Put':>8} {'Call Δ':>8}")
    print("-" * 32)
    
    for K in strikes:
        call_data = OptionPricer.commodity_option_black_scholes_approx(
            S0, K, maturity, r, commodity.kappa, commodity.theta, commodity.sigma, "call"
        )
        put_data = OptionPricer.commodity_option_black_scholes_approx(
            S0, K, maturity, r, commodity.kappa, commodity.theta, commodity.sigma, "put"
        )
        
        print(f"{K:>6.0f} {call_data['price']:>8.2f} {put_data['price']:>8.2f} {call_data['delta']:>8.3f}")


def demo_risk_management():
    """Demonstrate risk management functionality."""
    print("\n" + "=" * 60)
    print("RISK MANAGEMENT DEMONSTRATION")
    print("=" * 60)
    
    # Portfolio setup
    position_size = 10000  # 10,000 units
    current_price = 100.0
    position_value = position_size * current_price
    
    # OU parameters for the asset
    ou_params = {'lambda': 1.0, 'mu': 100.0, 'sigma': 20.0}
    
    print(f"Portfolio Position:")
    print(f"  Size: {position_size:,} units")
    print(f"  Current price: ${current_price:.2f}")
    print(f"  Total value: ${position_value:,}")
    
    print(f"\nAsset OU Parameters:")
    print(f"  Mean reversion speed (λ): {ou_params['lambda']:.2f}")
    print(f"  Long-term mean (μ): ${ou_params['mu']:.2f}")
    print(f"  Volatility (σ): ${ou_params['sigma']:.2f}")
    print(f"  Half-life: {np.log(2)/ou_params['lambda']:.2f} time units")
    
    # Risk analysis for different time horizons
    horizons = [1/252, 1/52, 1/12, 1/4, 1/2, 1]  # 1 day to 1 year
    horizon_labels = ["1 Day", "1 Week", "1 Month", "3 Months", "6 Months", "1 Year"]
    
    print(f"\nValue at Risk Analysis (5% confidence level):")
    print(f"{'Horizon':>10} {'VaR':>12} {'ES':>12} {'Max Loss':>12}")
    print("-" * 48)
    
    for horizon, label in zip(horizons, horizon_labels):
        risk = RiskMetrics.value_at_risk(
            position_value, ou_params, horizon, 
            confidence_level=0.05, n_simulations=10000
        )
        
        print(f"{label:>10} ${risk['VaR']:>11,.0f} ${risk['Expected_Shortfall']:>11,.0f} ${risk['Max_Loss']:>11,.0f}")
    
    # Multi-asset portfolio example
    print(f"\nMulti-Asset Portfolio VaR:")
    positions = np.array([1000, -500, 800])  # Long/short positions
    current_values = np.array([100, 150, 75])  # Asset prices
    
    ou_params_list = [
        {'lambda': 1.0, 'mu': 100, 'sigma': 20},
        {'lambda': 0.5, 'mu': 150, 'sigma': 25},
        {'lambda': 1.5, 'mu': 75, 'sigma': 15}
    ]
    
    # Correlation matrix
    correlation_matrix = np.array([
        [1.0, 0.3, 0.5],
        [0.3, 1.0, 0.2],
        [0.5, 0.2, 1.0]
    ])
    
    portfolio_risk = RiskMetrics.portfolio_var(
        positions, current_values, ou_params_list, correlation_matrix, 
        time_horizon=1/12  # 1 month
    )
    
    individual_values = positions * current_values
    total_exposure = np.sum(np.abs(individual_values))
    
    print(f"  Total portfolio exposure: ${total_exposure:,}")
    print(f"  Portfolio VaR (1 month): ${portfolio_risk['Portfolio_VaR']:,.0f}")
    print(f"  Diversification benefit: ${portfolio_risk['Diversification_Benefit']:,.0f}")


def main():
    """Run all demonstrations."""
    print("ORNSTEIN-UHLENBECK PRICING PACKAGE DEMONSTRATION")
    print("=" * 60)
    print("This demonstration showcases the key features of the ou_pricing package")
    print("for quantitative finance applications using mean-reverting processes.")
    
    demo_basic_ou()
    demo_vasicek_model()
    demo_commodity_model()
    demo_risk_management()
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETED")
    print("=" * 60)
    print("For more detailed examples with plots, see the examples/ directory:")
    print("- examples/basic_ou_example.py")
    print("- examples/vasicek_example.py") 
    print("- examples/commodity_example.py")
    print("\nFor comprehensive documentation, see USAGE.md")


if __name__ == "__main__":
    main()