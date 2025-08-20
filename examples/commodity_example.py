"""
Commodity pricing example using mean-reverting models.

This script demonstrates:
1. Mean-reverting commodity price simulation
2. Futures pricing
3. Option pricing approximation
4. Risk analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from ou_pricing import CommodityModel, OptionPricer, RiskMetrics

def main():
    print("=== Mean-Reverting Commodity Pricing Example ===\n")
    
    # Commodity model parameters (e.g., oil price)
    kappa = 0.8      # Mean reversion speed
    theta = 80.0     # Long-term equilibrium price ($80/barrel)
    sigma = 15.0     # Volatility ($15/barrel)
    S0 = 75.0        # Current spot price ($75/barrel)
    
    print(f"Commodity Model Parameters (Oil example):")
    print(f"κ (mean reversion speed): {kappa:.2f}")
    print(f"θ (long-term price): ${theta:.2f}/barrel")
    print(f"σ (volatility): ${sigma:.2f}/barrel")
    print(f"S₀ (current price): ${S0:.2f}/barrel")
    print(f"Half-life: {np.log(2)/kappa:.2f} time units\n")
    
    # Create commodity model
    commodity = CommodityModel(kappa, theta, sigma)
    
    # Simulate price paths
    T = 5.0         # 5-year simulation
    n_steps = 1000  # Daily steps (approximately)
    n_paths = 100   # Number of price paths
    
    print("=== Price Simulation ===")
    times, prices = commodity.simulate(T, n_steps, S0, n_paths, random_state=42)
    
    # Create plots
    plt.figure(figsize=(16, 12))
    
    # Price paths
    plt.subplot(3, 3, 1)
    for i in range(min(20, n_paths)):
        plt.plot(times, prices[:, i], alpha=0.5, linewidth=0.8)
    plt.axhline(y=theta, color='r', linestyle='--', linewidth=2, label='Long-term mean')
    plt.axhline(y=S0, color='g', linestyle=':', label='Initial price')
    plt.xlabel('Time (years)')
    plt.ylabel('Price ($/barrel)')
    plt.title('Simulated Commodity Price Paths')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Price distribution evolution
    plt.subplot(3, 3, 2)
    time_points = [0.5, 1.0, 2.0, 5.0]
    colors = ['blue', 'green', 'orange', 'red']
    
    for i, (t, color) in enumerate(zip(time_points, colors)):
        idx = int(t * n_steps / T)
        if idx < len(prices):
            plt.hist(prices[idx, :], bins=30, alpha=0.6, density=True, 
                    color=color, label=f't = {t}y')
    
    plt.axvline(x=theta, color='black', linestyle='--', alpha=0.7, label='Long-term mean')
    plt.xlabel('Price ($/barrel)')
    plt.ylabel('Density')
    plt.title('Price Distribution Evolution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Futures curve
    print("=== Futures Pricing ===")
    futures_maturities = np.array([0.25, 0.5, 1, 2, 3, 5])  # Years
    futures_prices = [commodity.futures_price(S0, T) for T in futures_maturities]
    
    plt.subplot(3, 3, 3)
    plt.plot(futures_maturities, futures_prices, 'bo-', linewidth=2, markersize=6)
    plt.axhline(y=S0, color='g', linestyle=':', label='Spot price')
    plt.axhline(y=theta, color='r', linestyle='--', label='Long-term price')
    plt.xlabel('Maturity (years)')
    plt.ylabel('Futures Price ($/barrel)')
    plt.title('Futures Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    print("Futures Prices:")
    for mat, fut_price in zip(futures_maturities, futures_prices):
        print(f"  {mat:4.1f}Y: ${fut_price:.2f}")
    
    # Options pricing
    print("\n=== Options Pricing ===")
    strike_prices = np.arange(60, 101, 5)
    option_maturity = 1.0  # 1-year options
    risk_free_rate = 0.03  # 3% risk-free rate
    
    call_prices = []
    put_prices = []
    
    for K in strike_prices:
        call_result = OptionPricer.commodity_option_black_scholes_approx(
            S0, K, option_maturity, risk_free_rate, kappa, theta, sigma, "call"
        )
        put_result = OptionPricer.commodity_option_black_scholes_approx(
            S0, K, option_maturity, risk_free_rate, kappa, theta, sigma, "put"
        )
        call_prices.append(call_result['price'])
        put_prices.append(put_result['price'])
    
    plt.subplot(3, 3, 4)
    plt.plot(strike_prices, call_prices, 'b-', linewidth=2, label='Call Options')
    plt.plot(strike_prices, put_prices, 'r-', linewidth=2, label='Put Options')
    plt.axvline(x=S0, color='g', linestyle=':', alpha=0.7, label='Current price')
    plt.xlabel('Strike Price ($/barrel)')
    plt.ylabel('Option Price ($)')
    plt.title(f'{option_maturity}-Year Options')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # At-the-money option details
    atm_call = OptionPricer.commodity_option_black_scholes_approx(
        S0, S0, option_maturity, risk_free_rate, kappa, theta, sigma, "call"
    )
    
    print(f"\nAt-the-money call option (K=${S0:.0f}, T={option_maturity}y):")
    print(f"  Price: ${atm_call['price']:.2f}")
    print(f"  Delta: {atm_call['delta']:.3f}")
    print(f"  Gamma: {atm_call['gamma']:.5f}")
    print(f"  Theta: ${atm_call['theta']:.3f}/day")
    print(f"  Vega: ${atm_call['vega']:.2f}/1% vol")
    
    # Risk analysis
    print("\n=== Risk Analysis ===")
    ou_params = {'lambda': kappa, 'mu': theta, 'sigma': sigma}
    
    # Position: Long 1000 barrels
    position_size = 1000
    current_position_value = position_size * S0
    
    # VaR calculation
    time_horizon = 1/12  # 1 month
    risk_metrics = RiskMetrics.value_at_risk(
        current_position_value, ou_params, time_horizon, 
        confidence_level=0.05, n_simulations=10000
    )
    
    print(f"Risk Analysis (Position: {position_size} barrels, 1-month horizon):")
    print(f"  Current value: ${current_position_value:,.0f}")
    print(f"  5% VaR: ${risk_metrics['VaR']:,.0f}")
    print(f"  Expected Shortfall: ${risk_metrics['Expected_Shortfall']:,.0f}")
    print(f"  Maximum potential loss: ${risk_metrics['Max_Loss']:,.0f}")
    print(f"  Maximum potential gain: ${risk_metrics['Max_Gain']:,.0f}")
    
    # VaR by time horizon
    horizons = np.array([1/365, 1/52, 1/12, 1/4, 1/2, 1])  # Days to year
    horizon_labels = ['1 Day', '1 Week', '1 Month', '3 Months', '6 Months', '1 Year']
    vars_by_horizon = []
    
    for h in horizons:
        var_h = RiskMetrics.value_at_risk(
            current_position_value, ou_params, h, n_simulations=5000
        )
        vars_by_horizon.append(var_h['VaR'])
    
    plt.subplot(3, 3, 5)
    plt.plot(horizons * 365, vars_by_horizon, 'ro-', linewidth=2, markersize=6)
    plt.xlabel('Time Horizon (days)')
    plt.ylabel('5% VaR ($)')
    plt.title('Value at Risk by Time Horizon')
    plt.grid(True, alpha=0.3)
    
    # Mean reversion analysis
    plt.subplot(3, 3, 6)
    tau_range = np.linspace(0, 3, 100)
    autocorr = commodity.autocorrelation(tau_range)
    plt.plot(tau_range, autocorr, 'b-', linewidth=2)
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, label='50% correlation')
    plt.xlabel('Time Lag')
    plt.ylabel('Autocorrelation')
    plt.title('Mean Reversion Profile')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Seasonality example (illustrative)
    plt.subplot(3, 3, 7)
    seasonal_months = np.arange(1, 13)
    # Simple seasonal pattern (winter higher, summer lower)
    seasonal_adjustment = 5 * np.cos(2 * np.pi * (seasonal_months - 1) / 12)
    seasonal_prices = theta + seasonal_adjustment
    
    plt.plot(seasonal_months, seasonal_prices, 'go-', linewidth=2, markersize=6)
    plt.axhline(y=theta, color='r', linestyle='--', alpha=0.7, label='Base long-term mean')
    plt.xlabel('Month')
    plt.ylabel('Seasonal Price Level')
    plt.title('Seasonal Price Pattern (Illustrative)')
    plt.xticks(range(1, 13))
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Statistics summary
    plt.subplot(3, 3, 8)
    plt.axis('off')
    
    final_prices = prices[-1, :]
    stats_text = f"""
    Final Price Statistics:
    Mean: ${np.mean(final_prices):.2f}
    Std Dev: ${np.std(final_prices):.2f}
    Min: ${np.min(final_prices):.2f}
    Max: ${np.max(final_prices):.2f}
    
    Model Properties:
    Half-life: {np.log(2)/kappa:.2f} years
    Long-run std: ${sigma/np.sqrt(2*kappa):.2f}
    Mean rev. strength: {kappa:.1f}
    """
    
    plt.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))
    
    # Storage cost impact
    plt.subplot(3, 3, 9)
    storage_costs = np.array([0.0, 0.02, 0.05, 0.10])  # Annual rates
    futures_with_storage = []
    
    maturity_test = 2.0  # 2-year maturity
    for storage_cost in storage_costs:
        fut_price = commodity.futures_price(S0, maturity_test, storage_cost=storage_cost)
        futures_with_storage.append(fut_price)
    
    plt.plot(storage_costs * 100, futures_with_storage, 'mo-', linewidth=2, markersize=6)
    plt.axhline(y=commodity.futures_price(S0, maturity_test), 
                color='b', linestyle='--', alpha=0.7, label='No storage cost')
    plt.xlabel('Storage Cost (%/year)')
    plt.ylabel('2-Year Futures Price ($)')
    plt.title('Impact of Storage Costs')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n=== Commodity pricing example completed ===")


if __name__ == "__main__":
    main()