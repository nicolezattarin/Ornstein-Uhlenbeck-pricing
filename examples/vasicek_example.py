"""
Vasicek interest rate model example.

This script demonstrates:
1. Creating a Vasicek model
2. Simulating interest rate paths
3. Pricing zero-coupon bonds
4. Generating yield curves
5. Bond options pricing
"""

import numpy as np
import matplotlib.pyplot as plt
from ou_pricing import VasicekModel, BondPricer

def main():
    print("=== Vasicek Interest Rate Model Example ===\n")
    
    # Vasicek model parameters
    kappa = 0.3     # Mean reversion speed
    theta = 0.05    # Long-term interest rate (5%)
    sigma = 0.01    # Volatility (1%)
    r0 = 0.03       # Initial rate (3%)
    
    print(f"Vasicek Model Parameters:")
    print(f"κ (mean reversion speed): {kappa}")
    print(f"θ (long-term rate): {theta:.2%}")
    print(f"σ (volatility): {sigma:.2%}")
    print(f"r₀ (initial rate): {r0:.2%}\n")
    
    # Create Vasicek model
    vasicek = VasicekModel(kappa, theta, sigma)
    
    # Simulate interest rate paths
    T = 20.0        # 20-year simulation
    n_steps = 500   # Number of steps
    n_paths = 50    # Number of paths
    
    print("=== Interest Rate Simulation ===")
    times, rates = vasicek.simulate(T, n_steps, r0, n_paths, random_state=42)
    
    # Plot interest rate paths
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    for i in range(min(10, n_paths)):
        plt.plot(times, rates[:, i] * 100, alpha=0.6, linewidth=0.8)
    plt.axhline(y=theta * 100, color='r', linestyle='--', linewidth=2, label='Long-term mean')
    plt.xlabel('Time (years)')
    plt.ylabel('Interest Rate (%)')
    plt.title('Simulated Interest Rate Paths')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Generate yield curve
    print("=== Yield Curve Analysis ===")
    maturities = np.array([0.25, 0.5, 1, 2, 5, 10, 20, 30])  # In years
    yields = vasicek.yield_curve(r0, maturities)
    
    plt.subplot(2, 3, 2)
    plt.plot(maturities, yields * 100, 'bo-', linewidth=2, markersize=6)
    plt.axhline(y=r0 * 100, color='g', linestyle=':', label='Current short rate')
    plt.axhline(y=theta * 100, color='r', linestyle='--', label='Long-term rate')
    plt.xlabel('Maturity (years)')
    plt.ylabel('Yield (%)')
    plt.title('Yield Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    print("Yield Curve:")
    for mat, yld in zip(maturities, yields):
        print(f"  {mat:4.1f}Y: {yld:.3%}")
    
    # Bond pricing examples
    print("\n=== Bond Pricing Examples ===")
    
    # Zero-coupon bonds
    bond_maturities = [1, 5, 10, 30]
    bond_prices = []
    
    for maturity in bond_maturities:
        price = vasicek.zero_coupon_bond_price(r0, maturity)
        bond_prices.append(price)
        yld = vasicek.bond_yield(r0, maturity)
        print(f"{maturity:2d}-year zero-coupon bond: Price = ${price:.4f}, Yield = {yld:.3%}")
    
    plt.subplot(2, 3, 3)
    plt.plot(bond_maturities, bond_prices, 'ro-', linewidth=2, markersize=8)
    plt.xlabel('Maturity (years)')
    plt.ylabel('Bond Price')
    plt.title('Zero-Coupon Bond Prices')
    plt.grid(True, alpha=0.3)
    
    # Coupon bond example
    print("\n=== Coupon Bond Example ===")
    coupon_rate = 0.04  # 4% annual coupon
    face_value = 1000
    maturity_years = 10
    
    # Semi-annual coupons
    coupon_times = np.arange(0.5, maturity_years + 0.5, 0.5)
    coupon_amounts = np.full(len(coupon_times), coupon_rate * face_value / 2)
    
    coupon_bond_price = BondPricer.coupon_bond_price(
        r0, coupon_times, coupon_amounts, kappa, theta, sigma, face_value
    )
    
    duration = BondPricer.bond_duration(
        r0, coupon_times, coupon_amounts, kappa, theta, sigma, face_value
    )
    
    print(f"10-year, 4% coupon bond (face value ${face_value}):")
    print(f"  Price: ${coupon_bond_price:.2f}")
    print(f"  Yield to maturity: {-np.log(coupon_bond_price/face_value)/maturity_years:.3%}")
    print(f"  Duration: {duration:.2f} years")
    
    # Interest rate and bond price evolution
    print("\n=== Rate-Bond Evolution Example ===")
    bond_maturity = 10.0
    sim_horizon = 5.0
    
    times_short, rates_paths, bond_prices = vasicek.simulate_rates_and_bonds(
        sim_horizon, 250, r0, bond_maturity, n_paths=20, random_state=42
    )
    
    plt.subplot(2, 3, 4)
    for i in range(min(5, rates_paths.shape[1])):
        plt.plot(times_short, rates_paths[:, i] * 100, alpha=0.7)
    plt.xlabel('Time (years)')
    plt.ylabel('Interest Rate (%)')
    plt.title('Interest Rate Evolution')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 5)
    for i in range(min(5, bond_prices.shape[1])):
        plt.plot(times_short, bond_prices[:, i], alpha=0.7)
    plt.xlabel('Time (years)')
    plt.ylabel('Bond Price')
    plt.title('10-Year Bond Price Evolution')
    plt.grid(True, alpha=0.3)
    
    # Statistics summary
    plt.subplot(2, 3, 6)
    plt.axis('off')
    
    final_rates = rates[:, -1]
    rate_stats = f"""
    Final Rate Statistics:
    Mean: {np.mean(final_rates):.3%}
    Std Dev: {np.std(final_rates):.3%}
    Min: {np.min(final_rates):.3%}
    Max: {np.max(final_rates):.3%}
    
    Model Properties:
    Half-life: {np.log(2)/kappa:.2f} years
    Long-run std: {sigma/np.sqrt(2*kappa):.3%}
    """
    
    plt.text(0.1, 0.5, rate_stats, fontsize=11, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    
    plt.tight_layout()
    plt.show()
    
    print("\n=== Vasicek example completed ===")


if __name__ == "__main__":
    main()