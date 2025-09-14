# Ornstein-Uhlenbeck Pricing Package

A comprehensive Python implementation of the Ornstein-Uhlenbeck process for quantitative finance applications.

## Overview

This package provides tools for simulating, analyzing, and pricing financial instruments based on mean-reverting stochastic processes. The Ornstein-Uhlenbeck (OU) process is fundamental in quantitative finance for modeling phenomena that exhibit mean reversion, such as interest rates, commodity prices, and volatility.

## Features

### Core OU Process (`ou_pricing.OrnsteinUhlenbeck`)
- Exact simulation using analytical solutions
- Theoretical statistical properties (mean, variance, autocorrelation)
- Probability density functions
- Parameter estimation (MLE and OLS)
- Comprehensive plotting and diagnostic tools

### Financial Models
- **Vasicek Model** (`ou_pricing.VasicekModel`): Interest rate modeling with zero-coupon bond pricing
- **Commodity Model** (`ou_pricing.CommodityModel`): Mean-reverting commodity price dynamics with futures pricing
- **Volatility Model** (`ou_pricing.VolatilityModel`): Square-root diffusion for stochastic volatility

### Pricing Tools
- **Bond Pricing** (`ou_pricing.BondPricer`): Zero-coupon and coupon bonds under Vasicek model
- **Option Pricing** (`ou_pricing.OptionPricer`): Approximate option pricing for mean-reverting underlyings
- **Risk Management** (`ou_pricing.RiskMetrics`): Value-at-Risk and portfolio risk analysis

### Utilities
- Parameter estimation from time series data
- Mean reversion analysis and diagnostics
- Yield curve calibration
- Comprehensive plotting and visualization

## Installation

```bash
# Install from source
git clone https://github.com/nicolezattarin/Ornstein-Uhlenbeck-pricing.git
cd Ornstein-Uhlenbeck-pricing
pip install -r requirements.txt
pip install -e .

# For development
pip install -r requirements-dev.txt
```

## Results

### Basic OU Process Simulation

Basic simulation and analysis of an OU process can be found in `examples/basic_ou_example.py` and analysis is included in the corresponding Jupyter notebook `notebooks/OU_Process_Analysis.ipynb`.

In the following figure we simulate 500 paths of an OU process with parameters `λ=0.5`, `μ=2.0`, `σ=0.3` over a time horizon of 10 time units with 1000 steps. The plot shows the mean-reverting behavior of the paths towards the long-term mean, alongside with the distribution and variance over time.

<img src="/imgs/basicOUprocess.png" alt="OU Process Simulation" width="800"/>

Moreover, we studied the time needed for the mean of the process to reach half of the distance to the long-term mean (half-life) for different values of `λ`. The results confirm the theoretical relationship between half-life and `λ`, given by `ln(2)/λ`.

<img src="/imgs/OUdecayLaw.png" alt="Half-life vs Lambda" width="600"/>

### Interest Rate Modeling (Vasicek)

```python
from ou_pricing import VasicekModel

# Create Vasicek model: dr_t = κ(θ - r_t)dt + σ dW_t
vasicek = VasicekModel(kappa=0.3, theta=0.05, sigma=0.01)

# Price zero-coupon bond
bond_price = vasicek.zero_coupon_bond_price(r0=0.03, T=10.0)
print(f"10-year bond price: ${bond_price:.4f}")

# Generate yield curve
maturities = np.array([1, 2, 5, 10, 20, 30])
yields = vasicek.yield_curve(r0=0.03, maturities=maturities)

for mat, yld in zip(maturities, yields):
    print(f"{mat:2d}Y: {yld:.3%}")
```

### Commodity Price Modeling

```python
from ou_pricing import CommodityModel, OptionPricer

# Mean-reverting commodity price
commodity = CommodityModel(kappa=0.8, theta=80.0, sigma=15.0)

# Futures pricing
futures_price = commodity.futures_price(S0=75.0, T=1.0)
print(f"1-year futures price: ${futures_price:.2f}")

# Option pricing (approximate)
option_data = OptionPricer.commodity_option_black_scholes_approx(
    S0=75.0, K=80.0, T=1.0, r=0.03,
    kappa=0.8, theta=80.0, sigma=15.0
)
print(f"Call option price: ${option_data['price']:.2f}")
print(f"Delta: {option_data['delta']:.3f}")
```

### Parameter Estimation

```python
from ou_pricing import estimate_parameters, analyze_mean_reversion

# Estimate parameters from data
dt = 1/252  # Daily data
estimated = estimate_parameters(price_data, dt, method='mle')

print(f"Mean reversion speed: {estimated['lambda']:.3f}")
print(f"Long-term mean: {estimated['mu']:.3f}")
print(f"Volatility: {estimated['sigma']:.3f}")

# Comprehensive analysis
analysis = analyze_mean_reversion(price_data, dt)
print(f"Half-life: {analysis['half_life']:.2f} days")
print(f"Is mean-reverting: {analysis['is_mean_reverting']}")
```

### Risk Management

```python
from ou_pricing import RiskMetrics

# Calculate Value at Risk
ou_params = {'lambda': 0.5, 'mu': 100.0, 'sigma': 10.0}
risk_metrics = RiskMetrics.value_at_risk(
    current_value=100000,  # $100k position
    ou_params=ou_params,
    time_horizon=1/12,     # 1 month
    confidence_level=0.05  # 5% VaR
)

print(f"5% VaR: ${risk_metrics['VaR']:,.0f}")
print(f"Expected Shortfall: ${risk_metrics['Expected_Shortfall']:,.0f}")
```

## Examples

The `examples/` directory contains comprehensive demonstrations:

- `basic_ou_example.py`: Core OU process simulation and analysis
- `vasicek_example.py`: Interest rate modeling and bond pricing
- `commodity_example.py`: Commodity pricing, options, and risk analysis

Run examples with:
```bash
python examples/basic_ou_example.py
python examples/vasicek_example.py
python examples/commodity_example.py
```

## Mathematical Background

### The Ornstein-Uhlenbeck Process

The OU process is defined by the stochastic differential equation:

```
dx_t = -λ(x_t - μ)dt + σ dW_t
```

Where:
- `λ > 0`: Mean reversion speed
- `μ`: Long-term mean (equilibrium level)  
- `σ > 0`: Volatility
- `W_t`: Standard Wiener process

#### Key Properties

- **Mean**: `E[x_t] = μ + (x_0 - μ)exp(-λt)`
- **Variance**: `Var[x_t] = (σ²/2λ)[1 - exp(-2λt)]`
- **Stationary Variance**: `σ²/(2λ)`
- **Autocorrelation**: `ρ(τ) = exp(-λ|τ|)`
- **Half-life**: `ln(2)/λ`

### Financial Applications

#### Vasicek Interest Rate Model
```
dr_t = κ(θ - r_t)dt + σ dW_t
```

Zero-coupon bond price:
```
P(t,T) = A(t,T) exp(-B(t,T) r_t)
```

Where `B(t,T) = [1-exp(-κ(T-t))]/κ` and `A(t,T)` involves the risk-neutral drift adjustment.

#### Mean-Reverting Commodity Prices
```
dS_t = κ(θ - S_t)dt + σ dW_t  
```

Futures price:
```
F(t,T) = θ + (S_t - θ)exp(-κ(T-t))
```

## Testing

Run the test suite:
```bash
pytest tests/ -v
```

## API Reference

### Core Classes

- `OrnsteinUhlenbeck`: Main OU process implementation
- `VasicekModel`: Interest rate modeling (inherits from OU)  
- `CommodityModel`: Commodity price modeling (inherits from OU)
- `VolatilityModel`: Stochastic volatility modeling

### Pricing Utilities

- `BondPricer`: Bond pricing under mean-reverting rates
- `OptionPricer`: Option pricing approximations
- `RiskMetrics`: Risk management and VaR calculation

### Utility Functions

- `simulate_paths()`: Convenience function for simulation
- `estimate_parameters()`: Parameter estimation from data
- `analyze_mean_reversion()`: Comprehensive mean reversion analysis
- `calibrate_to_yield_curve()`: Yield curve calibration
- `plot_diagnostics()`: Diagnostic plotting

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and add tests
4. Run tests (`pytest tests/`)
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

1. Uhlenbeck, G. E., & Ornstein, L. S. (1930). On the theory of the Brownian motion. Physical review, 36(5), 823-841.

2. Vasicek, O. (1977). An equilibrium characterization of the term structure. Journal of financial economics, 5(2), 177-188.

3. Shreve, S. E. (2004). Stochastic calculus for finance II: Continuous-time models. Springer.

4. Brigo, D., & Mercurio, F. (2006). Interest rate models-theory and practice: with smile, inflation and credit. Springer Science & Business Media.