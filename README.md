<p align="center">
  <img src="assets/cover.png" alt="Cover: random paths converging to their long-term mean" width="100%" />
</p>

# Ornstein-Uhlenbeck Pricing

A Python package to simulate mean-reverting processes and to price financial instruments that depend on them. It is built around the Ornstein-Uhlenbeck (OU) process, which describes quantities that tend to return to a long-term mean, such as interest rates, commodity prices and volatility.

```math
dX_t = \lambda(\mu - X_t)\,dt + \sigma\,dW_t
```

The theory and its applications in finance are explained in [BACKGROUND.md](BACKGROUND.md).

## Features

| Area | What you can do | Code |
| --- | --- | --- |
| Estimation | Fit the parameters to data, with maximum likelihood or least squares | `estimate_parameters` |
| Interest rates | Price zero-coupon bonds and build yield curves | `VasicekModel` |
| Bonds | Price zero-coupon and coupon bonds in the Vasicek model | `BondPricer` |
| Options | Price options on mean-reverting assets, with an approximation | `OptionPricer` |
| Risk | Compute Value at Risk for one asset or a portfolio | `RiskMetrics` |

The package also simulates exact OU paths, and computes their theoretical statistics and density.

## Getting started

```bash
git clone https://github.com/nicolezattarin/Ornstein-Uhlenbeck-pricing.git
cd Ornstein-Uhlenbeck-pricing
pip install numpy scipy pandas matplotlib seaborn tqdm
```

Run Python from this folder, so that it can find the `ou_pricing` package.

> [!IMPORTANT]
> **Known issue.** The package currently fails to import, because `ou_pricing/__init__.py` expects two classes, `CommodityModel` and `VolatilityModel`, that are missing from `ou_pricing/models.py`.

## The OU process

The figure shows 500 paths simulated with `λ = 0.5`, `μ = 2.0` and `σ = 0.3`, over 10 units of time and 1,000 steps. The paths move towards the long-term mean, and their distribution and variance become stable.

<p align="center">
  <img src="imgs/basicOUprocess.png" alt="Simulated OU paths with their distribution and variance over time" width="800" />
</p>

The half-life is the time the process needs, on average, to cover half of the distance to its mean. The simulations confirm the theoretical value, `ln(2)/λ`:

<p align="center">
  <img src="imgs/OUdecayLaw.png" alt="Half-life for different values of lambda" width="800" />
</p>

### Estimate the parameters from data

```python
from ou_pricing import estimate_parameters, analyze_mean_reversion

dt = 1/252  # daily data, with time in years

estimated = estimate_parameters(price_data, dt, method='mle')
print(f"Mean reversion speed: {estimated['lambda']:.3f}")
print(f"Long-term mean: {estimated['mu']:.3f}")
print(f"Volatility: {estimated['sigma']:.3f}")

analysis = analyze_mean_reversion(price_data, dt)
print(f"Half-life: {analysis['half_life'] * 252:.1f} trading days")
print(f"Is mean-reverting: {analysis['is_mean_reverting']}")
```

## The Vasicek model

The Vasicek model applies the OU process to the short-term interest rate:

```math
dr_t = \kappa(\theta - r_t)\,dt + \sigma\,dW_t
```

```python
import numpy as np
from ou_pricing import VasicekModel

vasicek = VasicekModel(kappa=0.3, theta=0.05, sigma=0.01)

# Price of a 10-year zero-coupon bond
price = vasicek.zero_coupon_bond_price(r0=0.03, T=10.0)
print(f"{price:.4f}")

# Yield curve
maturities = np.array([1, 2, 5, 10, 20, 30])
yields = vasicek.yield_curve(r0=0.03, maturities=maturities)
for maturity, y in zip(maturities, yields):
    print(f"{maturity:2d}Y: {y:.3%}")
```

This example simulates a 20-year zero-coupon bond. The mean reversion speed is `κ = 0.3`, the long-term rate is `θ = 5%`, the volatility is `σ = 1%`, and the rate starts at 3%.

<p align="center">
  <img src="imgs/OU_Vasicek_sim.png" alt="Simulated short rate and bond price in the Vasicek model" width="800" />
</p>

The next figures show how the yield curve depends on the parameters, first with slow mean reversion and then with fast mean reversion.

<p align="center">
  <img src="imgs/vasicek_kappa01.png" alt="Yield curves with kappa equal to 0.1" width="800" />
  <br />
  <em>Yield curves with κ = 0.1</em>
</p>

<p align="center">
  <img src="imgs/vasicek_kappa1.png" alt="Yield curves with kappa equal to 1" width="800" />
  <br />
  <em>Yield curves with κ = 1</em>
</p>

## Value at Risk

```python
from ou_pricing import RiskMetrics

risk = RiskMetrics.value_at_risk(
    current_value=100.0,   # current price of the asset
    ou_params={'lambda': 0.5, 'mu': 100.0, 'sigma': 10.0},
    time_horizon=1/12,     # one month
    confidence_level=0.05  # 5% VaR
)

print(f"5% VaR: {risk['VaR']:.2f}")
print(f"Expected shortfall: {risk['Expected_Shortfall']:.2f}")
```

The results refer to one unit of the asset, in the same currency as the price.

## Repository structure

| Path | Content |
| --- | --- |
| [`ou_pricing/`](ou_pricing) | The package |
| [`examples/basic_ou_example.py`](examples/basic_ou_example.py) | Simulation and analysis of the OU process |
| [`examples/vasicek_example.py`](examples/vasicek_example.py) | Interest rates and bond pricing |
| [`notebooks/`](notebooks) | OU process, interest rates, commodities and Value at Risk |
| [`tests/`](tests) | Tests, to run with `pytest` |

## License

Released under the [MIT License](LICENSE).
