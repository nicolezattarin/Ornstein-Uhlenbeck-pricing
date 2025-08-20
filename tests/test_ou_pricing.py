"""
Test suite for the OU pricing package.
"""

import pytest
import numpy as np
from ou_pricing import (
    OrnsteinUhlenbeck, VasicekModel, CommodityModel, 
    BondPricer, OptionPricer, simulate_paths, estimate_parameters
)


class TestOrnsteinUhlenbeck:
    """Test the core OU process implementation."""
    
    def test_initialization(self):
        """Test OU process initialization."""
        ou = OrnsteinUhlenbeck(lambda_=0.5, mu=1.0, sigma=0.2)
        assert ou.lambda_ == 0.5
        assert ou.mu == 1.0
        assert ou.sigma == 0.2
        
    def test_invalid_parameters(self):
        """Test that invalid parameters raise errors."""
        with pytest.raises(ValueError):
            OrnsteinUhlenbeck(lambda_=-0.1, mu=0, sigma=1)  # Negative lambda
        with pytest.raises(ValueError):
            OrnsteinUhlenbeck(lambda_=0.5, mu=0, sigma=-1)  # Negative sigma
    
    def test_simulation(self):
        """Test path simulation."""
        ou = OrnsteinUhlenbeck(lambda_=0.5, mu=1.0, sigma=0.2)
        times, paths = ou.simulate(T=1.0, n_steps=100, x0=0.0, n_paths=10, random_state=42)
        
        assert len(times) == 101
        assert paths.shape == (101, 10)
        assert paths[0, 0] == 0.0  # Initial condition
        
    def test_theoretical_properties(self):
        """Test theoretical mean and variance calculations."""
        ou = OrnsteinUhlenbeck(lambda_=0.5, mu=1.0, sigma=0.2)
        
        # At t=0
        assert ou.mean(0, x0=0.5) == 0.5
        assert ou.variance(0) == 0.0
        
        # At large t (should approach stationary)
        large_t = 10.0
        stat_var = ou.stationary_variance()
        assert abs(ou.variance(large_t) - stat_var) < 0.001
        assert abs(ou.mean(large_t, x0=0.5) - ou.mu) < 0.01
    
    def test_autocorrelation(self):
        """Test autocorrelation function."""
        ou = OrnsteinUhlenbeck(lambda_=0.5, mu=1.0, sigma=0.2)
        
        assert ou.autocorrelation(0) == 1.0
        assert abs(ou.autocorrelation(np.log(2)/0.5) - 0.5) < 0.001  # Half-life
    
    def test_density(self):
        """Test probability density function."""
        ou = OrnsteinUhlenbeck(lambda_=0.5, mu=1.0, sigma=0.2)
        
        x = np.linspace(-1, 3, 100)
        density = ou.density(x, t=1.0, x0=0.0)
        
        assert len(density) == len(x)
        assert np.all(density >= 0)
        assert abs(np.trapezoid(density, x) - 1.0) < 0.01  # Should integrate to 1


class TestVasicekModel:
    """Test the Vasicek interest rate model."""
    
    def test_initialization(self):
        """Test Vasicek model initialization."""
        vasicek = VasicekModel(kappa=0.3, theta=0.05, sigma=0.01)
        assert vasicek.kappa == 0.3
        assert vasicek.theta == 0.05
        assert vasicek.sigma == 0.01
    
    def test_bond_pricing(self):
        """Test zero-coupon bond pricing."""
        vasicek = VasicekModel(kappa=0.3, theta=0.05, sigma=0.01)
        
        # At T=0, price should be face value
        price_0 = vasicek.zero_coupon_bond_price(r0=0.05, T=0.0)
        assert abs(price_0 - 1.0) < 1e-10
        
        # At positive T, price should be less than face value (assuming positive rates)
        price_1 = vasicek.zero_coupon_bond_price(r0=0.05, T=1.0)
        assert 0 < price_1 < 1.0
    
    def test_yield_calculation(self):
        """Test bond yield calculation."""
        vasicek = VasicekModel(kappa=0.3, theta=0.05, sigma=0.01)
        
        # Yield should equal initial rate for instantaneous maturity
        yield_0 = vasicek.bond_yield(r0=0.05, T=0.001)
        assert abs(yield_0 - 0.05) < 0.001
    
    def test_yield_curve(self):
        """Test yield curve generation."""
        vasicek = VasicekModel(kappa=0.3, theta=0.05, sigma=0.01)
        
        maturities = np.array([1, 5, 10])
        yields = vasicek.yield_curve(r0=0.03, maturities=maturities)
        
        assert len(yields) == len(maturities)
        assert np.all(yields > 0)  # Yields should be positive


class TestCommodityModel:
    """Test the commodity pricing model."""
    
    def test_initialization(self):
        """Test commodity model initialization."""
        commodity = CommodityModel(kappa=0.5, theta=80.0, sigma=15.0)
        assert commodity.kappa == 0.5
        assert commodity.theta == 80.0
        assert commodity.sigma == 15.0
    
    def test_invalid_theta(self):
        """Test that negative theta raises error."""
        with pytest.raises(ValueError):
            CommodityModel(kappa=0.5, theta=-10.0, sigma=15.0)
    
    def test_futures_pricing(self):
        """Test futures price calculation."""
        commodity = CommodityModel(kappa=0.5, theta=80.0, sigma=15.0)
        
        # At T=0, futures should equal spot
        fut_0 = commodity.futures_price(S0=75.0, T=0.0)
        assert abs(fut_0 - 75.0) < 1e-10
        
        # At large T, futures should approach long-term mean
        fut_large = commodity.futures_price(S0=75.0, T=100.0)
        assert abs(fut_large - 80.0) < 0.01


class TestBondPricer:
    """Test bond pricing utilities."""
    
    def test_vasicek_bond_price(self):
        """Test Vasicek bond pricing."""
        price = BondPricer.vasicek_bond_price(
            r0=0.05, T=1.0, kappa=0.3, theta=0.05, sigma=0.01
        )
        assert 0 < price < 1.0
    
    def test_coupon_bond_price(self):
        """Test coupon bond pricing."""
        coupon_times = np.array([0.5, 1.0])
        coupon_amounts = np.array([25.0, 25.0])  # $25 semi-annual coupons
        
        price = BondPricer.coupon_bond_price(
            r0=0.05, 
            coupon_times=coupon_times,
            coupon_amounts=coupon_amounts,
            kappa=0.3, theta=0.05, sigma=0.01,
            face_value=1000.0
        )
        
        assert price > 0
        assert price < 1100  # Should be reasonable given coupons


class TestOptionPricer:
    """Test option pricing utilities."""
    
    def test_commodity_option_pricing(self):
        """Test commodity option pricing."""
        result = OptionPricer.commodity_option_black_scholes_approx(
            S0=75.0, K=80.0, T=1.0, r=0.03,
            kappa=0.5, theta=80.0, sigma=15.0,
            option_type="call"
        )
        
        assert 'price' in result
        assert 'delta' in result
        assert 'gamma' in result
        assert result['price'] > 0
        assert 0 <= result['delta'] <= 1
        assert result['gamma'] >= 0
    
    def test_put_call_parity_approx(self):
        """Test approximate put-call parity."""
        call_result = OptionPricer.commodity_option_black_scholes_approx(
            S0=75.0, K=80.0, T=1.0, r=0.03,
            kappa=0.5, theta=80.0, sigma=15.0,
            option_type="call"
        )
        
        put_result = OptionPricer.commodity_option_black_scholes_approx(
            S0=75.0, K=80.0, T=1.0, r=0.03,
            kappa=0.5, theta=80.0, sigma=15.0,
            option_type="put"
        )
        
        # Approximate put-call parity (will not be exact due to mean reversion)
        # C - P ≈ F - K*e^(-rT)
        from ou_pricing import CommodityModel
        commodity = CommodityModel(0.5, 80.0, 15.0)
        forward = commodity.futures_price(75.0, 1.0)
        
        theoretical_diff = forward - 80.0 * np.exp(-0.03 * 1.0)
        actual_diff = call_result['price'] - put_result['price']
        
        # Should be reasonably close
        assert abs(actual_diff - theoretical_diff) < 5.0


class TestUtilities:
    """Test utility functions."""
    
    def test_simulate_paths(self):
        """Test path simulation utility."""
        times, paths = simulate_paths(
            lambda_=0.5, mu=1.0, sigma=0.2,
            T=1.0, n_steps=100, n_paths=5, random_state=42
        )
        
        assert len(times) == 101
        assert paths.shape == (101, 5)
    
    def test_parameter_estimation_mle(self):
        """Test MLE parameter estimation."""
        # Generate synthetic data
        ou = OrnsteinUhlenbeck(lambda_=0.5, mu=1.0, sigma=0.2)
        times, paths = ou.simulate(T=10.0, n_steps=1000, x0=0.5, n_paths=1, random_state=42)
        
        # Estimate parameters
        dt = 10.0 / 1000
        estimated = estimate_parameters(paths[:, 0], dt, method='mle')
        
        # Should be reasonably close to true values
        assert abs(estimated['lambda'] - 0.5) < 0.2
        assert abs(estimated['mu'] - 1.0) < 0.3
        assert abs(estimated['sigma'] - 0.2) < 0.1
        assert 'log_likelihood' in estimated
    
    def test_parameter_estimation_ols(self):
        """Test OLS parameter estimation."""
        # Generate synthetic data
        ou = OrnsteinUhlenbeck(lambda_=0.5, mu=1.0, sigma=0.2)
        times, paths = ou.simulate(T=10.0, n_steps=1000, x0=0.5, n_paths=1, random_state=42)
        
        # Estimate parameters
        dt = 10.0 / 1000
        estimated = estimate_parameters(paths[:, 0], dt, method='ols')
        
        # Should be reasonably close to true values
        assert abs(estimated['lambda'] - 0.5) < 0.3
        assert abs(estimated['mu'] - 1.0) < 0.5
        assert abs(estimated['sigma'] - 0.2) < 0.2


if __name__ == "__main__":
    pytest.main([__file__])