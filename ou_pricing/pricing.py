"""
Pricing utilities for mean-reverting processes.

This module provides pricing functions for various financial instruments
based on Ornstein-Uhlenbeck and related processes.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from typing import Optional, Dict, Any, Callable
from .models import VasicekModel, CommodityModel


class BondPricer:
    """
    Bond pricing utilities for mean-reverting interest rate models.
    """
    
    @staticmethod
    def vasicek_bond_price(
        r0: float,
        T: float,
        kappa: float,
        theta: float,
        sigma: float,
        face_value: float = 1.0
    ) -> float:
        """
        Price a zero-coupon bond under the Vasicek model.
        
        Parameters
        ----------
        r0 : float
            Current short rate
        T : float
            Time to maturity
        kappa : float
            Mean reversion speed
        theta : float
            Long-term interest rate
        sigma : float
            Volatility
        face_value : float, default=1.0
            Face value of the bond
            
        Returns
        -------
        price : float
            Bond price
        """
        model = VasicekModel(kappa, theta, sigma)
        return model.zero_coupon_bond_price(r0, T, face_value)
    
    @staticmethod
    def coupon_bond_price(
        r0: float,
        coupon_times: np.ndarray,
        coupon_amounts: np.ndarray,
        kappa: float,
        theta: float,
        sigma: float,
        face_value: float = 1.0
    ) -> float:
        """
        Price a coupon-bearing bond under the Vasicek model.
        
        Parameters
        ----------
        r0 : float
            Current short rate
        coupon_times : array_like
            Times at which coupons are paid
        coupon_amounts : array_like
            Coupon amounts at each payment date
        kappa : float
            Mean reversion speed
        theta : float
            Long-term interest rate
        sigma : float
            Volatility
        face_value : float, default=1.0
            Face value of the bond (paid at maturity)
            
        Returns
        -------
        price : float
            Bond price
        """
        model = VasicekModel(kappa, theta, sigma)
        
        # Price as sum of discounted cash flows
        total_price = 0.0
        
        # Price coupon payments
        for t, coupon in zip(coupon_times, coupon_amounts):
            if t > 0:
                total_price += coupon * model.zero_coupon_bond_price(r0, t)
        
        # Price face value payment at maturity
        if len(coupon_times) > 0:
            maturity = max(coupon_times)
            total_price += face_value * model.zero_coupon_bond_price(r0, maturity)
        
        return total_price
    
    @staticmethod
    def bond_duration(
        r0: float,
        coupon_times: np.ndarray,
        coupon_amounts: np.ndarray,
        kappa: float,
        theta: float,
        sigma: float,
        face_value: float = 1.0
    ) -> float:
        """
        Calculate modified duration of a bond under the Vasicek model.
        
        Parameters
        ----------
        r0 : float
            Current short rate
        coupon_times : array_like
            Times at which coupons are paid
        coupon_amounts : array_like
            Coupon amounts at each payment date
        kappa : float
            Mean reversion speed
        theta : float
            Long-term interest rate
        sigma : float
            Volatility
        face_value : float, default=1.0
            Face value of the bond
            
        Returns
        -------
        duration : float
            Modified duration
        """
        # Calculate price and price sensitivity
        base_price = BondPricer.coupon_bond_price(
            r0, coupon_times, coupon_amounts, kappa, theta, sigma, face_value
        )
        
        # Small rate shock
        dr = 0.0001
        shocked_price = BondPricer.coupon_bond_price(
            r0 + dr, coupon_times, coupon_amounts, kappa, theta, sigma, face_value
        )
        
        # Modified duration approximation
        duration = -(shocked_price - base_price) / (base_price * dr)
        
        return duration


class OptionPricer:
    """
    Option pricing for mean-reverting underlying assets.
    """
    
    @staticmethod
    def commodity_option_black_scholes_approx(
        S0: float,
        K: float,
        T: float,
        r: float,
        kappa: float,
        theta: float,
        sigma: float,
        option_type: str = "call"
    ) -> Dict[str, float]:
        """
        Approximate option price for mean-reverting commodity using Black-Scholes.
        
        Parameters
        ----------
        S0 : float
            Current spot price
        K : float
            Strike price
        T : float
            Time to expiry
        r : float
            Risk-free rate
        kappa : float
            Mean reversion speed
        theta : float
            Long-term price level
        sigma : float
            Volatility
        option_type : str, default="call"
            Option type ("call" or "put")
            
        Returns
        -------
        results : dict
            Dictionary with 'price', 'delta', 'gamma', 'theta', 'vega'
        """
        model = CommodityModel(kappa, theta, sigma)
        
        # Forward price
        F = model.futures_price(S0, T)
        
        # Effective volatility
        var_integral = (sigma**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * T))
        eff_vol = np.sqrt(var_integral / T)
        
        # Black-Scholes formula with forward price
        d1 = (np.log(F / K) + 0.5 * eff_vol**2 * T) / (eff_vol * np.sqrt(T))
        d2 = d1 - eff_vol * np.sqrt(T)
        
        discount = np.exp(-r * T)
        
        if option_type.lower() == "call":
            price = discount * (F * norm.cdf(d1) - K * norm.cdf(d2))
            delta = np.exp(-kappa * T) * discount * norm.cdf(d1)
        elif option_type.lower() == "put":
            price = discount * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
            delta = np.exp(-kappa * T) * discount * (norm.cdf(d1) - 1)
        else:
            raise ValueError("option_type must be 'call' or 'put'")
        
        # Greeks (approximate)
        phi_d1 = norm.pdf(d1)
        gamma = discount * np.exp(-kappa * T) * phi_d1 / (S0 * eff_vol * np.sqrt(T))
        theta = -discount * (F * phi_d1 * eff_vol / (2 * np.sqrt(T)) + 
                           r * K * norm.cdf(d2 if option_type.lower() == "call" else -d2))
        vega = discount * F * phi_d1 * np.sqrt(T)
        
        return {
            'price': price,
            'delta': delta,
            'gamma': gamma,
            'theta': theta / 365,  # Per day
            'vega': vega / 100     # Per 1% vol change
        }
    
    @staticmethod
    def bond_option_price(
        r0: float,
        K: float,
        T_option: float,
        T_bond: float,
        kappa: float,
        theta: float,
        sigma: float,
        option_type: str = "call"
    ) -> float:
        """
        Price an option on a zero-coupon bond under the Vasicek model.
        
        Parameters
        ----------
        r0 : float
            Current short rate
        K : float
            Strike price
        T_option : float
            Option expiry time
        T_bond : float
            Bond maturity time (must be >= T_option)
        kappa : float
            Mean reversion speed
        theta : float
            Long-term interest rate
        sigma : float
            Volatility
        option_type : str, default="call"
            Option type ("call" or "put")
            
        Returns
        -------
        price : float
            Option price
        """
        if T_bond <= T_option:
            raise ValueError("Bond maturity must be greater than option expiry")
        
        model = VasicekModel(kappa, theta, sigma)
        
        # Time to bond maturity from option expiry
        tau = T_bond - T_option
        
        # Bond price volatility parameters
        B_tau = (1 - np.exp(-kappa * tau)) / kappa
        sigma_P = sigma * B_tau * np.sqrt((1 - np.exp(-2 * kappa * T_option)) / (2 * kappa))
        
        # Forward bond price
        current_bond_price = model.zero_coupon_bond_price(r0, T_bond)
        forward_bond_price = current_bond_price / model.zero_coupon_bond_price(r0, T_option)
        
        # Black's formula
        d1 = (np.log(forward_bond_price / K) + 0.5 * sigma_P**2) / sigma_P
        d2 = d1 - sigma_P
        
        option_bond_price = model.zero_coupon_bond_price(r0, T_option)
        
        if option_type.lower() == "call":
            return option_bond_price * (forward_bond_price * norm.cdf(d1) - K * norm.cdf(d2))
        elif option_type.lower() == "put":
            return option_bond_price * (K * norm.cdf(-d2) - forward_bond_price * norm.cdf(-d1))
        else:
            raise ValueError("option_type must be 'call' or 'put'")


class RiskMetrics:
    """
    Risk management utilities for mean-reverting processes.

    This class provides tools for calculating risk metrics such as Value at Risk (VaR),
    Expected Shortfall (ES), and portfolio-level VaR for assets that follow a mean-reverting 
    stochastic process, specifically the Ornstein-Uhlenbeck (OU) process.

    Theoretical Background:
    -----------------------
    1. Ornstein-Uhlenbeck (OU) Process:
       - The OU process is a continuous-time stochastic process that exhibits mean reversion.
       - Dynamics: dX_t = λ(μ - X_t) dt + σ dW_t
           where:
             λ   : speed of mean reversion
             μ   : long-term mean level
             σ   : volatility of the process
             W_t : standard Brownian motion
       - Rationale: Many financial variables, such as interest rates, volatility, or spreads,
         tend to revert to a long-term average rather than drift indefinitely. The OU process 
         captures this behavior, making it more realistic for risk modeling than a simple 
         Geometric Brownian Motion in these cases.

    2. Value at Risk (VaR):
       - VaR at a confidence level α represents the worst expected loss over a given time 
         horizon that will not be exceeded with probability 1 - α.
       - For mean-reverting assets, VaR is estimated by Monte Carlo simulation of the OU 
         process to account for the stochastic evolution of the asset value.
       - Expected Shortfall (Conditional VaR) complements VaR by averaging losses that exceed 
         the VaR threshold, providing information on the tail risk.

    3. Portfolio VaR:
       - For a portfolio of correlated mean-reverting assets, portfolio VaR accounts for:
           a) Individual asset volatilities over the horizon, derived from OU parameters.
           b) Correlation between assets, which affects diversification benefits.
       - The portfolio volatility is computed using the variance-covariance matrix, then scaled 
         by the positions to obtain a portfolio-level VaR.
       - Diversification benefit quantifies the reduction in risk due to imperfect correlations 
         among assets, i.e., the difference between the sum of individual VaRs and the portfolio VaR.

    Reasoning Behind Usage:
    -----------------------
    - Using OU-based VaR allows capturing realistic dynamics for assets that revert to a long-term mean.
    - Monte Carlo simulations provide a flexible approach to estimate risk metrics under 
      non-linear and non-normal distributions induced by mean-reversion.
    - Portfolio-level computations using correlations ensure that risk aggregation reflects
      diversification effects, which is crucial for risk management and regulatory reporting.

    References:
    -----------
    - Hull, J.C., "Options, Futures, and Other Derivatives", Chapter on Interest Rate Models.
    - Glasserman, P., "Monte Carlo Methods in Financial Engineering".
    - Jorion, P., "Value at Risk: The New Benchmark for Managing Financial Risk".
    """

    @staticmethod 
    def value_at_risk(
        current_value: float,
        ou_params: Dict[str, float],
        time_horizon: float,
        confidence_level: float = 0.05,
        n_simulations: int = 10000
    ) -> Dict[str, float]:
        """
        Calculate Value at Risk for a mean-reverting process.

        Parameters
        ----------
        current_value : float
            Current value of the asset
        ou_params : dict
            OU process parameters {'lambda': ..., 'mu': ..., 'sigma': ...}
        time_horizon : float
            Time horizon for VaR calculation
        confidence_level : float, default=0.05
            Confidence level (e.g., 0.05 for 5% VaR)
        n_simulations : int, default=10000
            Number of Monte Carlo simulations

        Returns
        -------
        risk_metrics : dict
            Dictionary with VaR, Expected Shortfall, and other metrics

        Notes
        -----
        The PnL is computed as `final_values - current_value` for each Monte Carlo path. 
        This is because:

        1. `final_values` represents the simulated asset values at the end of the time horizon.
        2. Subtracting `current_value` gives the profit or loss (PnL) for each path:
            PnL = X_T - X_0
        where X_0 is the current value and X_T is the simulated future value.
        3. This produces a distribution of potential gains and losses.
        4. Risk metrics (VaR, Expected Shortfall, Max Loss) are calculated from this PnL distribution,
        ensuring that the reported risk reflects **actual potential financial loss**, not raw asset prices.
        5. Using Monte Carlo simulation allows capturing the stochastic and mean-reverting nature
        of the OU process, providing realistic estimates of extreme losses.
        """
        from .ou_process import OrnsteinUhlenbeck

        model = OrnsteinUhlenbeck(ou_params['lambda'], ou_params['mu'], ou_params['sigma'])

        # Simulate final values
        paths, _ = model.simulate(
            T=time_horizon,
            n_steps=1,
            x0=current_value,
            n_paths=n_simulations
        )

        # Compute profit and loss (PnL) for each simulated path
        final_values = paths[-1, :]
        pnl = final_values - current_value  # PnL = final simulated value - current value

        # Calculate risk metrics
        var = np.percentile(pnl, confidence_level * 100)
        expected_shortfall = pnl[pnl <= var].mean()

        return {
            'VaR': -var,  # Negative for loss
            'Expected_Shortfall': -expected_shortfall,
            'Max_Loss': -pnl.min(),
            'Max_Gain': pnl.max(),
            'Mean_PnL': pnl.mean(),
            'Volatility_PnL': pnl.std()
        }

        
    @staticmethod
    def portfolio_var(
        positions: np.ndarray,
        current_values: np.ndarray,
        ou_params_list: list,
        correlation_matrix: np.ndarray,
        time_horizon: float,
        confidence_level: float = 0.05
    ) -> Dict[str, float]:
        """
        Calculate portfolio VaR with correlated mean-reverting assets.
        
        Parameters
        ----------
        positions : array_like
            Position sizes in each asset
        current_values : array_like
            Current values of each asset
        ou_params_list : list
            List of OU parameters for each asset
        correlation_matrix : array_like
            Correlation matrix between assets
        time_horizon : float
            Time horizon for VaR calculation
        confidence_level : float, default=0.05
            Confidence level
            
        Returns
        -------
        portfolio_risk : dict
            Portfolio risk metrics
        """
        n_assets = len(positions)
        
        if len(current_values) != n_assets:
            raise ValueError("Positions and values must have same length")
        if len(ou_params_list) != n_assets:
            raise ValueError("Must provide OU parameters for each asset")
        if correlation_matrix.shape != (n_assets, n_assets):
            raise ValueError("Correlation matrix dimension mismatch")
        
        # Calculate individual asset risks
        individual_vars = np.zeros(n_assets)
        individual_vols = np.zeros(n_assets)
        
        for i, params in enumerate(ou_params_list):
            # Variance at time horizon
            lambda_i = params['lambda']
            sigma_i = params['sigma']
            
            var_t = (sigma_i**2 / (2 * lambda_i)) * (1 - np.exp(-2 * lambda_i * time_horizon))
            individual_vols[i] = np.sqrt(var_t)
            individual_vars[i] = norm.ppf(confidence_level) * individual_vols[i]
        
        # Portfolio volatility
        position_values = positions * current_values
        weights = position_values / np.sum(np.abs(position_values))
        
        portfolio_vol = np.sqrt(
            weights.T @ (individual_vols[:, None] * individual_vols[None, :] * correlation_matrix) @ weights
        )
        
        portfolio_var = norm.ppf(confidence_level) * portfolio_vol * np.sum(np.abs(position_values))
        
        return {
            'Portfolio_VaR': -portfolio_var,
            'Portfolio_Volatility': portfolio_vol,
            'Individual_VaRs': -individual_vars,
            'Diversification_Benefit': np.sum(np.abs(individual_vars)) - np.abs(portfolio_var)
        }