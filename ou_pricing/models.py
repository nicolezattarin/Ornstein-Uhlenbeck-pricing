"""
Financial models based on the Ornstein-Uhlenbeck process.

This module implements specific financial models that use the OU process,
including interest rate models and commodity price models.
"""

import numpy as np
from typing import Optional, Tuple, Union
from .ou_process import OrnsteinUhlenbeck


class VasicekModel(OrnsteinUhlenbeck):
    """
    Vasicek interest rate model.
    
    The Vasicek model describes the short-term interest rate as:
    dr_t = κ(θ - r_t)dt + σ dW_t
    
    This is equivalent to an OU process with:
    - λ = κ (mean reversion speed)
    - μ = θ (long-term interest rate)
    - σ = σ (volatility)
    """
    
    def __init__(self, kappa: float, theta: float, sigma: float):
        """
        Initialize the Vasicek model.
        
        Parameters
        ----------
        kappa : float
            Mean reversion speed (must be positive)
        theta : float
            Long-term interest rate
        sigma : float
            Volatility (must be positive)
        """
        super().__init__(lambda_=kappa, mu=theta, sigma=sigma)
        self.kappa = kappa
        self.theta = theta
    
    def zero_coupon_bond_price(
        self,
        r0: float,
        T: float,
        face_value: float = 1.0
    ) -> float:
        """
        Price of a zero-coupon bond under the Vasicek model.

        The Vasicek short rate model follows:
            dr_t = κ(θ − r_t)dt + σ dW_t

        Under this model, the price of a zero-coupon bond with maturity T is:
            P(0,T) = A(T) * exp(−B(T) * r0)

        where
            B(T) = (1 − exp(−κT)) / κ

            A(T) = exp( (θ − σ²/(2κ²)) * (B(T) − T)
                    − (σ²/(4κ)) * B(T)² )

        Parameters
        ----------
        r0 : float
            Current short rate.
        T : float
            Time to maturity.
        face_value : float, default=1.0
            Face value of the bond.
            
        Returns
        -------
        price : float
            Bond price at time 0.
        """
        B_T = (1 - np.exp(-self.kappa * T)) / self.kappa
        A_T = np.exp(
            (self.theta - self.sigma**2 / (2 * self.kappa**2)) * (B_T - T) -
            (self.sigma**2 / (4 * self.kappa)) * B_T**2
        )
        
        return face_value * A_T * np.exp(-B_T * r0)

        
    def bond_yield(self, r0: float, T: float) -> float:
        """
        Yield to maturity of a zero-coupon bond.
        
        For a zero-coupon bond with price P(0,T), the yield to maturity y(T) is:
        
        y(T) = -ln(P(0,T)) / T
        
        Where P(0,T) is calculated using the Vasicek model formula.
        
        Parameters
        ----------
        r0 : float
            Current short rate
        T : float
            Time to maturity
                
        Returns
        -------
        yield : float
            Yield to maturity (continuously compounded)
        """
        price = self.zero_coupon_bond_price(r0, T)
        return -np.log(price) / T
    
    def yield_curve(
        self,
        r0: float,
        maturities: np.ndarray
    ) -> np.ndarray:
        """
        Generate the yield curve.
        
        Parameters
        ----------
        r0 : float
            Current short rate
        maturities : array_like
            Time to maturities
            
        Returns
        -------
        yields : np.ndarray
            Yields for each maturity
        """
        return np.array([self.bond_yield(r0, T) for T in maturities])
    
    def simulate_rates_and_bonds(
        self,
        T: float,
        n_steps: int,
        r0: float,
        bond_maturity: float,
        n_paths: int = 1,
        random_state: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Simulate interest rates and corresponding bond prices.
        
        Parameters
        ----------
        T : float
            Simulation horizon
        n_steps : int
            Number of time steps
        r0 : float
            Initial interest rate
        bond_maturity : float
            Maturity of the bond to track
        n_paths : int, default=1
            Number of paths to simulate
        random_state : int, optional
            Random seed
            
        Returns
        -------
        times : np.ndarray
            Time points
        rates : np.ndarray
            Simulated interest rate paths
        bond_prices : np.ndarray
            Corresponding bond prices
        """
        # rates can be simulated as a OU process
        rates, times = self.simulate(T, n_steps, r0, n_paths, random_state)

        # Calculate bond prices at each time point for each path
        bond_prices = np.zeros_like(rates)
        for i, t in enumerate(times):
            remaining_maturity = max(0, bond_maturity - t)
            if remaining_maturity > 0:
                for j in range(n_paths):
                    bond_prices[i, j] = self.zero_coupon_bond_price(
                        rates[i, j], remaining_maturity
                    )
            else:
                bond_prices[i, :] = 1.0  # Bond matures
                
        return times, rates, bond_prices


class CommodityModel(OrnsteinUhlenbeck):
    """
    Mean-reverting commodity price model.
    
    Models commodity prices as:
    dS_t = κ(θ - S_t)dt + σ dW_t
    
    Where:
    - κ is the mean reversion speed
    - θ is the long-term equilibrium price
    - σ is the volatility
    """
    
    def __init__(self, kappa: float, theta: float, sigma: float):
        """
        Initialize the commodity price model.
        
        Parameters
        ----------
        kappa : float
            Mean reversion speed (must be positive)
        theta : float
            Long-term equilibrium price
        sigma : float
            Volatility (must be positive)
        """
        if theta <= 0:
            raise ValueError("Long-term price (theta) must be positive")
            
        super().__init__(lambda_=kappa, mu=theta, sigma=sigma)
        self.kappa = kappa
        self.theta = theta
    
    def futures_price(
        self,
        S0: float,
        T: float,
        storage_cost: float = 0.0,
        convenience_yield: float = 0.0
    ) -> float:
        """
        Futures price under mean-reverting dynamics.
        
        Parameters
        ----------
        S0 : float
            Current spot price
        T : float
            Time to maturity
        storage_cost : float, default=0.0
            Storage cost rate
        convenience_yield : float, default=0.0
            Convenience yield rate
            
        Returns
        -------
        futures_price : float
            Theoretical futures price
        """
        adjusted_theta = self.theta + (storage_cost - convenience_yield) / self.kappa
        
        return adjusted_theta + (S0 - adjusted_theta) * np.exp(-self.kappa * T)
    
    def option_price_approximation(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        option_type: str = "call"
    ) -> float:
        """
        Approximate option price using modified Black-Scholes.
        
        This is a rough approximation that uses the integrated variance
        of the OU process.
        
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
        option_type : str, default="call"
            Option type ("call" or "put")
            
        Returns
        -------
        option_price : float
            Approximate option price
        """
        from scipy.stats import norm
        
        # Forward price (assuming no storage costs/convenience yield)
        F = self.theta + (S0 - self.theta) * np.exp(-self.kappa * T)
        
        # Integrated variance for OU process
        integrated_var = (self.sigma**2 / (2 * self.kappa)) * (
            1 - np.exp(-2 * self.kappa * T)
        )
        vol = np.sqrt(integrated_var / T)
        
        # Modified Black-Scholes
        d1 = (np.log(F / K) + 0.5 * vol**2 * T) / (vol * np.sqrt(T))
        d2 = d1 - vol * np.sqrt(T)
        
        discount_factor = np.exp(-r * T)
        
        if option_type.lower() == "call":
            return discount_factor * (F * norm.cdf(d1) - K * norm.cdf(d2))
        elif option_type.lower() == "put":
            return discount_factor * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
        else:
            raise ValueError("option_type must be 'call' or 'put'")


class VolatilityModel:
    """
    Mean-reverting stochastic volatility model (CIR-type).
    
    Models volatility as:
    dσ²_t = κ(θ - σ²_t)dt + ξ√σ²_t dW_t

    where 
    - dt is the time increment
    - σ²_t is the instantaneous variance
    - ξ is the volatility of volatility
    - dW_t is a Wiener process (Brownian motion)

    This is a square-root process that ensures volatility stays positive.
    """
    
    def __init__(self, kappa: float, theta: float, xi: float):
        """
        Initialize the volatility model.
        
        Parameters
        ----------
        kappa : float
            Mean reversion speed
        theta : float
            Long-term variance level
        xi : float
            Volatility of volatility
        """
        if kappa <= 0:
            raise ValueError("Mean reversion speed (kappa) must be positive")
        if theta <= 0:
            raise ValueError("Long-term variance (theta) must be positive")
        if xi <= 0:
            raise ValueError("Vol-of-vol (xi) must be positive")
        if 2 * kappa * theta <= xi**2:
            raise ValueError("Feller condition not satisfied: 2*kappa*theta > xi^2")
            
        self.kappa = kappa
        self.theta = theta
        self.xi = xi
    
    def simulate(
        self,
        T: float,
        n_steps: int,
        v0: float,
        n_paths: int = 1,
        random_state: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate volatility paths using Euler-Maruyama scheme.
        
        Parameters
        ----------
        T : float
            Time horizon
        n_steps : int
            Number of time steps
        v0 : float
            Initial variance
        n_paths : int, default=1
            Number of paths to simulate
        random_state : int, optional
            Random seed
            
        Returns
        -------
        times : np.ndarray
            Time points
        variance_paths : np.ndarray
            Simulated variance paths
        """
        if random_state is not None:
            np.random.seed(random_state)
            
        dt = T / n_steps
        times = np.linspace(0, T, n_steps + 1)
        
        variance_paths = np.zeros((n_steps + 1, n_paths))
        variance_paths[0] = v0
        
        for i in range(n_steps):
            dW = np.random.normal(0, np.sqrt(dt), n_paths)
            
            # Euler-Maruyama with absorption at zero
            drift = self.kappa * (self.theta - variance_paths[i])
            diffusion = self.xi * np.sqrt(np.maximum(variance_paths[i], 0))
            
            variance_paths[i + 1] = np.maximum(
                variance_paths[i] + drift * dt + diffusion * dW,
                0.0  # Absorbing barrier at zero
            )

        return variance_paths, times

    def __repr__(self) -> str:
        return f"VolatilityModel(κ={self.kappa:.3f}, θ={self.theta:.3f}, ξ={self.xi:.3f})"