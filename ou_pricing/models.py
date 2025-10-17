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
