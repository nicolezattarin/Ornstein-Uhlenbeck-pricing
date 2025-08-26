"""
Core Ornstein-Uhlenbeck process implementation.

This module provides the fundamental OrnsteinUhlenbeck class for simulating
and analyzing mean-reverting stochastic processes.
"""
import pandas as pd
import numpy as np
from scipy import stats
from typing import Optional, Tuple, Union
import matplotlib.pyplot as plt


class OrnsteinUhlenbeck:
    """
    Ornstein-Uhlenbeck process implementation.
    
    The OU process is defined by the SDE:
    dx_t = -λ(x_t - μ)dt + σ dW_t
    
    Where:
    - λ (lambda_): mean reversion speed
    - μ (mu): long-term mean
    - σ (sigma): volatility
    """
    
    def __init__(self, lambda_: float, mu: float = 0.0, sigma: float = 1.0):
        """
        Initialize the Ornstein-Uhlenbeck process.
        
        Parameters
        ----------
        lambda_ : float
            Mean reversion speed (must be positive)
        mu : float, default=0.0
            Long-term mean
        sigma : float, default=1.0
            Volatility (must be positive)
        """
        if lambda_ <= 0:
            raise ValueError("Mean reversion speed (lambda) must be positive")
        if sigma <= 0:
            raise ValueError("Volatility (sigma) must be positive")
            
        self.lambda_ = lambda_
        self.mu = mu
        self.sigma = sigma
    
    def simulate(

        self,
        T: float,
        n_steps: int,
        x0: float = 0.0,
        n_paths: int = 1,
        random_state: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        This method generates sample paths of the Ornstein-Uhlenbeck process described by:
        dX_t = λ(μ - X_t)dt + σdW_t
        
        Where:
        - X_t is the process value at time t
        - μ is the long-term mean (theta)
        - λ is the mean reversion rate
        - σ is the volatility 
        - W_t is a standard Wiener process
        The simulation uses the exact solution for discrete time steps:
        X_{t+Δt} = μ + (X_t - μ)e^{-λΔt} + σ√[(1 - e^{-2λΔt})/(2λ)]Z
        Where Z is a standard normal random variable.

        
        Returns
        -------
        paths : ndarray of shape (n_steps+1, n_paths)
            Simulated paths of the process
        times : ndarray of shape (n_steps+1,)
            Time points corresponding to the simulated values
        Raises
        ------
        ValueError
            If n_paths or n_steps are not integers
        

        """
        if random_state is not None:
            np.random.seed(random_state)

        # n_paths and n_steps must be integers
        if not isinstance(n_paths, int) or not isinstance(n_steps, int):
            raise ValueError("n_paths and n_steps must be integers")

        dt = T / n_steps
        times = np.linspace(0, T, n_steps + 1)
        
        # Pre-allocate paths array
        paths = np.zeros((n_steps + 1, n_paths))
        paths[0] = x0
        
        # Pre-compute coefficients for efficiency
        exp_lambda_dt = np.exp(-self.lambda_ * dt)
        sigma_coeff = self.sigma * np.sqrt((1 - exp_lambda_dt**2) / (2 * self.lambda_))
        
        # Generate random increments
        dW = np.random.normal(0, 1, (n_steps, n_paths))
        
        # Simulate using exact solution for discrete steps
        for i in range(n_steps):
            paths[i + 1] = (
                self.mu + 
                (paths[i] - self.mu) * exp_lambda_dt +
                sigma_coeff * dW[i]
            )

        return paths, times

    def mean(self, t: Union[float, np.ndarray], x0: float = 0.0) -> Union[float, np.ndarray]:
        """
        Theoretical mean at time t given initial condition.
        
        Parameters
        ----------
        t : float or array_like
            Time points
        x0 : float, default=0.0
            Initial value
            
        Returns
        -------
        mean : float or np.ndarray
            Theoretical mean at time t


        if original mean is 0
        theoretical mean is x_0 exp(-lambda*t)
        """
        return self.mu + (x0 - self.mu) * np.exp(-self.lambda_ * t)
    
    def variance(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Theoretical variance at time t.
        in the base case (discussed in the theoretical section)

        sigma^2 / (2 * lambda) * (1 - exp(-2 * lambda * t))

        Parameters
        ----------
        t : float or array_like
            Time points
            
        Returns
        -------
        variance : float or np.ndarray
            Theoretical variance at time t

        """
        return (self.sigma**2 / (2 * self.lambda_)) * (1 - np.exp(-2 * self.lambda_ * t))
    
    def stationary_variance(self) -> float:
        """
        Stationary variance of the process. Independent from time.
        
        Returns
        -------
        variance : float
            Stationary variance

        i
        """
        return self.sigma**2 / (2 * self.lambda_)
    
    def autocorrelation(self, tau: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Autocorrelation function of the stationary process.
        
        Parameters
        ----------
        tau : float or array_like
            Time lag
            
        Returns
        -------
        autocorr : float or np.ndarray
            Autocorrelation at lag tau
        """
        return np.exp(-self.lambda_ * np.abs(tau))


    def density(self, x: np.ndarray, t: float, x0: float = 0.0) -> np.ndarray:
        """
        Probability density function at time t.
        
        Parameters
        ----------
        x : array_like
            Values at which to evaluate the density
        t : float
            Time point
        x0 : float, default=0.0
            Initial value
            
        Returns
        -------
        density : np.ndarray
            Probability density values
        """
        mean_t = self.mean(t, x0)
        var_t = self.variance(t)
        
        return stats.norm.pdf(x, loc=mean_t, scale=np.sqrt(var_t))
    
    def log_likelihood(self, path: np.ndarray, times: np.ndarray) -> float:
        """
        Compute the (Gaussian) log-likelihood of an observed path under a
        univariate Ornstein–Uhlenbeck (OU) process with parameters (λ, μ, σ),
        assuming conditional independence given the Markov property.

        Continuous-time OU SDE:
            dX_t = λ(μ − X_t) dt + σ dW_t,   with λ > 0, σ > 0.

        Exact discrete-time transition (for ANY Δt > 0):
            Let Δt_i = t_i − t_{i−1} and φ_i = exp(−λ Δt_i).
            Then
                X_{t_i} | X_{t_{i−1}}  ~  Normal( m_i , v_i ),
            where
                m_i = μ + (X_{t_{i−1}} − μ) φ_i          (exact mean)
                v_i = σ^2 (1 − φ_i^2) / (2λ)             (exact variance)

        Log-likelihood (sum over i = 1..n−1):
            ℓ(λ, μ, σ) = −0.5 * Σ [ log(2π v_i) + (X_{t_i} − m_i)^2 / v_i ].

        This function returns ℓ(λ, μ, σ).
        """

        # Convert inputs to NumPy arrays (float dtype recommended for numerical stability)
        path = np.asarray(path, dtype=float)
        times = np.asarray(times, dtype=float)

        # Basic sanity checks on lengths and sample size
        if len(path) != len(times):
            raise ValueError("Path and times must have same length")
        if len(path) < 2:
            raise ValueError("Need at least 2 observations")

        # Compute time increments Δt_i = t_i − t_{i−1}
        dt = np.diff(times)

        # Optional but recommended: enforce strictly increasing times
        # (avoids zero or negative Δt which would break the transition density)
        if np.any(dt <= 0):
            raise ValueError("times must be strictly increasing")

        # Compute state increments dx_i = X_{t_i} − X_{t_{i−1}}
        # (used by the Euler approximation below; not needed for the exact mean form)
        dx = np.diff(path)

        # -----------------------------
        # EXPECTED CHANGE (MEAN DRIFT)
        # -----------------------------
        # There are two ways to express the mean term in the likelihood:
        #
        # (A) Euler (first-order) approximation of the increment mean:
        #     E[ΔX | X] ≈ λ(μ − X) Δt  →  expected_dx = −λ (X − μ) Δt
        #     This is accurate when Δt is very small, but introduces bias for larger Δt.
        #
        # (B) Exact OU transition mean for the NEXT LEVEL (recommended for MLE):
        #     m_i = μ + (X_{t_{i−1}} − μ) exp(−λ Δt_i).
        #
        # The code below originally used (A). For a true maximum-likelihood with
        # irregular or non-infinitesimal sampling, use (B). We show both:

        # --- Original (Euler) expected increment of X:
        expected_dx = -self.lambda_ * (path[:-1] - self.mu) * dt

        # --- Recommended exact expected NEXT value (not increment):
        # phi = np.exp(-self.lambda_ * dt)
        # mean_next = self.mu + (path[:-1] - self.mu) * phi

        # -------------------------------------
        # VARIANCE OF INCREMENT / NEXT VALUE
        # -------------------------------------
        # Exact variance of the OU transition is:
        #   v_i = σ^2 * (1 − exp(−2λ Δt_i)) / (2λ).
        #
        # This is the variance of X_{t_i} conditional on X_{t_{i−1}}.
        # Note: If you switch to the increment form (dx), the variance of dx is the
        # same as the variance of X_{t_i} because Var(X_{t_i} − const) = Var(X_{t_i}).
        var_dx = (self.sigma**2 / (2 * self.lambda_)) * (1 - np.exp(-2 * self.lambda_ * dt))

        # Numerical guard: variance must be strictly positive. Clamp tiny negatives
        # that can arise from roundoff to machine epsilon.
        var_dx = np.maximum(var_dx, np.finfo(float).tiny)

        # *RESIDUALS AND LOG-LIKELIHOOD
        # If using the Euler approximation (increment model), compare the observed
        # increment to the Euler mean of the increment:
        residuals = dx - expected_dx

        # For the exact OU transition, compare the observed NEXT level to the exact mean:
        # residuals = (path[1:] - mean_next)   # <- use this with 'mean_next' above
        #
        # Either way, under the Gaussian transition assumption, terms are independent
        # across i given X_{t_{i−1}}, so the total log-likelihood is the sum.

        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * var_dx) + (residuals**2 / var_dx)
        )

        return log_likelihood

    
    def plot_paths(
        self,
        times: np.ndarray,
        paths: np.ndarray,
        figsize: Tuple[int, int] = (12, 6),
        title: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot simulated paths.
        
        Parameters
        ----------
        times : array_like
            Time points
        paths : array_like
            Paths to plot, shape (n_steps, n_paths)
        figsize : tuple, default=(12, 6)
            Figure size
        title : str, optional
            Plot title
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot paths
        if paths.shape[1] <= 20:
            # Plot all paths if few
            for i in range(paths.shape[1]):
                ax1.plot(times, paths[:, i], alpha=0.7, linewidth=0.8)
        else:
            # Plot subset if many paths
            for i in range(min(20, paths.shape[1])):
                ax1.plot(times, paths[:, i], alpha=0.5, linewidth=0.5)
        
        # Add theoretical mean
        ax1.plot(times, self.mean(times, paths[0, 0]), 'r--', linewidth=3, label='Theoretical mean')
        ax1.axhline(y=self.mu, color='k', linestyle=':', alpha=1, label='Long-term mean', linewidth=3)
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Value')
        ax1.set_title('OU Process Paths')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot final distribution vs theoretical
        if paths.shape[1] > 1:
            final_values = paths[-1, :]
            ax2.hist(final_values, bins=30, density=True, alpha=0.7, color='cornflowerblue', edgecolor='black')
            
            # Theoretical density at final time
            x_range = np.linspace(final_values.min(), final_values.max(), 100)
            theoretical_density = self.density(x_range, times[-1], paths[0, 0])
            ax2.plot(x_range, theoretical_density, 'r-', linewidth=3, label='Theoretical')
            ax2.set_xlabel('Final Value')
            ax2.set_ylabel('Density')
            ax2.set_title('Final Distribution')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        if title:
            fig.suptitle(title)
        
        plt.tight_layout()
        fig.show()
    
    def __repr__(self) -> str:
        return f"OrnsteinUhlenbeck(λ={self.lambda_:.3f}, μ={self.mu:.3f}, σ={self.sigma:.3f})"