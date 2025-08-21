"""
Utility functions for Ornstein-Uhlenbeck process analysis.

This module provides helper functions for parameter estimation,
simulation, and analysis of mean-reverting processes.
"""

import numpy as np
from scipy.optimize import minimize
from scipy import stats
from typing import Tuple, Dict, Optional, Union
import matplotlib.pyplot as plt
from .ou_process import OrnsteinUhlenbeck


def simulate_paths(
    lambda_: float,
    mu: float,
    sigma: float,
    T: float,
    n_steps: int,
    x0: float = 0.0,
    n_paths: int = 1,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to simulate OU process paths.
    
    Parameters
    ----------
    lambda_ : float
        Mean reversion speed
    mu : float
        Long-term mean
    sigma : float
        Volatility
    T : float
        Time horizon
    n_steps : int
        Number of time steps
    x0 : float, default=0.0
        Initial value
    n_paths : int, default=1
        Number of paths to simulate
    random_state : int, optional
        Random seed
        
    Returns
    -------
    times : np.ndarray
        Time points
    paths : np.ndarray
        Simulated paths
    """
    ou = OrnsteinUhlenbeck(lambda_, mu, sigma)
    return ou.simulate(T, n_steps, x0, n_paths, random_state)


def estimate_parameters(
    data: np.ndarray,
    dt: float,
    method: str = "mle"
) -> Dict[str, float]:
    """
    Estimate OU process parameters from observed data.
    
    Parameters
    ----------
    data : array_like
        Observed time series data
    dt : float
        Time step between observations
    method : str, default="mle"
        Estimation method ("mle" for maximum likelihood, "ols" for ordinary least squares)
        
    Returns
    -------
    parameters : dict
        Estimated parameters and their standard errors
    """
    data = np.asarray(data)
    
    if len(data) < 2:
        raise ValueError("Need at least 2 data points")
    
    if method == "ols":
        return _estimate_ols(data, dt)
    elif method == "mle":
        return _estimate_mle(data, dt)
    else:
        raise ValueError("Method must be 'ols' or 'mle'")


def _estimate_ols(data: np.ndarray, dt: float) -> Dict[str, float]:
    """
    Estimate Ornstein–Uhlenbeck (OU) process parameters using Ordinary Least Squares (OLS).
    
    The continuous-time OU process:
        dX_t = λ(μ − X_t) dt + σ dW_t
    
    When sampled at fixed time steps dt, this process follows a discrete AR(1) model:
        X_{t+dt} = a + b X_t + ε_t,     ε_t ~ N(0, σ_ε²)
    where:
        b = exp(−λ dt)
        a = μ (1 − b)
    Once we fit (a, b) by regression, we can recover (λ, μ, σ).
    """
    n = len(data)
    x = data[:-1]       # regressors: X_t
    y = data[1:]        # targets:   X_{t+dt}
    
    # --- Step 1. Fit AR(1) model via least squares -----------------------
    # Regression form: X_{t+dt} = a + b X_t + ε_t
    # Build design matrix with a column of ones for intercept and column for X_t
    X = np.column_stack([np.ones(n-1), x])
    
    # Solve normal equations: beta = (X^T X)^(-1) X^T y
    # beta[0] = a (intercept), beta[1] = b (slope)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    a, b = beta[0], beta[1]
    
    # --- Step 2. Convert AR(1) parameters (a,b) → OU parameters (λ, μ) ---
    # Discrete-time coefficient b = exp(−λ dt)  →  λ = −ln(b)/dt
    lambda_est = -np.log(b) / dt
    
    # Intercept a = μ (1 − b)  →  μ = a / (1 − b)
    mu_est = a / (1 - b)
    
    # --- Step 3. Estimate residual variance and volatility σ -------------
    # Compute fitted values and residuals
    y_pred = a + b * x
    residuals = y - y_pred
    sigma_eps = np.std(residuals, ddof=2)  # standard deviation of AR(1) noise
    
    # Convert discrete-time noise σ_ε to continuous-time OU volatility σ
    # Relationship:
    #   Var[ε_t] = σ² (1 − e^(−2λdt)) / (2λ)
    # Solve for σ:
    #   σ = σ_ε * sqrt( 2λ / (1 − b²) ), since b = e^(−λdt)
    sigma_est = sigma_eps * np.sqrt(2 * lambda_est / (1 - b**2))
    
    # --- Step 4. Approximate standard errors for λ and μ -----------------
    # Covariance matrix of regression parameters (a,b):
    #   cov(β) = σ_ε² * (X^T X)^(-1)
    X_inv = np.linalg.inv(X.T @ X)
    sigma2_eps = np.var(residuals, ddof=2)
    cov_beta = sigma2_eps * X_inv
    
    # Transform to approximate SE for λ and μ
    # λ_SE uses delta-method approximation: SE(λ) ≈ SE(b)/(b dt)
    # μ_SE uses propagation: SE(μ) ≈ SE(a)/(1-b)²
    return {
        'lambda': lambda_est,
        'mu': mu_est,
        'sigma': sigma_est,
        'lambda_se': np.sqrt(cov_beta[1, 1]) / (b * dt),  # approximate SE(λ)
        'mu_se': np.sqrt(cov_beta[0, 0]) / (1 - b)**2,    # approximate SE(μ)
        'sigma_se': np.nan,  # Harder to compute analytically, omitted
        'log_likelihood': np.nan  # Not computed for OLS
    }


def _estimate_mle(data: np.ndarray, dt: float) -> Dict[str, float]:
    """
    Estimate Ornstein–Uhlenbeck (OU) process parameters using Maximum Likelihood Estimation (MLE).
    
    (i.e. given observed data --> maximise the function to get the parameters)
    
    Recall that the likelihood function represents the probability of observing the data
    given the parameters.

    MLE uses the *exact transition density* of the OU process:
        X_{t+dt} | X_t ~ Normal(mean = μ + (X_t−μ)e^(−λdt),
                                var  = σ² (1−e^(−2λdt))/(2λ))
    
    The log-likelihood is:
        L(λ, μ, σ) = Σ log p(X_{t+dt} | X_t)
    We maximize this function numerically to obtain parameter estimates.
    """
    
    # --- Step 1. Define negative log-likelihood to minimize --------------
    def neg_log_likelihood(params):
        lambda_, mu, sigma = params
        
        # Enforce positive parameters where required
        if lambda_ <= 0 or sigma <= 0:
            return np.inf
            
        try:
            # Assume OrnsteinUhlenbeck class provides log_likelihood()
            ou = OrnsteinUhlenbeck(lambda_, mu, sigma)
            times = np.arange(len(data)) * dt
            
            # We return the *negative* log-likelihood so we can minimize it
            return -ou.log_likelihood(data, times)
        except:
            # If anything breaks (numerical issues), penalize with infinity
            return np.inf
    
    # --- Step 2. Initial guess using OLS estimates -----------------------
    try:
        ols_params = _estimate_ols(data, dt)
        x0 = [ols_params['lambda'], ols_params['mu'], ols_params['sigma']]
    except:
        # Fallback: generic guess if OLS fails
        x0 = [1.0, np.mean(data), np.std(data)]
    
    # --- Step 3. Optimize using L-BFGS-B (handles bounds) ----------------
    result = minimize(
        neg_log_likelihood,
        x0,
        method='L-BFGS-B',
        bounds=[(1e-6, None),  # λ > 0
                (None, None),  # μ unrestricted
                (1e-6, None)]  # σ > 0
    )
    
    if not result.success:
        raise RuntimeError("MLE optimization failed")
    
    lambda_est, mu_est, sigma_est = result.x
    
    # --- Step 4. Approximate standard errors from inverse Hessian --------
    # The inverse Hessian of the log-likelihood ≈ covariance matrix of MLE
    try:
        hess_inv = result.hess_inv
        if hasattr(hess_inv, 'todense'):  # L-BFGS may return sparse matrix
            hess_inv = hess_inv.todense()
        se = np.sqrt(np.diag(hess_inv))   # standard errors = sqrt(diagonal)
    except:
        se = [np.nan, np.nan, np.nan]
    
    # --- Step 5. Return estimates and diagnostics ------------------------
    return {
        'lambda': lambda_est,
        'mu': mu_est,
        'sigma': sigma_est,
        'lambda_se': se[0],  # MLE standard error for λ
        'mu_se': se[1],      # MLE standard error for μ
        'sigma_se': se[2],   # MLE standard error for σ
        'log_likelihood': -result.fun  # maximized log-likelihood value
    }



def calibrate_to_yield_curve(
    maturities: np.ndarray,
    yields: np.ndarray,
    r0: Optional[float] = None
) -> Dict[str, float]:
    """
    Calibrate Vasicek model parameters to observed yield curve.
    
    Parameters
    ----------
    maturities : array_like
        Bond maturities in years
    yields : array_like
        Corresponding yields
    r0 : float, optional
        Current short rate (if None, uses shortest yield)
        
    Returns
    -------
    parameters : dict
        Calibrated Vasicek parameters
    """
    maturities = np.asarray(maturities)
    yields = np.asarray(yields)
    
    if len(maturities) != len(yields):
        raise ValueError("Maturities and yields must have same length")
    
    if r0 is None:
        r0 = yields[0]  # Use shortest rate as proxy
    
    def objective(params):
        kappa, theta, sigma = params
        
        if kappa <= 0 or sigma <= 0:
            return np.inf
        
        try:
            from .models import VasicekModel
            model = VasicekModel(kappa, theta, sigma)
            model_yields = model.yield_curve(r0, maturities)
            return np.sum((model_yields - yields)**2)
        except:
            return np.inf
    
    # Initial guess
    theta_guess = yields[-1]  # Long-term yield
    kappa_guess = 0.1
    sigma_guess = 0.01
    
    result = minimize(
        objective,
        [kappa_guess, theta_guess, sigma_guess],
        method='L-BFGS-B',
        bounds=[(1e-6, 5.0), (-0.1, 0.2), (1e-6, 0.5)]
    )
    
    if not result.success:
        raise RuntimeError("Calibration failed")
    
    kappa_cal, theta_cal, sigma_cal = result.x
    
    return {
        'kappa': kappa_cal,
        'theta': theta_cal,
        'sigma': sigma_cal,
        'rmse': np.sqrt(result.fun / len(yields)),
        'r0_used': r0
    }


def analyze_mean_reversion(
    data: np.ndarray,
    dt: float,
    lags: Optional[np.ndarray] = None
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Analyze mean reversion properties of a time series.
    
    Parameters
    ----------
    data : array_like
        Time series data
    dt : float
        Time step between observations
    lags : array_like, optional
        Lag values for autocorrelation analysis
        
    Returns
    -------
    analysis : dict
        Mean reversion analysis results
    """
    data = np.asarray(data)
    
    if lags is None:
        max_lag = min(50, len(data) // 4)
        lags = np.arange(1, max_lag + 1)
    
    # Estimate parameters
    params = estimate_parameters(data, dt, method='mle')
    
    # Half-life of mean reversion
    half_life = np.log(2) / params['lambda']
    
    # Autocorrelation function
    autocorr_empirical = np.array([
        np.corrcoef(data[:-lag], data[lag:])[0, 1] 
        for lag in lags if lag < len(data)
    ])
    
    autocorr_theoretical = np.exp(-params['lambda'] * lags * dt)
    
    # Augmented Dickey-Fuller test for unit root
    def adf_test(series):
        """Simple ADF test implementation."""
        y = np.diff(series)
        x = series[:-1]
        n = len(y)
        
        # Regression: Δy_t = α + β*y_{t-1} + ε_t
        X = np.column_stack([np.ones(n), x])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        
        residuals = y - X @ beta
        se_beta = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * np.var(residuals, ddof=2))
        
        t_stat = beta[1] / se_beta[1]
        
        # Critical values (approximate, for no trend, no constant case)
        critical_values = {0.01: -2.58, 0.05: -1.95, 0.10: -1.62}
        
        return t_stat, critical_values
    
    adf_stat, adf_critical = adf_test(data)
    
    return {
        'lambda': params['lambda'],
        'mu': params['mu'],
        'sigma': params['sigma'],
        'half_life': half_life,
        'lags': lags,
        'autocorr_empirical': autocorr_empirical,
        'autocorr_theoretical': autocorr_theoretical,
        'adf_statistic': adf_stat,
        'adf_critical_values': adf_critical,
        'is_mean_reverting': adf_stat < adf_critical[0.05]
    }


def plot_diagnostics(
    data: np.ndarray,
    dt: float,
    params: Optional[Dict[str, float]] = None,
    figsize: Tuple[int, int] = (15, 10)
) -> plt.Figure:
    """
    Create diagnostic plots for OU process fitting.
    
    Parameters
    ----------
    data : array_like
        Time series data
    dt : float
        Time step between observations
    params : dict, optional
        OU parameters (if None, will estimate)
    figsize : tuple, default=(15, 10)
        Figure size
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with diagnostic plots
    """
    if params is None:
        params = estimate_parameters(data, dt, method='mle')
    
    # Create OU process with estimated parameters
    ou = OrnsteinUhlenbeck(params['lambda'], params['mu'], params['sigma'])
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()
    
    # Time series plot
    times = np.arange(len(data)) * dt
    axes[0].plot(times, data, 'b-', alpha=0.7)
    axes[0].axhline(y=params['mu'], color='r', linestyle='--', label='Long-term mean')
    axes[0].set_xlabel('Time')
    axes[0].set_ylabel('Value')
    axes[0].set_title('Time Series')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Theoretical vs empirical mean
    theory_mean = [ou.mean(t, data[0]) for t in times]
    axes[1].plot(times, data, 'b-', alpha=0.5, label='Observed')
    axes[1].plot(times, theory_mean, 'r--', label='Theoretical mean')
    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Value')
    axes[1].set_title('Mean Function')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # QQ plot of residuals
    residuals = np.diff(data) - (-params['lambda'] * (data[:-1] - params['mu']) * dt)
    expected_std = params['sigma'] * np.sqrt(dt)
    standardized_residuals = residuals / expected_std
    
    stats.probplot(standardized_residuals, dist="norm", plot=axes[2])
    axes[2].set_title('QQ Plot of Standardized Residuals')
    axes[2].grid(True, alpha=0.3)
    
    # Autocorrelation function
    analysis = analyze_mean_reversion(data, dt)
    axes[3].plot(analysis['lags'] * dt, analysis['autocorr_empirical'], 'bo-', 
                 label='Empirical', markersize=4)
    axes[3].plot(analysis['lags'] * dt, analysis['autocorr_theoretical'], 'r--', 
                 label='Theoretical')
    axes[3].set_xlabel('Lag')
    axes[3].set_ylabel('Autocorrelation')
    axes[3].set_title('Autocorrelation Function')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    
    # Residuals histogram
    axes[4].hist(standardized_residuals, bins=30, density=True, alpha=0.7, 
                 color='skyblue', edgecolor='black')
    x_norm = np.linspace(standardized_residuals.min(), standardized_residuals.max(), 100)
    axes[4].plot(x_norm, stats.norm.pdf(x_norm, 0, 1), 'r-', linewidth=2, label='N(0,1)')
    axes[4].set_xlabel('Standardized Residuals')
    axes[4].set_ylabel('Density')
    axes[4].set_title('Residuals Distribution')
    axes[4].legend()
    axes[4].grid(True, alpha=0.3)
    
    # Parameter summary
    axes[5].axis('off')
    param_text = f"""
    Estimated Parameters:
    λ (mean reversion): {params['lambda']:.4f}
    μ (long-term mean): {params['mu']:.4f}
    σ (volatility): {params['sigma']:.4f}
    
    Half-life: {np.log(2)/params['lambda']:.2f} time units
    
    Goodness of Fit:
    Log-likelihood: {params.get('log_likelihood', 'N/A')}
    ADF statistic: {analysis['adf_statistic']:.3f}
    Mean-reverting: {analysis['is_mean_reverting']}
    """
    axes[5].text(0.1, 0.5, param_text, fontsize=11, verticalalignment='center',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    
    plt.tight_layout()
    return fig