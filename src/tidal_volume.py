"""
Tidal volume extraction and computation.

This module provides functions to compute tidal volume per breath
by integrating airflow signals over breath cycles.
"""

import numpy as np
import pandas as pd
from scipy import integrate
from typing import Optional, Tuple
import warnings


def compute_tidal_volume(
    airflow_signal: np.ndarray,
    breaths_df: pd.DataFrame,
    fs: float = 100.0,
    method: str = 'trapezoidal'
) -> pd.Series:
    """
    Compute tidal volume per breath by integrating airflow over each breath cycle.
    
    Parameters
    ----------
    airflow_signal : np.ndarray
        Airflow signal (Flow [L/s]). Positive = inspiration, negative = expiration
    breaths_df : pd.DataFrame
        DataFrame with breath indices (from detect_breaths)
        Must have columns: start_idx, end_idx
    fs : float, default=100.0
        Sampling frequency in Hz
    method : str, default='trapezoidal'
        Integration method:
        - 'trapezoidal': Trapezoidal rule
        - 'simpson': Simpson's rule (requires even number of intervals)
        
    Returns
    -------
    pd.Series
        Tidal volume for each breath in liters [L]
        Index matches breaths_df index
    """
    airflow_signal = np.asarray(airflow_signal)
    dt = 1.0 / fs
    
    tidal_volumes = []
    
    for idx, breath in breaths_df.iterrows():
        start_idx = int(breath['start_idx'])
        end_idx = int(breath['end_idx'])
        
        # Extract breath segment
        breath_airflow = airflow_signal[start_idx:end_idx]
        n_points = len(breath_airflow)
        
        if n_points < 2:
            tidal_volumes.append(0.0)
            continue
        
        # Time array for this breath
        time_segment = np.arange(n_points) * dt
        
        # Integrate absolute value of airflow to get volume
        # For breathing: positive = inspiration (adds volume), negative = expiration (removes volume)
        # We want the total volume displaced, so we integrate the absolute value
        # or integrate signed flow and take absolute value
        
        if method == 'trapezoidal':
            # Trapezoidal rule
            volume = integrate.trapezoid(np.abs(breath_airflow), time_segment)
        elif method == 'simpson':
            # Simpson's rule (requires even number of intervals)
            if n_points % 2 == 0:
                volume = integrate.simpson(np.abs(breath_airflow), time_segment)
            else:
                # Fall back to trapezoidal if odd number of points
                volume = integrate.trapezoid(np.abs(breath_airflow), time_segment)
        else:
            raise ValueError(f"Unknown integration method: {method}")
        
        # Alternative: integrate signed flow and take absolute value
        # This gives net volume change per breath (more physiologically correct)
        signed_volume = integrate.trapezoid(breath_airflow, time_segment)
        volume = abs(signed_volume)  # Tidal volume is the absolute value
        
        tidal_volumes.append(volume)
    
    return pd.Series(tidal_volumes, index=breaths_df.index, name='tidal_volume')


def validate_with_precomputed(
    computed_tv: pd.Series,
    precomputed_tv: np.ndarray,
    timestamps: np.ndarray,
    breaths_df: pd.DataFrame,
    tolerance: float = 0.1
) -> Tuple[pd.DataFrame, float]:
    """
    Compare computed tidal volume with pre-computed values from dataset.
    
    Parameters
    ----------
    computed_tv : pd.Series
        Computed tidal volumes (from compute_tidal_volume)
    precomputed_tv : np.ndarray
        Pre-computed V_tidal values from dataset (time-aligned)
    timestamps : np.ndarray
        Time array corresponding to precomputed_tv
    breaths_df : pd.DataFrame
        DataFrame with breath indices
    tolerance : float, default=0.1
        Relative tolerance for comparison (10%)
        
    Returns
    -------
    tuple
        - comparison_df: DataFrame with comparison metrics
        - mean_relative_error: Mean relative error
    """
    # Get tidal volume at end of each breath from precomputed values
    precomputed_at_breaths = []
    
    for idx, breath in breaths_df.iterrows():
        end_idx = int(breath['end_idx'])
        if end_idx < len(precomputed_tv):
            # Get value at end of breath
            tv_value = precomputed_tv[end_idx]
            precomputed_at_breaths.append(tv_value)
        else:
            precomputed_at_breaths.append(np.nan)
    
    precomputed_series = pd.Series(precomputed_at_breaths, index=breaths_df.index)
    
    # Compare
    comparison_df = pd.DataFrame({
        'computed_tv': computed_tv,
        'precomputed_tv': precomputed_series,
        'absolute_error': np.abs(computed_tv - precomputed_series),
        'relative_error': np.abs(computed_tv - precomputed_series) / (precomputed_series + 1e-10)
    })
    
    # Remove NaN values for error calculation
    valid_mask = ~(comparison_df['precomputed_tv'].isna() | comparison_df['computed_tv'].isna())
    if valid_mask.sum() > 0:
        mean_relative_error = comparison_df.loc[valid_mask, 'relative_error'].mean()
    else:
        mean_relative_error = np.nan
        warnings.warn("No valid comparisons found")
    
    return comparison_df, mean_relative_error


def compute_inspiratory_tidal_volume(
    airflow_signal: np.ndarray,
    breaths_df: pd.DataFrame,
    fs: float = 100.0
) -> pd.Series:
    """
    Compute inspiratory tidal volume (volume inspired per breath).
    
    Parameters
    ----------
    airflow_signal : np.ndarray
        Airflow signal (Flow [L/s])
    breaths_df : pd.DataFrame
        DataFrame with breath indices
    fs : float, default=100.0
        Sampling frequency in Hz
        
    Returns
    -------
    pd.Series
        Inspiratory tidal volume for each breath [L]
    """
    airflow_signal = np.asarray(airflow_signal)
    dt = 1.0 / fs
    
    insp_tv = []
    
    for idx, breath in breaths_df.iterrows():
        start_idx = int(breath['start_idx'])
        end_idx = int(breath['end_idx'])
        
        breath_airflow = airflow_signal[start_idx:end_idx]
        n_points = len(breath_airflow)
        
        if n_points < 2:
            insp_tv.append(0.0)
            continue
        
        time_segment = np.arange(n_points) * dt
        
        # Only integrate positive flow (inspiration)
        insp_airflow = np.maximum(breath_airflow, 0)
        volume = integrate.trapezoid(insp_airflow, time_segment)
        
        insp_tv.append(volume)
    
    return pd.Series(insp_tv, index=breaths_df.index, name='inspiratory_tv')


def compute_expiratory_tidal_volume(
    airflow_signal: np.ndarray,
    breaths_df: pd.DataFrame,
    fs: float = 100.0
) -> pd.Series:
    """
    Compute expiratory tidal volume (volume expired per breath).
    
    Parameters
    ----------
    airflow_signal : np.ndarray
        Airflow signal (Flow [L/s])
    breaths_df : pd.DataFrame
        DataFrame with breath indices
    fs : float, default=100.0
        Sampling frequency in Hz
        
    Returns
    -------
    pd.Series
        Expiratory tidal volume for each breath [L]
    """
    airflow_signal = np.asarray(airflow_signal)
    dt = 1.0 / fs
    
    exp_tv = []
    
    for idx, breath in breaths_df.iterrows():
        start_idx = int(breath['start_idx'])
        end_idx = int(breath['end_idx'])
        
        breath_airflow = airflow_signal[start_idx:end_idx]
        n_points = len(breath_airflow)
        
        if n_points < 2:
            exp_tv.append(0.0)
            continue
        
        time_segment = np.arange(n_points) * dt
        
        # Only integrate negative flow (expiration)
        exp_airflow = np.minimum(breath_airflow, 0)
        volume = abs(integrate.trapezoid(exp_airflow, time_segment))
        
        exp_tv.append(volume)
    
    return pd.Series(exp_tv, index=breaths_df.index, name='expiratory_tv')

