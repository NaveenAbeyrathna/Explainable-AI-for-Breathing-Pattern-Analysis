"""
Feature engineering for breathing pattern analysis.

This module extracts physiologically meaningful features from tidal volume
measurements using sliding windows.
"""

import numpy as np
import pandas as pd
from typing import Optional
from scipy.stats import variation


def extract_features(
    tidal_volumes: pd.Series,
    timestamps: np.ndarray,
    window_size: float = 60.0,
    step_size: float = 30.0,
    fs: float = 100.0
) -> pd.DataFrame:
    """
    Extract features from tidal volume series using sliding windows.
    
    Parameters
    ----------
    tidal_volumes : pd.Series
        Tidal volume per breath (index should match breath indices)
    timestamps : np.ndarray
        Time array corresponding to breaths (or breath end times)
    window_size : float, default=60.0
        Window size in seconds
    step_size : float, default=30.0
        Step size for sliding window in seconds
    fs : float, default=100.0
        Sampling frequency (not used directly, but kept for consistency)
        
    Returns
    -------
    pd.DataFrame
        Feature matrix with columns:
        - mean_tidal_volume: Mean tidal volume in window [L]
        - std_tidal_volume: Std deviation of tidal volume [L]
        - cv_tidal_volume: Coefficient of variation
        - breathing_rate: Breaths per minute
        - ibi_variability: Inter-breath interval variability (CV)
        - ie_ratio: Inspiration/Expiration ratio (if available)
        - window_start_time: Start time of window [s]
        - window_end_time: End time of window [s]
        - n_breaths: Number of breaths in window
    """
    if len(tidal_volumes) == 0:
        return pd.DataFrame()
    
    # Ensure timestamps is array
    timestamps = np.asarray(timestamps)
    
    # If timestamps is shorter than tidal_volumes, use breath indices
    if len(timestamps) < len(tidal_volumes):
        # Assume timestamps correspond to breath indices
        # Create time array from breath indices if needed
        if hasattr(tidal_volumes, 'index'):
            # Use index if it's a time-based index
            if isinstance(tidal_volumes.index, pd.DatetimeIndex):
                timestamps = (tidal_volumes.index - tidal_volumes.index[0]).total_seconds()
            else:
                # Assume indices are time-based or create from duration
                timestamps = np.arange(len(tidal_volumes)) * (window_size / 10.0)  # Rough estimate
        else:
            timestamps = np.arange(len(tidal_volumes)) * (window_size / 10.0)
    
    # Get time range
    t_min = timestamps[0] if len(timestamps) > 0 else 0.0
    t_max = timestamps[-1] if len(timestamps) > 0 else 0.0
    
    features_list = []
    
    # Sliding window
    window_start = t_min
    window_idx = 0
    
    while window_start < t_max:
        window_end = window_start + window_size
        
        # Find breaths in this window
        mask = (timestamps >= window_start) & (timestamps < window_end)
        window_tv = tidal_volumes[mask]
        window_times = timestamps[mask]
        
        if len(window_tv) > 0:
            # Extract features
            features = _extract_window_features(window_tv, window_times, window_start, window_end)
            features_list.append(features)
        
        window_start += step_size
        window_idx += 1
    
    if len(features_list) == 0:
        return pd.DataFrame()
    
    features_df = pd.DataFrame(features_list)
    return features_df


def _extract_window_features(
    tidal_volumes: pd.Series,
    timestamps: np.ndarray,
    window_start: float,
    window_end: float
) -> dict:
    """
    Extract features for a single window.
    
    Parameters
    ----------
    tidal_volumes : pd.Series
        Tidal volumes in window
    timestamps : np.ndarray
        Timestamps for breaths in window
    window_start : float
        Window start time
    window_end : float
        Window end time
        
    Returns
    -------
    dict
        Dictionary of feature values
    """
    tv_values = tidal_volumes.values
    
    # Mean tidal volume
    mean_tv = np.mean(tv_values)
    
    # Std deviation
    std_tv = np.std(tv_values)
    
    # Coefficient of variation
    if mean_tv > 1e-10:
        cv_tv = std_tv / mean_tv
    else:
        cv_tv = 0.0
    
    # Breathing rate (breaths per minute)
    n_breaths = len(tv_values)
    window_duration = window_end - window_start
    if window_duration > 0:
        breathing_rate = (n_breaths / window_duration) * 60.0  # breaths per minute
    else:
        breathing_rate = 0.0
    
    # Inter-breath interval variability
    if len(timestamps) > 1:
        intervals = np.diff(timestamps)
        if len(intervals) > 0 and np.mean(intervals) > 1e-10:
            ibi_cv = np.std(intervals) / np.mean(intervals)
        else:
            ibi_cv = 0.0
    else:
        ibi_cv = 0.0
    
    # I:E ratio (not available from tidal volume alone, set to NaN)
    # Would need airflow signal to compute
    ie_ratio = np.nan
    
    return {
        'mean_tidal_volume': mean_tv,
        'std_tidal_volume': std_tv,
        'cv_tidal_volume': cv_tv,
        'breathing_rate': breathing_rate,
        'ibi_variability': ibi_cv,
        'ie_ratio': ie_ratio,
        'window_start_time': window_start,
        'window_end_time': window_end,
        'n_breaths': n_breaths
    }


def extract_features_with_airflow(
    tidal_volumes: pd.Series,
    airflow_signal: np.ndarray,
    breaths_df: pd.DataFrame,
    timestamps: np.ndarray,
    window_size: float = 60.0,
    step_size: float = 30.0,
    fs: float = 100.0
) -> pd.DataFrame:
    """
    Extract features including I:E ratio (requires airflow signal).
    
    Parameters
    ----------
    tidal_volumes : pd.Series
        Tidal volume per breath
    airflow_signal : np.ndarray
        Airflow signal for computing I:E ratio
    breaths_df : pd.DataFrame
        DataFrame with breath indices
    timestamps : np.ndarray
        Time array
    window_size : float, default=60.0
        Window size in seconds
    step_size : float, default=30.0
        Step size in seconds
    fs : float, default=100.0
        Sampling frequency
        
    Returns
    -------
    pd.DataFrame
        Feature matrix including I:E ratio
    """
    # First get basic features
    features_df = extract_features(tidal_volumes, timestamps, window_size, step_size, fs)
    
    if len(features_df) == 0:
        return features_df
    
    # Compute I:E ratio for each window
    ie_ratios = []
    
    for _, window in features_df.iterrows():
        window_start = window['window_start_time']
        window_end = window['window_end_time']
        
        # Find breaths in window
        mask = (timestamps >= window_start) & (timestamps < window_end)
        window_breaths = breaths_df[mask] if hasattr(breaths_df, 'loc') else breaths_df
        
        # Compute I:E ratio
        ie_ratio = _compute_ie_ratio(airflow_signal, window_breaths, fs)
        ie_ratios.append(ie_ratio)
    
    features_df['ie_ratio'] = ie_ratios
    
    return features_df


def _compute_ie_ratio(
    airflow_signal: np.ndarray,
    breaths_df: pd.DataFrame,
    fs: float
) -> float:
    """
    Compute average I:E ratio for breaths in window.
    
    Parameters
    ----------
    airflow_signal : np.ndarray
        Airflow signal
    breaths_df : pd.DataFrame
        Breath indices
    fs : float
        Sampling frequency
        
    Returns
    -------
    float
        Average I:E ratio
    """
    if len(breaths_df) == 0:
        return np.nan
    
    ie_ratios = []
    
    for _, breath in breaths_df.iterrows():
        start_idx = int(breath['start_idx'])
        end_idx = int(breath['end_idx'])
        breath_airflow = airflow_signal[start_idx:end_idx]
        
        # Find zero crossing (inspiration -> expiration)
        zero_crossing = None
        for i in range(1, len(breath_airflow)):
            if breath_airflow[i-1] > 0 and breath_airflow[i] <= 0:
                zero_crossing = i
                break
        
        if zero_crossing is not None:
            insp_duration = zero_crossing / fs
            exp_duration = (len(breath_airflow) - zero_crossing) / fs
            
            if exp_duration > 1e-10:
                ie_ratio = insp_duration / exp_duration
                ie_ratios.append(ie_ratio)
    
    if len(ie_ratios) > 0:
        return np.mean(ie_ratios)
    else:
        return np.nan

