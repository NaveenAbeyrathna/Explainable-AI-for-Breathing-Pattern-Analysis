"""
Breath detection and segmentation utilities.

This module provides functions to identify individual breathing cycles
from respiratory airflow signals.
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from typing import Optional, Tuple, Dict
import warnings


def detect_breaths(
    signal_data: np.ndarray,
    fs: float = 100.0,
    method: str = 'zero_crossing',
    insp_indices: Optional[np.ndarray] = None,
    min_breath_duration: float = 1.0,
    max_breath_duration: float = 10.0
) -> pd.DataFrame:
    """
    Detect individual breathing cycles from airflow signal.
    
    Parameters
    ----------
    signal_data : np.ndarray
        Airflow signal (Flow [L/s]). Positive values = inspiration, negative = expiration
    fs : float, default=100.0
        Sampling frequency in Hz
    method : str, default='zero_crossing'
        Detection method:
        - 'zero_crossing': Detect zero crossings (inhalation start)
        - 'peak_trough': Detect peaks (peak inspiration) and troughs (peak expiration)
        - 'insp_indices': Use provided inspiratory indices (if available)
    insp_indices : np.ndarray, optional
        Pre-computed inspiratory indices from dataset (row indices)
    min_breath_duration : float, default=1.0
        Minimum breath duration in seconds (filter out artifacts)
    max_breath_duration : float, default=10.0
        Maximum breath duration in seconds (filter out artifacts)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with breath-level information:
        - start_idx: Start index of breath
        - end_idx: End index of breath
        - start_time: Start time in seconds
        - end_time: End time in seconds
        - duration: Breath duration in seconds
        - peak_insp_idx: Index of peak inspiration (if method='peak_trough')
        - peak_exp_idx: Index of peak expiration (if method='peak_trough')
    """
    signal_data = np.asarray(signal_data)
    n_samples = len(signal_data)
    dt = 1.0 / fs
    
    if method == 'insp_indices' and insp_indices is not None:
        breath_indices = _detect_from_insp_indices(
            insp_indices, n_samples, min_breath_duration, max_breath_duration, fs
        )
    elif method == 'zero_crossing':
        breath_indices = _detect_zero_crossings(
            signal_data, fs, min_breath_duration, max_breath_duration
        )
    elif method == 'peak_trough':
        breath_indices = _detect_peaks_troughs(
            signal_data, fs, min_breath_duration, max_breath_duration
        )
    else:
        raise ValueError(f"Unknown detection method: {method}")
    
    # Create DataFrame
    if len(breath_indices) == 0:
        warnings.warn("No breaths detected!")
        return pd.DataFrame(columns=['start_idx', 'end_idx', 'start_time', 'end_time', 'duration'])
    
    breaths_df = pd.DataFrame(breath_indices)
    breaths_df['start_time'] = breaths_df['start_idx'] * dt
    breaths_df['end_time'] = breaths_df['end_idx'] * dt
    breaths_df['duration'] = breaths_df['end_time'] - breaths_df['start_time']
    
    return breaths_df


def _detect_zero_crossings(
    signal_data: np.ndarray,
    fs: float,
    min_duration: float,
    max_duration: float
) -> list:
    """
    Detect breaths using zero-crossing method.
    
    Finds transitions from negative (expiration) to positive (inspiration).
    Each zero-crossing marks the start of a new breath cycle.
    """
    # Find zero crossings (negative to positive)
    crossings = []
    for i in range(1, len(signal_data)):
        if signal_data[i-1] <= 0 and signal_data[i] > 0:
            crossings.append(i)
    
    if len(crossings) < 2:
        return []
    
    # Create breath segments
    breath_indices = []
    for i in range(len(crossings) - 1):
        start_idx = crossings[i]
        end_idx = crossings[i + 1]
        duration = (end_idx - start_idx) / fs
        
        # Filter by duration
        if min_duration <= duration <= max_duration:
            breath_indices.append({
                'start_idx': start_idx,
                'end_idx': end_idx
            })
    
    return breath_indices


def _detect_peaks_troughs(
    signal_data: np.ndarray,
    fs: float,
    min_duration: float,
    max_duration: float
) -> list:
    """
    Detect breaths using peak and trough detection.
    
    Finds peaks (peak inspiration) and troughs (peak expiration).
    """
    # Find peaks (positive values) - peak inspiration
    peaks, _ = find_peaks(signal_data, height=0, distance=int(fs * 1.0))
    
    # Find troughs (negative values) - peak expiration
    troughs, _ = find_peaks(-signal_data, height=0, distance=int(fs * 1.0))
    
    # Combine and sort
    all_points = np.concatenate([peaks, troughs])
    all_points = np.sort(all_points)
    
    if len(all_points) < 2:
        return []
    
    # Create breath segments (from peak inspiration to next peak inspiration)
    breath_indices = []
    peak_list = list(peaks)
    
    for i in range(len(peak_list) - 1):
        start_idx = peak_list[i]
        end_idx = peak_list[i + 1]
        duration = (end_idx - start_idx) / fs
        
        # Find corresponding trough between peaks
        peak_exp_idx = None
        troughs_between = troughs[(troughs > start_idx) & (troughs < end_idx)]
        if len(troughs_between) > 0:
            peak_exp_idx = troughs_between[0]
        
        # Filter by duration
        if min_duration <= duration <= max_duration:
            breath_info = {
                'start_idx': start_idx,
                'end_idx': end_idx,
                'peak_insp_idx': start_idx,
                'peak_exp_idx': peak_exp_idx
            }
            breath_indices.append(breath_info)
    
    return breath_indices


def _detect_from_insp_indices(
    insp_indices: np.ndarray,
    n_samples: int,
    min_duration: float,
    max_duration: float,
    fs: float
) -> list:
    """
    Detect breaths from pre-computed inspiratory indices.
    
    Parameters
    ----------
    insp_indices : np.ndarray
        Array of inspiratory indices (row indices from dataset)
    n_samples : int
        Total number of samples in signal
    min_duration : float
        Minimum breath duration in seconds
    max_duration : float
        Maximum breath duration in seconds
    fs : float
        Sampling frequency
        
    Returns
    -------
    list
        List of breath dictionaries
    """
    insp_indices = np.asarray(insp_indices, dtype=int)
    insp_indices = np.unique(insp_indices)  # Remove duplicates
    insp_indices = insp_indices[(insp_indices >= 0) & (insp_indices < n_samples)]
    
    if len(insp_indices) < 2:
        return []
    
    breath_indices = []
    for i in range(len(insp_indices) - 1):
        start_idx = insp_indices[i]
        end_idx = insp_indices[i + 1]
        duration = (end_idx - start_idx) / fs
        
        # Filter by duration
        if min_duration <= duration <= max_duration:
            breath_indices.append({
                'start_idx': start_idx,
                'end_idx': end_idx
            })
    
    return breath_indices


def get_breath_phases(
    signal_data: np.ndarray,
    breaths_df: pd.DataFrame
) -> Dict[str, np.ndarray]:
    """
    Separate inhalation and exhalation phases for each breath.
    
    Parameters
    ----------
    signal_data : np.ndarray
        Airflow signal
    breaths_df : pd.DataFrame
        DataFrame with breath indices (from detect_breaths)
        
    Returns
    -------
    dict
        Dictionary with arrays for each breath:
        - inhalation: List of inhalation segments
        - exhalation: List of exhalation segments
    """
    inhalation_segments = []
    exhalation_segments = []
    
    for _, breath in breaths_df.iterrows():
        start_idx = int(breath['start_idx'])
        end_idx = int(breath['end_idx'])
        breath_signal = signal_data[start_idx:end_idx]
        
        # Find zero crossing within breath (inhalation -> exhalation transition)
        zero_crossing = None
        for i in range(1, len(breath_signal)):
            if breath_signal[i-1] > 0 and breath_signal[i] <= 0:
                zero_crossing = i
                break
        
        if zero_crossing is not None:
            # Separate into inhalation (positive) and exhalation (negative)
            inhalation = breath_signal[:zero_crossing]
            exhalation = breath_signal[zero_crossing:]
            
            inhalation_segments.append(inhalation)
            exhalation_segments.append(exhalation)
        else:
            # If no zero crossing, treat entire breath as one phase
            if np.mean(breath_signal) > 0:
                inhalation_segments.append(breath_signal)
            else:
                exhalation_segments.append(breath_signal)
    
    return {
        'inhalation': inhalation_segments,
        'exhalation': exhalation_segments
    }


def compute_breathing_rate(
    breaths_df: pd.DataFrame,
    window_size: float = 60.0
) -> np.ndarray:
    """
    Compute breathing rate (breaths per minute) over sliding windows.
    
    Parameters
    ----------
    breaths_df : pd.DataFrame
        DataFrame with breath information
    window_size : float, default=60.0
        Window size in seconds
        
    Returns
    -------
    np.ndarray
        Breathing rate for each breath (breaths/min)
    """
    if len(breaths_df) == 0:
        return np.array([])
    
    # Compute instantaneous breathing rate from intervals
    durations = breaths_df['duration'].values
    breathing_rates = 60.0 / durations  # breaths per minute
    
    return breathing_rates

