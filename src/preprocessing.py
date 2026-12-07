"""
Signal preprocessing utilities for respiratory airflow signals.

This module provides functions for filtering, cleaning, and normalizing
respiratory airflow signals.
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt
from typing import Optional


def filter_signal(
    signal_data: np.ndarray,
    fs: float = 100.0,
    lowcut: float = 0.05,
    highcut: float = 2.0,
    order: int = 4,
    remove_dc: bool = True,
    normalize: bool = False
) -> np.ndarray:
    """
    Apply bandpass filter to respiratory airflow signal.
    
    Parameters
    ----------
    signal_data : np.ndarray
        Input airflow signal (Flow [L/s])
    fs : float, default=100.0
        Sampling frequency in Hz
    lowcut : float, default=0.05
        Low cutoff frequency in Hz (removes baseline drift)
    highcut : float, default=2.0
        High cutoff frequency in Hz (removes high-frequency noise)
    order : int, default=4
        Filter order for Butterworth filter
    remove_dc : bool, default=True
        If True, remove DC component (subtract mean)
    normalize : bool, default=False
        If True, normalize signal to zero mean and unit variance
        
    Returns
    -------
    np.ndarray
        Filtered signal
    """
    signal_data = np.asarray(signal_data, dtype=np.float64)
    
    # Remove DC component
    if remove_dc:
        signal_data = signal_data - np.mean(signal_data)
    
    # Design bandpass filter
    nyquist = fs / 2.0
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Ensure frequencies are in valid range [0, 1]
    low = max(0.0, min(low, 0.99))
    high = max(0.01, min(high, 0.99))
    
    if low >= high:
        # If filter parameters are invalid, return signal with just DC removal
        print(f"Warning: Invalid filter parameters (lowcut={lowcut}, highcut={highcut}). Skipping filtering.")
        filtered = signal_data
    else:
        # Design Butterworth bandpass filter
        b, a = butter(order, [low, high], btype='band')
        
        # Apply filter (forward-backward to avoid phase distortion)
        filtered = filtfilt(b, a, signal_data)
    
    # Normalize if requested
    if normalize:
        std = np.std(filtered)
        if std > 1e-10:  # Avoid division by zero
            filtered = (filtered - np.mean(filtered)) / std
    
    return filtered


def remove_drift(
    signal_data: np.ndarray,
    fs: float = 100.0,
    cutoff: float = 0.05
) -> np.ndarray:
    """
    Remove low-frequency drift from signal using high-pass filter.
    
    Parameters
    ----------
    signal_data : np.ndarray
        Input signal
    fs : float, default=100.0
        Sampling frequency in Hz
    cutoff : float, default=0.05
        Cutoff frequency in Hz
        
    Returns
    -------
    np.ndarray
        Signal with drift removed
    """
    signal_data = np.asarray(signal_data, dtype=np.float64)
    
    # Design high-pass filter
    nyquist = fs / 2.0
    cutoff_norm = cutoff / nyquist
    cutoff_norm = max(0.001, min(cutoff_norm, 0.99))
    
    b, a = butter(4, cutoff_norm, btype='high')
    filtered = filtfilt(b, a, signal_data)
    
    return filtered


def normalize_signal(
    signal_data: np.ndarray,
    method: str = 'zscore'
) -> np.ndarray:
    """
    Normalize signal.
    
    Parameters
    ----------
    signal_data : np.ndarray
        Input signal
    method : str, default='zscore'
        Normalization method:
        - 'zscore': Zero mean, unit variance
        - 'minmax': Scale to [0, 1]
        - 'robust': Use median and IQR (robust to outliers)
        
    Returns
    -------
    np.ndarray
        Normalized signal
    """
    signal_data = np.asarray(signal_data, dtype=np.float64)
    
    if method == 'zscore':
        mean = np.mean(signal_data)
        std = np.std(signal_data)
        if std > 1e-10:
            return (signal_data - mean) / std
        else:
            return signal_data - mean
    
    elif method == 'minmax':
        min_val = np.min(signal_data)
        max_val = np.max(signal_data)
        if max_val - min_val > 1e-10:
            return (signal_data - min_val) / (max_val - min_val)
        else:
            return signal_data - min_val
    
    elif method == 'robust':
        median = np.median(signal_data)
        q75, q25 = np.percentile(signal_data, [75, 25])
        iqr = q75 - q25
        if iqr > 1e-10:
            return (signal_data - median) / iqr
        else:
            return signal_data - median
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def preprocess_pipeline(
    signal_data: np.ndarray,
    fs: float = 100.0,
    lowcut: float = 0.05,
    highcut: float = 2.0,
    remove_dc: bool = True,
    normalize: bool = False
) -> np.ndarray:
    """
    Complete preprocessing pipeline: filter + optional normalization.
    
    Parameters
    ----------
    signal_data : np.ndarray
        Input airflow signal
    fs : float, default=100.0
        Sampling frequency in Hz
    lowcut : float, default=0.05
        Low cutoff frequency in Hz
    highcut : float, default=2.0
        High cutoff frequency in Hz
    remove_dc : bool, default=True
        Remove DC component
    normalize : bool, default=False
        Normalize signal
        
    Returns
    -------
    np.ndarray
        Preprocessed signal
    """
    filtered = filter_signal(
        signal_data,
        fs=fs,
        lowcut=lowcut,
        highcut=highcut,
        remove_dc=remove_dc,
        normalize=normalize
    )
    
    return filtered

