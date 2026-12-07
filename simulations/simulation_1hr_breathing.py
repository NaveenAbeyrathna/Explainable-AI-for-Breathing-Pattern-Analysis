"""
Simulation of 1-hour breathing patterns for pipeline validation.

This module generates synthetic respiratory airflow signals with known
abnormal patterns for testing and validation.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import warnings


class BreathingSimulator:
    """
    Simulator for generating synthetic breathing patterns.
    """
    
    def __init__(self, fs: float = 100.0):
        """
        Initialize simulator.
        
        Parameters
        ----------
        fs : float, default=100.0
            Sampling frequency in Hz
        """
        self.fs = fs
        self.dt = 1.0 / fs
        
    def generate_1hr_breathing(
        self,
        noise_level: float = 0.05,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Generate 1-hour breathing signal with three distinct segments.
        
        Segment 1 (0-20 min): Normal breathing
        Segment 2 (20-40 min): Shallow breathing
        Segment 3 (40-60 min): Irregular breathing
        
        Parameters
        ----------
        noise_level : float, default=0.05
            Noise level (std of Gaussian noise relative to signal amplitude)
        seed : int, optional
            Random seed for reproducibility
            
        Returns
        -------
        tuple
            - time: Time array in seconds
            - airflow: Airflow signal (Flow [L/s])
            - ground_truth: DataFrame with segment labels and true parameters
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Total duration: 1 hour = 3600 seconds
        total_duration = 3600.0
        n_samples = int(total_duration * self.fs)
        time = np.arange(n_samples) * self.dt
        
        # Initialize airflow signal
        airflow = np.zeros(n_samples)
        ground_truth_segments = []
        
        # Segment 1: Normal breathing (0-20 min)
        t1_start = 0.0
        t1_end = 20.0 * 60.0  # 20 minutes
        airflow_1, params_1 = self._generate_segment(
            t1_start, t1_end, time,
            mean_tv=0.5,  # 500 ml
            tv_std=0.05,
            breathing_rate_mean=15.0,  # 15 bpm
            breathing_rate_std=2.0,
            pattern='normal'
        )
        idx1_start = int(t1_start * self.fs)
        idx1_end = int(t1_end * self.fs)
        airflow[idx1_start:idx1_end] = airflow_1
        ground_truth_segments.append({
            'start_time': t1_start,
            'end_time': t1_end,
            'pattern': 'normal',
            'mean_tv': params_1['mean_tv'],
            'breathing_rate': params_1['breathing_rate']
        })
        
        # Segment 2: Shallow breathing (20-40 min)
        t2_start = 20.0 * 60.0
        t2_end = 40.0 * 60.0
        airflow_2, params_2 = self._generate_segment(
            t2_start, t2_end, time,
            mean_tv=0.25,  # 250 ml (shallow)
            tv_std=0.03,
            breathing_rate_mean=15.0,  # Same rate
            breathing_rate_std=1.5,
            pattern='shallow'
        )
        idx2_start = int(t2_start * self.fs)
        idx2_end = int(t2_end * self.fs)
        airflow[idx2_start:idx2_end] = airflow_2
        ground_truth_segments.append({
            'start_time': t2_start,
            'end_time': t2_end,
            'pattern': 'shallow',
            'mean_tv': params_2['mean_tv'],
            'breathing_rate': params_2['breathing_rate']
        })
        
        # Segment 3: Irregular breathing (40-60 min)
        t3_start = 40.0 * 60.0
        t3_end = 60.0 * 60.0
        airflow_3, params_3 = self._generate_segment(
            t3_start, t3_end, time,
            mean_tv=0.5,
            tv_std=0.15,  # High variability
            breathing_rate_mean=18.0,  # Slightly higher
            breathing_rate_std=5.0,  # High variability
            pattern='irregular'
        )
        idx3_start = int(t3_start * self.fs)
        idx3_end = int(t3_end * self.fs)
        airflow[idx3_start:idx3_end] = airflow_3
        ground_truth_segments.append({
            'start_time': t3_start,
            'end_time': t3_end,
            'pattern': 'irregular',
            'mean_tv': params_3['mean_tv'],
            'breathing_rate': params_3['breathing_rate']
        })
        
        # Add noise
        noise = np.random.normal(0, noise_level * np.std(airflow), n_samples)
        airflow += noise
        
        # Create ground truth DataFrame
        ground_truth = pd.DataFrame(ground_truth_segments)
        
        return time, airflow, ground_truth
    
    def _generate_segment(
        self,
        t_start: float,
        t_end: float,
        time_array: np.ndarray,
        mean_tv: float,
        tv_std: float,
        breathing_rate_mean: float,
        breathing_rate_std: float,
        pattern: str = 'normal'
    ) -> Tuple[np.ndarray, Dict]:
        """
        Generate a breathing segment with specified parameters.
        
        Parameters
        ----------
        t_start : float
            Start time in seconds
        t_end : float
            End time in seconds
        time_array : np.ndarray
            Full time array
        mean_tv : float
            Mean tidal volume in liters
        tv_std : float
            Std deviation of tidal volume
        breathing_rate_mean : float
            Mean breathing rate (breaths/min)
        breathing_rate_std : float
            Std deviation of breathing rate
        pattern : str
            Pattern type ('normal', 'shallow', 'irregular')
            
        Returns
        -------
        tuple
            - airflow: Airflow signal for this segment
            - params: Dictionary of actual parameters used
        """
        # Get time indices for this segment
        mask = (time_array >= t_start) & (time_array < t_end)
        segment_time = time_array[mask]
        n_segment = len(segment_time)
        
        if n_segment == 0:
            return np.array([]), {}
        
        # Generate breath-by-breath parameters
        duration = t_end - t_start
        
        # Start with initial breathing rate
        current_rate = np.random.normal(breathing_rate_mean, breathing_rate_std)
        current_rate = max(5.0, min(30.0, current_rate))  # Clamp to reasonable range
        
        # Generate breaths
        breaths = []
        t_current = 0.0
        
        while t_current < duration:
            # Breath duration from rate
            breath_duration = 60.0 / current_rate
            
            # Tidal volume for this breath
            tv = np.random.normal(mean_tv, tv_std)
            tv = max(0.1, tv)  # Minimum 100 ml
            
            # Store breath info
            breaths.append({
                'start_time': t_current,
                'duration': breath_duration,
                'tidal_volume': tv
            })
            
            # Update time
            t_current += breath_duration
            
            # Update breathing rate (with variability)
            if pattern == 'irregular':
                # High variability for irregular pattern
                current_rate += np.random.normal(0, breathing_rate_std * 0.5)
            else:
                # Lower variability
                current_rate += np.random.normal(0, breathing_rate_std * 0.2)
            
            current_rate = max(5.0, min(30.0, current_rate))
        
        # Generate airflow signal from breaths
        airflow = np.zeros(n_segment)
        
        for breath in breaths:
            breath_start_idx = int((breath['start_time'] + t_start - time_array[0]) * self.fs)
            breath_end_idx = int((breath['start_time'] + breath['duration'] + t_start - time_array[0]) * self.fs)
            
            # Clamp indices
            breath_start_idx = max(0, min(breath_start_idx, n_segment - 1))
            breath_end_idx = max(breath_start_idx + 1, min(breath_end_idx, n_segment))
            
            if breath_end_idx <= breath_start_idx:
                continue
            
            # Generate breath waveform (sine-like for inspiration, exponential for expiration)
            n_breath_samples = breath_end_idx - breath_start_idx
            breath_time = np.arange(n_breath_samples) * self.dt
            
            # Inspiration phase (first 40% of breath)
            insp_duration = breath['duration'] * 0.4
            insp_samples = int(insp_duration * self.fs)
            insp_samples = min(insp_samples, n_breath_samples // 2)
            
            if insp_samples > 0:
                insp_time = np.arange(insp_samples) * self.dt
                # Sine wave for inspiration
                insp_flow = np.sin(np.pi * insp_time / insp_duration) * (breath['tidal_volume'] / insp_duration)
                airflow[breath_start_idx:breath_start_idx + insp_samples] = insp_flow
            
            # Expiration phase (remaining 60%)
            exp_start_idx = breath_start_idx + insp_samples
            if exp_start_idx < breath_end_idx:
                exp_samples = breath_end_idx - exp_start_idx
                exp_time = np.arange(exp_samples) * self.dt
                exp_duration = breath['duration'] - insp_duration
                
                # Exponential decay for expiration
                exp_flow = -np.exp(-exp_time / (exp_duration * 0.5)) * (breath['tidal_volume'] / exp_duration)
                airflow[exp_start_idx:breath_end_idx] = exp_flow
        
        # Compute actual parameters
        actual_mean_tv = np.mean([b['tidal_volume'] for b in breaths]) if breaths else mean_tv
        actual_mean_rate = 60.0 / np.mean([b['duration'] for b in breaths]) if breaths else breathing_rate_mean
        
        params = {
            'mean_tv': actual_mean_tv,
            'breathing_rate': actual_mean_rate,
            'n_breaths': len(breaths)
        }
        
        return airflow, params


def generate_ground_truth_labels(
    time: np.ndarray,
    ground_truth_df: pd.DataFrame
) -> np.ndarray:
    """
    Generate ground truth anomaly labels for each time point.
    
    Parameters
    ----------
    time : np.ndarray
        Time array
    ground_truth_df : pd.DataFrame
        Ground truth segments DataFrame
        
    Returns
    -------
    np.ndarray
        Binary labels: 0 = normal, 1 = abnormal
    """
    labels = np.zeros(len(time), dtype=int)
    
    for _, segment in ground_truth_df.iterrows():
        if segment['pattern'] in ['shallow', 'irregular']:
            mask = (time >= segment['start_time']) & (time < segment['end_time'])
            labels[mask] = 1
    
    return labels

