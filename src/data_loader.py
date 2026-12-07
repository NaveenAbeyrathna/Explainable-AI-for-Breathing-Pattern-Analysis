"""
Data loading utilities for respiratory dataset.

This module provides functions to load and preprocess data from the
PEEP study respiratory dataset CSV files.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, List, Optional, Tuple


def load_subject_data(
    subject_id: Union[int, str],
    dataset_path: Union[str, Path],
    use_precomputed_tv: bool = False
) -> pd.DataFrame:
    """
    Load respiratory data for a single subject.
    
    Parameters
    ----------
    subject_id : int or str
        Subject ID (1-80). Will be zero-padded to 2 digits.
    dataset_path : str or Path
        Path to the dataset root directory containing Processed_Dataset folder
    use_precomputed_tv : bool, default=False
        If True, include pre-computed V_tidal column from dataset
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - time: Time in seconds
        - airflow: Flow [L/s] signal
        - tidal_volume (optional): Pre-computed V_tidal [L]
        - pressure: Pressure [cmH2O]
        - chest: Chest circumference [mm]
        - abdomen: Abdominal circumference [mm]
        - inspiratory_indices: Inspiratory indices (if available)
    """
    dataset_path = Path(dataset_path)
    
    # Format subject ID
    if isinstance(subject_id, int):
        subject_id_str = f"{subject_id:02d}"
    else:
        subject_id_str = str(subject_id).zfill(2)
    
    # Construct file path
    filename = f"ProcessedData_Subject{subject_id_str}.csv"
    filepath = dataset_path / "Processed_Dataset" / filename
    
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    # Load CSV file
    df = pd.read_csv(filepath)
    
    # Extract and rename columns
    result = pd.DataFrame()
    
    # Time column
    if "Time [s]" in df.columns:
        result["time"] = df["Time [s]"].values
    else:
        raise ValueError(f"Time [s] column not found in {filename}")
    
    # Flow (airflow) signal - primary signal for analysis
    if "Flow [L/s]" in df.columns:
        result["airflow"] = df["Flow [L/s]"].values
    else:
        raise ValueError(f"Flow [L/s] column not found in {filename}")
    
    # Pre-computed tidal volume (optional, for validation)
    if use_precomputed_tv and "V_tidal [L]" in df.columns:
        result["tidal_volume"] = df["V_tidal [L]"].values
    
    # Pressure
    if "Pressure [cmH2O]" in df.columns:
        result["pressure"] = df["Pressure [cmH2O]"].values
    
    # Circumference measurements
    if "Chest [mm]" in df.columns:
        result["chest"] = df["Chest [mm]"].values
    if "Abd [mm]" in df.columns:
        result["abdomen"] = df["Abd [mm]"].values
    
    # Inspiratory indices (if available)
    if "Inspiratory Indicies" in df.columns:
        # Convert to numpy array, handling NaN values
        insp_indices = df["Inspiratory Indicies"].values
        # Remove NaN values
        result["inspiratory_indices"] = insp_indices[~pd.isna(insp_indices)]
    
    # Add metadata
    result.attrs['subject_id'] = subject_id_str
    result.attrs['sampling_rate'] = _estimate_sampling_rate(result["time"].values)
    result.attrs['duration'] = result["time"].max() - result["time"].min()
    
    return result


def load_multiple_subjects(
    subject_ids: List[Union[int, str]],
    dataset_path: Union[str, Path]
) -> dict:
    """
    Load data for multiple subjects.
    
    Parameters
    ----------
    subject_ids : list of int or str
        List of subject IDs to load
    dataset_path : str or Path
        Path to the dataset root directory
        
    Returns
    -------
    dict
        Dictionary mapping subject_id (str) to DataFrame
    """
    dataset_path = Path(dataset_path)
    data_dict = {}
    
    for subject_id in subject_ids:
        try:
            df = load_subject_data(subject_id, dataset_path, use_precomputed_tv=True)
            subject_id_str = df.attrs.get('subject_id', str(subject_id).zfill(2))
            data_dict[subject_id_str] = df
        except Exception as e:
            print(f"Warning: Failed to load subject {subject_id}: {e}")
            continue
    
    return data_dict


def _estimate_sampling_rate(time_array: np.ndarray) -> float:
    """
    Estimate sampling rate from time array.
    
    Parameters
    ----------
    time_array : np.ndarray
        Time values in seconds
        
    Returns
    -------
    float
        Estimated sampling rate in Hz
    """
    if len(time_array) < 2:
        return 100.0  # Default
    
    dt = np.diff(time_array)
    # Remove outliers (e.g., gaps in recording)
    dt_clean = dt[dt < np.percentile(dt, 95)]
    
    if len(dt_clean) == 0:
        return 100.0  # Default
    
    mean_dt = np.mean(dt_clean)
    fs = 1.0 / mean_dt if mean_dt > 0 else 100.0
    
    return float(fs)


def get_available_subjects(dataset_path: Union[str, Path]) -> List[str]:
    """
    Get list of available subject IDs from dataset.
    
    Parameters
    ----------
    dataset_path : str or Path
        Path to the dataset root directory
        
    Returns
    -------
    list of str
        List of available subject ID strings (e.g., ['01', '02', ...])
    """
    dataset_path = Path(dataset_path)
    processed_dir = dataset_path / "Processed_Dataset"
    
    if not processed_dir.exists():
        return []
    
    subjects = []
    for filepath in processed_dir.glob("ProcessedData_Subject*.csv"):
        # Extract subject ID from filename
        # Format: ProcessedData_Subject01.csv
        stem = filepath.stem
        subject_id = stem.replace("ProcessedData_Subject", "")
        subjects.append(subject_id)
    
    return sorted(subjects)

