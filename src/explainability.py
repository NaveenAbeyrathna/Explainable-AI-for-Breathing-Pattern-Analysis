"""
Explainable AI utilities for breathing pattern analysis.

This module provides functions for explaining model decisions using
SHAP values and reconstruction error attribution.
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple
import warnings

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Explainability functions will be limited.")


def explain_with_shap(
    model,
    features: np.ndarray,
    sample_indices: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
    background_data: Optional[np.ndarray] = None,
    n_samples: int = 100
) -> Dict:
    """
    Compute SHAP values for model predictions.
    
    Parameters
    ----------
    model
        Trained model (must have predict or decision_function method)
    features : np.ndarray
        Feature matrix (n_samples, n_features)
    sample_indices : np.ndarray, optional
        Indices of samples to explain (if None, explain all)
    feature_names : list of str, optional
        Names of features
    background_data : np.ndarray, optional
        Background dataset for SHAP (if None, uses subset of features)
    n_samples : int, default=100
        Number of background samples to use
        
    Returns
    -------
    dict
        Dictionary containing:
        - shap_values: SHAP values array
        - expected_value: Expected value (baseline)
        - feature_names: Feature names
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP is required for explainability")
    
    features = np.asarray(features)
    
    # Select samples to explain
    if sample_indices is not None:
        samples_to_explain = features[sample_indices]
    else:
        samples_to_explain = features
    
    # Prepare background data
    if background_data is None:
        # Use subset of features as background
        n_background = min(n_samples, len(features))
        background_indices = np.random.choice(len(features), n_background, replace=False)
        background_data = features[background_indices]
    else:
        background_data = np.asarray(background_data)
    
    # Create feature names if not provided
    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(features.shape[1])]
    
    # Create SHAP explainer
    # Try TreeExplainer first (for tree-based models)
    try:
        if hasattr(model, 'model') and hasattr(model.model, 'tree_'):
            explainer = shap.TreeExplainer(model.model)
            shap_values = explainer.shap_values(samples_to_explain)
        else:
            # Use KernelExplainer for other models
            explainer = shap.KernelExplainer(model.predict, background_data)
            shap_values = explainer.shap_values(samples_to_explain)
    except Exception as e:
        # Fall back to KernelExplainer
        warnings.warn(f"TreeExplainer failed, using KernelExplainer: {e}")
        explainer = shap.KernelExplainer(model.predict, background_data)
        shap_values = explainer.shap_values(samples_to_explain)
    
    # Handle case where shap_values is a list (binary classification)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use positive class
    
    # Get expected value
    if hasattr(explainer, 'expected_value'):
        expected_value = explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[0] if len(expected_value) > 0 else 0.0
    else:
        expected_value = 0.0
    
    return {
        'shap_values': shap_values,
        'expected_value': expected_value,
        'feature_names': feature_names,
        'explainer': explainer
    }


def attribute_reconstruction_error(
    autoencoder,
    features: np.ndarray,
    window_idx: int,
    device: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    Attribute reconstruction error to individual features.
    
    Parameters
    ----------
    autoencoder
        Trained LSTM Autoencoder model
    features : np.ndarray
        Feature sequences (n_samples, seq_len, n_features)
    window_idx : int
        Index of window to analyze
    device : str, optional
        Device ('cpu' or 'cuda')
        
    Returns
    -------
    dict
        Dictionary containing:
        - feature_errors: Reconstruction error per feature
        - total_error: Total reconstruction error
        - feature_contributions: Relative contribution of each feature
    """
    features = np.asarray(features)
    
    if window_idx >= len(features):
        raise ValueError(f"window_idx {window_idx} out of range")
    
    # Get reconstruction
    window_data = features[window_idx:window_idx+1]
    reconstructed = autoencoder.reconstruct(window_data, device)
    
    # Compute error per feature (MSE)
    original = window_data[0]  # (seq_len, n_features)
    recon = reconstructed[0]   # (seq_len, n_features)
    
    feature_errors = np.mean((original - recon) ** 2, axis=0)  # (n_features,)
    total_error = np.mean(feature_errors)
    
    # Relative contributions
    if total_error > 1e-10:
        feature_contributions = feature_errors / total_error
    else:
        feature_contributions = np.zeros_like(feature_errors)
    
    return {
        'feature_errors': feature_errors,
        'total_error': total_error,
        'feature_contributions': feature_contributions
    }


def interpret_anomaly(
    shap_values: np.ndarray,
    feature_names: List[str],
    threshold: float = 0.1,
    sample_idx: int = 0
) -> Dict[str, any]:
    """
    Generate human-readable interpretation of anomaly from SHAP values.
    
    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values (n_samples, n_features) or (n_features,) for single sample
    feature_names : list of str
        Names of features
    threshold : float, default=0.1
        Threshold for significant contribution (absolute value)
    sample_idx : int, default=0
        Index of sample to interpret (if shap_values is 2D)
        
    Returns
    -------
    dict
        Dictionary containing:
        - interpretation: Human-readable explanation
        - contributing_features: Features with significant contributions
        - physiological_explanation: Physiological interpretation
    """
    shap_values = np.asarray(shap_values)
    
    # Handle 2D array
    if shap_values.ndim == 2:
        shap_vals = shap_values[sample_idx]
    else:
        shap_vals = shap_values
    
    # Find significant contributions
    abs_shap = np.abs(shap_vals)
    significant_mask = abs_shap > threshold
    significant_indices = np.where(significant_mask)[0]
    
    # Get contributing features
    contributing_features = []
    for idx in significant_indices:
        feature_name = feature_names[idx] if idx < len(feature_names) else f"Feature_{idx}"
        contribution = shap_vals[idx]
        contributing_features.append({
            'feature': feature_name,
            'contribution': float(contribution),
            'abs_contribution': float(abs_shap[idx])
        })
    
    # Sort by absolute contribution
    contributing_features.sort(key=lambda x: x['abs_contribution'], reverse=True)
    
    # Generate physiological interpretation
    physiological_explanation = _generate_physiological_interpretation(
        contributing_features, feature_names
    )
    
    # Generate text interpretation
    interpretation_parts = []
    for feat_info in contributing_features[:5]:  # Top 5
        feature = feat_info['feature']
        contrib = feat_info['contribution']
        direction = "increased" if contrib > 0 else "decreased"
        interpretation_parts.append(
            f"{feature} {direction} (contribution: {contrib:.3f})"
        )
    
    interpretation = "Anomaly detected. Key contributing factors:\n" + "\n".join(
        [f"  - {part}" for part in interpretation_parts]
    )
    
    return {
        'interpretation': interpretation,
        'contributing_features': contributing_features,
        'physiological_explanation': physiological_explanation
    }


def _generate_physiological_interpretation(
    contributing_features: List[Dict],
    feature_names: List[str]
) -> str:
    """
    Generate physiological interpretation from feature contributions.
    
    Parameters
    ----------
    contributing_features : list
        List of feature contribution dictionaries
    feature_names : list of str
        Feature names
        
    Returns
    -------
    str
        Physiological interpretation
    """
    explanations = []
    
    for feat_info in contributing_features:
        feature = feat_info['feature'].lower()
        contrib = feat_info['contribution']
        
        if 'tidal' in feature and 'mean' in feature:
            if contrib < 0:
                explanations.append("Decreased mean tidal volume suggests shallow breathing")
            else:
                explanations.append("Increased tidal volume variability")
        
        elif 'cv' in feature or 'variability' in feature:
            if contrib > 0:
                explanations.append("Increased variability indicates irregular breathing pattern")
        
        elif 'breathing_rate' in feature or 'rate' in feature:
            if contrib > 0:
                explanations.append("Elevated breathing rate detected")
            else:
                explanations.append("Reduced breathing rate detected")
        
        elif 'ibi' in feature or 'interval' in feature:
            if contrib > 0:
                explanations.append("Irregular inter-breath intervals")
        
        elif 'ie' in feature or 'ratio' in feature:
            explanations.append("Altered inspiration/expiration ratio suggests respiratory instability")
    
    if len(explanations) == 0:
        return "Anomaly detected but no clear physiological pattern identified from available features."
    
    return "Physiological interpretation:\n" + "\n".join([f"  - {exp}" for exp in explanations[:5]])


def plot_shap_summary(
    shap_values: np.ndarray,
    feature_names: List[str],
    plot_type: str = 'bar'
):
    """
    Plot SHAP summary (requires matplotlib and shap).
    
    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values
    feature_names : list of str
        Feature names
    plot_type : str, default='bar'
        Plot type: 'bar', 'summary', 'waterfall'
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP is required for plotting")
    
    import matplotlib.pyplot as plt
    
    shap_values = np.asarray(shap_values)
    
    # Handle 2D array (take mean across samples)
    if shap_values.ndim == 2:
        shap_vals = np.mean(np.abs(shap_values), axis=0)
    else:
        shap_vals = np.abs(shap_values)
    
    # Create feature importance plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if plot_type == 'bar':
        # Bar plot of mean absolute SHAP values
        sorted_indices = np.argsort(shap_vals)[::-1]
        sorted_values = shap_vals[sorted_indices]
        sorted_names = [feature_names[i] for i in sorted_indices]
        
        ax.barh(range(len(sorted_names)), sorted_values)
        ax.set_yticks(range(len(sorted_names)))
        ax.set_yticklabels(sorted_names)
        ax.set_xlabel('Mean |SHAP Value|')
        ax.set_title('Feature Importance (SHAP)')
        ax.invert_yaxis()
    
    plt.tight_layout()
    return fig, ax

