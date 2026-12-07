"""
Anomaly detection models for breathing pattern analysis.

This module provides machine learning models for detecting abnormal
breathing patterns, including Isolation Forest and LSTM Autoencoder.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Optional, Tuple
import warnings

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. LSTM Autoencoder will not work.")


class BreathingAnomalyDetector:
    """
    Isolation Forest-based anomaly detector for breathing patterns.
    """
    
    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 100,
        random_state: Optional[int] = None
    ):
        """
        Initialize Isolation Forest anomaly detector.
        
        Parameters
        ----------
        contamination : float, default=0.1
            Expected proportion of anomalies (0.0 to 0.5)
        n_estimators : int, default=100
            Number of trees in the forest
        random_state : int, optional
            Random state for reproducibility
        """
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def fit(self, X: np.ndarray):
        """
        Fit the anomaly detector.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        """
        X = np.asarray(X)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit Isolation Forest
        self.model.fit(X_scaled)
        self.is_fitted = True
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix
            
        Returns
        -------
        np.ndarray
            Predictions: 1 for normal, -1 for anomaly
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X = np.asarray(X)
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict(X_scaled)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores (lower = more anomalous).
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix
            
        Returns
        -------
        np.ndarray
            Anomaly scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before scoring")
        
        X = np.asarray(X)
        X_scaled = self.scaler.transform(X)
        
        return self.model.score_samples(X_scaled)


class LSTMAutoencoder(nn.Module if TORCH_AVAILABLE else object):
    """
    LSTM Autoencoder for temporal anomaly detection.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        latent_dim: int = 32,
        dropout: float = 0.1
    ):
        """
        Initialize LSTM Autoencoder.
        
        Parameters
        ----------
        input_dim : int
            Number of input features
        hidden_dim : int, default=64
            Hidden dimension of LSTM layers
        num_layers : int, default=2
            Number of LSTM layers
        latent_dim : int, default=32
            Latent dimension (bottleneck)
        dropout : float, default=0.1
            Dropout rate
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for LSTM Autoencoder")
        
        super(LSTMAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Latent layer
        self.latent = nn.Linear(hidden_dim, latent_dim)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        
        # Decoder
        self.decoder = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.output = nn.Linear(hidden_dim, input_dim)
        
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent representation."""
        _, (hidden, _) = self.encoder(x)
        # Take last layer's hidden state
        last_hidden = hidden[-1]
        latent = self.latent(last_hidden)
        return latent
    
    def decode(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Decode latent representation to output."""
        hidden = self.latent_to_hidden(latent)
        # Expand for LSTM input
        hidden = hidden.unsqueeze(0).repeat(self.num_layers, 1, 1)
        
        # Create input sequence (zeros)
        decoder_input = torch.zeros(
            latent.size(0), seq_len, self.hidden_dim,
            device=latent.device
        )
        
        # Decode
        output, _ = self.decoder(decoder_input, (hidden, torch.zeros_like(hidden)))
        output = self.output(output)
        return output
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        latent = self.encode(x)
        seq_len = x.size(1)
        reconstructed = self.decode(latent, seq_len)
        return reconstructed
    
    def fit(
        self,
        X: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        device: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Train the autoencoder.
        
        Parameters
        ----------
        X : np.ndarray
            Feature sequences (n_samples, seq_len, n_features)
        epochs : int, default=100
            Number of training epochs
        batch_size : int, default=32
            Batch size
        learning_rate : float, default=0.001
            Learning rate
        device : str, optional
            Device ('cpu' or 'cuda')
        verbose : bool, default=True
            Print training progress
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
        
        X = np.asarray(X)
        
        # Scale features
        # Reshape for scaling: (n_samples * seq_len, n_features)
        n_samples, seq_len, n_features = X.shape
        X_reshaped = X.reshape(-1, n_features)
        X_scaled = self.scaler.fit_transform(X_reshaped)
        X_scaled = X_scaled.reshape(n_samples, seq_len, n_features)
        
        # Convert to tensors
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        X_tensor = torch.FloatTensor(X_scaled).to(device)
        self.to(device)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        
        # Training loop
        self.train()
        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0
            
            # Batch training
            for i in range(0, len(X_tensor), batch_size):
                batch = X_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                reconstructed = self.forward(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                n_batches += 1
            
            avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
        
        self.is_fitted = True
        
    def reconstruct(self, X: np.ndarray, device: Optional[str] = None) -> np.ndarray:
        """
        Reconstruct input sequences.
        
        Parameters
        ----------
        X : np.ndarray
            Feature sequences
        device : str, optional
            Device ('cpu' or 'cuda')
            
        Returns
        -------
        np.ndarray
            Reconstructed sequences
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before reconstruction")
        
        X = np.asarray(X)
        n_samples, seq_len, n_features = X.shape
        
        # Scale
        X_reshaped = X.reshape(-1, n_features)
        X_scaled = self.scaler.transform(X_reshaped)
        X_scaled = X_scaled.reshape(n_samples, seq_len, n_features)
        
        # Convert to tensor
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        X_tensor = torch.FloatTensor(X_scaled).to(device)
        self.eval()
        
        with torch.no_grad():
            reconstructed = self.forward(X_tensor)
            reconstructed = reconstructed.cpu().numpy()
        
        # Inverse transform
        reconstructed_reshaped = reconstructed.reshape(-1, n_features)
        reconstructed_original = self.scaler.inverse_transform(reconstructed_reshaped)
        reconstructed_original = reconstructed_original.reshape(n_samples, seq_len, n_features)
        
        return reconstructed_original
    
    def get_reconstruction_error(self, X: np.ndarray, device: Optional[str] = None) -> np.ndarray:
        """
        Compute reconstruction error for each sample.
        
        Parameters
        ----------
        X : np.ndarray
            Feature sequences
        device : str, optional
            Device ('cpu' or 'cuda')
            
        Returns
        -------
        np.ndarray
            Mean squared reconstruction error per sample
        """
        X = np.asarray(X)
        reconstructed = self.reconstruct(X, device)
        
        # Compute MSE per sample
        mse = np.mean((X - reconstructed) ** 2, axis=(1, 2))
        
        return mse

