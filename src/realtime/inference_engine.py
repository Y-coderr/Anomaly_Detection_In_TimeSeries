"""
Real-time inference engine for anomaly detection.
"""

import torch
import numpy as np
from pathlib import Path
import json
from collections import deque
from typing import Dict, Optional, Tuple, List

from src.models.network import RNNPredictor

class RealTimeInferenceEngine:
    """Handle real-time model inference for anomaly detection."""
    
    def __init__(
        self,
        model_path: Path,
        sequence_length: int,
        hidden_size: int = 128,
        prediction_history_size: int = 1000,
        anomaly_threshold: float = 2.0
    ):
        """
        Initialize inference engine.
        
        Args:
            model_path: Path to saved model checkpoint
            sequence_length: Length of input sequences
            hidden_size: Hidden size of the model
            prediction_history_size: Number of predictions to keep
            anomaly_threshold: Z-score threshold for anomaly detection
        """
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.prediction_history = deque(maxlen=prediction_history_size)
        self.anomaly_threshold = anomaly_threshold
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Statistics for anomaly detection
        self.prediction_mean = 0.0
        self.prediction_std = 1.0
        self.n_predictions = 0
    
    def _load_model(self, model_path: Path) -> torch.nn.Module:
        """Load and initialize the model."""
        # Create model with correct architecture (21 sensors)
        model = RNNPredictor(
            input_size=22,  # Number of sensors + time
            hidden_size=self.hidden_size,
            num_layers=2,
            dropout=0.1,
            cell_type='lstm'
        )
        
        # Load checkpoint
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model
    
    def update_statistics(self, prediction: float):
        """Update running statistics with new prediction."""
        self.n_predictions += 1
        
        # Update mean and std using Welford's online algorithm
        delta = prediction - self.prediction_mean
        self.prediction_mean += delta / self.n_predictions
        
        if self.n_predictions > 1:
            delta2 = prediction - self.prediction_mean
            self.prediction_std = np.sqrt(
                (self.prediction_std**2 * (self.n_predictions - 2) + delta * delta2) /
                (self.n_predictions - 1)
            )
    
    def predict(
        self,
        sequence: np.ndarray
    ) -> Tuple[float, bool, Optional[np.ndarray]]:
        """
        Make prediction on a sequence.
        
        Args:
            sequence: Input sequence of shape (sequence_length, n_features)
        
        Returns:
            Tuple of (anomaly_score, is_anomaly, reconstructed_sequence)
        """
        # Convert to tensor
        x = torch.FloatTensor(sequence).unsqueeze(0)  # Add batch dimension
        
        # Make prediction
        with torch.no_grad():
            reconstruction = self.model(x)
            reconstruction = reconstruction.squeeze(0).numpy()
            
            # Calculate reconstruction error (anomaly score)
            error = torch.mean((reconstruction - x.squeeze(0)) ** 2).item()
        
        # Update statistics
        self.update_statistics(error)
        self.prediction_history.append(error)
        
        # Determine if anomaly
        if self.n_predictions < 100:  # Wait for enough data
            is_anomaly = False
        else:
            z_score = (error - self.prediction_mean) / max(self.prediction_std, 1e-8)
            is_anomaly = z_score > self.anomaly_threshold
        
        return error, is_anomaly, reconstruction
    
    def get_threshold(self) -> float:
        """Get current anomaly threshold value."""
        return self.prediction_mean + self.anomaly_threshold * self.prediction_std
    
    def get_prediction_history(self) -> List[float]:
        """Get list of recent prediction scores."""
        return list(self.prediction_history)
    
    def save_state(self, path: Path):
        """Save engine state for later restoration."""
        state = {
            'prediction_mean': self.prediction_mean,
            'prediction_std': self.prediction_std,
            'n_predictions': self.n_predictions,
            'prediction_history': list(self.prediction_history)
        }
        
        with open(path, 'w') as f:
            json.dump(state, f)
    
    def load_state(self, path: Path):
        """Load saved engine state."""
        with open(path, 'r') as f:
            state = json.load(f)
        
        self.prediction_mean = state['prediction_mean']
        self.prediction_std = state['prediction_std']
        self.n_predictions = state['n_predictions']
        self.prediction_history = deque(
            state['prediction_history'],
            maxlen=self.prediction_history.maxlen
        )