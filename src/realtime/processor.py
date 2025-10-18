"""
Real-time data processing module for streaming sensor data.
"""

import numpy as np
from collections import deque
from typing import Dict, List, Optional
import time
from datetime import datetime

class RealTimeProcessor:
    """Process streaming sensor data for real-time anomaly detection."""
    
    def __init__(
        self,
        sequence_length: int,
        feature_names: List[str],
        buffer_size: Optional[int] = None
    ):
        """
        Initialize the real-time processor.
        
        Args:
            sequence_length: Length of sequences for model input
            feature_names: List of sensor names to process
            buffer_size: Maximum size of the data buffer (optional)
        """
        self.sequence_length = sequence_length
        self.feature_names = feature_names
        self.buffer_size = buffer_size or (sequence_length * 2)
        
        # Initialize data buffer
        self.data_buffer = deque(maxlen=self.buffer_size)
        
        # Track statistics for normalization
        self.means = {}
        self.stds = {}
        self.n_samples = 0
        
    def update_statistics(self, reading: Dict[str, float]):
        """Update running statistics with new reading."""
        self.n_samples += 1
        
        for feature in self.feature_names:
            value = reading[feature]
            
            if feature not in self.means:
                self.means[feature] = value
                self.stds[feature] = 0.0
            else:
                # Update mean and std using Welford's online algorithm
                delta = value - self.means[feature]
                self.means[feature] += delta / self.n_samples
                
                delta2 = value - self.means[feature]
                self.stds[feature] += delta * delta2
        
        # Finalize standard deviations
        if self.n_samples > 1:
            for feature in self.feature_names:
                self.stds[feature] = np.sqrt(
                    self.stds[feature] / (self.n_samples - 1)
                )
    
    def normalize_reading(self, reading: Dict[str, float]) -> Dict[str, float]:
        """Normalize a single reading using current statistics."""
        normalized = {}
        
        for feature in self.feature_names:
            value = reading[feature]
            std = max(self.stds.get(feature, 1.0), 1e-8)  # Avoid division by zero
            normalized[feature] = (value - self.means.get(feature, 0.0)) / std
        
        return normalized
    
    def add_reading(self, reading: Dict[str, float]):
        """
        Process and add a new sensor reading.
        
        Args:
            reading: Dictionary of sensor readings
        """
        # Add timestamp if not present
        if 'timestamp' not in reading:
            reading['timestamp'] = datetime.now().isoformat()
        
        # Update statistics
        self.update_statistics(reading)
        
        # Normalize and store reading
        normalized = self.normalize_reading(reading)
        self.data_buffer.append(normalized)
    
    def get_current_sequence(self) -> Optional[np.ndarray]:
        """
        Get the most recent sequence for model input.
        
        Returns:
            Numpy array of shape (sequence_length, n_features) if enough data,
            None otherwise
        """
        if len(self.data_buffer) < self.sequence_length:
            return None
        
        # Extract last sequence_length readings
        sequence = list(self.data_buffer)[-self.sequence_length:]
        
        # Convert to numpy array
        features = []
        for reading in sequence:
            features.append([reading[f] for f in self.feature_names])
        
        return np.array(features)
    
    def get_latest_timestamp(self) -> Optional[str]:
        """Get timestamp of most recent reading."""
        if not self.data_buffer:
            return None
        return list(self.data_buffer)[-1].get('timestamp')
    
    def clear_buffer(self):
        """Clear the data buffer."""
        self.data_buffer.clear()