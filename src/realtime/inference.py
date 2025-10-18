"""
Real-time inference pipeline for anomaly detection.
"""

import torch
import numpy as np
from pathlib import Path
import logging
from collections import deque
from typing import Dict, List, Optional, Tuple
import json
import time
from datetime import datetime

from src.models.network import RNNPredictor
from src.utils.data_loader import StandardScaler

logger = logging.getLogger(__name__)

class RealTimeAnomalyDetector:
    """Real-time anomaly detector for streaming sensor data."""
    
    def __init__(
        self,
        model_path: Path,
        scaler_path: Path,
        sequence_length: int = 50,
        hidden_size: int = 128,
        threshold_percentile: float = 95,
        alert_threshold: float = 0.8
    ):
        """
        Initialize real-time anomaly detector.
        
        Args:
            model_path: Path to saved model checkpoint
            scaler_path: Path to saved scaler
            sequence_length: Length of input sequences
            hidden_size: Number of hidden units in model
            threshold_percentile: Percentile for anomaly threshold
            alert_threshold: Threshold for triggering alerts (0-1)
        """
        self.sequence_length = sequence_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model(model_path, hidden_size)
        
        # Load scaler
        self.scaler = self._load_scaler(scaler_path)
        
        # Initialize sequence buffer
        self.sequence_buffer = deque(maxlen=sequence_length)
        
        # Initialize thresholds
        self.threshold_percentile = threshold_percentile
        self.alert_threshold = alert_threshold
        self.anomaly_threshold = None
        
        # Initialize history
        self.prediction_history = []
        self.error_history = []
        self.alert_history = []
    
    def _load_model(self, model_path: Path, hidden_size: int) -> torch.nn.Module:
        """Load trained model from checkpoint."""
        input_size = 24  # 3 operational settings + 21 sensors
        model = RNNPredictor(
            input_size=input_size,
            hidden_size=hidden_size
        )
        
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def _load_scaler(self, scaler_path: Path) -> StandardScaler:
        """Load fitted scaler."""
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return scaler
    
    def update_sequence(self, sensor_data: Dict[str, float]) -> None:
        """
        Update sequence buffer with new sensor data.
        
        Args:
            sensor_data: Dictionary of sensor readings
        """
        # Convert dict to array in correct order
        data_array = np.array([
            sensor_data[f'op_setting_{i}'] for i in range(1, 4)
        ] + [
            sensor_data[f'sensor_{i}'] for i in range(1, 22)
        ]).reshape(1, -1)
        
        # Normalize data
        data_normalized = self.scaler.transform(data_array)
        
        # Add to buffer
        self.sequence_buffer.append(data_normalized[0])
    
    def predict(self) -> Tuple[float, bool, float]:
        """
        Make prediction and check for anomalies.
        
        Returns:
            rul: Predicted Remaining Useful Life
            is_anomaly: Whether current state is anomalous
            anomaly_score: Score indicating degree of anomaly (0-1)
        """
        if len(self.sequence_buffer) < self.sequence_length:
            return None, False, 0.0
        
        # Prepare sequence
        sequence = np.array(list(self.sequence_buffer))
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            prediction = self.model(sequence_tensor)
            rul = prediction.item()
        
        # Calculate error and anomaly score
        if self.prediction_history:
            error = abs(rul - self.prediction_history[-1])
            self.error_history.append(error)
            
            # Update anomaly threshold
            if len(self.error_history) >= 100:  # Need enough history
                self.anomaly_threshold = np.percentile(
                    self.error_history, 
                    self.threshold_percentile
                )
            
            # Check for anomaly
            if self.anomaly_threshold is not None:
                anomaly_score = error / self.anomaly_threshold
                is_anomaly = anomaly_score > self.alert_threshold
            else:
                anomaly_score = 0.0
                is_anomaly = False
        else:
            error = 0.0
            anomaly_score = 0.0
            is_anomaly = False
        
        # Update history
        self.prediction_history.append(rul)
        if is_anomaly:
            self.alert_history.append({
                'timestamp': datetime.now().isoformat(),
                'rul': rul,
                'anomaly_score': anomaly_score
            })
        
        return rul, is_anomaly, anomaly_score
    
    def get_status(self) -> Dict:
        """Get current system status."""
        return {
            'current_rul': self.prediction_history[-1] if self.prediction_history else None,
            'anomaly_threshold': self.anomaly_threshold,
            'sequence_buffer_size': len(self.sequence_buffer),
            'total_predictions': len(self.prediction_history),
            'total_alerts': len(self.alert_history),
            'recent_alerts': self.alert_history[-5:]  # Last 5 alerts
        }
    
    def save_history(self, save_path: Path) -> None:
        """Save prediction and alert history."""
        history = {
            'predictions': self.prediction_history,
            'errors': self.error_history,
            'alerts': self.alert_history
        }
        
        with open(save_path, 'w') as f:
            json.dump(history, f, indent=4)