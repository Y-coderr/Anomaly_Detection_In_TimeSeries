"""
Evaluation and anomaly detection logic.
"""

import logging
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, precision_recall_curve, f1_score
from typing import Dict, Tuple, List, Any
import json

from src.models.network import RNNPredictor, RNNAutoencoder
from src.utils.data_loader import get_data_loaders

logger = logging.getLogger(__name__)

def load_best_model(
    model_path: Path,
    input_size: int,
    hidden_size: int,
    model_type: str,
    device: torch.device
) -> torch.nn.Module:
    """
    Load the best model from checkpoint.
    
    Args:
        model_path: Path to model checkpoint
        input_size: Number of input features
        hidden_size: Number of hidden units
        model_type: Type of model ('lstm' or 'gru')
        device: Device to load model on
        
    Returns:
        model: Loaded model
    """
    # Create model
    model = RNNPredictor(
        input_size=input_size,
        hidden_size=hidden_size,
        cell_type=model_type
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model

def calculate_prediction_errors(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate prediction errors for anomaly detection.
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device to run on
        
    Returns:
        predictions: Model predictions
        errors: Absolute errors between predictions and targets
    """
    predictions = []
    targets = []
    
    with torch.no_grad():
        for sequences, batch_targets in data_loader:
            sequences = sequences.to(device)
            outputs = model(sequences)
            
            if isinstance(model, RNNAutoencoder):
                pred = outputs[1]  # reconstruction
            else:
                pred = outputs
            
            predictions.extend(pred.cpu().numpy())
            targets.extend(batch_targets.numpy())
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    errors = np.abs(predictions - targets.reshape(-1, 1))
    
    return predictions, errors

def detect_anomalies(
    errors: np.ndarray,
    threshold_percentile: float = 95
) -> Tuple[np.ndarray, float]:
    """
    Detect anomalies based on prediction errors.
    
    Args:
        errors: Array of prediction errors
        threshold_percentile: Percentile for anomaly threshold
        
    Returns:
        is_anomaly: Boolean array indicating anomalies
        threshold: Threshold value used
    """
    threshold = np.percentile(errors, threshold_percentile)
    is_anomaly = errors > threshold
    
    return is_anomaly, threshold

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    errors: np.ndarray,
    is_anomaly: np.ndarray
) -> Dict[str, float]:
    """
    Calculate evaluation metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        errors: Prediction errors
        is_anomaly: Boolean array indicating anomalies
        
    Returns:
        metrics: Dictionary of metrics
    """
    # RUL prediction metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = np.mean(np.abs(errors))
    
    # Anomaly detection metrics
    # Assuming last 20% of lifecycle is anomalous (pre-failure)
    true_anomalies = np.zeros_like(y_true, dtype=bool)
    for engine_id in np.unique(range(len(y_true))):
        engine_length = len(y_true[range(len(y_true)) == engine_id])
        anomaly_start = int(0.8 * engine_length)
        true_anomalies[range(len(y_true)) == engine_id][anomaly_start:] = True
    
    precision, recall, _ = precision_recall_curve(true_anomalies, errors.ravel())
    f1 = f1_score(true_anomalies, is_anomaly.ravel())
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'precision': float(precision.mean()),
        'recall': float(recall.mean()),
        'f1_score': float(f1)
    }

def plot_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    errors: np.ndarray,
    is_anomaly: np.ndarray,
    save_dir: Path,
    engine_id: int = 0
):
    """
    Plot evaluation results.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        errors: Prediction errors
        is_anomaly: Boolean array indicating anomalies
        save_dir: Directory to save plots
        engine_id: ID of engine to plot
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot predictions vs actual
    plt.figure(figsize=(12, 6))
    plt.plot(y_true, label='Actual RUL')
    plt.plot(y_pred, label='Predicted RUL')
    plt.fill_between(
        range(len(is_anomaly)),
        y_pred.ravel(),
        where=is_anomaly.ravel(),
        color='red',
        alpha=0.3,
        label='Anomaly'
    )
    plt.xlabel('Time')
    plt.ylabel('Remaining Useful Life')
    plt.title('RUL Prediction and Anomaly Detection')
    plt.legend()
    plt.savefig(save_dir / 'rul_prediction.png')
    plt.close()
    
    # Plot error distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(errors.ravel(), bins=50)
    plt.xlabel('Prediction Error')
    plt.ylabel('Count')
    plt.title('Error Distribution')
    plt.savefig(save_dir / 'error_distribution.png')
    plt.close()

def evaluate_model(args: Any, device: torch.device):
    """
    Evaluate the model and detect anomalies.
    
    Args:
        args: Command line arguments
        device: Device to run on
    """
    # Load data
    _, test_loader = get_data_loaders(
        args.data_dir,
        args.sequence_length,
        args.batch_size
    )
    
    # Load model
    model_path = args.results_dir / 'models' / f'best_model_{args.model_type}.pt'
    input_size = next(iter(test_loader))[0].shape[2]
    model = load_best_model(
        model_path,
        input_size,
        args.hidden_size,
        args.model_type,
        device
    )
    
    # Calculate predictions and errors
    predictions, errors = calculate_prediction_errors(
        model,
        test_loader,
        device
    )
    
    # Detect anomalies
    is_anomaly, threshold = detect_anomalies(errors)
    
    # Calculate metrics
    # Collect all targets
    all_targets = []
    for _, batch_targets in test_loader:
        all_targets.extend(batch_targets.numpy())
    all_targets = np.array(all_targets)
    
    metrics = calculate_metrics(
        all_targets,
        predictions,
        errors,
        is_anomaly
    )
    
    # Save metrics
    metrics_path = args.results_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    logger.info(f'Metrics:\n{json.dumps(metrics, indent=4)}')
    
    # Plot results
    plot_dir = args.results_dir / 'plots'
    plot_results(
        all_targets,
        predictions,
        errors,
        is_anomaly,
        plot_dir
    )
    
    logger.info(f'Results saved to {args.results_dir}')