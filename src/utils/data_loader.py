"""
Data loading and preprocessing utilities for NASA C-MAPSS dataset.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict

# Column names for the dataset
# First 2 columns are: unit number, time cycles
# Next 3 columns are operational settings
# Remaining columns are sensor readings
COLUMNS = ['unit_number', 'time_cycles'] + \
         [f'op_setting_{i}' for i in range(1, 4)] + \
         [f'sensor_{i}' for i in range(1, 22)]

class CMAPSSDataset(Dataset):
    """PyTorch Dataset for C-MAPSS data."""
    
    def __init__(
        self,
        sequences: np.ndarray,
        targets: np.ndarray,
        sequence_length: int = 50
    ):
        """
        Initialize the dataset.
        
        Args:
            sequences: Array of sensor and operational setting sequences
            targets: Array of RUL values
            sequence_length: Length of input sequences
        """
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
        self.sequence_length = sequence_length
        
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.targets[idx]

def load_cmapss_data(
    data_dir: Path,
    sequence_length: int = 50,
    train_test_split: float = 0.8
) -> Tuple[DataLoader, DataLoader, StandardScaler]:
    """
    Load and preprocess the C-MAPSS dataset.
    
    Args:
        data_dir: Directory containing dataset files
        sequence_length: Length of input sequences
        train_test_split: Fraction of data to use for training
    
    Returns:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        scaler: Fitted StandardScaler for feature normalization
    """
    # Load the raw data
    train_data = pd.read_csv(
        data_dir / 'train_FD001.txt',
        sep='\s+',
        header=None,
        names=COLUMNS,
        index_col=False
    )
    test_data = pd.read_csv(
        data_dir / 'test_FD001.txt',
        sep='\s+',
        header=None,
        names=COLUMNS,
        index_col=False
    )
    test_rul = pd.read_csv(
        data_dir / 'RUL_FD001.txt',
        sep='\s+',
        header=None,
        names=['RUL'],
        index_col=False
    )
    
    # Clean the data
    train_data = train_data.drop(['unit_number', 'time_cycles'], axis=1)
    test_data = test_data.drop(['unit_number', 'time_cycles'], axis=1)
    
    # Normalize features
    scaler = StandardScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    test_data_scaled = scaler.transform(test_data)
    
    # Create sequences and targets
    train_sequences, train_targets = create_sequences(
        train_data_scaled,
        sequence_length
    )
    test_sequences, test_targets = create_sequences(
        test_data_scaled,
        sequence_length,
        test_rul.values,
        is_test=True
    )
    
    # Create datasets
    train_dataset = CMAPSSDataset(train_sequences, train_targets)
    test_dataset = CMAPSSDataset(test_sequences, test_targets)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, test_loader, scaler

def create_sequences(
    data: np.ndarray,
    sequence_length: int,
    rul_values: np.ndarray = None,
    is_test: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sequences from time series data.
    
    Args:
        data: Input time series data
        sequence_length: Length of input sequences
        rul_values: Optional RUL values for test data
    
    Returns:
        sequences: Array of input sequences
        targets: Array of target values (RUL)
    """
    sequences = []
    targets = []
    
    # Convert data to numpy array if it's a DataFrame
    if hasattr(data, 'values'):
        data = data.values
    
    # Group by engine ID
    unique_engines = np.unique(data[:, 0])
    
    # For test data, ensure we only process engines we have RUL values for
    if is_test and rul_values is not None:
        n_test_engines = len(rul_values)
        unique_engines = unique_engines[:n_test_engines]
    
    for i, engine_id in enumerate(unique_engines):
        # Get data for this engine
        engine_data = data[data[:, 0] == engine_id]
        
        # Remove engine ID and time cycles columns
        engine_data = engine_data[:, 2:]  # Keep only operational settings and sensors
        
        if rul_values is not None:
            # For test data, use provided RUL values
            # The RUL value is the final RUL for this engine
            final_rul = rul_values.iloc[i, 0] if hasattr(rul_values, 'iloc') else rul_values[i]  # Get scalar value
            # Generate RUL for each time step (counting down to final_rul)
            rul = np.arange(start=final_rul + len(engine_data), 
                          stop=final_rul, 
                          step=-1)
        else:
            # For training data, RUL is the number of remaining cycles
            rul = np.arange(start=len(engine_data), 
                          stop=0, 
                          step=-1)
        
        # Create sequences
        for j in range(len(engine_data) - sequence_length + 1):
            # Extract sequence and corresponding RUL
            seq = engine_data[j:j + sequence_length]
            target_rul = rul[j + sequence_length - 1]
            
            sequences.append(seq)
            targets.append(target_rul)
    
    return np.array(sequences), np.array(targets)

def get_data_loaders(
    data_dir: Path,
    sequence_length: int = 50,
    batch_size: int = 32
) -> Tuple[DataLoader, DataLoader]:
    """
    Get train and test data loaders.
    
    Args:
        data_dir: Directory containing dataset files
        sequence_length: Length of input sequences
        batch_size: Batch size for training
        
    Returns:
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
    """
    # Load and preprocess data
    train_loader, test_loader, _ = load_cmapss_data(
        data_dir,
        sequence_length=sequence_length
    )
    
    return train_loader, test_loader