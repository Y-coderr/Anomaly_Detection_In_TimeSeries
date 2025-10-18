"""
Training loop implementation with early stopping and checkpointing.
"""

import logging
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any
import json
from tqdm import tqdm

from src.models.network import RNNPredictor, RNNAutoencoder
from src.utils.data_loader import get_data_loaders

logger = logging.getLogger(__name__)

def train_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> float:
    """
    Train for one epoch.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        
    Returns:
        mean_loss: Average loss for the epoch
    """
    model.train()
    total_loss = 0
    
    for batch_idx, (sequences, targets) in enumerate(train_loader):
        sequences = sequences.to(device)
        targets = targets.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(sequences)
        
        # Compute loss
        if isinstance(model, RNNAutoencoder):
            loss = criterion(outputs[1], sequences)  # reconstruction loss
        else:
            loss = criterion(outputs, targets.unsqueeze(1))
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(train_loader)

def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """
    Validate the model.
    
    Args:
        model: Neural network model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to run on
        
    Returns:
        mean_loss: Average validation loss
    """
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for sequences, targets in val_loader:
            sequences = sequences.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model(sequences)
            
            # Compute loss
            if isinstance(model, RNNAutoencoder):
                loss = criterion(outputs[1], sequences)
            else:
                loss = criterion(outputs, targets.unsqueeze(1))
            
            total_loss += loss.item()
    
    return total_loss / len(val_loader)

def train_model(args: Any, device: torch.device) -> Dict[str, Any]:
    """
    Train the model with early stopping and checkpointing.
    
    Args:
        args: Command line arguments
        device: Device to run on
        
    Returns:
        training_info: Dictionary containing training history and best model info
    """
    # Create data loaders
    train_loader, val_loader = get_data_loaders(
        args.data_dir,
        args.sequence_length,
        args.batch_size
    )
    
    # Create model
    input_size = next(iter(train_loader))[0].shape[2]  # number of features
    if args.model_type == 'lstm':
        model = RNNPredictor(
            input_size=input_size,
            hidden_size=args.hidden_size,
            cell_type='lstm'
        )
    else:  # gru
        model = RNNPredictor(
            input_size=input_size,
            hidden_size=args.hidden_size,
            cell_type='gru'
        )
    
    model = model.to(device)
    logger.info(f'Model architecture:\n{model}')
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5
    )
    
    # Training loop
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rates': []
    }
    
    # Create results directory
    model_dir = args.results_dir / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info('Starting training...')
    try:
        for epoch in range(args.epochs):
            # Train
            train_loss = train_epoch(
                model, train_loader, criterion, optimizer, device
            )
            
            # Validate
            val_loss = validate(model, val_loader, criterion, device)
            
            # Update learning rate
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']
            
            # Log progress
            logger.info(
                f'Epoch {epoch+1}/{args.epochs} - '
                f'train_loss: {train_loss:.6f} - '
                f'val_loss: {val_loss:.6f} - '
                f'lr: {current_lr:.6f}'
            )
            
            # Save history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['learning_rates'].append(current_lr)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                # Save model checkpoint
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'history': history
                }
                
                checkpoint_path = model_dir / f'best_model_{args.model_type}.pt'
                torch.save(checkpoint, checkpoint_path)
                logger.info(f'Saved best model to {checkpoint_path}')
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                logger.info(
                    f'Early stopping triggered after {epoch+1} epochs'
                )
                break
            
            # Save training history
            history_path = model_dir / 'training_history.json'
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=4)
    
    except KeyboardInterrupt:
        logger.info('Training interrupted by user')
    
    return {
        'history': history,
        'best_val_loss': best_val_loss,
        'final_epoch': epoch
    }