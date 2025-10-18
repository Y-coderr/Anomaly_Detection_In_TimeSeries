#!/usr/bin/env python3
"""
Main entry point for Anomaly Detection in Time Series using LSTM/GRU
on NASA C-MAPSS Turbofan Engine Dataset.
"""

import argparse
import logging
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Anomaly Detection in Time Series using LSTM/GRU'
    )
    parser.add_argument(
        '--data-dir',
        type=Path,
        default=Path('data'),
        help='Directory containing the NASA C-MAPSS dataset files'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['lstm', 'gru'],
        default='lstm',
        help='Type of RNN cell to use'
    )
    parser.add_argument(
        '--sequence-length',
        type=int,
        default=50,
        help='Length of input sequences'
    )
    parser.add_argument(
        '--hidden-size',
        type=int,
        default=128,
        help='Number of hidden units in RNN'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Training batch size'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Learning rate for optimizer'
    )
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=Path('results'),
        help='Directory to save results'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'evaluate'],
        default='train',
        help='Program mode: train or evaluate'
    )
    
    return parser.parse_args()

def main():
    """Main execution flow."""
    args = parse_args()
    logger.info(f'Running with arguments: {args}')
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    
    # Verify data files exist
    data_files = ['train_FD001.txt', 'test_FD001.txt', 'RUL_FD001.txt']
    for file in data_files:
        if not (args.data_dir / file).exists():
            raise FileNotFoundError(
                f'Data file {file} not found in {args.data_dir}. '
                'Please download the NASA C-MAPSS dataset.'
            )
    
    if args.mode == 'train':
        # Import here to avoid loading unnecessary modules
        from src.train import train_model
        train_model(args, device)
    else:
        # Import here to avoid loading unnecessary modules
        from src.evaluate import evaluate_model
        evaluate_model(args, device)

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception("An error occurred during execution:")
        raise