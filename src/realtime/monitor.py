"""
Main script for real-time anomaly detection monitoring.
"""

import sys
from pathlib import Path
import time
import argparse
import json
import multiprocessing as mp
from queue import Empty
import logging
from typing import Dict, Optional

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

from src.realtime.processor import RealTimeProcessor
from src.realtime.inference_engine import RealTimeInferenceEngine
from src.realtime.advanced_simulator import AdvancedTurbofanSimulator

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def simulate_data(
    data_queue: mp.Queue,
    stop_event: mp.Event,
    data_path: Path,
    cycle_time: float = 0.1  # Reduced default cycle time
):
    """
    Simulate sensor data stream in a separate process.
    
    Args:
        data_queue: Queue to send data to main process
        stop_event: Event to signal process termination
        data_path: Path to training data file (not used anymore)
        cycle_time: Time between readings in seconds
    """
    simulator = AdvancedTurbofanSimulator(
        cycle_time=cycle_time,
        noise_level=0.1
    )
    
    try:
        # Use the simulate method with max_cycles parameter
        for reading in simulator.simulate(max_cycles=1000):
            if stop_event.is_set():
                break
            data_queue.put(reading)
    except Exception as e:
        logger.error(f"Simulator error: {e}")
    finally:
        logger.info("Simulator shutting down")

def process_stream(
    model_path: Path,
    data_path: Path,
    sequence_length: int = 50,
    cycle_time: float = 1.0
):
    """
    Process streaming data and detect anomalies.
    
    Args:
        model_path: Path to saved model
        data_path: Path to training data file
        sequence_length: Length of sequences for model input
        cycle_time: Time between readings in seconds
    """
    # Initialize feature names
    # We have 21 sensor features (1-21)
    feature_names = [f'sensor_{i}' for i in range(1, 22)]
    
    # Initialize components
    processor = RealTimeProcessor(
        sequence_length=sequence_length,
        feature_names=feature_names
    )
    
    engine = RealTimeInferenceEngine(
        model_path=model_path,
        sequence_length=sequence_length
    )
    
    # Set up multiprocessing
    data_queue = mp.Queue()
    stop_event = mp.Event()
    
    # Start simulator in separate process
    simulator_process = mp.Process(
        target=simulate_data,
        args=(data_queue, stop_event, data_path, cycle_time)
    )
    simulator_process.start()
    
    try:
        while True:
            try:
                # Get new reading
                reading = data_queue.get(timeout=5.0)
                
                # Process reading
                processor.add_reading(reading)
                
                # Get sequence for prediction
                sequence = processor.get_current_sequence()
                if sequence is not None:
                    # Make prediction
                    score, is_anomaly, _ = engine.predict(sequence)
                    
                    # Log results
                    status = "ANOMALY" if is_anomaly else "normal"
                    logger.info(
                        f"Score: {score:.4f} - Status: {status} - "
                        f"Threshold: {engine.get_threshold():.4f}"
                    )
                    
                    # Save results
                    result = {
                        'timestamp': processor.get_latest_timestamp(),
                        'score': score,
                        'is_anomaly': is_anomaly,
                        'threshold': engine.get_threshold()
                    }
                    
                    output_dir = Path('data/results')
                    output_dir.mkdir(parents=True, exist_ok=True)
                    
                    with open(output_dir / 'latest.json', 'w') as f:
                        json.dump(result, f, indent=4)
            
            except Empty:
                logger.warning("No data received for 5 seconds")
                continue
            
            except KeyboardInterrupt:
                logger.info("Shutting down...")
                break
            
            except Exception as e:
                logger.error(f"Error processing data: {e}")
                break
    
    finally:
        # Clean up
        stop_event.set()
        simulator_process.join(timeout=5.0)
        if simulator_process.is_alive():
            simulator_process.terminate()

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Real-time anomaly detection monitoring'
    )
    
    parser.add_argument(
        '--model-path',
        type=Path,
        required=True,
        help='Path to saved model'
    )
    
    parser.add_argument(
        '--data-path',
        type=Path,
        required=True,
        help='Path to training data file'
    )
    
    parser.add_argument(
        '--sequence-length',
        type=int,
        default=50,
        help='Length of sequences for model input'
    )
    
    parser.add_argument(
        '--cycle-time',
        type=float,
        default=0.1,  # Reduced default cycle time
        help='Time between readings in seconds'
    )
    
    args = parser.parse_args()
    
    # Start processing
    process_stream(
        model_path=args.model_path,
        data_path=args.data_path,
        sequence_length=args.sequence_length,
        cycle_time=args.cycle_time
    )

if __name__ == '__main__':
    main()