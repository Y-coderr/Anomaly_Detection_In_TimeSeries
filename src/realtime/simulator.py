"""
Simulate real-time sensor data stream from a turbofan engine.
"""

import numpy as np
import time
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Generator
import pandas as pd

class TurbofanSimulator:
    """Simulate turbofan engine sensor readings."""
    
    def __init__(
        self,
        data_path: Path,
        cycle_time: float = 1.0,
        noise_level: float = 0.1
    ):
        """
        Initialize simulator.
        
        Args:
            data_path: Path to real sensor data file
            cycle_time: Time between cycles in seconds
            noise_level: Amount of noise to add to readings
        """
        self.cycle_time = cycle_time
        self.noise_level = noise_level
        
        # Load real data for realistic simulation
        self.data = pd.read_csv(
            data_path,
            sep='\s+',
            header=None
        )
        
        # Get column names
        self.op_settings = [f'op_setting_{i}' for i in range(1, 4)]
        self.sensors = [f'sensor_{i}' for i in range(1, 22)]
        
        # Calculate mean and std of each sensor
        self.means = self.data.mean()
        self.stds = self.data.std()
    
    def generate_reading(self) -> Dict[str, float]:
        """Generate a single sensor reading."""
        reading = {}
        
        # Generate operational settings
        for i, col in enumerate(self.op_settings):
            base = self.means[i]
            std = self.stds[i]
            reading[col] = np.random.normal(base, std * self.noise_level)
        
        # Generate sensor readings
        for i, col in enumerate(self.sensors):
            base = self.means[i + 3]  # Skip first 3 columns (op settings)
            std = self.stds[i + 3]
            reading[col] = np.random.normal(base, std * self.noise_level)
        
        return reading
    
    def simulate_degradation(
        self,
        total_cycles: int,
        degradation_start: int
    ) -> Generator[Dict[str, float], None, None]:
        """
        Simulate engine degradation over time.
        
        Args:
            total_cycles: Total number of cycles to simulate
            degradation_start: Cycle at which degradation begins
        
        Yields:
            Dictionary of sensor readings
        """
        degradation_factor = 1.0
        
        for cycle in range(total_cycles):
            # Increase degradation after start point
            if cycle >= degradation_start:
                degradation_factor += 0.01
            
            # Generate base reading
            reading = self.generate_reading()
            
            # Apply degradation to sensitive sensors
            sensitive_sensors = ['sensor_2', 'sensor_7', 'sensor_12', 'sensor_15']
            for sensor in sensitive_sensors:
                reading[sensor] *= degradation_factor
            
            yield reading
            time.sleep(self.cycle_time)

def main():
    """Run simulator and save data."""
    # Initialize simulator
    simulator = TurbofanSimulator(
        data_path=Path('data/train_FD001.txt'),
        cycle_time=1.0,
        noise_level=0.1
    )
    
    # Create output directory
    output_dir = Path('data/simulated')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Simulate degradation
    print("Starting simulation...")
    readings = []
    
    try:
        for reading in simulator.simulate_degradation(
            total_cycles=300,
            degradation_start=200
        ):
            # Add timestamp
            reading['timestamp'] = datetime.now().isoformat()
            readings.append(reading)
            
            # Print current values
            print(f"\rCycle {len(readings)}", end="")
            
            # Save periodically
            if len(readings) % 50 == 0:
                with open(output_dir / 'simulation.json', 'w') as f:
                    json.dump(readings, f, indent=4)
    
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")
    
    # Save final results
    with open(output_dir / 'simulation.json', 'w') as f:
        json.dump(readings, f, indent=4)
    
    print(f"\nSimulation complete. Data saved to {output_dir}")

if __name__ == "__main__":
    main()