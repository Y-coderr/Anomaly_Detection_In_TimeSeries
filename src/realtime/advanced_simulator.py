"""
Advanced turbofan engine sensor simulator with realistic patterns.
"""

import numpy as np
import time
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Generator, List, Optional
import pandas as pd
import random
from scipy.signal import savgol_filter

class AdvancedTurbofanSimulator:
    """Simulate realistic turbofan engine sensor readings with various patterns."""
    
    def __init__(
        self,
        base_data_path: Optional[Path] = None,
        cycle_time: float = 1.0,
        noise_level: float = 0.1
    ):
        """
        Initialize simulator with realistic patterns.
        
        Args:
            base_data_path: Optional path to real sensor data for initialization
            cycle_time: Time between readings in seconds
            noise_level: Base noise level for sensors
        """
        self.cycle_time = cycle_time
        self.noise_level = noise_level
        
        # Sensor configuration
        self.n_sensors = 21
        self.sensor_names = [f'sensor_{i}' for i in range(1, self.n_sensors + 1)]
        
        # Load base statistics if provided
        if base_data_path is not None and base_data_path.exists():
            data = pd.read_csv(base_data_path, sep='\s+', header=None)
            # Select only sensor columns (assuming they are the last 21 columns)
            sensor_data = data.iloc[:, -self.n_sensors:]
            self.base_means = sensor_data.mean()
            self.base_stds = sensor_data.std()
        else:
            # Generate realistic base values
            self.base_means = self._generate_base_means()
            self.base_stds = self._generate_base_stds()
        
        # Initialize patterns
        self.patterns = self._initialize_patterns()
        
        # Failure modes
        self.failure_modes = self._initialize_failure_modes()
        self.active_failures = []
        
        # State
        self.cycle = 0
        self.seasonal_phase = 0
        
    def _generate_base_means(self) -> np.ndarray:
        """Generate realistic base means for sensors."""
        # Temperature sensors (higher values)
        temp_sensors = [1, 5, 9, 13, 17]
        # Pressure sensors (medium values)
        pressure_sensors = [2, 6, 10, 14, 18]
        # Vibration sensors (lower values)
        vibration_sensors = [3, 7, 11, 15, 19]
        # Speed sensors (varying values)
        speed_sensors = [4, 8, 12, 16, 20]
        
        means = np.zeros(self.n_sensors)
        
        for i in range(self.n_sensors):
            if i+1 in temp_sensors:
                means[i] = np.random.uniform(400, 600)
            elif i+1 in pressure_sensors:
                means[i] = np.random.uniform(40, 60)
            elif i+1 in vibration_sensors:
                means[i] = np.random.uniform(0.1, 0.5)
            elif i+1 in speed_sensors:
                means[i] = np.random.uniform(1000, 2000)
            else:
                means[i] = np.random.uniform(100, 200)
        
        return means
    
    def _generate_base_stds(self) -> np.ndarray:
        """Generate realistic standard deviations."""
        return self.base_means * np.random.uniform(0.05, 0.15, size=self.n_sensors)
    
    def _initialize_patterns(self) -> Dict:
        """Initialize various patterns for sensor behavior."""
        return {
            'seasonal': {
                'period': 1000,  # cycles per season
                'amplitude': self.base_means * 0.1  # 10% variation
            },
            'drift': {
                'rate': self.base_means * 0.0001  # 0.01% per cycle
            },
            'cyclic': {
                'period': 100,  # cycles per oscillation
                'amplitude': self.base_means * 0.05  # 5% variation
            }
        }
    
    def _initialize_failure_modes(self) -> List[Dict]:
        """Initialize different failure modes."""
        return [
            {
                'name': 'bearing_wear',
                'affected_sensors': [3, 7, 11, 15, 19],  # Vibration sensors
                'progression_rate': 0.001,
                'pattern': 'exponential',
                'threshold': 2.0
            },
            {
                'name': 'temperature_problem',
                'affected_sensors': [1, 5, 9, 13, 17],  # Temperature sensors
                'progression_rate': 0.002,
                'pattern': 'linear',
                'threshold': 1.5
            },
            {
                'name': 'pressure_leak',
                'affected_sensors': [2, 6, 10, 14, 18],  # Pressure sensors
                'progression_rate': 0.003,
                'pattern': 'step',
                'threshold': 1.8
            }
        ]
    
    def _apply_seasonal_pattern(self, base_values: np.ndarray) -> np.ndarray:
        """Apply seasonal variation to sensor values."""
        seasonal = self.patterns['seasonal']
        phase = 2 * np.pi * self.seasonal_phase / seasonal['period']
        variation = np.sin(phase) * seasonal['amplitude']
        return base_values + variation
    
    def _apply_drift(self, base_values: np.ndarray) -> np.ndarray:
        """Apply long-term drift to sensor values."""
        drift = self.patterns['drift']['rate'] * self.cycle
        return base_values + drift
    
    def _apply_cyclic_pattern(self, base_values: np.ndarray) -> np.ndarray:
        """Apply cyclic variation to sensor values."""
        cyclic = self.patterns['cyclic']
        phase = 2 * np.pi * self.cycle / cyclic['period']
        variation = np.sin(phase) * cyclic['amplitude']
        return base_values + variation
    
    def _apply_noise(self, base_values: np.ndarray) -> np.ndarray:
        """Apply realistic noise to sensor values."""
        noise = np.random.normal(0, self.noise_level, size=self.n_sensors)
        noise *= self.base_stds  # Scale noise by sensor-specific std
        return base_values + noise
    
    def _apply_failures(self, base_values: np.ndarray) -> np.ndarray:
        """Apply active failure modes to sensor values."""
        values = base_values.copy()
        
        for failure in self.active_failures:
            affected_sensors = np.array(failure['affected_sensors']) - 1
            progression = failure['progression_rate'] * (self.cycle - failure['start_cycle'])
            
            if failure['pattern'] == 'exponential':
                effect = np.exp(progression) - 1
            elif failure['pattern'] == 'linear':
                effect = progression
            else:  # step
                effect = 1.0
            
            values[affected_sensors] *= (1 + effect)
        
        return values
    
    def _check_for_new_failure(self):
        """Randomly initiate new failure modes."""
        if (not self.active_failures and 
            self.cycle > 500 and 
            random.random() < 0.001):  # 0.1% chance per cycle
            
            failure = random.choice(self.failure_modes).copy()
            failure['start_cycle'] = self.cycle
            self.active_failures.append(failure)
    
    def generate_reading(self) -> Dict[str, float]:
        """Generate a single sensor reading with all patterns applied."""
        # Start with base values
        values = self.base_means.copy()
        
        # Apply patterns
        values = self._apply_seasonal_pattern(values)
        values = self._apply_drift(values)
        values = self._apply_cyclic_pattern(values)
        
        # Apply failures
        values = self._apply_failures(values)
        
        # Add noise
        values = self._apply_noise(values)
        
        # Create reading dictionary
        reading = {
            f'sensor_{i+1}': float(values[i])
            for i in range(self.n_sensors)
        }
        
        # Add timestamp
        reading['timestamp'] = datetime.now().isoformat()
        
        return reading
    
    def simulate(self, max_cycles: Optional[int] = None) -> Generator[Dict[str, float], None, None]:
        """
        Generate a stream of sensor readings.
        
        Args:
            max_cycles: Optional maximum number of cycles to simulate
        
        Yields:
            Dictionary of sensor readings
        """
        try:
            while True:
                if max_cycles is not None and self.cycle >= max_cycles:
                    break
                
                # Check for new failures
                self._check_for_new_failure()
                
                # Generate reading
                reading = self.generate_reading()
                
                yield reading
                
                # Update state
                self.cycle += 1
                self.seasonal_phase = (self.seasonal_phase + 1) % self.patterns['seasonal']['period']
                
                # Wait
                time.sleep(self.cycle_time)
                
        except KeyboardInterrupt:
            print("\nSimulation interrupted by user")
        
        finally:
            if self.active_failures:
                print("\nActive failures at end of simulation:")
                for failure in self.active_failures:
                    print(f"- {failure['name']} (started at cycle {failure['start_cycle']})")

def main():
    """Run simulator with example configuration."""
    # Initialize simulator
    simulator = AdvancedTurbofanSimulator(
        cycle_time=1.0,
        noise_level=0.1
    )
    
    # Create output directory
    output_dir = Path('data/simulated')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Starting simulation...")
    print("Press Ctrl+C to stop")
    
    # Run simulation
    for reading in simulator.simulate():
        # Save latest reading
        with open(output_dir / 'latest.json', 'w') as f:
            json.dump(reading, f, indent=4)
        
        # Print status
        status = "🔴 FAILURE" if simulator.active_failures else "🟢 NORMAL"
        print(f"\rCycle {simulator.cycle} | Status: {status}", end="")

if __name__ == "__main__":
    main()