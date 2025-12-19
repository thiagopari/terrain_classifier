#!/usr/bin/env python3
"""
Synthetic Terrain Data Generator
Generates realistic IMU data for different terrain types
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import os

class TerrainDataGenerator:
    def __init__(self, sample_rate=50):  # 50 Hz like typical IMU
        self.sample_rate = sample_rate
        self.dt = 1.0 / sample_rate
        
        # Terrain characteristics
        self.terrain_params = {
            'asphalt': {
                'base_accel_std': 0.3,      # Smooth surface, low vibration
                'freq_range': (1, 5),        # Low frequency content
                'z_offset': 9.81,            # Gravity
                'gyro_std': 0.05,            # Minimal rotation
                'color': 'gray'
            },
            'grass': {
                'base_accel_std': 0.8,       # Moderate vibration
                'freq_range': (2, 10),       # Medium frequency
                'z_offset': 9.81,
                'gyro_std': 0.15,            # Some rotation from uneven ground
                'color': 'green'
            },
            'gravel': {
                'base_accel_std': 1.5,       # High vibration, rough surface
                'freq_range': (5, 20),       # High frequency content
                'z_offset': 9.81,
                'gyro_std': 0.25,            # More rotation from rocks
                'color': 'brown'
            },
            'tile': {
                'base_accel_std': 0.5,       # Smooth but with gaps
                'freq_range': (3, 8),        # Periodic from tile spacing
                'z_offset': 9.81,
                'gyro_std': 0.08,            # Slight rotation
                'color': 'orange'
            }
        }
    
    def generate_terrain_segment(self, terrain_type, duration_sec=30, walking_speed=1.5):
        """
        Generate IMU data for a specific terrain
        
        Args:
            terrain_type: 'asphalt', 'grass', 'gravel', or 'tile'
            duration_sec: Length of data segment in seconds
            walking_speed: Simulated walking speed in m/s
        """
        params = self.terrain_params[terrain_type]
        n_samples = int(duration_sec * self.sample_rate)
        t = np.linspace(0, duration_sec, n_samples)
        
        # Generate base walking frequency (footstep cadence ~2 Hz)
        walking_freq = 2.0
        walking_component = 0.3 * np.sin(2 * np.pi * walking_freq * t)
        
        # Add terrain-specific frequency content
        freq_low, freq_high = params['freq_range']
        terrain_freqs = np.linspace(freq_low, freq_high, 5)
        terrain_component = np.zeros(n_samples)
        for freq in terrain_freqs:
            amplitude = params['base_accel_std'] * np.random.uniform(0.1, 0.3)
            phase = np.random.uniform(0, 2*np.pi)
            terrain_component += amplitude * np.sin(2 * np.pi * freq * t + phase)
        
        # Accelerometer data
        accel_x = walking_component + terrain_component + \
                  np.random.normal(0, params['base_accel_std']*0.3, n_samples)
        accel_y = 0.5 * walking_component + terrain_component * 0.7 + \
                  np.random.normal(0, params['base_accel_std']*0.3, n_samples)
        accel_z = params['z_offset'] + terrain_component * 0.5 + \
                  np.random.normal(0, params['base_accel_std']*0.2, n_samples)
        
        # Gyroscope data (angular velocity)
        gyro_x = np.random.normal(0, params['gyro_std'], n_samples)
        gyro_y = np.random.normal(0, params['gyro_std'], n_samples)
        gyro_z = np.random.normal(0, params['gyro_std']*0.5, n_samples)
        
        # Add some correlation to gyro from walking motion
        gyro_x += 0.1 * np.sin(2 * np.pi * walking_freq * t + np.pi/4)
        gyro_y += 0.1 * np.sin(2 * np.pi * walking_freq * t)
        
        # Create DataFrame
        data = pd.DataFrame({
            'timestamp': t,
            'accel_x': accel_x,
            'accel_y': accel_y,
            'accel_z': accel_z,
            'gyro_x': gyro_x,
            'gyro_y': gyro_y,
            'gyro_z': gyro_z,
            'terrain': terrain_type
        })
        
        return data
    
    def generate_full_dataset(self, samples_per_terrain=3, duration_per_sample=30):
        """
        Generate complete dataset with multiple samples per terrain
        """
        all_data = []
        
        for terrain in self.terrain_params.keys():
            print(f"Generating {samples_per_terrain} samples for {terrain}...")
            for i in range(samples_per_terrain):
                data = self.generate_terrain_segment(terrain, duration_per_sample)
                data['sample_id'] = i
                all_data.append(data)
        
        full_dataset = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal dataset size: {len(full_dataset)} samples")
        print(f"Samples per terrain: {len(full_dataset[full_dataset['terrain']=='asphalt'])}")
        
        return full_dataset
    
    def visualize_terrain_samples(self, dataset, save_path=None):
        """
        Visualize sample data from each terrain type
        """
        fig, axes = plt.subplots(4, 2, figsize=(15, 12))
        fig.suptitle('Synthetic IMU Data by Terrain Type', fontsize=16)
        
        terrains = list(self.terrain_params.keys())
        
        for idx, terrain in enumerate(terrains):
            # Get first sample of this terrain
            terrain_data = dataset[dataset['terrain'] == terrain].iloc[:500]  # First 10 seconds
            t = terrain_data['timestamp'].values
            
            # Plot accelerometer
            ax_accel = axes[idx, 0]
            ax_accel.plot(t, terrain_data['accel_x'], label='X', alpha=0.7)
            ax_accel.plot(t, terrain_data['accel_y'], label='Y', alpha=0.7)
            ax_accel.plot(t, terrain_data['accel_z'], label='Z', alpha=0.7)
            ax_accel.set_title(f'{terrain.capitalize()} - Accelerometer')
            ax_accel.set_ylabel('Acceleration (m/s²)')
            ax_accel.legend(loc='upper right')
            ax_accel.grid(True, alpha=0.3)
            
            # Plot gyroscope
            ax_gyro = axes[idx, 1]
            ax_gyro.plot(t, terrain_data['gyro_x'], label='X', alpha=0.7)
            ax_gyro.plot(t, terrain_data['gyro_y'], label='Y', alpha=0.7)
            ax_gyro.plot(t, terrain_data['gyro_z'], label='Z', alpha=0.7)
            ax_gyro.set_title(f'{terrain.capitalize()} - Gyroscope')
            ax_gyro.set_ylabel('Angular Velocity (rad/s)')
            ax_gyro.legend(loc='upper right')
            ax_gyro.grid(True, alpha=0.3)
            
            if idx == 3:
                ax_accel.set_xlabel('Time (s)')
                ax_gyro.set_xlabel('Time (s)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def plot_frequency_spectrum(self, dataset, save_path=None):
        """
        Plot frequency spectrum for each terrain to show differences
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Frequency Spectrum Analysis by Terrain', fontsize=16)
        axes = axes.flatten()
        
        terrains = list(self.terrain_params.keys())
        
        for idx, terrain in enumerate(terrains):
            terrain_data = dataset[dataset['terrain'] == terrain].iloc[:1500]  # 30 seconds
            
            # Compute FFT of Z-axis acceleration (most informative)
            accel_z = terrain_data['accel_z'].values - terrain_data['accel_z'].mean()
            fft = np.fft.fft(accel_z)
            freqs = np.fft.fftfreq(len(accel_z), self.dt)
            
            # Only positive frequencies
            positive_freqs = freqs[:len(freqs)//2]
            positive_fft = np.abs(fft[:len(fft)//2])
            
            # Plot
            ax = axes[idx]
            ax.plot(positive_freqs, positive_fft, 
                   color=self.terrain_params[terrain]['color'], linewidth=2)
            ax.set_title(f'{terrain.capitalize()}')
            ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel('Magnitude')
            ax.set_xlim(0, 25)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Frequency spectrum saved to {save_path}")
        
        plt.show()


def main():
    # Create output directory
    output_dir = os.path.expanduser('~/ros2_ws/src/terrain_classifier/data')
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Terrain Classification - Synthetic Data Generator")
    print("=" * 60)
    
    # Initialize generator
    generator = TerrainDataGenerator(sample_rate=50)
    
    # Generate dataset
    print("\nGenerating synthetic IMU data...")
    dataset = generator.generate_full_dataset(
        samples_per_terrain=5,   # 5 samples per terrain
        duration_per_sample=30   # 30 seconds each
    )
    
    # Save raw data
    raw_data_path = os.path.join(output_dir, 'synthetic_terrain_data.csv')
    dataset.to_csv(raw_data_path, index=False)
    print(f"\n✓ Raw data saved to: {raw_data_path}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    viz_path = os.path.join(output_dir, 'terrain_signals.png')
    generator.visualize_terrain_samples(dataset, save_path=viz_path)
    
    freq_path = os.path.join(output_dir, 'frequency_spectrum.png')
    generator.plot_frequency_spectrum(dataset, save_path=freq_path)
    
    # Print statistics
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    for terrain in ['asphalt', 'grass', 'gravel', 'tile']:
        terrain_data = dataset[dataset['terrain'] == terrain]
        print(f"\n{terrain.upper()}:")
        print(f"  Total samples: {len(terrain_data)}")
        print(f"  Duration: {len(terrain_data)/50:.1f} seconds")
        print(f"  Accel X std: {terrain_data['accel_x'].std():.3f}")
        print(f"  Accel Z std: {terrain_data['accel_z'].std():.3f}")
        print(f"  Gyro X std: {terrain_data['gyro_x'].std():.3f}")
    
    print("\n" + "=" * 60)
    print("✓ Data generation complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"1. Review the visualizations in {output_dir}")
    print(f"2. Run feature extraction on this data")
    print(f"3. Train the SVM classifier")

if __name__ == '__main__':
    main()
