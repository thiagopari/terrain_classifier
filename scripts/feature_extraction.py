#!/usr/bin/env python3
"""
Feature Extraction for Terrain Classification
Extracts time-domain and frequency-domain features from IMU data
Uses concepts from EECE 5644: statistical features, FFT, dimensionality reduction
"""

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import os

class IMUFeatureExtractor:
    def __init__(self, window_size=100, overlap=50, sample_rate=50):
        """
        Args:
            window_size: Number of samples per window (100 = 2 seconds at 50Hz)
            overlap: Number of overlapping samples between windows
            sample_rate: IMU sampling rate in Hz
        """
        self.window_size = window_size
        self.overlap = overlap
        self.sample_rate = sample_rate
        self.step_size = window_size - overlap
        
    def sliding_window(self, data, terrain_labels):
        """
        Split time series into overlapping windows
        """
        windows = []
        labels = []
        
        n_samples = len(data)
        
        for start_idx in range(0, n_samples - self.window_size + 1, self.step_size):
            end_idx = start_idx + self.window_size
            window = data[start_idx:end_idx]
            
            # Get most common label in window (in case of transitions)
            window_labels_slice = terrain_labels[start_idx:end_idx]
            unique, counts = np.unique(window_labels_slice, return_counts = True)
            window_label = unique[np.argmax(counts)]
            
            windows.append(window)
            labels.append(window_label)
        
        return np.array(windows), np.array(labels)
    
    def extract_time_domain_features(self, signal_window):
        """
        Extract statistical features from time domain
        Concepts from EECE 5644: mean, variance, higher moments
        """
        features = []
        
        # Basic statistics
        features.append(np.mean(signal_window))           # Mean
        features.append(np.std(signal_window))            # Standard deviation
        features.append(np.var(signal_window))            # Variance
        
        # Higher order moments (from your course)
        features.append(stats.skew(signal_window))        # Skewness (3rd moment)
        features.append(stats.kurtosis(signal_window))    # Kurtosis (4th moment)
        
        # Signal energy and amplitude features
        features.append(np.sqrt(np.mean(signal_window**2)))  # RMS (Root Mean Square)
        features.append(np.max(signal_window) - np.min(signal_window))  # Peak-to-peak
        features.append(np.median(signal_window))         # Median
        features.append(np.percentile(signal_window, 75) - np.percentile(signal_window, 25))  # IQR
        
        return features
    
    def extract_frequency_domain_features(self, signal_window):
        """
        Extract features from frequency domain using FFT
        Concepts from EECE 5644: spectral analysis
        """
        features = []
        
        # Remove DC component
        signal_centered = signal_window - np.mean(signal_window)
        
        # Compute FFT
        fft_vals = fft(signal_centered)
        fft_freq = fftfreq(len(signal_centered), 1/self.sample_rate)
        
        # Only positive frequencies
        positive_freq_idx = fft_freq > 0
        fft_magnitude = np.abs(fft_vals[positive_freq_idx])
        fft_freq_positive = fft_freq[positive_freq_idx]
        
        # Spectral features
        features.append(np.sum(fft_magnitude))            # Total spectral energy
        features.append(np.max(fft_magnitude))            # Peak magnitude
        features.append(fft_freq_positive[np.argmax(fft_magnitude)])  # Dominant frequency
        
        # Spectral centroid (weighted mean frequency)
        spectral_centroid = np.sum(fft_freq_positive * fft_magnitude) / np.sum(fft_magnitude)
        features.append(spectral_centroid)
        
        # Energy in frequency bands
        low_freq_mask = (fft_freq_positive >= 0) & (fft_freq_positive < 5)
        mid_freq_mask = (fft_freq_positive >= 5) & (fft_freq_positive < 10)
        high_freq_mask = (fft_freq_positive >= 10) & (fft_freq_positive < 25)
        
        features.append(np.sum(fft_magnitude[low_freq_mask]))   # Low freq energy (0-5 Hz)
        features.append(np.sum(fft_magnitude[mid_freq_mask]))   # Mid freq energy (5-10 Hz)
        features.append(np.sum(fft_magnitude[high_freq_mask]))  # High freq energy (10-25 Hz)
        
        return features
    
    def extract_features_from_window(self, window):
        """
        Extract all features from a single 6-axis IMU window
        window shape: (window_size, 6) where columns are [accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z]
        """
        all_features = []
        
        # Extract features for each axis
        for axis_idx in range(6):
            signal = window[:, axis_idx]
            
            # Time domain features
            time_features = self.extract_time_domain_features(signal)
            all_features.extend(time_features)
            
            # Frequency domain features
            freq_features = self.extract_frequency_domain_features(signal)
            all_features.extend(freq_features)
        
        # Add cross-axis features
        accel_magnitude = np.sqrt(window[:, 0]**2 + window[:, 1]**2 + window[:, 2]**2)
        gyro_magnitude = np.sqrt(window[:, 3]**2 + window[:, 4]**2 + window[:, 5]**2)
        
        all_features.append(np.mean(accel_magnitude))
        all_features.append(np.std(accel_magnitude))
        all_features.append(np.mean(gyro_magnitude))
        all_features.append(np.std(gyro_magnitude))
        
        return np.array(all_features)
    
    def process_dataset(self, data):
        """
        Process entire dataset: windowing + feature extraction
        """
        print("Processing dataset...")
        print(f"Window size: {self.window_size} samples ({self.window_size/self.sample_rate:.1f}s)")
        print(f"Overlap: {self.overlap} samples")
        print(f"Step size: {self.step_size} samples")
        
        # Extract IMU columns and labels
        imu_data = data[['accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']].values
        terrain_labels = data['terrain'].values
        
        # Create windows
        print("\nCreating sliding windows...")
        windows, labels = self.sliding_window(imu_data, terrain_labels)
        print(f"Created {len(windows)} windows")
        
        # Extract features from each window
        print("\nExtracting features...")
        features_list = []
        for i, window in enumerate(windows):
            if i % 100 == 0:
                print(f"  Processing window {i}/{len(windows)}...")
            features = self.extract_features_from_window(window)
            features_list.append(features)
        
        features_array = np.array(features_list)
        
        print(f"\n✓ Feature extraction complete!")
        print(f"  Feature matrix shape: {features_array.shape}")
        print(f"  ({features_array.shape[0]} samples, {features_array.shape[1]} features)")
        
        return features_array, labels
    
    def get_feature_names(self):
        """
        Generate feature names for interpretation
        """
        axes = ['accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']
        time_features = ['mean', 'std', 'var', 'skew', 'kurtosis', 'rms', 'peak2peak', 'median', 'iqr']
        freq_features = ['spectral_energy', 'peak_magnitude', 'dominant_freq', 'spectral_centroid',
                        'low_freq_energy', 'mid_freq_energy', 'high_freq_energy']
        
        feature_names = []
        for axis in axes:
            for feat in time_features:
                feature_names.append(f"{axis}_{feat}")
            for feat in freq_features:
                feature_names.append(f"{axis}_{feat}")
        
        # Cross-axis features
        feature_names.extend(['accel_mag_mean', 'accel_mag_std', 'gyro_mag_mean', 'gyro_mag_std'])
        
        return feature_names


def visualize_feature_distributions(features, labels, feature_names, save_path=None):
    """
    Visualize feature distributions by terrain type
    """
    # Select a few informative features to plot
    selected_features = [
        'accel_z_std',           # Z-axis vibration
        'accel_z_peak2peak',     # Z-axis amplitude variation
        'accel_z_dominant_freq', # Dominant vibration frequency
        'accel_z_high_freq_energy',  # High frequency content
        'gyro_x_std',            # Rotation variation
        'accel_mag_std'          # Overall acceleration magnitude variation
    ]
    
    # Find indices of selected features
    selected_indices = [feature_names.index(feat) for feat in selected_features if feat in feature_names]
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Feature Distributions by Terrain Type', fontsize=16)
    axes = axes.flatten()
    
    terrain_types = np.unique(labels)
    colors = {'asphalt': 'gray', 'grass': 'green', 'gravel': 'brown', 'tile': 'orange'}
    
    for idx, feat_idx in enumerate(selected_indices):
        ax = axes[idx]
        
        for terrain in terrain_types:
            terrain_mask = labels == terrain
            terrain_features = features[terrain_mask, feat_idx]
            
            ax.hist(terrain_features, bins=30, alpha=0.5, 
                   label=terrain.capitalize(), color=colors.get(terrain, 'blue'))
        
        ax.set_xlabel(selected_features[idx])
        ax.set_ylabel('Count')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Feature distributions saved to {save_path}")
    
    plt.show()


def apply_lda(features, labels, n_components=3):
    """
    Apply Linear Discriminant Analysis for dimensionality reduction
    Concept from EECE 5644 - supervised dimensionality reduction
    """
    print(f"\nApplying LDA (reducing to {n_components} dimensions)...")
    
    # Standardize features first
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply LDA
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    features_lda = lda.fit_transform(features_scaled, labels)
    
    print(f"✓ LDA complete: {features.shape[1]}D → {features_lda.shape[1]}D")
    print(f"  Explained variance ratio: {lda.explained_variance_ratio_}")
    
    return features_lda, lda, scaler


def visualize_lda_space(features_lda, labels, save_path=None):
    """
    Visualize data in LDA-reduced space
    """
    fig = plt.figure(figsize=(12, 5))
    
    terrain_types = np.unique(labels)
    colors = {'asphalt': 'gray', 'grass': 'green', 'gravel': 'brown', 'tile': 'orange'}
    
    # 2D plot (first two LDA components)
    ax1 = fig.add_subplot(121)
    for terrain in terrain_types:
        mask = labels == terrain
        ax1.scatter(features_lda[mask, 0], features_lda[mask, 1], 
                   alpha=0.6, label=terrain.capitalize(), 
                   color=colors.get(terrain, 'blue'), s=20)
    
    ax1.set_xlabel('LDA Component 1')
    ax1.set_ylabel('LDA Component 2')
    ax1.set_title('2D LDA Projection')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 3D plot (all three LDA components)
    ax2 = fig.add_subplot(122, projection='3d')
    for terrain in terrain_types:
        mask = labels == terrain
        ax2.scatter(features_lda[mask, 0], features_lda[mask, 1], features_lda[mask, 2],
                   alpha=0.6, label=terrain.capitalize(), 
                   color=colors.get(terrain, 'blue'), s=20)
    
    ax2.set_xlabel('LDA Component 1')
    ax2.set_ylabel('LDA Component 2')
    ax2.set_zlabel('LDA Component 3')
    ax2.set_title('3D LDA Projection')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"LDA visualization saved to {save_path}")
    
    plt.show()


def main():
    # Paths
    data_dir = os.path.expanduser('~/ros2_ws/src/terrain_classifier/data')
    raw_data_path = os.path.join(data_dir, 'synthetic_terrain_data.csv')
    
    print("=" * 60)
    print("Terrain Classification - Feature Extraction")
    print("=" * 60)
    
    # Load data
    print("\nLoading synthetic data...")
    data = pd.read_csv(raw_data_path)
    print(f"✓ Loaded {len(data)} samples")
    
    # Initialize feature extractor
    extractor = IMUFeatureExtractor(
        window_size=100,   # 2 seconds at 50Hz
        overlap=50,        # 50% overlap
        sample_rate=50
    )
    
    # Extract features
    features, labels = extractor.process_dataset(data)
    
    # Get feature names
    feature_names = extractor.get_feature_names()
    
    # Save features
    features_path = os.path.join(data_dir, 'features_raw.npy')
    labels_path = os.path.join(data_dir, 'labels.npy')
    np.save(features_path, features)
    np.save(labels_path, labels)
    print(f"\n✓ Features saved to: {features_path}")
    print(f"✓ Labels saved to: {labels_path}")
    
    # Visualize feature distributions
    print("\nGenerating feature distribution plots...")
    dist_path = os.path.join(data_dir, 'feature_distributions.png')
    visualize_feature_distributions(features, labels, feature_names, save_path=dist_path)
    
    # Apply LDA (dimensionality reduction from your course)
    features_lda, lda_model, scaler = apply_lda(features, labels, n_components=3)
    
    # Save LDA-transformed features
    features_lda_path = os.path.join(data_dir, 'features_lda.npy')
    np.save(features_lda_path, features_lda)
    print(f"✓ LDA features saved to: {features_lda_path}")
    
    # Visualize LDA space
    print("\nGenerating LDA visualization...")
    lda_viz_path = os.path.join(data_dir, 'lda_projection.png')
    visualize_lda_space(features_lda, labels, save_path=lda_viz_path)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Feature Extraction Summary")
    print("=" * 60)
    print(f"Original features: {features.shape[1]}")
    print(f"LDA-reduced features: {features_lda.shape[1]}")
    print(f"Total samples: {len(labels)}")
    print(f"Samples per terrain:")
    for terrain in np.unique(labels):
        count = np.sum(labels == terrain)
        print(f"  {terrain}: {count}")
    
    print("\n" + "=" * 60)
    print("✓ Feature extraction complete!")
    print("=" * 60)
    print("\nNext step: Train SVM classifier on these features")

if __name__ == '__main__':
    main()
