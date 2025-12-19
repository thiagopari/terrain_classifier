#!/usr/bin/env python3
"""
Real-time Terrain Classification ROS2 Node
Subscribes to IMU data, extracts features, classifies terrain
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String
import numpy as np
from collections import deque
import pickle
import os
from scipy import signal, stats
from scipy.fft import fft, fftfreq

class TerrainClassifierNode(Node):
    def __init__(self):
        super().__init__('terrain_classifier_node')
        
        # Parameters
        self.window_size = 100  # 2 seconds at 50Hz
        self.sample_rate = 50
        
        # Load trained model
        model_path = os.path.expanduser('~/ros2_ws/src/terrain_classifier/data/terrain_classifier_model.pkl')
        self.load_model(model_path)
        
        # Sliding window buffer for IMU data
        self.imu_buffer = deque(maxlen=self.window_size)
        
        # Subscriber to IMU data
        self.imu_subscriber = self.create_subscription(
            Imu,
            '/imu/data',
            self.imu_callback,
            10
        )
        
        # Publisher for terrain classification
        self.terrain_publisher = self.create_publisher(
            String,
            '/terrain_class',
            10
        )
        
        # Statistics
        self.classification_count = 0
        self.last_terrain = "unknown"
        
        self.get_logger().info('Terrain Classifier Node started!')
        self.get_logger().info(f'Waiting for {self.window_size} IMU samples to start classification...')
    
    def load_model(self, model_path):
            """Load trained SVM model and preprocessing pipeline"""
            try:
                # Load complete pipeline
                pipeline_path = os.path.expanduser('~/ros2_ws/src/terrain_classifier/data/terrain_classifier_pipeline.pkl')
                
                with open(pipeline_path, 'rb') as f:
                    pipeline = pickle.load(f)
                
                self.scaler = pipeline['scaler']
                self.lda = pipeline['lda']
                self.svm_model = pipeline['svm_model']
                self.label_encoder = pipeline['label_encoder']
                
                self.get_logger().info(f'✓ Pipeline loaded from: {pipeline_path}')
                self.get_logger().info(f'  Classes: {list(self.label_encoder.classes_)}')
                
            except Exception as e:
                self.get_logger().error(f'Failed to load pipeline: {e}')
                raise
    def imu_callback(self, msg):
        """Callback for incoming IMU data"""
        # Extract IMU measurements
        imu_sample = [
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z
        ]
        
        # Add to buffer
        self.imu_buffer.append(imu_sample)
        
        # Only classify when buffer is full
        if len(self.imu_buffer) == self.window_size:
            self.classify_terrain()
    
    def extract_time_domain_features(self, signal_window):
        """Extract statistical features from time domain"""
        features = []
        
        # Basic statistics
        features.append(np.mean(signal_window))
        features.append(np.std(signal_window))
        features.append(np.var(signal_window))
        
        # Higher order moments
        features.append(stats.skew(signal_window))
        features.append(stats.kurtosis(signal_window))
        
        # Signal energy and amplitude
        features.append(np.sqrt(np.mean(signal_window**2)))  # RMS
        features.append(np.max(signal_window) - np.min(signal_window))  # Peak-to-peak
        features.append(np.median(signal_window))
        features.append(np.percentile(signal_window, 75) - np.percentile(signal_window, 25))  # IQR
        
        return features
    
    def extract_frequency_domain_features(self, signal_window):
        """Extract features from frequency domain using FFT"""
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
        features.append(np.sum(fft_magnitude))  # Total spectral energy
        features.append(np.max(fft_magnitude))  # Peak magnitude
        features.append(fft_freq_positive[np.argmax(fft_magnitude)])  # Dominant frequency
        
        # Spectral centroid
        spectral_centroid = np.sum(fft_freq_positive * fft_magnitude) / np.sum(fft_magnitude)
        features.append(spectral_centroid)
        
        # Energy in frequency bands
        low_freq_mask = (fft_freq_positive >= 0) & (fft_freq_positive < 5)
        mid_freq_mask = (fft_freq_positive >= 5) & (fft_freq_positive < 10)
        high_freq_mask = (fft_freq_positive >= 10) & (fft_freq_positive < 25)
        
        features.append(np.sum(fft_magnitude[low_freq_mask]))
        features.append(np.sum(fft_magnitude[mid_freq_mask]))
        features.append(np.sum(fft_magnitude[high_freq_mask]))
        
        return features
    
    def extract_features(self):
        """Extract all features from current buffer"""
        # Convert buffer to numpy array
        window = np.array(self.imu_buffer)  # Shape: (window_size, 6)
        
        all_features = []
        
        # Extract features for each axis
        for axis_idx in range(6):
            signal_data = window[:, axis_idx]
            
            # Time domain features
            time_features = self.extract_time_domain_features(signal_data)
            all_features.extend(time_features)
            
            # Frequency domain features
            freq_features = self.extract_frequency_domain_features(signal_data)
            all_features.extend(freq_features)
        
        # Cross-axis features
        accel_magnitude = np.sqrt(window[:, 0]**2 + window[:, 1]**2 + window[:, 2]**2)
        gyro_magnitude = np.sqrt(window[:, 3]**2 + window[:, 4]**2 + window[:, 5]**2)
        
        all_features.append(np.mean(accel_magnitude))
        all_features.append(np.std(accel_magnitude))
        all_features.append(np.mean(gyro_magnitude))
        all_features.append(np.std(gyro_magnitude))
        
        return np.array(all_features).reshape(1, -1)
    
    def classify_terrain(self):
        """Classify terrain from current buffer"""
        try:
            # Extract features
            features = self.extract_features()
            
            # Apply preprocessing pipeline
            features_scaled = self.scaler.transform(features)
            features_lda = self.lda.transform(features_scaled)
            
            # Predict terrain
            prediction_encoded = self.svm_model.predict(features_lda)
            terrain = self.label_encoder.inverse_transform(prediction_encoded)[0]
            
            # Publish result
            msg = String()
            msg.data = terrain
            self.terrain_publisher.publish(msg)
            
            # Log if terrain changed
            if terrain != self.last_terrain:
                self.get_logger().info(f'Terrain: {terrain.upper()}')
                self.last_terrain = terrain
            
            self.classification_count += 1
            
            # Periodic status update
            if self.classification_count % 50 == 0:
                self.get_logger().info(f'Processed {self.classification_count} classifications')
                
        except Exception as e:
            self.get_logger().error(f'Classification error: {e}')
def main(args=None):
    rclpy.init(args=args)
    node = TerrainClassifierNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('Shutting down terrain classifier...')
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
