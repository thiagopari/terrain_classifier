#!/usr/bin/env python3
"""
IMU Publisher that cycles through different terrain types
For testing the classifier
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
import numpy as np

class IMUTerrainPublisher(Node):
    def __init__(self):
        super().__init__('imu_terrain_publisher')
        
        self.publisher = self.create_publisher(Imu, '/imu/data', 10)
        self.timer = self.create_timer(0.02, self.publish_imu)  # 50Hz
        
        self.sample_rate = 50
        self.time = 0
        self.terrain_duration = 10.0  # seconds per terrain
        
        # Terrain parameters (same as generator)
        self.terrains = ['asphalt', 'grass', 'gravel', 'tile']
        self.terrain_idx = 0
        self.current_terrain = self.terrains[0]
        
        self.terrain_params = {
            'asphalt': {'accel_std': 0.3, 'freq_range': (1, 5), 'gyro_std': 0.05},
            'grass': {'accel_std': 0.8, 'freq_range': (2, 10), 'gyro_std': 0.15},
            'gravel': {'accel_std': 1.5, 'freq_range': (5, 20), 'gyro_std': 0.25},
            'tile': {'accel_std': 0.5, 'freq_range': (3, 8), 'gyro_std': 0.08}
        }
        
        self.get_logger().info('IMU Terrain Publisher started!')
        self.get_logger().info(f'Publishing terrain: {self.current_terrain.upper()}')
    
    def publish_imu(self):
        # Check if should switch terrain
        if self.time % self.terrain_duration < 0.02:  # Approximately every terrain_duration seconds
            self.terrain_idx = (self.terrain_idx + 1) % len(self.terrains)
            self.current_terrain = self.terrains[self.terrain_idx]
            self.get_logger().info(f'\n>>> Switching to terrain: {self.current_terrain.upper()} <<<\n')
        
        params = self.terrain_params[self.current_terrain]
        
        # Generate terrain-specific IMU data
        walking_freq = 2.0
        walking_component = 0.3 * np.sin(2 * np.pi * walking_freq * self.time)
        
        # Terrain frequency components
        freq_low, freq_high = params['freq_range']
        terrain_component = 0
        for freq in np.linspace(freq_low, freq_high, 3):
            amplitude = params['accel_std'] * 0.2
            terrain_component += amplitude * np.sin(2 * np.pi * freq * self.time + np.random.uniform(0, 2*np.pi))
        
        # Create IMU message
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'imu_link'
        
        # Accelerometer
        msg.linear_acceleration.x = walking_component + terrain_component + np.random.normal(0, params['accel_std']*0.3)
        msg.linear_acceleration.y = 0.5 * walking_component + terrain_component * 0.7 + np.random.normal(0, params['accel_std']*0.3)
        msg.linear_acceleration.z = 9.81 + terrain_component * 0.5 + np.random.normal(0, params['accel_std']*0.2)
        
        # Gyroscope
        msg.angular_velocity.x = 0.1 * np.sin(2 * np.pi * walking_freq * self.time) + np.random.normal(0, params['gyro_std'])
        msg.angular_velocity.y = 0.1 * np.sin(2 * np.pi * walking_freq * self.time + np.pi/4) + np.random.normal(0, params['gyro_std'])
        msg.angular_velocity.z = np.random.normal(0, params['gyro_std']*0.5)
        
        self.publisher.publish(msg)
        self.time += 1.0 / self.sample_rate

def main(args=None):
    rclpy.init(args=args)
    node = IMUTerrainPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
