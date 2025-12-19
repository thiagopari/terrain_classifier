#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
import numpy as np

class IMUGenerator(Node):
    def __init__(self):
        super().__init__('imu_generator')
        self.publisher = self.create_publisher(Imu, '/imu/data', 10)
        self.timer = self.create_timer(0.02, self.publish_imu)  # 50Hz
        self.get_logger().info('IMU Generator started - publishing synthetic data')
        
    def publish_imu(self):
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'imu_link'
        
        # Synthetic acceleration (simulate walking vibration)
        msg.linear_acceleration.x = np.random.normal(0, 0.5)
        msg.linear_acceleration.y = np.random.normal(0, 0.5)
        msg.linear_acceleration.z = 9.81 + np.random.normal(0, 0.2)
        
        # Synthetic gyroscope
        msg.angular_velocity.x = np.random.normal(0, 0.1)
        msg.angular_velocity.y = np.random.normal(0, 0.1)
        msg.angular_velocity.z = np.random.normal(0, 0.1)
        
        self.publisher.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = IMUGenerator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
