#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

class MyNode(Node):

    def __init__(self):
        super().__init__("first_node") # This is the Node Name
        self.get_logger().info("Hello from ROS 2!") # This is like print()

def main(args=None):
    rclpy.init(args=args) # 1. Initialize ROS communication
    node = MyNode()       # 2. Create the Node
    rclpy.spin(node)      # 3. Keep the Node running (Pause here)
    rclpy.shutdown()      # 4. Shutdown explicitly

if __name__ == '__main__':
    main()


