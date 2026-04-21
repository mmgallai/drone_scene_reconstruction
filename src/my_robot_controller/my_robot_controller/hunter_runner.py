#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from turtlesim.msg import Pose
from turtlesim.srv import Spawn, Kill
import math
import random

class HunterRunner(Node):
    def __init__(self):
        super().__init__('hunter_runner')
        
        # Publishers
        self.hunter_pub = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)
        self.runner_pub = self.create_publisher(Twist, '/runner/cmd_vel', 10)
        
        # Subscribers
        self.hunter_pose = None
        self.runner_pose = None
        self.create_subscription(Pose, '/turtle1/pose', self.hunter_pose_cb, 10)
        self.create_subscription(Pose, '/runner/pose', self.runner_pose_cb, 10)
        
        # Services
        self.spawn_cli = self.create_client(Spawn, '/spawn')
        self.kill_cli = self.create_client(Kill, '/kill')
        
        # State variables
        self.runner_active = False
        self.runner_ang_z = 0.0
        
        # Timers
        self.create_timer(0.05, self.control_loop)       # Runs 20 times a second
        self.create_timer(2.0, self.change_runner_dir)   # Changes direction every 2 seconds
        
        # Start the game
        self.spawn_runner()

    def hunter_pose_cb(self, msg):
        self.hunter_pose = msg

    def runner_pose_cb(self, msg):
        self.runner_pose = msg

    def spawn_runner(self):
        req = Spawn.Request()
        req.x = random.uniform(1.0, 10.0)
        req.y = random.uniform(1.0, 10.0)
        req.theta = random.uniform(-3.14, 3.14)
        req.name = 'runner'
        self.spawn_cli.call_async(req)
        self.runner_active = True

    def kill_runner(self):
        req = Kill.Request()
        req.name = 'runner'
        self.kill_cli.call_async(req)
        self.runner_active = False
        self.runner_pose = None

    def change_runner_dir(self):
        self.runner_ang_z = random.uniform(-1.0, 1.0)

    def control_loop(self):
        if not self.hunter_pose or not self.runner_pose or not self.runner_active:
            return

        # Calculate Distance
        dx = self.runner_pose.x - self.hunter_pose.x
        dy = self.runner_pose.y - self.hunter_pose.y
        distance = math.sqrt(dx**2 + dy**2)

        # Check Kill Condition
        if distance < 1.0:
            self.kill_runner()
            self.spawn_runner()
            return

        # Move Runner
        r_msg = Twist()
        r_msg.linear.x = 1.0
        r_msg.angular.z = self.runner_ang_z
        self.runner_pub.publish(r_msg)

        # Move Hunter
        angle_to_runner = math.atan2(dy, dx)
        angle_diff = angle_to_runner - self.hunter_pose.theta
        
        # Normalize the angle so it doesn't spin wildly
        while angle_diff > math.pi: angle_diff -= 2 * math.pi
        while angle_diff < -math.pi: angle_diff += 2 * math.pi

        h_msg = Twist()
        h_msg.linear.x = min(1.0, distance) # Speed caps at 1.0, slows down as it gets closer
        h_msg.angular.z = 4.0 * angle_diff  # Steer towards the runner
        self.hunter_pub.publish(h_msg)

def main(args=None):
    rclpy.init(args=args)
    node = HunterRunner()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
