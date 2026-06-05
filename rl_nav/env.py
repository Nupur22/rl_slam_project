import gymnasium as gym
import numpy as np
from gymnasium import spaces

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

import math
import time

class GazeboNavEnv(gym.Env):

    def __init__(self):
        super().__init__()

        # --- Gymnasium spaces ---
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(26,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # --- Goal position (fixed for now, random later) ---
        self.goal_x = 1.5
        self.goal_y = 0.0
        self.goal_threshold = 0.3   # within 30cm = reached goal
        self.collision_threshold = 0.12  # closer than 20cm = collision

        # --- Internal state ---
        self.lidar_data = np.ones(24)   # 24 LIDAR beams, start as max range
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.max_steps = 500
        self.current_step = 0
        self.prev_dist = 0.0

        # --- Start ROS 2 ---
        rclpy.init()
        self.node = Node('gazebo_nav_env')

        # Subscribe to LIDAR
        self.node.create_subscription(
            LaserScan, '/scan', self.lidar_callback, 10
        )

        # Subscribe to odometry (robot position)
        self.node.create_subscription(
            Odometry, '/odom', self.odom_callback, 10
        )

        # Publisher to move the robot
        self.cmd_pub = self.node.create_publisher(Twist, '/cmd_vel', 10)

        print("ROS 2 node started, waiting for sensor data...")
        # Wait for first sensor readings to arrive
        for _ in range(20):
            rclpy.spin_once(self.node, timeout_sec=0.1)
        print("Environment ready!")

    def lidar_callback(self, msg):
        # Get 24 evenly spaced beams from the full scan
        ranges = np.array(msg.ranges)
        # Replace inf/nan with max range
        ranges = np.where(np.isfinite(ranges), ranges, 3.5)
        # Pick 24 evenly spaced beams
        indices = np.linspace(0, len(ranges)-1, 24, dtype=int)
        self.lidar_data = ranges[indices]

    def odom_callback(self, msg):
        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y

    def get_observation(self):
        # Normalize LIDAR: 0 = wall right here, 1 = wall far away
        lidar_norm = np.clip(self.lidar_data / 3.5, 0.0, 1.0)

        # Distance to goal (normalized to 0-1 assuming max dist = 5m)
        dist_to_goal = math.sqrt(
            (self.goal_x - self.robot_x)**2 +
            (self.goal_y - self.robot_y)**2
        )
        dist_norm = np.clip(dist_to_goal / 5.0, 0.0, 1.0)

        # Angle to goal (normalized to 0-1)
        angle_to_goal = math.atan2(
            self.goal_y - self.robot_y,
            self.goal_x - self.robot_x
        )
        angle_norm = (angle_to_goal + math.pi) / (2 * math.pi)

        obs = np.append(lidar_norm, [dist_norm, angle_norm])
        return obs.astype(np.float32)

    def step(self, action):
        self.current_step += 1

        # Send action to robot
        cmd = Twist()
        cmd.linear.x = float(action[0])   # forward speed
        cmd.angular.z = float(action[1])  # turn speed
        self.cmd_pub.publish(cmd)

        # Wait for Gazebo to simulate one step
        rclpy.spin_once(self.node, timeout_sec=0.1)

        # Get new observation
        obs = self.get_observation()

        # --- Calculate reward ---
        dist_to_goal = math.sqrt(
            (self.goal_x - self.robot_x)**2 +
            (self.goal_y - self.robot_y)**2
        )
        sorted_lidar = np.sort(self.lidar_data)
        min_lidar = sorted_lidar[3]

        # Check what happened
        reached_goal = dist_to_goal < self.goal_threshold
        collision = min_lidar < self.collision_threshold
        timeout = self.current_step >= self.max_steps

        if reached_goal:
            reward = 200.0
            terminated = True
            print("GOAL REACHED!")
        elif collision:
            reward = -200.0
            terminated = True
            print("COLLISION!")
        else:
            # Small reward for getting closer, small penalty per step
            reward = (self.prev_dist - dist_to_goal) * 10 - 0.005
            terminated = False

        truncated = timeout

        return obs, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        self.current_step = 0

        # Stop the robot
        cmd = Twist()
        self.cmd_pub.publish(cmd)
        rclpy.spin_once(self.node, timeout_sec=0.1)
        time.sleep(0.5)

        # Randomize goal position within the arena
        super().reset(seed=seed)
        self.goal_x = float(self.np_random.uniform(-1.5, 1.5))
        self.goal_y = float(self.np_random.uniform(-1.5, 1.5))
        print(f"New goal: ({self.goal_x:.2f}, {self.goal_y:.2f})")

        # Get fresh observation
        for _ in range(5):
            rclpy.spin_once(self.node, timeout_sec=0.1)

        obs = self.get_observation()
        self.prev_dist = math.sqrt((self.goal_x - self.robot_x)**2 + (self.goal_y - self.robot_y)**2)
        return obs, {}

    def close(self):
        # Stop robot and shutdown ROS
        cmd = Twist()
        self.cmd_pub.publish(cmd)
        self.node.destroy_node()
        rclpy.shutdown()
        print("Environment closed!")
