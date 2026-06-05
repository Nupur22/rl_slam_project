import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Empty
import numpy as np
import math
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

class RobotSLAMEnv(gym.Env, Node):
    def __init__(self):
        # Initialize both Gym and ROS2 Node
        
        Node.__init__(self, 'robot_slam_env')
        gym.Env.__init__(self)
        
        # 1. NAVIGATION GOAL (Target coordinates in the map)
        self.goal_x = 2.0
        self.goal_y = 2.0
        self.robot_pose = [0.0, 0.0, 0.0]  # x, y, yaw
        self.last_dist = 2.82 # Distance from (0,0) to (2,2)

        # 2. ROS2 INFRASTRUCTURE
        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self.sub_scan = self.create_subscription(LaserScan, 'scan', self.scan_callback, 10)
        self.sub_pose = self.create_subscription(PoseWithCovarianceStamped, '/pose', self.pose_callback, 10)
        self.reset_client = self.create_client(Empty, '/reset_simulation')

        # 3. DATA STORAGE
        self.latest_scan = np.ones(26) * 3.5
        self.collision = False
        
        # 4. REINFORCEMENT LEARNING SPACES
        # State: 26 Lidar + 2 Goal Info + 3 SLAM Pose = 31 total
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32)
        # Actions: [Linear Velocity, Angular Velocity]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def pose_callback(self, msg):
        self.robot_pose[0] = msg.pose.pose.position.x
        self.robot_pose[1] = msg.pose.pose.position.y
        # Convert SLAM Quaternions to Yaw (Rotation)
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.robot_pose[2] = math.atan2(siny_cosp, cosy_cosp)

    def scan_callback(self, msg):
        ranges = np.array(msg.ranges)
        ranges = np.nan_to_num(ranges, nan=3.5, posinf=3.5, neginf=0.0)
        # Downsample 360 Lidar points to 26 for the AI
        indices = np.linspace(0, len(ranges) - 1, 26).astype(int)
        self.latest_scan = np.clip(ranges[indices], 0.0, 3.5)
        if np.min(self.latest_scan) < 0.18: # Safety threshold
            self.collision = True

    def get_observation(self):
        # Calculate relative distance and angle to goal
        dx = self.goal_x - self.robot_pose[0]
        dy = self.goal_y - self.robot_pose[1]
        dist_to_goal = math.sqrt(dx**2 + dy**2)
        angle_to_goal = math.atan2(dy, dx) - self.robot_pose[2]
        angle_to_goal = math.atan2(math.sin(angle_to_goal), math.cos(angle_to_goal)) # Normalize
        
        return np.concatenate([self.latest_scan, [dist_to_goal, angle_to_goal], self.robot_pose]).astype(np.float32)

    def step(self, action):
        # 1. Apply Movement
        cmd = Twist()
        cmd.linear.x = float(np.clip(action[0] * 0.2, 0.0, 0.22))
        cmd.angular.z = float(np.clip(action[1] * 0.8, -1.0, 1.0))
        self.pub_cmd.publish(cmd)
        
        # 2. Update ROS2
        rclpy.spin_once(self, timeout_sec=0.01)
        
        # 3. Calculate Reward
        state = self.get_observation()
        current_dist = state[26]
        
        reward = -0.1 # Small penalty for time
        done = False

        if self.collision:
            reward = -50.0
            done = True
        elif current_dist < 0.3: # Goal reached!
            reward = 100.0
            done = True
        else:
            # Reward for moving closer to goal
            reward += (self.last_dist - current_dist) * 20
        
        self.last_dist = current_dist
        return state, reward, done, False, {}

    def reset(self, seed=None, options=None):
        # Stop the robot and reset simulation
        self.pub_cmd.publish(Twist())
        while not self.reset_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Reset service not available...')
        self.reset_client.call_async(Empty.Request())
        
        self.collision = False
        self.last_dist = 2.82
        return self.get_observation(), {}

# --- MAIN TRAINING LOOP ---
def main():
    rclpy.init()
    env = RobotSLAMEnv()
    
    # Using PPO (Proximal Policy Optimization) - Standard for Robotics
    model = PPO("MlpPolicy", env, verbose=1, device="cpu")
    
    print("Starting Training...")
    model.learn(total_timesteps=50000)
    
    # Save the new brain!
    model.save("slam_nav_model")
    print("Model Saved!")
    
    rclpy.shutdown()

if __name__ == '__main__':
    main()
