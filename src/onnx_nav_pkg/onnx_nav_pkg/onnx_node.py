import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import onnxruntime as ort
import numpy as np
import math
import sys

class SlamNavigator(Node):
    # ── tunables ──────────────────────────────────────────────────────────────
    GOAL_X, GOAL_Y          = 2.0, 2.0
    GOAL_TOLERANCE          = 0.3
    SCAN_STEP               = 15
    N_SCAN_BEAMS            = 24
    OBS_SIZE                = N_SCAN_BEAMS + 2
    INF_REPLACE             = 3.5
    ALPHA                   = 0.2
    MAX_LINEAR              = 0.35
    MIN_LINEAR              = 0.0
    MAX_ANGULAR             = 1.0
    MAX_NAV_SECONDS         = 300.0
    ANGULAR_SCALE_THRESHOLD = 45.0
    # ──────────────────────────────────────────────────────────────────────────

    def __init__(self):
        super().__init__('slam_navigator')
        self.current_x = self.current_y = self.yaw = 0.0
        self.filtered_yaw = 0.0
        self.latest_scan   = None
        self.goal_reached  = False
        self.odom_received = False
        self.start_time    = self.get_clock().now()
        self.last_angular  = 0.0

        model_path = '/home/nupur22/rl_slam_project/src/onnx_nav_pkg/model/ppo_nav_robot.onnx'
        self.session    = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.cmd_pub  = self.create_publisher(Twist, '/cmd_vel', 10)
        self.timer    = self.create_timer(0.1, self.control_loop)
        
        self.get_logger().info("Navigator Node Initialized Successfully")

    def odom_callback(self, msg):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        if not self.odom_received:
            self.abs_goal_x = self.current_x + self.GOAL_X
            self.abs_goal_y = self.current_y + self.GOAL_Y
            self.odom_received = True

    def scan_callback(self, msg):
        ranges = np.clip(np.where(np.isinf(msg.ranges) | np.isnan(msg.ranges), self.INF_REPLACE, msg.ranges), 0.0, self.INF_REPLACE)
        self.latest_scan = np.resize(ranges[::self.SCAN_STEP], self.N_SCAN_BEAMS)

    def control_loop(self):
        if self.latest_scan is None or not self.odom_received or self.goal_reached:
            return

        self.filtered_yaw = 0.9 * self.filtered_yaw + 0.1 * self.yaw
        dist = math.hypot(self.abs_goal_x - self.current_x, self.abs_goal_y - self.current_y)

        if dist < self.GOAL_TOLERANCE:
            self._stop()
            return

        angle_to_goal = math.atan2(self.abs_goal_y - self.current_y, self.abs_goal_x - self.current_x)
        rel_angle = math.atan2(math.sin(angle_to_goal - self.filtered_yaw), math.cos(angle_to_goal - self.filtered_yaw))

        if abs(rel_angle) > math.radians(20):
            twist = Twist()
            twist.angular.z = 0.5 if rel_angle > 0 else -0.5
            self.cmd_pub.publish(twist)
        else:
            obs = np.concatenate([self.latest_scan, [dist, rel_angle]], dtype=np.float32).reshape(1, self.OBS_SIZE)
            raw = self.session.run(None, {self.input_name: obs})[0][0]
            
            twist = Twist()
            twist.linear.x = float(np.clip(raw[0], self.MIN_LINEAR, self.MAX_LINEAR))
            twist.angular.z = float(np.clip(raw[1], -self.MAX_ANGULAR, self.MAX_ANGULAR))
            self.cmd_pub.publish(twist)

        # FORCE PRINTING TO STDOUT
        print(f"Status: Dist={dist:.2f}m, Angle={math.degrees(rel_angle):.1f}deg", flush=True)

    def _stop(self):
        self.cmd_pub.publish(Twist())
        self.goal_reached = True
        print("GOAL REACHED - STOPPING", flush=True)

def main(args=None):
    rclpy.init(args=args)
    node = SlamNavigator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
