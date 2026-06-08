## RL-SLAM Navigation System

This project implements an autonomous navigation system for mobile robots by bridging Deep Reinforcement Learning (RL) with SLAM-based localization. The system uses a PPO-agent to translate raw sensor data into velocity commands, while relying on a SLAM pipeline to provide accurate odometry and environmental mapping.
Overview

The navigation controller is designed as a modular ROS 2 node that consumes real-time data from a SLAM-based localization pipeline (e.g., slam_toolbox). By decoupling the "brain" (RL policy) from the "eyes" (SLAM), the robot can effectively navigate dynamic environments with goal-oriented path planning.
Key Technical Components

    SLAM Integration: Utilizes real-time odometry and Lidar inputs derived from the SLAM localization pipeline for precise pose estimation and obstacle awareness.

    Deep RL Inference: Employs a PPO (Proximal Policy Optimization) agent trained via Stable-Baselines3, exported to ONNX format for low-latency, framework-independent inference.

    Safety Architecture: Implemented a custom ROS 2 Python node acting as a safety wrapper, featuring signal filtering for noisy sensor data and collision-avoidance logic.

    Simulation: Validated in Gazebo, ensuring stable sensor-actuator loops under varying environmental conditions.
## Demo Video Link: 
https://github.com/Nupur22/rl_slam_project/releases/download/demo/RL_slam_project.mp4

## Getting Started
1. Build

cd ~/rl_slam_project
colcon build --packages-select onnx_nav_pkg
source install/setup.bash

2. Execution

Run the following components in separate terminals:

Terminal 1: Simulation

source install/setup.bash
ros2 launch <robot_package> <simulation_launch>.launch.py

Terminal 2: SLAM Localization

source install/setup.bash
ros2 launch slam_toolbox online_async_launch.py

Terminal 3: RL Navigation Node

source install/setup.bash
ros2 run onnx_nav_pkg onnx_node

## Technologies

    Robotik & Frameworks: ROS 2 Humble, Gazebo, SLAM (Localization Pipeline).

    KI & Deep Learning: Reinforcement Learning (PPO), Stable-Baselines3 (SB3).

    Deployment & Optimization: ONNX Runtime, Model Inference.

    Development: Python, NumPy, Linux (Ubuntu/WSL2), Git.
