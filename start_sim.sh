#!/bin/bash
source ~/.bashrc
export GAZEBO_MODEL_PATH=$GAZEBO_MODEL_PATH:~/my_workspace/install/turtlebot3_gazebo/share/turtlebot3_gazebo/models
pkill -9 -f gzserver && pkill -9 -f gzclient
sleep 3

echo "Starting gzserver..."
gzserver ~/my_workspace/install/turtlebot3_gazebo/share/turtlebot3_gazebo/worlds/turtlebot3_world.world -s libgazebo_ros_init.so -s libgazebo_ros_factory.so &
sleep 10

echo "Spawning robot..."
ros2 run gazebo_ros spawn_entity.py -entity burger -file ~/my_workspace/install/turtlebot3_gazebo/share/turtlebot3_gazebo/models/turtlebot3_burger/model.sdf -x -2.0 -y -0.5 -z 0.01 &
sleep 3

echo "Starting robot state publisher..."
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$(cat ~/my_workspace/install/turtlebot3_gazebo/share/turtlebot3_gazebo/urdf/turtlebot3_burger.urdf)" &
sleep 2

echo "Opening Gazebo window..."
gzclient &

echo "Simulation ready!"
ros2 topic list
