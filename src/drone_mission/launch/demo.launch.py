"""
Autonomous Drone Mission Demo Launch File
==========================================
Launches the complete pipeline in the correct order:

  1. Gazebo Harmonic simulator (with drone + AprilTag world)
  2. ros_gz_bridge (camera + pose topics)
  3. AprilTag detector node
  4. Image capture node
  5. Mission node (delayed 5s to allow Gazebo to fully initialize)

Usage:
  ros2 launch drone_mission demo.launch.py

Optional args:
  headless:=true     Run Gazebo without GUI (for CI/recording)
  verbose:=true      Extra Gazebo output

Watch the demo:
  - Gazebo window: 3D simulation view
  - Terminal: state machine progress + capture logs
  - rqt_image_view /apriltag/debug_image  ← annotated camera feed
  - Output: ~/mission_output/  ← saved images + poses.json + colmap_images.txt
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                             TimerAction, SetEnvironmentVariable)
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = get_package_share_directory('drone_mission')
    world_file = os.path.join(pkg_share, 'worlds', 'mission_world.sdf')
    bridge_config = os.path.join(pkg_share, 'config', 'bridge.yaml')

    # ── Launch Arguments ───────────────────────────────────────────────────
    headless_arg = DeclareLaunchArgument(
        'headless', default_value='false',
        description='Run Gazebo without GUI (headless mode)')

    verbose_arg = DeclareLaunchArgument(
        'verbose', default_value='false',
        description='Enable verbose Gazebo output')

    # ── Gazebo Simulator ───────────────────────────────────────────────────
    gz_sim_gui = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen',
        condition=UnlessCondition(LaunchConfiguration('headless'))
    )

    gz_sim_headless = ExecuteProcess(
        cmd=['gz', 'sim', '-r', '-s', world_file],  # -s = server only
        output='screen',
        condition=IfCondition(LaunchConfiguration('headless'))
    )

    # ── ros_gz_bridge ──────────────────────────────────────────────────────
    # Bridges Gazebo transport topics to ROS 2 topics (camera, pose, clock)
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
        parameters=[{
            'config_file': bridge_config,
            'qos_overrides./clock.publisher.durability': 'transient_local',
        }],
        output='screen',
        remappings=[],
    )

    # ── AprilTag Detector ──────────────────────────────────────────────────
    # Starts immediately - will process frames as soon as they arrive
    apriltag_detector = Node(
        package='drone_mission',
        executable='apriltag_detector',
        name='apriltag_detector',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # ── Image Capture ──────────────────────────────────────────────────────
    image_capture = Node(
        package='drone_mission',
        executable='image_capture',
        name='image_capture',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # ── Mission Node ───────────────────────────────────────────────────────
    # Delayed by 5s to let Gazebo initialize, load scene, and register services
    mission_node = Node(
        package='drone_mission',
        executable='mission_node',
        name='mission_node',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    mission_delayed = TimerAction(
        period=5.0,
        actions=[mission_node]
    )

    # ── Bridge delayed start ───────────────────────────────────────────────
    # Small delay for bridge to let Gazebo start publishing topics first
    bridge_delayed = TimerAction(
        period=2.0,
        actions=[bridge]
    )

    return LaunchDescription([
        headless_arg,
        verbose_arg,

        # 1. Start Gazebo first
        gz_sim_gui,
        gz_sim_headless,

        # 2. Start bridge after short delay
        bridge_delayed,

        # 3. Start detection + capture immediately (they wait for topics)
        apriltag_detector,
        image_capture,

        # 4. Start mission after Gazebo is fully up
        mission_delayed,
    ])
