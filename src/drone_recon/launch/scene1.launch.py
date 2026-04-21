"""
Scene 1 Launch — Fire Hydrant
Starts: Gazebo → ros_gz_bridge → sam3_detector → mission_node → image_capture

Works both on a bare Ubuntu host and inside the Docker container.
"""

import os
import importlib.util
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# ── PYTHONPATH for user-installed pip packages ────────────────────────────────
# On the host machine, ultralytics/torch are installed in the user site-packages
# directory which ROS 2 nodes don't see by default.  In Docker they are
# installed system-wide, so the directory doesn't exist and we skip injection.
_user_site = os.path.expanduser('~/.local/lib/python3.12/site-packages')
_base_pythonpath = os.environ.get('PYTHONPATH', '')
if os.path.isdir(_user_site) and importlib.util.find_spec('ultralytics') is None:
    _extra_pythonpath = _user_site + ':' + _base_pythonpath
else:
    _extra_pythonpath = _base_pythonpath

# ── SAM3 weights path ─────────────────────────────────────────────────────────
# Supports override via SAM3_WEIGHTS_PATH env var (set by Docker entrypoint).
_sam3_default = os.environ.get(
    'SAM3_WEIGHTS_PATH',
    os.path.expanduser('~/ros2_ws/build/drone_recon/sam3/sam3.pt'))


def generate_launch_description():
    pkg = get_package_share_directory('drone_recon')
    world_file = os.path.join(pkg, 'worlds', 'scene1_hydrant.sdf')

    headless   = LaunchConfiguration('headless')
    output_dir = LaunchConfiguration('output_dir')

    # ── Gazebo ───────────────────────────────────────────────────────────────
    # Headless mode: -s flag starts the physics/sensor server without the GUI.
    # The ogre2 renderer still produces camera images via Xvfb or EGL.
    gz_cmd_gui      = ['gz', 'sim', '-r', world_file]
    gz_cmd_headless = ['gz', 'sim', '-r', '-s', world_file]

    from launch.conditions import IfCondition, UnlessCondition

    gz_gui = ExecuteProcess(
        cmd=gz_cmd_gui,
        output='screen',
        condition=UnlessCondition(headless),
        additional_env={'GZ_SIM_RESOURCE_PATH': os.path.expanduser('~/.gz/fuel')},
    )
    gz_headless = ExecuteProcess(
        cmd=gz_cmd_headless,
        output='screen',
        condition=IfCondition(headless),
        additional_env={'GZ_SIM_RESOURCE_PATH': os.path.expanduser('~/.gz/fuel')},
    )

    # ── ros_gz_bridge (start 3 s after Gazebo) ───────────────────────────────
    bridge = TimerAction(period=3.0, actions=[
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='gz_bridge',
            arguments=['--ros-args', '-p',
                       f'config_file:={os.path.join(pkg, "config", "bridge.yaml")}'],
            output='screen',
        )
    ])

    # ── SAM3 detector (start 5 s after launch) ───────────────────────────────
    sam3 = TimerAction(period=5.0, actions=[
        Node(
            package='drone_recon',
            executable='sam3_detector',
            name='sam3_detector',
            output='screen',
            additional_env={'PYTHONPATH': _extra_pythonpath},
            parameters=[{
                'target_prompt': 'fire hydrant',
                'model_size':    'b',
                'confidence':    0.35,
                'model_path':    _sam3_default,
            }],
        )
    ])

    # ── Mission node (start 7 s after launch) ────────────────────────────────
    mission = TimerAction(period=7.0, actions=[
        Node(
            package='drone_recon',
            executable='mission_node',
            name='mission_node',
            output='screen',
        )
    ])

    # ── Image capture node (start 7 s after launch) ──────────────────────────
    capture = TimerAction(period=7.0, actions=[
        Node(
            package='drone_recon',
            executable='image_capture',
            name='image_capture',
            output='screen',
            parameters=[{'output_dir': output_dir}],
        )
    ])

    return LaunchDescription([
        DeclareLaunchArgument(
            'headless', default_value='false',
            description='Run Gazebo server-only (no GUI window). '
                        'Requires Xvfb or a forwarded DISPLAY for camera rendering.'),
        DeclareLaunchArgument(
            'output_dir', default_value=os.path.expanduser('~/recon_output'),
            description='Directory to save captured images and metadata'),
        gz_gui,
        gz_headless,
        bridge,
        sam3,
        mission,
        capture,
    ])
