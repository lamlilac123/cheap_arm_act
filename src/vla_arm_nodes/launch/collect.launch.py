# File: src/vla_arm_nodes/launch/collect.launch.py
"""ROS 2 launch file for teleoperated dataset collection (mcu_writer + data_collector)."""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Launch mcu_writer_node and data_collector_node with synchronized shutdown."""
    pkg_share = get_package_share_directory("vla_arm_nodes")
    default_config = os.environ.get(
        "VLA_ARM_CONFIG_PATH",
        os.path.join(pkg_share, "config", "robot_config.json"),
    )

    config_path_arg = DeclareLaunchArgument(
        "config_path",
        default_value=default_config,
        description="Path to robot_config.json",
    )
    serial_port_arg = DeclareLaunchArgument(
        "serial_port",
        default_value="/dev/ttyUSB0",
        description="ESP32 USB-Serial device path",
    )
    baudrate_arg = DeclareLaunchArgument(
        "baudrate",
        default_value="115200",
        description="ESP32 UART baudrate",
    )
    camera_source_arg = DeclareLaunchArgument(
        "camera_source",
        default_value="",
        description="Optional IP camera URL override (empty = read camera.source from robot_config.json)",
    )
    output_dir_arg = DeclareLaunchArgument(
        "output_dir",
        default_value="dataset_raw",
        description="Root directory for recorded raw takes",
    )
    topic_name_arg = DeclareLaunchArgument(
        "topic_name",
        default_value="servo_angles",
        description="ROS 2 Int32MultiArray command topic",
    )

    mcu_writer = Node(
        package="vla_arm_nodes",
        executable="mcu_writer_node",
        name="mcu_writer_node",
        output="screen",
        parameters=[
            {
                "config_path": LaunchConfiguration("config_path"),
                "serial_port": LaunchConfiguration("serial_port"),
                "baudrate": LaunchConfiguration("baudrate"),
                "topic_name": LaunchConfiguration("topic_name"),
            }
        ],
    )

    data_collector = Node(
        package="vla_arm_nodes",
        executable="data_collector_node",
        name="data_collector_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                "config_path": LaunchConfiguration("config_path"),
                "camera_source": LaunchConfiguration("camera_source"),
                "output_dir": LaunchConfiguration("output_dir"),
                "topic_name": LaunchConfiguration("topic_name"),
            }
        ],
    )

    shutdown_on_collector_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=data_collector,
            on_exit=[Shutdown(reason="data_collector_node exited")],
        )
    )

    return LaunchDescription(
        [
            config_path_arg,
            serial_port_arg,
            baudrate_arg,
            camera_source_arg,
            output_dir_arg,
            topic_name_arg,
            mcu_writer,
            data_collector,
            shutdown_on_collector_exit,
        ]
    )
