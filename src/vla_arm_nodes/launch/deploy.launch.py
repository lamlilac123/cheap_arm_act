# File: src/vla_arm_nodes/launch/deploy.launch.py
"""ROS 2 launch file for autonomous 25 Hz ONNX Runtime deployment (mcu_writer + vla_inference)."""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Launch mcu_writer_node and vla_inference_node with synchronized shutdown."""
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
        default_value="",
        description="Optional ESP32 serial device override (empty = serial.port from robot_config.json / VLA_ARM_SERIAL_PORT)",
    )
    baudrate_arg = DeclareLaunchArgument(
        "baudrate",
        default_value="0",
        description="Optional ESP32 UART baudrate override (0 = serial.baudrate from robot_config.json)",
    )
    camera_source_arg = DeclareLaunchArgument(
        "camera_source",
        default_value="",
        description="Optional IP camera URL override (empty = read camera.source from robot_config.json)",
    )
    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="",
        description="Optional ONNX path override (empty = control.model_path from robot_config.json)",
    )
    device_arg = DeclareLaunchArgument(
        "device",
        default_value="",
        description="Optional ONNX Runtime provider override: auto, cpu, cuda, tensorrt (empty = control.device from robot_config.json / VLA_ARM_DEVICE)",
    )
    topic_name_arg = DeclareLaunchArgument(
        "topic_name",
        default_value="",
        description="Optional ROS 2 Int32MultiArray topic override (empty = control.ros_topic from robot_config.json)",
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

    vla_inference = Node(
        package="vla_arm_nodes",
        executable="vla_inference_node",
        name="vla_inference_node",
        output="screen",
        parameters=[
            {
                "config_path": LaunchConfiguration("config_path"),
                "camera_source": LaunchConfiguration("camera_source"),
                "model_path": LaunchConfiguration("model_path"),
                "device": LaunchConfiguration("device"),
                "topic_name": LaunchConfiguration("topic_name"),
            }
        ],
    )

    shutdown_on_inference_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=vla_inference,
            on_exit=[Shutdown(reason="vla_inference_node exited")],
        )
    )

    return LaunchDescription(
        [
            config_path_arg,
            serial_port_arg,
            baudrate_arg,
            camera_source_arg,
            model_path_arg,
            device_arg,
            topic_name_arg,
            mcu_writer,
            vla_inference,
            shutdown_on_inference_exit,
        ]
    )
