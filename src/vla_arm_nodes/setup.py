from glob import glob
import os

from setuptools import find_packages, setup

package_name = "vla_arm_nodes"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            [os.path.join("resource", package_name)],
        ),
        (os.path.join("share", package_name), ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*.launch.py")),
        ),
        (
            os.path.join("share", package_name, "config"),
            glob(os.path.join("config", "*.json")),
        ),
        (
            os.path.join("share", package_name, "models"),
            glob(os.path.join("models", "*")),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="cheap_arm_act Maintainers",
    maintainer_email="dev@cheaparm.local",
    description="Low-cost 4-DOF VLA/ACT robotic manipulator ROS 2 nodes and hexagonal core control library.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mcu_writer_node = vla_arm_nodes.mcu_writer_node:main",
            "data_collector_node = vla_arm_nodes.data_collector_node:main",
            "vla_inference_node = vla_arm_nodes.vla_inference_node:main",
        ],
    },
)
