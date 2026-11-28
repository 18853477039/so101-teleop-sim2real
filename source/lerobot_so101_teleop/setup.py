"""Installation script for the 'lerobot_so101_teleop' python package."""

import os

from setuptools import setup, find_packages

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # NOTE: Add dependencies
    "psutil",
]

# Installation operation
setup(
    name="lerobot_so101_teleop",
    packages=find_packages(where=".."),
    package_dir={"": ".."},
    install_requires=INSTALL_REQUIRES,
    zip_safe=False,
)