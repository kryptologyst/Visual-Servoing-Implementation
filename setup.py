#!/usr/bin/env python3
"""Setup script for visual servoing package."""

import os
import sys
from setuptools import setup, find_packages

# Read README
def read_readme():
    """Read README file."""
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    """Read requirements from file."""
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

if __name__ == "__main__":
    setup(
        name="visual-servoing",
        version="1.0.0",
        author="AI Assistant",
        author_email="ai@example.com",
        description="Modern Image-Based and Position-Based Visual Servoing Implementation",
        long_description=read_readme(),
        long_description_content_type="text/markdown",
        url="https://github.com/your-repo/visual-servoing-implementation",
        packages=find_packages(where="src"),
        package_dir={"": "src"},
        classifiers=[
            "Development Status :: 4 - Beta",
            "Intended Audience :: Science/Research",
            "License :: OSI Approved :: MIT License",
            "Operating System :: OS Independent",
            "Programming Language :: Python :: 3",
            "Programming Language :: Python :: 3.10",
            "Programming Language :: Python :: 3.11",
            "Programming Language :: Python :: 3.12",
            "Topic :: Scientific/Engineering :: Artificial Intelligence",
            "Topic :: Scientific/Engineering :: Robotics",
        ],
        python_requires=">=3.10",
        install_requires=read_requirements(),
        extras_require={
            "dev": [
                "black>=23.0.0",
                "ruff>=0.0.280",
                "mypy>=1.5.0",
                "pytest>=7.4.0",
                "pytest-cov>=4.1.0",
                "pre-commit>=3.3.0",
            ],
        },
        entry_points={
            "console_scripts": [
                "visual-servoing-demo=visual_servoing.demo.app:main",
                "visual-servoing-example=scripts.example:main",
            ],
        },
        include_package_data=True,
        package_data={
            "visual_servoing": [
                "config/*.yaml",
                "robots/urdf/*.urdf",
                "launch/*.launch.py",
            ],
        },
    )
