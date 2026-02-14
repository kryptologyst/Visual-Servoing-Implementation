"""Visual Servoing: Modern Image-Based and Position-Based Visual Servoing Implementation.

This package provides a comprehensive implementation of visual servoing algorithms
for robotics applications, including both Image-Based Visual Servoing (IBVS) and
Position-Based Visual Servoing (PBVS) approaches.

Key Features:
- Image-Based Visual Servoing (IBVS) with interaction matrix
- Position-Based Visual Servoing (PBVS) with pose control
- Camera calibration and distortion handling
- Feature detection and tracking
- Robot kinematics and dynamics
- Comprehensive evaluation metrics
- ROS 2 integration
- Simulation support

Example:
    >>> from visual_servoing.controllers import ImageBasedVisualServoing, CameraModel
    >>> from visual_servoing.perception import FeatureDetector
    >>> 
    >>> # Create camera model
    >>> camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
    >>> 
    >>> # Create IBVS controller
    >>> ibvs = ImageBasedVisualServoing(camera, gain=0.1)
    >>> 
    >>> # Set target features
    >>> target_features = np.array([[100, 100], [200, 200]])
    >>> ibvs.set_target(target_features, depth=1.0)
    >>> 
    >>> # Compute velocity command
    >>> velocity, converged = ibvs.compute_velocity_command()
"""

from .controllers import (
    CameraModel,
    ImageBasedVisualServoing,
    PositionBasedVisualServoing,
    normalize_angle,
    set_random_seed,
)
from .perception import (
    ColorBasedDetector,
    FeatureDetector,
    FeatureTracker,
    PoseEstimator,
)
from .utils import (
    Joint,
    Link,
    RobotModel,
    create_6dof_arm,
    create_differential_drive,
    VisualServoingMetrics,
    VisualServoingEvaluator,
    BenchmarkSuite,
)

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = "ai@example.com"

__all__ = [
    # Controllers
    "CameraModel",
    "ImageBasedVisualServoing",
    "PositionBasedVisualServoing",
    "normalize_angle",
    "set_random_seed",
    # Perception
    "ColorBasedDetector",
    "FeatureDetector",
    "FeatureTracker",
    "PoseEstimator",
    # Utils
    "Joint",
    "Link",
    "RobotModel",
    "create_6dof_arm",
    "create_differential_drive",
    "VisualServoingMetrics",
    "VisualServoingEvaluator",
    "BenchmarkSuite",
]
