"""Core visual servoing controllers and utilities.

This module provides Image-Based Visual Servoing (IBVS) and Position-Based Visual Servoing (PBVS)
implementations with proper camera calibration, interaction matrices, and control laws.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

# Type aliases
ArrayLike = Union[npt.NDArray[np.floating], npt.NDArray[np.integer]]
FloatArray = npt.NDArray[np.floating]


class CameraModel:
    """Camera model with intrinsic parameters and distortion coefficients.
    
    This class encapsulates camera calibration parameters and provides methods
    for projecting 3D points to image coordinates and vice versa.
    """
    
    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        dist_coeffs: Optional[FloatArray] = None,
    ) -> None:
        """Initialize camera model with intrinsic parameters.
        
        Args:
            fx: Focal length in x direction (pixels)
            fy: Focal length in y direction (pixels)
            cx: Principal point x coordinate (pixels)
            cy: Principal point y coordinate (pixels)
            dist_coeffs: Distortion coefficients (k1, k2, p1, p2, k3)
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.dist_coeffs = dist_coeffs if dist_coeffs is not None else np.zeros(5)
        
        # Camera matrix
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Image dimensions (will be set when needed)
        self.width: Optional[int] = None
        self.height: Optional[int] = None
    
    def project_point(self, point_3d: FloatArray) -> Tuple[FloatArray, bool]:
        """Project a 3D point to image coordinates.
        
        Args:
            point_3d: 3D point in camera frame (x, y, z)
            
        Returns:
            Tuple of (image coordinates, visibility flag)
        """
        if point_3d[2] <= 0:
            return np.array([0.0, 0.0]), False
            
        # Normalized coordinates
        x_norm = point_3d[0] / point_3d[2]
        y_norm = point_3d[1] / point_3d[2]
        
        # Apply distortion if coefficients are provided
        if np.any(self.dist_coeffs != 0):
            r2 = x_norm**2 + y_norm**2
            k1, k2, p1, p2, k3 = self.dist_coeffs
            
            # Radial distortion
            radial_dist = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
            
            # Tangential distortion
            x_dist = x_norm * radial_dist + 2 * p1 * x_norm * y_norm + p2 * (r2 + 2 * x_norm**2)
            y_dist = y_norm * radial_dist + p1 * (r2 + 2 * y_norm**2) + 2 * p2 * x_norm * y_norm
        else:
            x_dist, y_dist = x_norm, y_norm
        
        # Project to image coordinates
        u = self.fx * x_dist + self.cx
        v = self.fy * y_dist + self.cy
        
        # Check visibility
        visible = (
            u >= 0 and u < (self.width or 640) and
            v >= 0 and v < (self.height or 480)
        )
        
        return np.array([u, v]), visible
    
    def unproject_point(self, image_point: FloatArray, depth: float) -> FloatArray:
        """Unproject image point to 3D coordinates.
        
        Args:
            image_point: Image coordinates (u, v)
            depth: Depth value (z coordinate)
            
        Returns:
            3D point in camera frame
        """
        u, v = image_point
        
        # Convert to normalized coordinates
        x_norm = (u - self.cx) / self.fx
        y_norm = (v - self.cy) / self.fy
        
        # TODO: Apply inverse distortion if needed
        
        return np.array([x_norm * depth, y_norm * depth, depth])


class ImageBasedVisualServoing:
    """Image-Based Visual Servoing (IBVS) controller.
    
    This class implements IBVS using the interaction matrix approach,
    where the control law is derived from the relationship between
    camera velocity and image feature velocity.
    """
    
    def __init__(
        self,
        camera: CameraModel,
        gain: float = 0.1,
        max_velocity: float = 0.5,
        convergence_threshold: float = 5.0,
    ) -> None:
        """Initialize IBVS controller.
        
        Args:
            camera: Camera model with calibration parameters
            gain: Control gain (lambda in IBVS literature)
            max_velocity: Maximum allowed velocity (m/s or rad/s)
            convergence_threshold: Convergence threshold in pixels
        """
        self.camera = camera
        self.gain = gain
        self.max_velocity = max_velocity
        self.convergence_threshold = convergence_threshold
        
        # Target features (set during initialization)
        self.target_features: Optional[FloatArray] = None
        self.target_depth: Optional[float] = None
        
        # Current features
        self.current_features: Optional[FloatArray] = None
        
        logger.info(f"IBVS controller initialized with gain={gain}, max_vel={max_velocity}")
    
    def set_target(self, features: FloatArray, depth: float) -> None:
        """Set target features for visual servoing.
        
        Args:
            features: Target image features (Nx2 array of [u, v] coordinates)
            depth: Average depth of target features
        """
        self.target_features = features.copy()
        self.target_depth = depth
        logger.info(f"Target set with {len(features)} features at depth {depth:.3f}m")
    
    def update_features(self, features: FloatArray) -> None:
        """Update current image features.
        
        Args:
            features: Current image features (Nx2 array of [u, v] coordinates)
        """
        self.current_features = features.copy()
    
    def compute_interaction_matrix(self, features: FloatArray, depth: float) -> FloatArray:
        """Compute the interaction matrix L for given features and depth.
        
        Args:
            features: Image features (Nx2 array of [u, v] coordinates)
            depth: Depth value for features
            
        Returns:
            Interaction matrix L (2N x 6)
        """
        n_features = len(features)
        L = np.zeros((2 * n_features, 6))
        
        for i, (u, v) in enumerate(features):
            # Normalized coordinates
            x = (u - self.camera.cx) / self.camera.fx
            y = (v - self.camera.cy) / self.camera.fy
            
            # Interaction matrix for point feature
            L[2*i, :] = [
                -1/depth, 0, x/depth, x*y, -(1 + x**2), y
            ]
            L[2*i + 1, :] = [
                0, -1/depth, y/depth, 1 + y**2, -x*y, -x
            ]
        
        return L
    
    def compute_velocity_command(self) -> Tuple[FloatArray, bool]:
        """Compute velocity command for visual servoing.
        
        Returns:
            Tuple of (velocity command [vx, vy, vz, wx, wy, wz], converged flag)
        """
        if self.target_features is None or self.current_features is None:
            logger.warning("Target or current features not set")
            return np.zeros(6), False
        
        if self.target_depth is None:
            logger.warning("Target depth not set")
            return np.zeros(6), False
        
        # Compute feature error
        error = self.current_features.flatten() - self.target_features.flatten()
        
        # Check convergence
        error_norm = np.linalg.norm(error)
        converged = error_norm < self.convergence_threshold
        
        if converged:
            logger.debug("Visual servoing converged")
            return np.zeros(6), True
        
        # Compute interaction matrix
        L = self.compute_interaction_matrix(self.current_features, self.target_depth)
        
        # Compute velocity using pseudo-inverse
        try:
            L_pinv = np.linalg.pinv(L)
            velocity = -self.gain * L_pinv @ error
        except np.linalg.LinAlgError:
            logger.warning("Singular interaction matrix, using damped least squares")
            damping = 0.01
            L_pinv = L.T @ np.linalg.inv(L @ L.T + damping * np.eye(L.shape[0]))
            velocity = -self.gain * L_pinv @ error
        
        # Apply velocity limits
        velocity_norm = np.linalg.norm(velocity)
        if velocity_norm > self.max_velocity:
            velocity = velocity * (self.max_velocity / velocity_norm)
        
        logger.debug(f"Velocity command: {velocity}, error norm: {error_norm:.3f}")
        return velocity, converged


class PositionBasedVisualServoing:
    """Position-Based Visual Servoing (PBVS) controller.
    
    This class implements PBVS where the control law is derived from
    the pose error between current and target camera poses.
    """
    
    def __init__(
        self,
        camera: CameraModel,
        gain_translation: float = 0.5,
        gain_rotation: float = 0.5,
        max_velocity: float = 0.5,
        convergence_threshold_translation: float = 0.01,
        convergence_threshold_rotation: float = 0.01,
    ) -> None:
        """Initialize PBVS controller.
        
        Args:
            camera: Camera model with calibration parameters
            gain_translation: Control gain for translation
            gain_rotation: Control gain for rotation
            max_velocity: Maximum allowed velocity (m/s or rad/s)
            convergence_threshold_translation: Convergence threshold for translation (m)
            convergence_threshold_rotation: Convergence threshold for rotation (rad)
        """
        self.camera = camera
        self.gain_translation = gain_translation
        self.gain_rotation = gain_rotation
        self.max_velocity = max_velocity
        self.convergence_threshold_translation = convergence_threshold_translation
        self.convergence_threshold_rotation = convergence_threshold_rotation
        
        # Target pose (set during initialization)
        self.target_pose: Optional[np.ndarray] = None  # 4x4 transformation matrix
        
        # Current pose
        self.current_pose: Optional[np.ndarray] = None  # 4x4 transformation matrix
        
        logger.info(f"PBVS controller initialized with gains: trans={gain_translation}, rot={gain_rotation}")
    
    def set_target_pose(self, pose: np.ndarray) -> None:
        """Set target camera pose.
        
        Args:
            pose: Target pose as 4x4 transformation matrix
        """
        self.target_pose = pose.copy()
        logger.info("Target pose set")
    
    def update_current_pose(self, pose: np.ndarray) -> None:
        """Update current camera pose.
        
        Args:
            pose: Current pose as 4x4 transformation matrix
        """
        self.current_pose = pose.copy()
    
    def compute_pose_error(self) -> Tuple[FloatArray, FloatArray]:
        """Compute pose error between current and target poses.
        
        Returns:
            Tuple of (translation error, rotation error)
        """
        if self.target_pose is None or self.current_pose is None:
            logger.warning("Target or current pose not set")
            return np.zeros(3), np.zeros(3)
        
        # Compute relative transformation
        T_error = np.linalg.inv(self.current_pose) @ self.target_pose
        
        # Extract translation error
        translation_error = T_error[:3, 3]
        
        # Extract rotation error (axis-angle representation)
        R_error = T_error[:3, :3]
        rotation_error = Rotation.from_matrix(R_error).as_rotvec()
        
        return translation_error, rotation_error
    
    def compute_velocity_command(self) -> Tuple[FloatArray, bool]:
        """Compute velocity command for visual servoing.
        
        Returns:
            Tuple of (velocity command [vx, vy, vz, wx, wy, wz], converged flag)
        """
        translation_error, rotation_error = self.compute_pose_error()
        
        # Check convergence
        trans_converged = np.linalg.norm(translation_error) < self.convergence_threshold_translation
        rot_converged = np.linalg.norm(rotation_error) < self.convergence_threshold_rotation
        converged = trans_converged and rot_converged
        
        if converged:
            logger.debug("PBVS converged")
            return np.zeros(6), True
        
        # Compute velocity command
        velocity_translation = self.gain_translation * translation_error
        velocity_rotation = self.gain_rotation * rotation_error
        
        velocity = np.concatenate([velocity_translation, velocity_rotation])
        
        # Apply velocity limits
        velocity_norm = np.linalg.norm(velocity)
        if velocity_norm > self.max_velocity:
            velocity = velocity * (self.max_velocity / velocity_norm)
        
        logger.debug(f"PBVS velocity: {velocity}, trans_error: {np.linalg.norm(translation_error):.3f}, "
                    f"rot_error: {np.linalg.norm(rotation_error):.3f}")
        
        return velocity, converged


def set_random_seed(seed: int) -> None:
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    logger.info(f"Random seed set to {seed}")


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-π, π].
    
    Args:
        angle: Input angle in radians
        
    Returns:
        Normalized angle in [-π, π]
    """
    return ((angle + np.pi) % (2 * np.pi)) - np.pi
