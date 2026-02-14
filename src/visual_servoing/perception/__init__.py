"""Perception module for visual servoing.

This module provides feature detection, tracking, and pose estimation capabilities
for visual servoing applications.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

# Type aliases
FloatArray = npt.NDArray[np.floating]


class FeatureDetector:
    """Feature detector for visual servoing applications.
    
    This class provides various feature detection methods suitable for
    visual servoing, including corner detection, blob detection, and
    template matching.
    """
    
    def __init__(
        self,
        method: str = "harris",
        max_features: int = 100,
        quality_level: float = 0.01,
        min_distance: int = 10,
    ) -> None:
        """Initialize feature detector.
        
        Args:
            method: Detection method ("harris", "shi_tomasi", "orb", "sift")
            max_features: Maximum number of features to detect
            quality_level: Quality level for feature detection
            min_distance: Minimum distance between features
        """
        self.method = method
        self.max_features = max_features
        self.quality_level = quality_level
        self.min_distance = min_distance
        
        # Initialize detector based on method
        if method == "harris":
            self.detector = None  # Will use cv2.cornerHarris
        elif method == "shi_tomasi":
            self.detector = None  # Will use cv2.goodFeaturesToTrack
        elif method == "orb":
            self.detector = cv2.ORB_create(nfeatures=max_features)
        elif method == "sift":
            self.detector = cv2.SIFT_create(nfeatures=max_features)
        else:
            raise ValueError(f"Unknown detection method: {method}")
        
        logger.info(f"Feature detector initialized with method: {method}")
    
    def detect_features(self, image: np.ndarray) -> List[Tuple[float, float]]:
        """Detect features in the image.
        
        Args:
            image: Input image (grayscale)
            
        Returns:
            List of feature coordinates (x, y)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        features = []
        
        if self.method == "harris":
            # Harris corner detection
            corners = cv2.cornerHarris(gray, 2, 3, 0.04)
            corners = cv2.dilate(corners, None)
            
            # Find corner coordinates
            corner_coords = np.where(corners > self.quality_level * corners.max())
            for y, x in zip(corner_coords[0], corner_coords[1]):
                features.append((float(x), float(y)))
                
        elif self.method == "shi_tomasi":
            # Shi-Tomasi corner detection
            corners = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=self.max_features,
                qualityLevel=self.quality_level,
                minDistance=self.min_distance
            )
            if corners is not None:
                features = [(float(x), float(y)) for x, y in corners.reshape(-1, 2)]
                
        elif self.method in ["orb", "sift"]:
            # ORB or SIFT detection
            keypoints = self.detector.detect(gray, None)
            features = [(float(kp.pt[0]), float(kp.pt[1])) for kp in keypoints]
        
        # Limit number of features
        if len(features) > self.max_features:
            features = features[:self.max_features]
        
        logger.debug(f"Detected {len(features)} features using {self.method}")
        return features


class FeatureTracker:
    """Feature tracker using optical flow.
    
    This class provides Lucas-Kanade optical flow tracking for
    visual servoing applications.
    """
    
    def __init__(
        self,
        max_corners: int = 100,
        quality_level: float = 0.01,
        min_distance: int = 10,
        block_size: int = 3,
        win_size: Tuple[int, int] = (15, 15),
        max_level: int = 2,
        criteria: Tuple[int, int, float] = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    ) -> None:
        """Initialize feature tracker.
        
        Args:
            max_corners: Maximum number of corners to track
            quality_level: Quality level for corner detection
            min_distance: Minimum distance between corners
            block_size: Block size for corner detection
            win_size: Window size for optical flow
            max_level: Maximum pyramid level
            criteria: Termination criteria for corner detection
        """
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.block_size = block_size
        self.win_size = win_size
        self.max_level = max_level
        self.criteria = criteria
        
        # Previous frame data
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_corners: Optional[np.ndarray] = None
        
        logger.info("Feature tracker initialized")
    
    def initialize_tracking(self, image: np.ndarray) -> List[Tuple[float, float]]:
        """Initialize tracking with corner detection.
        
        Args:
            image: Input image (grayscale)
            
        Returns:
            List of initial corner coordinates (x, y)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect corners
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=self.block_size
        )
        
        if corners is not None:
            self.prev_corners = corners
            self.prev_gray = gray.copy()
            corner_list = [(float(x), float(y)) for x, y in corners.reshape(-1, 2)]
            logger.info(f"Initialized tracking with {len(corner_list)} corners")
            return corner_list
        else:
            logger.warning("No corners detected for tracking initialization")
            return []
    
    def track_features(self, image: np.ndarray) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """Track features using optical flow.
        
        Args:
            image: Current image (grayscale)
            
        Returns:
            Tuple of (old_points, new_points) - both lists of (x, y) coordinates
        """
        if self.prev_gray is None or self.prev_corners is None:
            logger.warning("Tracking not initialized")
            return [], []
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate optical flow
        new_corners, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_corners,
            None,
            winSize=self.win_size,
            maxLevel=self.max_level,
            criteria=self.criteria
        )
        
        # Filter good points
        good_old = self.prev_corners[status == 1]
        good_new = new_corners[status == 1]
        
        # Convert to lists
        old_points = [(float(x), float(y)) for x, y in good_old.reshape(-1, 2)]
        new_points = [(float(x), float(y)) for x, y in good_new.reshape(-1, 2)]
        
        # Update for next iteration
        self.prev_corners = good_new
        self.prev_gray = gray.copy()
        
        logger.debug(f"Tracked {len(new_points)} features")
        return old_points, new_points


class PoseEstimator:
    """Pose estimator using PnP (Perspective-n-Point) algorithm.
    
    This class provides pose estimation capabilities for visual servoing
    applications using known 3D-2D correspondences.
    """
    
    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: Optional[np.ndarray] = None,
        method: str = "pnp",
    ) -> None:
        """Initialize pose estimator.
        
        Args:
            camera_matrix: Camera intrinsic matrix (3x3)
            dist_coeffs: Distortion coefficients
            method: PnP method ("pnp", "epnp", "iterative")
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs if dist_coeffs is not None else np.zeros(4)
        self.method = method
        
        # Map method names to OpenCV flags
        method_map = {
            "pnp": cv2.SOLVEPNP_PNP,
            "epnp": cv2.SOLVEPNP_EPNP,
            "iterative": cv2.SOLVEPNP_ITERATIVE,
        }
        self.pnp_method = method_map.get(method, cv2.SOLVEPNP_PNP)
        
        logger.info(f"Pose estimator initialized with method: {method}")
    
    def estimate_pose(
        self,
        object_points: np.ndarray,
        image_points: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Estimate pose from 3D-2D correspondences.
        
        Args:
            object_points: 3D object points (Nx3)
            image_points: 2D image points (Nx2)
            
        Returns:
            Tuple of (rotation_vector, translation_vector, success_flag)
        """
        if len(object_points) < 4:
            logger.warning("Insufficient points for pose estimation")
            return np.zeros(3), np.zeros(3), False
        
        try:
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=self.pnp_method
            )
            
            if success:
                logger.debug("Pose estimation successful")
                return rvec.flatten(), tvec.flatten(), True
            else:
                logger.warning("Pose estimation failed")
                return np.zeros(3), np.zeros(3), False
                
        except cv2.error as e:
            logger.error(f"Pose estimation error: {e}")
            return np.zeros(3), np.zeros(3), False
    
    def pose_to_matrix(self, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        """Convert rotation vector and translation vector to transformation matrix.
        
        Args:
            rvec: Rotation vector (3x1)
            tvec: Translation vector (3x1)
            
        Returns:
            4x4 transformation matrix
        """
        # Convert rotation vector to rotation matrix
        R, _ = cv2.Rodrigues(rvec)
        
        # Create transformation matrix
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = tvec
        
        return T


class ColorBasedDetector:
    """Color-based object detector for simple visual servoing tasks.
    
    This class provides HSV-based color detection for objects with
    known color characteristics.
    """
    
    def __init__(
        self,
        lower_hsv: Tuple[int, int, int],
        upper_hsv: Tuple[int, int, int],
        min_area: int = 100,
        max_area: int = 10000,
    ) -> None:
        """Initialize color-based detector.
        
        Args:
            lower_hsv: Lower HSV threshold (H, S, V)
            upper_hsv: Upper HSV threshold (H, S, V)
            min_area: Minimum contour area
            max_area: Maximum contour area
        """
        self.lower_hsv = np.array(lower_hsv)
        self.upper_hsv = np.array(upper_hsv)
        self.min_area = min_area
        self.max_area = max_area
        
        logger.info(f"Color detector initialized with HSV range: {lower_hsv} - {upper_hsv}")
    
    def detect_object(self, image: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """Detect object using color-based segmentation.
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Tuple of (center_x, center_y, area) or None if no object detected
        """
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Create mask
        mask = cv2.inRange(hsv, self.lower_hsv, self.upper_hsv)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Find largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Check area constraints
        if area < self.min_area or area > self.max_area:
            return None
        
        # Calculate centroid
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            return float(cx), float(cy), float(area)
        
        return None
