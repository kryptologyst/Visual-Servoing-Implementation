"""Tests for visual servoing controllers."""

import numpy as np
import pytest
from visual_servoing import (
    CameraModel,
    ImageBasedVisualServoing,
    PositionBasedVisualServoing,
    set_random_seed,
)


class TestCameraModel:
    """Test camera model functionality."""
    
    def test_camera_initialization(self):
        """Test camera model initialization."""
        camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
        
        assert camera.fx == 500
        assert camera.fy == 500
        assert camera.cx == 320
        assert camera.cy == 240
        assert camera.K.shape == (3, 3)
    
    def test_project_point(self):
        """Test 3D point projection."""
        camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
        
        # Test point at z=1
        point_3d = np.array([0.1, 0.1, 1.0])
        image_point, visible = camera.project_point(point_3d)
        
        expected_u = 500 * 0.1 + 320  # fx * x/z + cx
        expected_v = 500 * 0.1 + 240  # fy * y/z + cy
        
        assert abs(image_point[0] - expected_u) < 1e-6
        assert abs(image_point[1] - expected_v) < 1e-6
        assert visible
    
    def test_project_point_behind_camera(self):
        """Test projection of point behind camera."""
        camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
        
        point_3d = np.array([0.1, 0.1, -1.0])  # Behind camera
        image_point, visible = camera.project_point(point_3d)
        
        assert not visible


class TestImageBasedVisualServoing:
    """Test IBVS controller functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
        self.ibvs = ImageBasedVisualServoing(self.camera, gain=0.1)
        set_random_seed(42)
    
    def test_ibvs_initialization(self):
        """Test IBVS initialization."""
        assert self.ibvs.camera == self.camera
        assert self.ibvs.gain == 0.1
        assert self.ibvs.max_velocity == 0.5
        assert self.ibvs.target_features is None
    
    def test_set_target(self):
        """Test setting target features."""
        target_features = np.array([[100, 100], [200, 200]])
        self.ibvs.set_target(target_features, depth=1.0)
        
        assert self.ibvs.target_features is not None
        assert np.array_equal(self.ibvs.target_features, target_features)
        assert self.ibvs.target_depth == 1.0
    
    def test_compute_interaction_matrix(self):
        """Test interaction matrix computation."""
        features = np.array([[100, 100], [200, 200]])
        depth = 1.0
        
        L = self.ibvs.compute_interaction_matrix(features, depth)
        
        assert L.shape == (4, 6)  # 2 features * 2 coordinates, 6 DOF
        assert not np.allclose(L, 0)  # Should not be all zeros
    
    def test_velocity_command_convergence(self):
        """Test velocity command computation and convergence."""
        # Set target
        target_features = np.array([[320, 240]])  # Center of image
        self.ibvs.set_target(target_features, depth=1.0)
        
        # Set current features (close to target)
        current_features = np.array([[325, 245]])
        self.ibvs.update_features(current_features)
        
        velocity, converged = self.ibvs.compute_velocity_command()
        
        assert velocity.shape == (6,)
        assert isinstance(converged, bool)
        assert np.linalg.norm(velocity) <= self.ibvs.max_velocity
    
    def test_velocity_command_at_target(self):
        """Test velocity command when at target."""
        # Set target
        target_features = np.array([[320, 240]])
        self.ibvs.set_target(target_features, depth=1.0)
        
        # Set current features (same as target)
        current_features = np.array([[320, 240]])
        self.ibvs.update_features(current_features)
        
        velocity, converged = self.ibvs.compute_velocity_command()
        
        assert np.allclose(velocity, 0, atol=1e-6)
        assert converged


class TestPositionBasedVisualServoing:
    """Test PBVS controller functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
        self.pbvs = PositionBasedVisualServoing(self.camera)
        set_random_seed(42)
    
    def test_pbvs_initialization(self):
        """Test PBVS initialization."""
        assert self.pbvs.camera == self.camera
        assert self.pbvs.gain_translation == 0.5
        assert self.pbvs.gain_rotation == 0.5
        assert self.pbvs.target_pose is None
    
    def test_set_target_pose(self):
        """Test setting target pose."""
        target_pose = np.eye(4)
        target_pose[:3, 3] = [0.5, 0.2, 0.3]
        
        self.pbvs.set_target_pose(target_pose)
        
        assert self.pbvs.target_pose is not None
        assert np.array_equal(self.pbvs.target_pose, target_pose)
    
    def test_compute_pose_error(self):
        """Test pose error computation."""
        # Set target pose
        target_pose = np.eye(4)
        target_pose[:3, 3] = [0.5, 0.2, 0.3]
        self.pbvs.set_target_pose(target_pose)
        
        # Set current pose (different from target)
        current_pose = np.eye(4)
        current_pose[:3, 3] = [0.4, 0.1, 0.2]
        self.pbvs.update_current_pose(current_pose)
        
        translation_error, rotation_error = self.pbvs.compute_pose_error()
        
        assert translation_error.shape == (3,)
        assert rotation_error.shape == (3,)
        assert not np.allclose(translation_error, 0)
    
    def test_velocity_command_convergence(self):
        """Test velocity command computation and convergence."""
        # Set target pose
        target_pose = np.eye(4)
        target_pose[:3, 3] = [0.5, 0.2, 0.3]
        self.pbvs.set_target_pose(target_pose)
        
        # Set current pose (close to target)
        current_pose = np.eye(4)
        current_pose[:3, 3] = [0.49, 0.19, 0.29]
        self.pbvs.update_current_pose(current_pose)
        
        velocity, converged = self.pbvs.compute_velocity_command()
        
        assert velocity.shape == (6,)
        assert isinstance(converged, bool)
        assert np.linalg.norm(velocity) <= self.pbvs.max_velocity
    
    def test_velocity_command_at_target(self):
        """Test velocity command when at target."""
        # Set target pose
        target_pose = np.eye(4)
        target_pose[:3, 3] = [0.5, 0.2, 0.3]
        self.pbvs.set_target_pose(target_pose)
        
        # Set current pose (same as target)
        current_pose = target_pose.copy()
        self.pbvs.update_current_pose(current_pose)
        
        velocity, converged = self.pbvs.compute_velocity_command()
        
        assert np.allclose(velocity, 0, atol=1e-6)
        assert converged


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_set_random_seed(self):
        """Test random seed setting."""
        set_random_seed(42)
        val1 = np.random.random()
        
        set_random_seed(42)
        val2 = np.random.random()
        
        assert val1 == val2
    
    def test_normalize_angle(self):
        """Test angle normalization."""
        from visual_servoing.controllers.core import normalize_angle
        
        # Test normal case
        assert abs(normalize_angle(0.5) - 0.5) < 1e-6
        
        # Test wrapping
        assert abs(normalize_angle(2 * np.pi + 0.5) - 0.5) < 1e-6
        assert abs(normalize_angle(-2 * np.pi + 0.5) - 0.5) < 1e-6
        
        # Test edge cases
        assert abs(normalize_angle(np.pi) - np.pi) < 1e-6
        assert abs(normalize_angle(-np.pi) - (-np.pi)) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__])
