#!/usr/bin/env python3
"""ROS 2 node for visual servoing control."""

import logging
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge

from visual_servoing import (
    CameraModel,
    ImageBasedVisualServoing,
    PositionBasedVisualServoing,
    ColorBasedDetector,
    set_random_seed,
)


class VisualServoingNode(Node):
    """ROS 2 node for visual servoing control."""
    
    def __init__(self):
        """Initialize the visual servoing node."""
        super().__init__('visual_servoing_node')
        
        # Set random seed for reproducibility
        set_random_seed(42)
        
        # Declare parameters
        self.declare_parameter('algorithm', 'ibvs')
        self.declare_parameter('gain', 0.1)
        self.declare_parameter('max_velocity', 0.5)
        self.declare_parameter('convergence_threshold', 5.0)
        self.declare_parameter('camera_fx', 500.0)
        self.declare_parameter('camera_fy', 500.0)
        self.declare_parameter('camera_cx', 320.0)
        self.declare_parameter('camera_cy', 240.0)
        
        # Get parameters
        self.algorithm = self.get_parameter('algorithm').value
        self.gain = self.get_parameter('gain').value
        self.max_velocity = self.get_parameter('max_velocity').value
        self.convergence_threshold = self.get_parameter('convergence_threshold').value
        
        # Initialize camera model
        fx = self.get_parameter('camera_fx').value
        fy = self.get_parameter('camera_fy').value
        cx = self.get_parameter('camera_cx').value
        cy = self.get_parameter('camera_cy').value
        
        self.camera = CameraModel(fx, fy, cx, cy)
        self.camera.width = 640
        self.camera.height = 480
        
        # Initialize controllers
        self.ibvs: Optional[ImageBasedVisualServoing] = None
        self.pbvs: Optional[PositionBasedVisualServoing] = None
        
        if self.algorithm == 'ibvs':
            self.ibvs = ImageBasedVisualServoing(
                self.camera,
                gain=self.gain,
                max_velocity=self.max_velocity,
                convergence_threshold=self.convergence_threshold
            )
        elif self.algorithm == 'pbvs':
            self.pbvs = PositionBasedVisualServoing(
                self.camera,
                gain_translation=self.gain,
                gain_rotation=self.gain,
                max_velocity=self.max_velocity
            )
        
        # Initialize detector
        self.detector = ColorBasedDetector(
            lower_hsv=(30, 50, 50),
            upper_hsv=(90, 255, 255),
            min_area=100,
            max_area=10000
        )
        
        # Initialize CV bridge
        self.bridge = CvBridge()
        
        # State variables
        self.target_set = False
        self.current_features: Optional[np.ndarray] = None
        self.target_features: Optional[np.ndarray] = None
        
        # Publishers
        self.velocity_pub = self.create_publisher(
            Twist,
            'cmd_vel',
            10
        )
        
        self.convergence_pub = self.create_publisher(
            Bool,
            'converged',
            10
        )
        
        # Subscribers
        self.image_sub = self.create_subscription(
            Image,
            'camera/image_raw',
            self.image_callback,
            10
        )
        
        self.target_pose_sub = self.create_subscription(
            PoseStamped,
            'target_pose',
            self.target_pose_callback,
            10
        )
        
        # Timer for control loop
        self.control_timer = self.create_timer(
            0.1,  # 10 Hz
            self.control_loop
        )
        
        self.get_logger().info(f'Visual servoing node initialized with algorithm: {self.algorithm}')
    
    def image_callback(self, msg: Image) -> None:
        """Process incoming camera image."""
        try:
            # Convert ROS image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            
            # Detect object
            detection_result = self.detector.detect_object(cv_image)
            
            if detection_result is not None:
                cx, cy, area = detection_result
                self.current_features = np.array([[cx, cy]])
                
                # Set target if not already set
                if not self.target_set:
                    self.target_features = self.current_features.copy()
                    self.set_target()
                    self.target_set = True
                    self.get_logger().info(f'Target set at: {self.target_features}')
            
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')
    
    def target_pose_callback(self, msg: PoseStamped) -> None:
        """Process target pose for PBVS."""
        if self.algorithm == 'pbvs' and self.pbvs is not None:
            # Convert ROS pose to transformation matrix
            pose = msg.pose
            target_pose = np.eye(4)
            
            # Position
            target_pose[0, 3] = pose.position.x
            target_pose[1, 3] = pose.position.y
            target_pose[2, 3] = pose.position.z
            
            # Orientation (quaternion to rotation matrix)
            from scipy.spatial.transform import Rotation
            quat = [pose.orientation.x, pose.orientation.y, 
                   pose.orientation.z, pose.orientation.w]
            target_pose[:3, :3] = Rotation.from_quat(quat).as_matrix()
            
            self.pbvs.set_target_pose(target_pose)
            self.get_logger().info('Target pose set for PBVS')
    
    def set_target(self) -> None:
        """Set target for visual servoing."""
        if self.algorithm == 'ibvs' and self.ibvs is not None and self.target_features is not None:
            self.ibvs.set_target(self.target_features, depth=1.0)
        elif self.algorithm == 'pbvs' and self.pbvs is not None:
            # For PBVS, we need a target pose (handled in callback)
            pass
    
    def control_loop(self) -> None:
        """Main control loop."""
        if not self.target_set or self.current_features is None:
            return
        
        try:
            velocity_command: Optional[np.ndarray] = None
            converged = False
            
            if self.algorithm == 'ibvs' and self.ibvs is not None:
                self.ibvs.update_features(self.current_features)
                velocity_command, converged = self.ibvs.compute_velocity_command()
            
            elif self.algorithm == 'pbvs' and self.pbvs is not None:
                # For PBVS, we would need current pose estimation
                # This is a simplified version
                velocity_command = np.zeros(6)
                converged = True
            
            if velocity_command is not None:
                # Convert to ROS Twist message
                twist = Twist()
                twist.linear.x = float(velocity_command[0])
                twist.linear.y = float(velocity_command[1])
                twist.linear.z = float(velocity_command[2])
                twist.angular.x = float(velocity_command[3])
                twist.angular.y = float(velocity_command[4])
                twist.angular.z = float(velocity_command[5])
                
                # Apply velocity limits
                linear_norm = np.sqrt(velocity_command[0]**2 + velocity_command[1]**2 + velocity_command[2]**2)
                angular_norm = np.sqrt(velocity_command[3]**2 + velocity_command[4]**2 + velocity_command[5]**2)
                
                if linear_norm > self.max_velocity:
                    scale = self.max_velocity / linear_norm
                    twist.linear.x *= scale
                    twist.linear.y *= scale
                    twist.linear.z *= scale
                
                if angular_norm > self.max_velocity:
                    scale = self.max_velocity / angular_norm
                    twist.angular.x *= scale
                    twist.angular.y *= scale
                    twist.angular.z *= scale
                
                # Publish velocity command
                self.velocity_pub.publish(twist)
                
                # Publish convergence status
                convergence_msg = Bool()
                convergence_msg.data = converged
                self.convergence_pub.publish(convergence_msg)
                
                if converged:
                    self.get_logger().info('Visual servoing converged!')
        
        except Exception as e:
            self.get_logger().error(f'Error in control loop: {e}')


def main(args=None):
    """Main function."""
    rclpy.init(args=args)
    
    try:
        node = VisualServoingNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
