#!/usr/bin/env python3
"""Simple example demonstrating visual servoing.

This script demonstrates basic usage of the visual servoing package
with a simple simulation.
"""

import numpy as np
import matplotlib.pyplot as plt
from visual_servoing import (
    CameraModel,
    ImageBasedVisualServoing,
    PositionBasedVisualServoing,
    VisualServoingEvaluator,
    set_random_seed,
)


def main():
    """Run visual servoing example."""
    print("Visual Servoing Example")
    print("=" * 50)
    
    # Set random seed for reproducibility
    set_random_seed(42)
    
    # Create camera model
    camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
    print(f"Camera model created: fx={camera.fx}, fy={camera.fy}")
    
    # Create IBVS controller
    ibvs = ImageBasedVisualServoing(camera, gain=0.1)
    print("IBVS controller created")
    
    # Create PBVS controller
    pbvs = PositionBasedVisualServoing(camera, gain_translation=0.5, gain_rotation=0.5)
    print("PBVS controller created")
    
    # Create evaluator
    evaluator = VisualServoingEvaluator()
    print("Evaluator created")
    
    # Example 1: IBVS with point features
    print("\nExample 1: Image-Based Visual Servoing")
    print("-" * 40)
    
    # Define target features (4 corners of a square)
    target_features = np.array([
        [100, 100],  # Top-left
        [200, 100],  # Top-right
        [200, 200],  # Bottom-right
        [100, 200]   # Bottom-left
    ])
    
    ibvs.set_target(target_features, depth=1.0)
    print(f"Target features set: {len(target_features)} points")
    
    # Simulate control loop
    current_features = target_features + np.random.normal(0, 10, target_features.shape)
    print(f"Initial feature error: {np.linalg.norm(current_features - target_features):.2f} pixels")
    
    # Run control loop
    max_iterations = 50
    errors = []
    velocities = []
    
    for iteration in range(max_iterations):
        # Update controller with current features
        ibvs.update_features(current_features)
        
        # Compute velocity command
        velocity, converged = ibvs.compute_velocity_command()
        
        # Store data
        error = np.linalg.norm(current_features - target_features)
        errors.append(error)
        velocities.append(np.linalg.norm(velocity))
        
        # Update features (simplified dynamics)
        feature_velocity = velocity[:2]  # Use only x, y components
        current_features += feature_velocity * 0.1  # dt = 0.1s
        
        # Add some noise
        current_features += np.random.normal(0, 0.5, current_features.shape)
        
        if converged:
            print(f"IBVS converged in {iteration + 1} iterations")
            break
    
    print(f"Final feature error: {errors[-1]:.2f} pixels")
    print(f"Max velocity: {max(velocities):.3f}")
    
    # Example 2: PBVS with pose control
    print("\nExample 2: Position-Based Visual Servoing")
    print("-" * 40)
    
    # Define target pose
    target_pose = np.eye(4)
    target_pose[:3, 3] = [0.5, 0.2, 0.3]  # x, y, z in meters
    pbvs.set_target_pose(target_pose)
    print(f"Target pose set: {target_pose[:3, 3]}")
    
    # Simulate control loop
    current_pose = np.eye(4)
    current_pose[:3, 3] = [0.3, 0.1, 0.2]  # Different from target
    pbvs.update_current_pose(current_pose)
    
    pbvs_errors = []
    pbvs_velocities = []
    
    for iteration in range(max_iterations):
        # Compute velocity command
        velocity, converged = pbvs.compute_velocity_command()
        
        # Store data
        translation_error, rotation_error = pbvs.compute_pose_error()
        error = np.linalg.norm(translation_error)
        pbvs_errors.append(error)
        pbvs_velocities.append(np.linalg.norm(velocity))
        
        # Update pose (simplified dynamics)
        current_pose[:3, 3] += velocity[:3] * 0.1  # dt = 0.1s
        
        # Update controller
        pbvs.update_current_pose(current_pose)
        
        if converged:
            print(f"PBVS converged in {iteration + 1} iterations")
            break
    
    print(f"Final position error: {pbvs_errors[-1]:.3f} meters")
    print(f"Max velocity: {max(pbvs_velocities):.3f}")
    
    # Plot results
    print("\nGenerating plots...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # IBVS error
    ax1.plot(errors)
    ax1.set_title('IBVS Feature Error')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Error (pixels)')
    ax1.grid(True)
    
    # IBVS velocity
    ax2.plot(velocities)
    ax2.set_title('IBVS Velocity Command')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Velocity')
    ax2.grid(True)
    
    # PBVS error
    ax3.plot(pbvs_errors)
    ax3.set_title('PBVS Position Error')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('Error (meters)')
    ax3.grid(True)
    
    # PBVS velocity
    ax4.plot(pbvs_velocities)
    ax4.set_title('PBVS Velocity Command')
    ax4.set_xlabel('Iteration')
    ax4.set_ylabel('Velocity')
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('visual_servoing_example.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'visual_servoing_example.png'")
    
    # Performance comparison
    print("\nPerformance Comparison")
    print("-" * 40)
    print(f"IBVS - Final error: {errors[-1]:.2f} pixels, Max velocity: {max(velocities):.3f}")
    print(f"PBVS - Final error: {pbvs_errors[-1]:.3f} meters, Max velocity: {max(pbvs_velocities):.3f}")
    
    print("\nExample completed successfully!")


if __name__ == "__main__":
    main()
