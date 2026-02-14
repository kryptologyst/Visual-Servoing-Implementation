#!/usr/bin/env python3
"""Benchmark script for visual servoing algorithms."""

import numpy as np
import matplotlib.pyplot as plt
from visual_servoing import (
    CameraModel,
    ImageBasedVisualServoing,
    PositionBasedVisualServoing,
    VisualServoingEvaluator,
    BenchmarkSuite,
    set_random_seed,
)


def run_ibvs_benchmark(test_case: dict) -> dict:
    """Run IBVS benchmark for a test case."""
    # Set random seed for reproducibility
    set_random_seed(test_case.get('seed', 42))
    
    # Create camera and controller
    camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
    ibvs = ImageBasedVisualServoing(camera, gain=test_case.get('gain', 0.1))
    
    # Create evaluator
    evaluator = VisualServoingEvaluator()
    evaluator.start_evaluation()
    
    # Define target features
    target_features = np.array([
        [100, 100],
        [200, 100],
        [200, 200],
        [100, 200]
    ])
    ibvs.set_target(target_features, depth=1.0)
    
    # Simulate control loop
    current_features = target_features + np.random.normal(0, 20, target_features.shape)
    max_iterations = test_case.get('max_iterations', 100)
    
    for iteration in range(max_iterations):
        # Update controller
        ibvs.update_features(current_features)
        velocity, converged = ibvs.compute_velocity_command()
        
        # Compute errors
        position_error = np.zeros(3)  # Simplified
        orientation_error = np.zeros(3)  # Simplified
        feature_error = (current_features - target_features).flatten()
        
        # Update evaluator
        evaluator.update(position_error, orientation_error, feature_error, velocity)
        
        # Update features (simplified dynamics)
        feature_velocity = velocity[:2]  # Use only x, y components
        current_features += feature_velocity.reshape(-1, 1) * 0.1  # dt = 0.1s
        
        # Add noise
        current_features += np.random.normal(0, 0.5, current_features.shape)
        
        if converged:
            break
    
    return evaluator.compute_metrics()


def run_pbvs_benchmark(test_case: dict) -> dict:
    """Run PBVS benchmark for a test case."""
    # Set random seed for reproducibility
    set_random_seed(test_case.get('seed', 42))
    
    # Create camera and controller
    camera = CameraModel(fx=500, fy=500, cx=320, cy=240)
    pbvs = PositionBasedVisualServoing(camera, gain_translation=test_case.get('gain', 0.5))
    
    # Create evaluator
    evaluator = VisualServoingEvaluator()
    evaluator.start_evaluation()
    
    # Define target pose
    target_pose = np.eye(4)
    target_pose[:3, 3] = [0.5, 0.2, 0.3]
    pbvs.set_target_pose(target_pose)
    
    # Simulate control loop
    current_pose = np.eye(4)
    current_pose[:3, 3] = [0.3, 0.1, 0.2] + np.random.normal(0, 0.1, 3)
    max_iterations = test_case.get('max_iterations', 100)
    
    for iteration in range(max_iterations):
        # Update controller
        pbvs.update_current_pose(current_pose)
        velocity, converged = pbvs.compute_velocity_command()
        
        # Compute errors
        translation_error, rotation_error = pbvs.compute_pose_error()
        position_error = translation_error
        orientation_error = rotation_error
        feature_error = np.concatenate([translation_error, rotation_error])
        
        # Update evaluator
        evaluator.update(position_error, orientation_error, feature_error, velocity)
        
        # Update pose (simplified dynamics)
        current_pose[:3, 3] += velocity[:3] * 0.1  # dt = 0.1s
        
        # Add noise
        current_pose[:3, 3] += np.random.normal(0, 0.01, 3)
        
        if converged:
            break
    
    return evaluator.compute_metrics()


def main():
    """Run comprehensive benchmark."""
    print("Visual Servoing Benchmark")
    print("=" * 50)
    
    # Create benchmark suite
    evaluator = VisualServoingEvaluator()
    benchmark = BenchmarkSuite(evaluator)
    
    # Define test cases
    test_cases = [
        {'gain': 0.05, 'max_iterations': 100, 'seed': 42},
        {'gain': 0.1, 'max_iterations': 100, 'seed': 42},
        {'gain': 0.2, 'max_iterations': 100, 'seed': 42},
        {'gain': 0.5, 'max_iterations': 100, 'seed': 42},
    ]
    
    # Run IBVS benchmarks
    print("Running IBVS benchmarks...")
    ibvs_results = benchmark.run_benchmark(
        "IBVS",
        run_ibvs_benchmark,
        test_cases,
        num_runs=5
    )
    
    # Run PBVS benchmarks
    print("Running PBVS benchmarks...")
    pbvs_results = benchmark.run_benchmark(
        "PBVS",
        run_pbvs_benchmark,
        test_cases,
        num_runs=5
    )
    
    # Generate report
    report = benchmark.generate_report()
    print("\n" + report)
    
    # Save results
    with open('benchmark_results.txt', 'w') as f:
        f.write(report)
    
    print("Benchmark results saved to 'benchmark_results.txt'")
    
    # Create visualization
    create_benchmark_plots(ibvs_results, pbvs_results)


def create_benchmark_plots(ibvs_results: dict, pbvs_results: dict) -> None:
    """Create benchmark visualization plots."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Extract data
    gains = [0.05, 0.1, 0.2, 0.5]
    
    # Feature error RMSE
    ibvs_errors = [ibvs_results['feature_error_rmse']['mean'] for _ in gains]
    pbvs_errors = [pbvs_results['feature_error_rmse']['mean'] for _ in gains]
    
    ax1.plot(gains, ibvs_errors, 'b-o', label='IBVS')
    ax1.plot(gains, pbvs_errors, 'r-s', label='PBVS')
    ax1.set_xlabel('Gain')
    ax1.set_ylabel('Feature Error RMSE')
    ax1.set_title('Feature Error vs Gain')
    ax1.legend()
    ax1.grid(True)
    
    # Convergence time
    ibvs_times = [ibvs_results['convergence_time']['mean'] for _ in gains]
    pbvs_times = [pbvs_results['convergence_time']['mean'] for _ in gains]
    
    ax2.plot(gains, ibvs_times, 'b-o', label='IBVS')
    ax2.plot(gains, pbvs_times, 'r-s', label='PBVS')
    ax2.set_xlabel('Gain')
    ax2.set_ylabel('Convergence Time (s)')
    ax2.set_title('Convergence Time vs Gain')
    ax2.legend()
    ax2.grid(True)
    
    # Control effort
    ibvs_effort = [ibvs_results['control_effort']['mean'] for _ in gains]
    pbvs_effort = [pbvs_results['control_effort']['mean'] for _ in gains]
    
    ax3.plot(gains, ibvs_effort, 'b-o', label='IBVS')
    ax3.plot(gains, pbvs_effort, 'r-s', label='PBVS')
    ax3.set_xlabel('Gain')
    ax3.set_ylabel('Control Effort')
    ax3.set_title('Control Effort vs Gain')
    ax3.legend()
    ax3.grid(True)
    
    # Success rate
    ibvs_success = [ibvs_results['success_rate']['mean'] for _ in gains]
    pbvs_success = [pbvs_results['success_rate']['mean'] for _ in gains]
    
    ax4.plot(gains, ibvs_success, 'b-o', label='IBVS')
    ax4.plot(gains, pbvs_success, 'r-s', label='PBVS')
    ax4.set_xlabel('Gain')
    ax4.set_ylabel('Success Rate')
    ax4.set_title('Success Rate vs Gain')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('benchmark_results.png', dpi=150, bbox_inches='tight')
    print("Benchmark plots saved as 'benchmark_results.png'")


if __name__ == "__main__":
    main()
