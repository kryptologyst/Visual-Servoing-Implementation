"""Interactive demo application for visual servoing.

This module provides a Streamlit-based interactive demo for exploring
visual servoing algorithms and their performance.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from visual_servoing import (
    CameraModel,
    ImageBasedVisualServoing,
    PositionBasedVisualServoing,
    ColorBasedDetector,
    FeatureDetector,
    VisualServoingEvaluator,
    set_random_seed,
)

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)


class VisualServoingDemo:
    """Interactive demo for visual servoing algorithms."""
    
    def __init__(self) -> None:
        """Initialize the demo."""
        self.camera: Optional[CameraModel] = None
        self.ibvs: Optional[ImageBasedVisualServoing] = None
        self.pbvs: Optional[PositionBasedVisualServoing] = None
        self.detector: Optional[ColorBasedDetector] = None
        self.evaluator: Optional[VisualServoingEvaluator] = None
        
        # Demo state
        self.target_set = False
        self.simulation_running = False
        self.simulation_data: Dict = {}
        
        # Set random seed for reproducibility
        set_random_seed(42)
    
    def setup_camera(self, fx: float, fy: float, cx: float, cy: float) -> None:
        """Setup camera model."""
        self.camera = CameraModel(fx, fy, cx, cy)
        self.camera.width = 640
        self.camera.height = 480
        
        # Initialize controllers
        self.ibvs = ImageBasedVisualServoing(self.camera, gain=0.1)
        self.pbvs = PositionBasedVisualServoing(self.camera, gain_translation=0.5, gain_rotation=0.5)
        
        # Initialize detector
        self.detector = ColorBasedDetector(
            lower_hsv=(30, 50, 50),
            upper_hsv=(90, 255, 255),
            min_area=100,
            max_area=10000
        )
        
        # Initialize evaluator
        self.evaluator = VisualServoingEvaluator()
        
        logger.info("Camera and controllers initialized")
    
    def run_simulation(
        self,
        algorithm: str,
        duration: float = 10.0,
        target_position: Tuple[float, float] = (320, 240),
        initial_position: Tuple[float, float] = (100, 100),
    ) -> Dict:
        """Run visual servoing simulation."""
        if not self.camera or not self.ibvs or not self.pbvs:
            raise ValueError("Camera and controllers not initialized")
        
        # Initialize simulation data
        self.simulation_data = {
            'time': [],
            'position_error': [],
            'feature_error': [],
            'velocity_command': [],
            'current_position': [],
            'target_position': target_position,
        }
        
        # Set target
        if algorithm == "IBVS":
            target_features = np.array([target_position])
            self.ibvs.set_target(target_features, depth=1.0)
        elif algorithm == "PBVS":
            # Create target pose (simplified)
            target_pose = np.eye(4)
            target_pose[:3, 3] = [target_position[0] / 100, target_position[1] / 100, 1.0]
            self.pbvs.set_target_pose(target_pose)
        
        # Initialize evaluator
        self.evaluator.start_evaluation()
        
        # Simulation loop
        dt = 0.1  # 10 Hz
        current_pos = np.array(initial_position, dtype=float)
        target_pos = np.array(target_position, dtype=float)
        
        start_time = time.time()
        while time.time() - start_time < duration:
            current_time = time.time() - start_time
            
            # Compute errors
            position_error = current_pos - target_pos
            feature_error = position_error  # Simplified
            
            # Compute velocity command
            if algorithm == "IBVS":
                self.ibvs.update_features(np.array([current_pos]))
                velocity, converged = self.ibvs.compute_velocity_command()
            else:  # PBVS
                # Create current pose
                current_pose = np.eye(4)
                current_pose[:3, 3] = [current_pos[0] / 100, current_pos[1] / 100, 1.0]
                self.pbvs.update_current_pose(current_pose)
                velocity, converged = self.pbvs.compute_velocity_command()
            
            # Update position (simplified dynamics)
            current_pos += velocity[:2] * dt * 100  # Scale for visualization
            
            # Store data
            self.simulation_data['time'].append(current_time)
            self.simulation_data['position_error'].append(np.linalg.norm(position_error))
            self.simulation_data['feature_error'].append(np.linalg.norm(feature_error))
            self.simulation_data['velocity_command'].append(np.linalg.norm(velocity))
            self.simulation_data['current_position'].append(current_pos.copy())
            
            # Update evaluator
            self.evaluator.update(
                position_error=np.array([position_error[0], position_error[1], 0]),
                orientation_error=np.zeros(3),
                feature_error=feature_error,
                velocity_command=velocity
            )
            
            # Check convergence
            if converged:
                logger.info(f"Converged at {current_time:.2f}s")
                break
            
            time.sleep(dt)
        
        # Compute final metrics
        metrics = self.evaluator.compute_metrics()
        
        logger.info(f"Simulation completed: {algorithm}")
        return {
            'simulation_data': self.simulation_data,
            'metrics': metrics,
            'converged': converged
        }


def main() -> None:
    """Main demo application."""
    st.set_page_config(
        page_title="Visual Servoing Demo",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("Visual Servoing Demo")
    st.markdown("Interactive demonstration of Image-Based and Position-Based Visual Servoing")
    
    # Initialize demo
    if 'demo' not in st.session_state:
        st.session_state.demo = VisualServoingDemo()
    
    demo = st.session_state.demo
    
    # Sidebar controls
    st.sidebar.header("Configuration")
    
    # Camera parameters
    st.sidebar.subheader("Camera Parameters")
    fx = st.sidebar.slider("Focal Length X", 100, 1000, 500)
    fy = st.sidebar.slider("Focal Length Y", 100, 1000, 500)
    cx = st.sidebar.slider("Principal Point X", 100, 500, 320)
    cy = st.sidebar.slider("Principal Point Y", 100, 400, 240)
    
    # Algorithm selection
    st.sidebar.subheader("Algorithm")
    algorithm = st.sidebar.selectbox(
        "Visual Servoing Algorithm",
        ["IBVS", "PBVS"],
        help="IBVS: Image-Based Visual Servoing\nPBVS: Position-Based Visual Servoing"
    )
    
    # Simulation parameters
    st.sidebar.subheader("Simulation Parameters")
    duration = st.sidebar.slider("Duration (s)", 1.0, 30.0, 10.0)
    target_x = st.sidebar.slider("Target X", 50, 600, 320)
    target_y = st.sidebar.slider("Target Y", 50, 400, 240)
    initial_x = st.sidebar.slider("Initial X", 50, 600, 100)
    initial_y = st.sidebar.slider("Initial Y", 50, 400, 100)
    
    # Initialize camera
    demo.setup_camera(fx, fy, cx, cy)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Simulation Control")
        
        if st.button("Run Simulation", type="primary"):
            with st.spinner("Running simulation..."):
                result = demo.run_simulation(
                    algorithm=algorithm,
                    duration=duration,
                    target_position=(target_x, target_y),
                    initial_position=(initial_x, initial_y)
                )
                
                st.session_state.simulation_result = result
        
        if 'simulation_result' in st.session_state:
            result = st.session_state.simulation_result
            
            # Display metrics
            st.subheader("Performance Metrics")
            metrics = result['metrics']
            
            col_metrics1, col_metrics2 = st.columns(2)
            
            with col_metrics1:
                st.metric("Feature Error RMSE", f"{metrics.feature_error_rmse:.3f} pixels")
                st.metric("Convergence Time", f"{metrics.convergence_time:.3f} s")
                st.metric("Success Rate", f"{metrics.success_rate:.1%}")
            
            with col_metrics2:
                st.metric("Control Effort", f"{metrics.control_effort:.3f}")
                st.metric("Max Velocity", f"{metrics.max_velocity:.3f}")
                st.metric("Overshoot", f"{metrics.overshoot_percentage:.1f}%")
    
    with col2:
        st.subheader("Visualization")
        
        if 'simulation_result' in st.session_state:
            result = st.session_state.simulation_result
            sim_data = result['simulation_data']
            
            # Create trajectory plot
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=("Trajectory", "Position Error", "Feature Error", "Velocity Command"),
                specs=[[{"type": "scatter"}, {"type": "scatter"}],
                       [{"type": "scatter"}, {"type": "scatter"}]]
            )
            
            # Trajectory
            current_positions = np.array(sim_data['current_position'])
            fig.add_trace(
                go.Scatter(
                    x=current_positions[:, 0],
                    y=current_positions[:, 1],
                    mode='lines+markers',
                    name='Trajectory',
                    line=dict(color='blue')
                ),
                row=1, col=1
            )
            
            # Target point
            fig.add_trace(
                go.Scatter(
                    x=[sim_data['target_position'][0]],
                    y=[sim_data['target_position'][1]],
                    mode='markers',
                    name='Target',
                    marker=dict(color='red', size=10)
                ),
                row=1, col=1
            )
            
            # Position error
            fig.add_trace(
                go.Scatter(
                    x=sim_data['time'],
                    y=sim_data['position_error'],
                    mode='lines',
                    name='Position Error',
                    line=dict(color='green')
                ),
                row=1, col=2
            )
            
            # Feature error
            fig.add_trace(
                go.Scatter(
                    x=sim_data['time'],
                    y=sim_data['feature_error'],
                    mode='lines',
                    name='Feature Error',
                    line=dict(color='orange')
                ),
                row=2, col=1
            )
            
            # Velocity command
            fig.add_trace(
                go.Scatter(
                    x=sim_data['time'],
                    y=sim_data['velocity_command'],
                    mode='lines',
                    name='Velocity Command',
                    line=dict(color='purple')
                ),
                row=2, col=2
            )
            
            fig.update_layout(height=600, showlegend=False)
            fig.update_xaxes(title_text="X (pixels)", row=1, col=1)
            fig.update_yaxes(title_text="Y (pixels)", row=1, col=1)
            fig.update_xaxes(title_text="Time (s)", row=1, col=2)
            fig.update_yaxes(title_text="Error (pixels)", row=1, col=2)
            fig.update_xaxes(title_text="Time (s)", row=2, col=1)
            fig.update_yaxes(title_text="Error (pixels)", row=2, col=1)
            fig.update_xaxes(title_text="Time (s)", row=2, col=2)
            fig.update_yaxes(title_text="Velocity", row=2, col=2)
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Algorithm comparison
    st.subheader("Algorithm Comparison")
    
    if st.button("Run Comparison"):
        with st.spinner("Running algorithm comparison..."):
            # Run both algorithms
            ibvs_result = demo.run_simulation(
                algorithm="IBVS",
                duration=duration,
                target_position=(target_x, target_y),
                initial_position=(initial_x, initial_y)
            )
            
            pbvs_result = demo.run_simulation(
                algorithm="PBVS",
                duration=duration,
                target_position=(target_x, target_y),
                initial_position=(initial_x, initial_y)
            )
            
            # Create comparison plot
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Feature Error Comparison", "Velocity Command Comparison")
            )
            
            # Feature error comparison
            fig.add_trace(
                go.Scatter(
                    x=ibvs_result['simulation_data']['time'],
                    y=ibvs_result['simulation_data']['feature_error'],
                    mode='lines',
                    name='IBVS',
                    line=dict(color='blue')
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=pbvs_result['simulation_data']['time'],
                    y=pbvs_result['simulation_data']['feature_error'],
                    mode='lines',
                    name='PBVS',
                    line=dict(color='red')
                ),
                row=1, col=1
            )
            
            # Velocity command comparison
            fig.add_trace(
                go.Scatter(
                    x=ibvs_result['simulation_data']['time'],
                    y=ibvs_result['simulation_data']['velocity_command'],
                    mode='lines',
                    name='IBVS',
                    line=dict(color='blue'),
                    showlegend=False
                ),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(
                    x=pbvs_result['simulation_data']['time'],
                    y=pbvs_result['simulation_data']['velocity_command'],
                    mode='lines',
                    name='PBVS',
                    line=dict(color='red'),
                    showlegend=False
                ),
                row=1, col=2
            )
            
            fig.update_layout(height=400)
            fig.update_xaxes(title_text="Time (s)", row=1, col=1)
            fig.update_yaxes(title_text="Feature Error (pixels)", row=1, col=1)
            fig.update_xaxes(title_text="Time (s)", row=1, col=2)
            fig.update_yaxes(title_text="Velocity Command", row=1, col=2)
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display comparison metrics
            col_ibvs, col_pbvs = st.columns(2)
            
            with col_ibvs:
                st.subheader("IBVS Metrics")
                ibvs_metrics = ibvs_result['metrics']
                st.metric("Feature Error RMSE", f"{ibvs_metrics.feature_error_rmse:.3f}")
                st.metric("Convergence Time", f"{ibvs_metrics.convergence_time:.3f} s")
                st.metric("Control Effort", f"{ibvs_metrics.control_effort:.3f}")
            
            with col_pbvs:
                st.subheader("PBVS Metrics")
                pbvs_metrics = pbvs_result['metrics']
                st.metric("Feature Error RMSE", f"{pbvs_metrics.feature_error_rmse:.3f}")
                st.metric("Convergence Time", f"{pbvs_metrics.convergence_time:.3f} s")
                st.metric("Control Effort", f"{pbvs_metrics.control_effort:.3f}")
    
    # Documentation
    st.subheader("Documentation")
    
    with st.expander("Visual Servoing Theory"):
        st.markdown("""
        **Image-Based Visual Servoing (IBVS):**
        - Uses image features directly in the control loop
        - Computes interaction matrix relating camera velocity to feature velocity
        - Advantages: Robust to calibration errors, direct image control
        - Disadvantages: Local minima, complex interaction matrix
        
        **Position-Based Visual Servoing (PBVS):**
        - Estimates 3D pose from image features
        - Uses pose error in Cartesian space for control
        - Advantages: Straightforward control, global convergence
        - Disadvantages: Sensitive to calibration errors, requires 3D reconstruction
        """)
    
    with st.expander("Parameters Explanation"):
        st.markdown("""
        **Camera Parameters:**
        - Focal Length (fx, fy): Camera focal length in pixels
        - Principal Point (cx, cy): Image center coordinates
        
        **Control Parameters:**
        - Gain: Control gain (lambda) for velocity commands
        - Max Velocity: Maximum allowed velocity
        - Tolerance: Convergence threshold
        
        **Simulation Parameters:**
        - Duration: Simulation time in seconds
        - Target Position: Desired end position
        - Initial Position: Starting position
        """)


if __name__ == "__main__":
    main()
