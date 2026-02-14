#!/usr/bin/env python3
"""ROS 2 launch file for visual servoing simulation."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description for visual servoing simulation."""
    
    # Declare launch arguments
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation time'
    )
    
    use_gazebo_arg = DeclareLaunchArgument(
        'use_gazebo',
        default_value='true',
        description='Launch Gazebo simulation'
    )
    
    robot_name_arg = DeclareLaunchArgument(
        'robot_name',
        default_value='6dof_arm',
        description='Robot name'
    )
    
    # Robot state publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': open(
                PathJoinSubstitution([
                    FindPackageShare('visual_servoing'),
                    'robots/urdf/6dof_arm.urdf'
                ])
            ).read(),
            'use_sim_time': LaunchConfiguration('use_sim_time')
        }]
    )
    
    # Joint state publisher
    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time')
        }]
    )
    
    # Visual servoing node
    visual_servoing_node = Node(
        package='visual_servoing',
        executable='visual_servoing_node',
        name='visual_servoing_node',
        output='screen',
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'algorithm': 'ibvs',  # ibvs or pbvs
            'gain': 0.1,
            'max_velocity': 0.5,
            'convergence_threshold': 5.0
        }]
    )
    
    # RViz2
    rviz_config_file = PathJoinSubstitution([
        FindPackageShare('visual_servoing'),
        'config/visual_servoing.rviz'
    ])
    
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time')
        }]
    )
    
    # Gazebo launch
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('gazebo_ros'),
                'launch/gazebo.launch.py'
            ])
        ]),
        condition=IfCondition(LaunchConfiguration('use_gazebo')),
        launch_arguments={
            'world': PathJoinSubstitution([
                FindPackageShare('visual_servoing'),
                'worlds/visual_servoing.world'
            ])
        }.items()
    )
    
    # Spawn robot in Gazebo
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_robot',
        output='screen',
        arguments=[
            '-entity', LaunchConfiguration('robot_name'),
            '-file', PathJoinSubstitution([
                FindPackageShare('visual_servoing'),
                'robots/urdf/6dof_arm.urdf'
            ]),
            '-x', '0',
            '-y', '0',
            '-z', '0.1'
        ],
        condition=IfCondition(LaunchConfiguration('use_gazebo'))
    )
    
    return LaunchDescription([
        use_sim_time_arg,
        use_gazebo_arg,
        robot_name_arg,
        robot_state_publisher,
        joint_state_publisher,
        visual_servoing_node,
        rviz_node,
        gazebo_launch,
        spawn_robot,
    ])
