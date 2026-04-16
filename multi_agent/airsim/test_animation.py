"""
Test script to verify animation functionality
Creates a simple animation with synthetic data
"""

import numpy as np
import sys
import os

# Add the scripts directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'scripts'))

from create_animation import create_trajectory_animation


def test_simple_animation():
    """Test animation with simple straight-line trajectories"""
    print("=" * 60)
    print("Testing Animation Feature")
    print("=" * 60)
    
    # Create simple trajectories for 3 drones
    num_steps = 80
    
    trajectories = {}
    start_positions = {}
    target_positions = {}
    
    # Drone 0: Straight path, left side
    start_positions['drone0'] = np.array([0.0, -15.0, -30.0])
    target_positions['drone0'] = np.array([100.0, -12.0, -30.0])
    
    # Drone 1: Straight path, center
    start_positions['drone1'] = np.array([0.0, 0.0, -30.0])
    target_positions['drone1'] = np.array([100.0, 2.0, -30.0])
    
    # Drone 2: Straight path, right side
    start_positions['drone2'] = np.array([0.0, 15.0, -30.0])
    target_positions['drone2'] = np.array([100.0, 13.0, -30.0])
    
    # Generate trajectories with slight variations
    for drone_name in ['drone0', 'drone1', 'drone2']:
        start = start_positions[drone_name]
        target = target_positions[drone_name]
        
        trajectory = []
        for i in range(num_steps):
            t = i / (num_steps - 1)
            
            # Linear interpolation with small random noise
            pos = start + t * (target - start)
            
            # Add small random variations to make it realistic
            noise = np.random.randn(3) * 0.5
            pos = pos + noise
            
            trajectory.append(pos)
        
        trajectories[drone_name] = trajectory
    
    print("\nTrajectory data created:")
    print(f"  - Number of drones: {len(trajectories)}")
    print(f"  - Steps per trajectory: {num_steps}")
    print(f"  - Duration at 20 FPS: {num_steps / 20:.1f} seconds")
    
    # Create animation
    print("\nGenerating animation...")
    create_trajectory_animation(
        trajectories=trajectories,
        start_positions=start_positions,
        target_positions=target_positions,
        episode_num=1,
        output_dir="test_animations",
        fps=20
    )
    
    print("\n" + "=" * 60)
    print("✓ Test completed successfully!")
    print("=" * 60)
    print("\nCheck the 'test_animations' folder for output:")
    print("  - trajectory_animation_episode_0001.gif")
    print("\nYou can view the GIF in any web browser or image viewer.")


def test_complex_animation():
    """Test animation with more complex curved trajectories"""
    print("=" * 60)
    print("Testing Complex Animation with Curved Paths")
    print("=" * 60)
    
    num_steps = 120
    
    trajectories = {}
    start_positions = {}
    target_positions = {}
    
    # Drone 0: Sinusoidal path
    start_positions['drone0'] = np.array([0.0, -18.0, -30.0])
    target_positions['drone0'] = np.array([100.0, -15.0, -30.0])
    
    trajectory0 = []
    for i in range(num_steps):
        t = i / (num_steps - 1)
        x = t * 100
        y = -18 + 3 * np.sin(t * 4 * np.pi) + t * 3
        z = -30 + 2 * np.sin(t * 2 * np.pi)
        trajectory0.append(np.array([x, y, z]))
    trajectories['drone0'] = trajectory0
    
    # Drone 1: Spiral path
    start_positions['drone1'] = np.array([0.0, 0.0, -30.0])
    target_positions['drone1'] = np.array([100.0, 0.0, -30.0])
    
    trajectory1 = []
    for i in range(num_steps):
        t = i / (num_steps - 1)
        x = t * 100
        radius = 5 * (1 - t)  # Decreasing radius
        y = radius * np.cos(t * 6 * np.pi)
        z = -30 + radius * np.sin(t * 6 * np.pi)
        trajectory1.append(np.array([x, y, z]))
    trajectories['drone1'] = trajectory1
    
    # Drone 2: Wave path
    start_positions['drone2'] = np.array([0.0, 18.0, -30.0])
    target_positions['drone2'] = np.array([100.0, 15.0, -30.0])
    
    trajectory2 = []
    for i in range(num_steps):
        t = i / (num_steps - 1)
        x = t * 100
        y = 18 - 3 * np.cos(t * 3 * np.pi) - t * 3
        z = -30 + 3 * np.cos(t * 4 * np.pi)
        trajectory2.append(np.array([x, y, z]))
    trajectories['drone2'] = trajectory2
    
    print("\nComplex trajectory data created:")
    print(f"  - Number of drones: {len(trajectories)}")
    print(f"  - Steps per trajectory: {num_steps}")
    print(f"  - Duration at 20 FPS: {num_steps / 20:.1f} seconds")
    print(f"  - Path types: Sinusoidal, Spiral, Wave")
    
    # Create animation
    print("\nGenerating complex animation...")
    create_trajectory_animation(
        trajectories=trajectories,
        start_positions=start_positions,
        target_positions=target_positions,
        episode_num=2,
        output_dir="test_animations",
        fps=20
    )
    
    print("\n" + "=" * 60)
    print("✓ Complex test completed successfully!")
    print("=" * 60)
    print("\nCheck the 'test_animations' folder for output:")
    print("  - trajectory_animation_episode_0002.gif")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test animation functionality')
    parser.add_argument('--simple', action='store_true', help='Run simple animation test')
    parser.add_argument('--complex', action='store_true', help='Run complex animation test')
    parser.add_argument('--all', action='store_true', help='Run all tests')
    
    args = parser.parse_args()
    
    if args.all or (not args.simple and not args.complex):
        # Run all tests by default
        test_simple_animation()
        print("\n")
        test_complex_animation()
    else:
        if args.simple:
            test_simple_animation()
        if args.complex:
            test_complex_animation()
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
