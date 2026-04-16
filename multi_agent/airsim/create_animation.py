"""
Standalone script to create animated 3D trajectory visualizations
Can be used to generate animations from saved trajectory data
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter
import os
import argparse


def create_trajectory_animation(trajectories, start_positions, target_positions, 
                                episode_num, output_dir="animations", fps=20):
    """
    Create animated 3D visualization of drone trajectories
    
    Args:
        trajectories: Dict of {drone_name: list of [x, y, z] positions}
        start_positions: Dict of {drone_name: [x, y, z] start position}
        target_positions: Dict of {drone_name: [x, y, z] target position}
        episode_num: Episode number for filename
        output_dir: Directory to save animation
        fps: Frames per second for animation
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if we have trajectory data
    if not any(len(traj) > 0 for traj in trajectories.values()):
        print("No trajectory data to animate")
        return
    
    # Find the maximum trajectory length
    max_len = max(len(traj) for traj in trajectories.values() if len(traj) > 0)
    
    if max_len < 2:
        print("Insufficient trajectory data for animation")
        return
    
    # Create figure with 3D plot
    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
    
    # Initialize plot elements
    lines = {}
    points = {}
    trails = {}
    distance_texts = {}
    
    # Add timestamp text
    time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, fontsize=14, 
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Add statistics text
    stats_text = ax.text2D(0.05, 0.85, '', transform=ax.transAxes, fontsize=10,
                           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    # Plot start and target positions
    for idx, (drone_name, trajectory) in enumerate(trajectories.items()):
        if len(trajectory) == 0:
            continue
        
        color = colors[idx % len(colors)]
        start = start_positions[drone_name]
        target = target_positions[drone_name]
        
        # Start position (circle)
        ax.scatter(start[0], start[1], start[2], c=color, marker='o', 
                  s=150, label=f'{drone_name}', edgecolors='black', linewidths=2, alpha=0.8)
        
        # Target position (star)
        ax.scatter(target[0], target[1], target[2], c=color, marker='*', 
                  s=300, edgecolors='black', linewidths=2, alpha=0.9)
        
        # Planned path (dashed line)
        ax.plot([start[0], target[0]], [start[1], target[1]], [start[2], target[2]], 
               c=color, linestyle='--', linewidth=1.5, alpha=0.3)
        
        # Initialize trajectory line
        line, = ax.plot([], [], [], c=color, linewidth=2.5, alpha=0.7)
        lines[drone_name] = line
        
        # Initialize current position marker
        point, = ax.plot([], [], [], c=color, marker='o', markersize=14, 
                        markeredgecolor='black', markeredgewidth=2.5, alpha=1.0)
        points[drone_name] = point
        
        # Initialize trail (fading trajectory)
        trail, = ax.plot([], [], [], c=color, linewidth=1.5, alpha=0.4)
        trails[drone_name] = trail
    
    # Set axis labels and title
    ax.set_xlabel('X (Forward) [m]', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (Lateral) [m]', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z (Altitude) [m]', fontsize=12, fontweight='bold')
    ax.set_title(f'Drone Swarm Trajectory Animation - Episode {episode_num}', 
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    # Set axis limits based on all trajectories
    all_positions = []
    for traj in trajectories.values():
        if len(traj) > 0:
            all_positions.extend(traj)
    
    if all_positions:
        all_positions = np.array(all_positions)
        x_min, x_max = all_positions[:, 0].min(), all_positions[:, 0].max()
        y_min, y_max = all_positions[:, 1].min(), all_positions[:, 1].max()
        z_min, z_max = all_positions[:, 2].min(), all_positions[:, 2].max()
        
        # Add padding
        x_pad = max((x_max - x_min) * 0.15, 5)
        y_pad = max((y_max - y_min) * 0.15, 5)
        z_pad = max((z_max - z_min) * 0.15, 2)
        
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_zlim(z_min - z_pad, z_max + z_pad)
    
    # Animation update function
    def update(frame):
        # Update time text
        time_text.set_text(f'Timestep: {frame}/{max_len} | Time: {frame * 0.1:.1f}s')
        
        # Calculate statistics
        total_distance_traveled = 0
        min_separation = float('inf')
        drones_at_target = 0
        
        active_positions = []
        
        for drone_name, trajectory in trajectories.items():
            if len(trajectory) == 0:
                continue
            
            traj_array = np.array(trajectory)
            end_idx = min(frame + 1, len(traj_array))
            
            if end_idx > 0:
                # Update trajectory line
                lines[drone_name].set_data(traj_array[:end_idx, 0], traj_array[:end_idx, 1])
                lines[drone_name].set_3d_properties(traj_array[:end_idx, 2])
                
                # Update current position marker
                current_pos = traj_array[end_idx - 1]
                points[drone_name].set_data([current_pos[0]], [current_pos[1]])
                points[drone_name].set_3d_properties([current_pos[2]])
                
                active_positions.append(current_pos)
                
                # Update trail (last 15 positions with fading effect)
                trail_start = max(0, end_idx - 15)
                trails[drone_name].set_data(traj_array[trail_start:end_idx, 0], 
                                           traj_array[trail_start:end_idx, 1])
                trails[drone_name].set_3d_properties(traj_array[trail_start:end_idx, 2])
                
                # Calculate distance traveled
                if end_idx > 1:
                    segment_distances = np.linalg.norm(np.diff(traj_array[:end_idx], axis=0), axis=1)
                    total_distance_traveled += np.sum(segment_distances)
                
                # Check if at target
                target = target_positions[drone_name]
                dist_to_target = np.linalg.norm(current_pos - target)
                if dist_to_target < 5.0:
                    drones_at_target += 1
        
        # Calculate minimum separation between drones
        if len(active_positions) > 1:
            for i in range(len(active_positions)):
                for j in range(i + 1, len(active_positions)):
                    dist = np.linalg.norm(active_positions[i] - active_positions[j])
                    min_separation = min(min_separation, dist)
        
        # Update statistics text
        stats_str = f'Distance: {total_distance_traveled:.1f}m\n'
        if min_separation != float('inf'):
            stats_str += f'Min Sep: {min_separation:.2f}m\n'
        stats_str += f'At Target: {drones_at_target}/{len(trajectories)}'
        stats_text.set_text(stats_str)
        
        # Rotate view for better 3D perception (slower rotation)
        ax.view_init(elev=20 + 5 * np.sin(frame * 0.02), azim=30 + frame * 0.3)
        
        return list(lines.values()) + list(points.values()) + list(trails.values()) + [time_text, stats_text]
    
    # Create animation
    print(f"Creating animation with {max_len} frames at {fps} FPS...")
    anim = FuncAnimation(fig, update, frames=max_len, interval=1000/fps, blit=False, repeat=True)
    
    # Save as GIF
    gif_filename = os.path.join(output_dir, f'trajectory_animation_episode_{episode_num:04d}.gif')
    writer = PillowWriter(fps=fps)
    
    print(f"Saving animation to {gif_filename}...")
    anim.save(gif_filename, writer=writer, dpi=100)
    plt.close(fig)
    
    print(f"✓ Animation saved successfully!")
    print(f"  File: {gif_filename}")
    print(f"  Duration: {max_len / fps:.1f} seconds")
    print(f"  Size: {os.path.getsize(gif_filename) / (1024*1024):.2f} MB")


def demo_animation():
    """Create a demo animation with synthetic trajectory data"""
    
    print("Creating demo animation with synthetic data...")
    
    # Create synthetic trajectories for 3 drones
    num_steps = 100
    trajectories = {}
    start_positions = {}
    target_positions = {}
    
    # Drone 0: Straight path
    start_positions['drone0'] = np.array([0, -10, -30])
    target_positions['drone0'] = np.array([100, -10, -30])
    t = np.linspace(0, 1, num_steps)
    trajectories['drone0'] = [
        start_positions['drone0'] + t[i] * (target_positions['drone0'] - start_positions['drone0'])
        for i in range(num_steps)
    ]
    
    # Drone 1: Curved path
    start_positions['drone1'] = np.array([0, 0, -30])
    target_positions['drone1'] = np.array([100, 0, -30])
    trajectories['drone1'] = [
        np.array([t[i] * 100, 10 * np.sin(t[i] * np.pi), -30 + 3 * np.sin(t[i] * 2 * np.pi)])
        for i in range(num_steps)
    ]
    
    # Drone 2: Another path
    start_positions['drone2'] = np.array([0, 10, -30])
    target_positions['drone2'] = np.array([100, 10, -30])
    trajectories['drone2'] = [
        np.array([t[i] * 100, 10 - 5 * t[i], -30 + 2 * np.cos(t[i] * 3 * np.pi)])
        for i in range(num_steps)
    ]
    
    create_trajectory_animation(
        trajectories=trajectories,
        start_positions=start_positions,
        target_positions=target_positions,
        episode_num=9999,
        output_dir="demo_animations",
        fps=20
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create animated trajectory visualizations')
    parser.add_argument('--demo', action='store_true', help='Create demo animation with synthetic data')
    
    args = parser.parse_args()
    
    if args.demo:
        demo_animation()
    else:
        print("This script is meant to be imported and used with real trajectory data.")
        print("Run with --demo flag to see a demonstration:")
        print("  python create_animation.py --demo")
