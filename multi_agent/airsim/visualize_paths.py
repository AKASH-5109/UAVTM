"""
Visualize the planned paths for each drone
"""
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def visualize_drone_paths(start_positions, target_positions):
    """
    Visualize the planned straight-line paths for each drone
    
    Args:
        start_positions: dict of {drone_name: np.array([x, y, z])}
        target_positions: dict of {drone_name: np.array([x, y, z])}
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'cyan']
    
    for idx, (drone_name, start) in enumerate(start_positions.items()):
        target = target_positions[drone_name]
        color = colors[idx % len(colors)]
        
        # Plot start position
        ax.scatter(start[0], start[1], start[2], 
                  c=color, marker='o', s=100, label=f'{drone_name} start')
        
        # Plot target position
        ax.scatter(target[0], target[1], target[2], 
                  c=color, marker='*', s=200, label=f'{drone_name} target')
        
        # Plot planned path (straight line)
        ax.plot([start[0], target[0]], 
               [start[1], target[1]], 
               [start[2], target[2]], 
               c=color, linestyle='--', linewidth=2, alpha=0.6)
    
    ax.set_xlabel('X (Forward)')
    ax.set_ylabel('Y (Lateral)')
    ax.set_zlabel('Z (Vertical)')
    ax.set_title('Drone Planned Paths with Collision Avoidance')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('drone_paths_plan.png', dpi=150)
    print("Path visualization saved to 'drone_paths_plan.png'")
    plt.show()

if __name__ == "__main__":
    # Example usage
    start_positions = {
        'drone0': np.array([0, -10, -5]),
        'drone1': np.array([0, 10, -5])
    }
    
    target_positions = {
        'drone0': np.array([100, 10, -5]),
        'drone1': np.array([100, -10, -5])
    }
    
    visualize_drone_paths(start_positions, target_positions)
