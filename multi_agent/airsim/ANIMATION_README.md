# Trajectory Animation Feature

## Overview

This project now includes animated 3D trajectory visualizations that show drone movements over time. The animations provide a dynamic view of how drones navigate from start to target positions while avoiding collisions.

## Features

### 1. Automatic Animation Generation

During training and evaluation, animations are automatically generated at the end of each episode:

- **Static Visualization**: 4-panel view (3D, Top, Side, Front)
- **Animated Visualization**: Time-based 3D animation with rotating camera

### 2. Animation Details

The animated visualizations include:

- **Drone trajectories** evolving over time
- **Current positions** marked with large colored circles
- **Fading trails** showing recent movement (last 15 positions)
- **Start positions** (circles) and **target positions** (stars)
- **Planned paths** (dashed lines)
- **Timestamp display** showing current step and elapsed time
- **Real-time statistics**:
  - Total distance traveled
  - Minimum separation between drones
  - Number of drones at target
- **Rotating camera** for better 3D perception

### 3. Output Files

Animations are saved in the configured output directory:

**Training**: `output_imgs/trajectory_animation_episode_XXXX.gif`
**Evaluation**: `evaluation_imgs/trajectory_animation_episode_XXXX.gif`

## Usage

### During Training

Animations are automatically generated when you run training:

```bash
python train.py
```

After each episode completes, you'll see:
```
Trajectory visualization saved: output_imgs/trajectory_episode_0001.png
✓ Trajectory animation saved: output_imgs/trajectory_animation_episode_0001.gif
```

### During Evaluation

Run evaluation to generate animations for test episodes:

```bash
python evaluate.py
```

The script will evaluate 10 episodes and generate animations in `evaluation_imgs/`.

### Standalone Animation Creation

Use the standalone script to create demo animations:

```bash
# Create demo animation with synthetic data
python create_animation.py --demo
```

This generates a demonstration animation in `demo_animations/` folder.

## Requirements

The animation feature requires:

```bash
pip install matplotlib pillow
```

These are already included in the `environment.yml` file.

## Configuration

### Adjust Animation Speed

In `airsim_env.py`, modify the `save_trajectory_animation()` method:

```python
# Change FPS (frames per second)
writer = PillowWriter(fps=20)  # Default: 20 FPS

# Change frame interval
anim = FuncAnimation(fig, update, frames=max_len, interval=50)  # 50ms per frame
```

### Adjust Animation Quality

```python
# Change DPI (dots per inch) for higher quality
anim.save(gif_filename, writer=writer, dpi=100)  # Default: 100 DPI
# Higher DPI = better quality but larger file size
```

### Disable Animation

If you want to disable animation generation (to save time/disk space):

In `airsim_env.py`, comment out the animation call in the `reset()` method:

```python
def reset(self, ...):
    if self.episode_count > 0 and any(len(traj) > 0 for traj in self.trajectories.values()):
        self.save_trajectory_visualization()
        # self.save_trajectory_animation()  # Comment this line
```

## Customization

### Change Colors

Modify the color palette in `save_trajectory_animation()`:

```python
colors = ['blue', 'red', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
```

### Change Camera Rotation

Adjust the view rotation speed:

```python
# In the update() function
ax.view_init(elev=20 + 5 * np.sin(frame * 0.02), azim=30 + frame * 0.3)
#                                         ^^^^                    ^^^
#                                    Elevation speed         Azimuth speed
```

### Change Trail Length

Modify how many recent positions are shown in the trail:

```python
# Show last 15 positions (default)
trail_start = max(0, end_idx - 15)

# Show last 30 positions (longer trail)
trail_start = max(0, end_idx - 30)
```

## Troubleshooting

### "Missing dependency" Error

If you see:
```
Warning: Could not create animation. Missing dependency: No module named 'PIL'
```

Install Pillow:
```bash
pip install Pillow
```

### Animation Too Large

If GIF files are too large:

1. Reduce DPI: `dpi=75` instead of `dpi=100`
2. Reduce FPS: `fps=15` instead of `fps=20`
3. Reduce figure size: `figsize=(12, 9)` instead of `figsize=(16, 12)`

### Animation Too Slow to Generate

If animation generation takes too long:

1. Reduce frame count by sampling: Only animate every Nth frame
2. Disable rotation: Set constant `azim` and `elev` values
3. Disable for training, enable only for evaluation

## Examples

### Expected Output

After running evaluation, you should see files like:

```
evaluation_imgs/
├── trajectory_episode_0001.png          # Static 4-panel view
├── trajectory_animation_episode_0001.gif # Animated 3D view
├── trajectory_episode_0002.png
├── trajectory_animation_episode_0002.gif
...
```

### File Sizes

Typical file sizes:
- Static PNG: ~200-500 KB
- Animated GIF: ~2-5 MB (depends on episode length and settings)

### Animation Duration

- Episode with 100 steps at 20 FPS = 5 seconds
- Episode with 500 steps at 20 FPS = 25 seconds
- Episode with 1000 steps at 20 FPS = 50 seconds

## Performance Impact

- **Training**: Minimal impact (animations generated only at episode end)
- **Evaluation**: ~5-10 seconds per animation
- **Disk Space**: ~3-5 MB per episode animation

## Advanced Usage

### Batch Animation Creation

Create animations for multiple episodes:

```python
from create_animation import create_trajectory_animation

# Load your trajectory data
for episode_num, (trajectories, starts, targets) in enumerate(episode_data):
    create_trajectory_animation(
        trajectories=trajectories,
        start_positions=starts,
        target_positions=targets,
        episode_num=episode_num,
        output_dir="batch_animations",
        fps=20
    )
```

### Custom Animation Function

Create your own animation with custom features:

```python
from create_animation import create_trajectory_animation

# Your custom trajectory data
my_trajectories = {
    'drone0': [[0, 0, -30], [1, 0, -30], ...],
    'drone1': [[0, 5, -30], [1, 5, -30], ...],
}

my_starts = {
    'drone0': np.array([0, 0, -30]),
    'drone1': np.array([0, 5, -30]),
}

my_targets = {
    'drone0': np.array([100, 0, -30]),
    'drone1': np.array([100, 5, -30]),
}

create_trajectory_animation(
    trajectories=my_trajectories,
    start_positions=my_starts,
    target_positions=my_targets,
    episode_num=1,
    output_dir="custom_animations",
    fps=30  # Higher FPS for smoother animation
)
```

## Tips

1. **View animations**: Use any GIF viewer or web browser to view the animations
2. **Share results**: Animations are great for presentations and reports
3. **Debug trajectories**: Use animations to identify navigation issues
4. **Compare policies**: Generate animations for different trained models
5. **Monitor training**: Check animations periodically to see learning progress

## Future Enhancements

Possible improvements:
- MP4 video export (requires ffmpeg)
- Interactive 3D plots (requires plotly)
- Side-by-side comparison animations
- Collision event highlighting
- Velocity vector visualization
- Real-time animation during training
