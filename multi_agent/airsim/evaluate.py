import sys
import os
import time
import yaml

# Add modified libraries to Python path
modified_libs_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'modified_libs'))
if modified_libs_path not in sys.path:
    sys.path.insert(0, modified_libs_path)

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback
from scripts.network import NatureCNN
from stable_baselines3.common.env_checker import check_env
from pettingzoo.test import parallel_api_test

from scripts.airsim_env import AirSimDroneEnv, petting_zoo

# Load inference configs
with open('config.yml', 'r') as f:
    config = yaml.safe_load(f)

# Determine input image shape
image_shape = (84,84,1) if config["train_mode"]=="depth" else (84,84,3)

# Create evaluation output directory
os.makedirs("evaluation_imgs", exist_ok=True)

env = petting_zoo(        
        ip_address="127.0.0.1", 
        image_shape=image_shape,
        input_mode=config["train_mode"],
        num_drones=config["num_drones"]
        )

# Access the base environment and change output directory
# The environment is wrapped: ConcatVecEnv -> VecEnv -> PettingZooEnv -> AirSimDroneEnv
try:
    # Navigate through the wrapper layers
    base_env = env.venv.par_env
    base_env.output_dir = "evaluation_imgs"
    print(f"✓ Output directory set to: evaluation_imgs/")
except Exception as e:
    print(f"Warning: Could not set output directory: {e}")
    print("Trajectories will be saved to default output_imgs/ folder")

model = PPO.load("saved_policy/best_model", env=env)

obs, info = env.reset()

# Evaluate the agents
episode_reward = 0
episode_count = 0
num_episodes = 10  # Number of evaluation episodes

print("=" * 60)
print("Starting Evaluation - Running {} episodes".format(num_episodes))
print("=" * 60)

for episode in range(num_episodes):
    obs, info = env.reset()
    episode_reward = 0
    step_count = 0
    
    print(f"\n--- Episode {episode + 1}/{num_episodes} ---")
    
    for step in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Handle reward - it might be a dict or array
        if isinstance(reward, dict):
            episode_reward += sum(reward.values())
        elif hasattr(reward, '__iter__'):
            episode_reward += sum(reward)
        else:
            episode_reward += reward
            
        step_count += 1
        
        if terminated.all() or truncated.all():
            print(f"Episode {episode + 1} finished:")
            print(f"  Steps: {step_count}")
            print(f"  Total Reward: {float(episode_reward):.2f}")
            break

print("\n" + "=" * 60)
print("Evaluation Complete!")
print(f"Total episodes: {num_episodes}")
print(f"Check evaluation_imgs/ folder for trajectory visualizations")
print("=" * 60)

# Generate final animation for the last episode
try:
    print("\nGenerating final trajectory animation...")
    base_env.save_trajectory_animation()
except Exception as e:
    print(f"Could not generate animation: {e}")
