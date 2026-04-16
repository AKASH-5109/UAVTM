import sys
import os
import time
import yaml

# Add modified libraries to Python path
modified_libs_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'modified_libs'))
if modified_libs_path not in sys.path:
    sys.path.insert(0, modified_libs_path)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from scripts.network import CustomCombinedExtractor
from stable_baselines3.common.env_checker import check_env
from pettingzoo.test import parallel_api_test

from scripts.airsim_env import AirSimDroneEnv, petting_zoo

# Load inference configs
with open('config.yml', 'r') as f:
    config = yaml.safe_load(f)

# Determine input image shape
image_shape = (84,84,1) if config["train_mode"]=="depth" else (84,84,3)

# parallel_api_test(env_parallel)

env = petting_zoo(        
        ip_address="127.0.0.1", 
        image_shape=image_shape,
        input_mode=config["train_mode"],
        num_drones=config["num_drones"]
        )

#check_env(env)

policy_kwargs = dict(
    features_extractor_class=CustomCombinedExtractor
)

# New model
model = PPO(
    'MultiInputPolicy', 
    env, 
    learning_rate=0.0001, #0.0001, 0.00005, 0.00001
    batch_size=256,
    clip_range=0.2, #0.1
    verbose=1, 
    seed=42,
    device="cuda",
    tensorboard_log="./tb_logs/",
    policy_kwargs=policy_kwargs,
)

# Continual learning to save msgpackrpc error (uncomment to load existing model)
# custom_objects = { 'learning_rate': 0.0001 } #0.00005, 0.00001
# model = PPO.load("saved_policy/best_model", custom_objects = custom_objects, tensorboard_log="tb_logs\ppo_run_map1_1696308625.3478022_1", env=env)

print('==========================================================')
print('Model Design:')
print(model.policy)
print('==========================================================')

# Evaluation callback
callbacks = []
callback_on_best = StopTrainingOnRewardThreshold(reward_threshold=5000, verbose=1)  # Increased threshold
eval_callback = EvalCallback(
    env,
    callback_on_new_best=callback_on_best,
    n_eval_episodes=30,
    best_model_save_path="saved_policy",
    #log_path=".", # Not for load model
    eval_freq=8192,
)

callbacks.append(eval_callback)
kwargs = {}
kwargs["callback"] = callbacks

log_name = "ppo_run_map1_" + str(time.time())

model.learn(
    total_timesteps=20000,
    tb_log_name=log_name,
    reset_num_timesteps = True, # Set to False when loading existing model
    **kwargs
)
