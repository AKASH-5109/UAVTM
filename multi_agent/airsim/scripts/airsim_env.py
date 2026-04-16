import os
import cv2
import math
import numpy as np
import matplotlib.pyplot as plt
import gymnasium
import supersuit as ss
from itertools import combinations
from . import airsim
from pettingzoo import ParallelEnv
from typing import Optional, overload
from gymnasium.utils import EzPickle, seeding

os.environ['KMP_DUPLICATE_LIB_OK']='True'

def env(**kwargs):
    env = AirSimDroneEnv(**kwargs)
    env = ss.black_death_v3(env)
    #env = ss.frame_stack_v2(env, 3)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, base_class="stable_baselines3")
    return env


petting_zoo = env


class AirSimDroneEnv(ParallelEnv, EzPickle):
    metadata = {'name': 'drones', 'render_modes': ['human']}

    def __init__(self,  
                 ip_address, 
                 image_shape, 
                 input_mode, 
                 num_drones
                 ):
        EzPickle.__init__(self,  
                 ip_address = ip_address, 
                 image_shape = image_shape, 
                 input_mode = input_mode, 
                 num_drones = num_drones
                 )
        
        # Settings
        self.image_shape = image_shape
        self.input_mode = input_mode
        self.num = num_drones

        # Init
        self.drone = airsim.MultirotorClient(ip=ip_address)

        # PettingZoo variables
        self.possible_agents = ["drone"+str(i) for i in range(0,num_drones)]
        self.agents = self.possible_agents[:]
        self.truncations = None
        self.info = None
        self.collision_time = None
        self.reward = None
        self.done = None
        self.obj = None
        self.max_steps = 1000  # Increased timesteps for longer episodes
        self.current_step = None
        
        # Trajectory tracking for visualization
        self.trajectories = {agent: [] for agent in self.possible_agents}
        self.episode_count = 0
        
        # Create output directory for trajectory images
        self.output_dir = "output_imgs"
        os.makedirs(self.output_dir, exist_ok=True)

        # Observation space
        self.observation_spaces = gymnasium.spaces.Dict(
                {
                    id:gymnasium.spaces.Dict(
                        {
                            "cam":gymnasium.spaces.Box(
                                low=0, 
                                high=255, 
                                shape=self.image_shape, 
                                dtype=np.uint8
                            ),
                            "pos":gymnasium.spaces.Box(
                                low=-200.0, 
                                high=200.0, 
                                shape=(3,), 
                                dtype=np.float32
                            )
                        }
                    )
                    for id in self.possible_agents
                }
            )
        

        # Action space - very small actions for precise control
        self.action_spaces = gymnasium.spaces.Dict(
                {
                    id:gymnasium.spaces.Box(
                        low=np.array([0.0, -0.5, -0.5]),
                        high=np.array([1.0, 0.5, 0.5]),
                        shape=(3,), 
                        dtype=np.float32
                    )
                    for id in self.possible_agents
                }
            )
        
        # Setup flight and set seed
        self.setup_flight()
        self._seed(42)

    @overload
    def observation_space(self):
        return self.observation_space

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)

    def step(self, action):
        self.current_step += 1
        self.reward = {agent:(self.reward[agent] if self.done[agent]!=1 else 0) for agent in self.possible_agents}

        # Get current positions of all active drones
        current_positions = {}
        for i in self.agents:
            x, y, z = self.drone.simGetVehiclePose(i).position
            current_positions[i] = np.array([x, y, z])
            # Record trajectory
            self.trajectories[i].append([x, y, z])

        # Execute actions with path planning and collision avoidance
        for i in self.agents:
            # Get target for this specific drone
            target = self.target_positions[i]
            current = current_positions[i]
            
            # Compute path direction to target
            path_direction, distance_to_target = self.compute_path_direction(current, target)
            
            # Check for collision risk with other drones (increased to 3.5m for safety margin)
            collision_risk, obstacle_pos, obstacle_dist = self.check_collision_risk(i, current_positions, threshold=3.5)
            
            # Follow preplanned path by default, only deviate if collision detected
            if collision_risk:
                # COLLISION DETECTED - compute avoidance vector
                avoidance_vector = self.compute_avoidance_vector(current, obstacle_pos)
                # Very strong avoidance to maintain 2m minimum distance (90% avoidance, 10% path)
                modified_direction = 0.90 * avoidance_vector + 0.10 * path_direction
                # Normalize
                norm = np.linalg.norm(modified_direction)
                if norm > 0:
                    modified_direction = modified_direction / norm
                
                # Use constant speed during avoidance
                avoidance_speed = 1.2
                modified_action = modified_direction * avoidance_speed
                print(f"{i} AVOIDING collision! Distance to obstacle: {obstacle_dist:.2f}m - Maintaining 2m minimum distance")
            else:
                # NO COLLISION - follow preplanned path directly
                # Use constant forward speed along the planned path
                planned_speed = 1.2  # Constant speed along planned path
                modified_action = path_direction * planned_speed
                
                # RL action only provides minor speed adjustment (not direction)
                speed_adjustment = np.clip(action[i][0], 0.8, 1.2)  # 80% to 120% of planned speed
                modified_action = modified_action * speed_adjustment
            
            # Execute the modified action
            self.do_action(modified_action, i)
            
        obs, info = self.get_obs(self.done)
        self.reward, self.done = self.compute_reward(self.reward, self.done, action, current_positions)

        # PettingZoo
        self.agents = [k for k in self.done.keys() if self.done[k]!=1]

        print("##################################")
        print("########### Step debug ###########")
        print("##################################")
        print(f"Current timestep: {self.current_step}")
        #print("Chosen actions for each drone:", action)
        #print("Obs len:", len(obs))
        print("Returned rewards", self.reward)
        print("Active agents (not dead/not success):", self.agents)
        print("Done?", self.done)
        print("Infos?", info)
        #print("Truncated?", self.truncations)

        return obs, self.reward, self.done, self.truncations, info

    def observe(self, agent):
        return self.get_ob(agent_id=agent)

    def reset(self,
              seed: Optional[int] = None,
              return_info: bool = False,
              options: Optional[dict] = None,):

        # Save trajectory visualizations from previous episode
        if self.episode_count > 0 and any(len(traj) > 0 for traj in self.trajectories.values()):
            self.save_trajectory_visualization()
            self.save_trajectory_animation()
        
        self.episode_count += 1
        self.setup_flight()
        obs, infos = self.get_obs(self.done)

        return obs, infos

    def render(self):
        return self.get_obs(self.done)

    def generate_pos(self):
        # Start the agent at random section at a random yz position
        # Left border -18, right border 18
        # Height: 30 meters (Z=-30 in AirSim coordinates)
        res = True
        while res:
            # Generate
            y = np.random.uniform(-18, 18, self.num) 
            #y -= np.array([i for i in range(len(y))]) * 2 # AirSim BUG: spawn offset must be considered!
            z = np.full(self.num, -30.0)  # Fixed height at 30 meters
            y_combos = combinations(y, 2)
            y_diff = [a-b for a,b in y_combos]

            # Check range
            if all(ele < -5 or ele > 5 for ele in y_diff):
                res = False

        return y,z
    
    def generate_destinations(self):
        """Generate unique destination for each drone"""
        res = True
        while res:
            # Generate destinations in target area
            y = np.random.uniform(-18, 18, self.num)
            z = np.full(self.num, -30.0)  # Fixed height at 30 meters
            y_combos = combinations(y, 2)
            y_diff = [a-b for a,b in y_combos]
            
            # Ensure destinations are separated
            if all(abs(ele) > 5 for ele in y_diff):
                res = False
        
        return y, z
    
    def compute_path_direction(self, current_pos, target_pos):
        """Compute normalized direction vector from current position to target"""
        direction = target_pos - current_pos
        distance = np.linalg.norm(direction)
        if distance > 0.1:
            return direction / distance, distance
        return np.zeros(3), 0.0
    
    def check_collision_risk(self, agent_id, other_positions, threshold=5.0):
        """Check if there's collision risk with other drones"""
        x, y, z = self.drone.simGetVehiclePose(agent_id).position
        current_pos = np.array([x, y, z])
        
        for other_id, other_pos in other_positions.items():
            if other_id != agent_id:
                distance = np.linalg.norm(current_pos - other_pos)
                if distance < threshold:
                    return True, other_pos, distance
        return False, None, float('inf')
    
    def compute_avoidance_vector(self, current_pos, obstacle_pos):
        """Compute avoidance vector - moves AWAY from obstacle"""
        to_obstacle = obstacle_pos - current_pos
        # Move in OPPOSITE direction (away from obstacle)
        avoidance = -to_obstacle  # Negative means away from obstacle
        norm = np.linalg.norm(avoidance)
        if norm > 0:
            return avoidance / norm
        return np.array([0, 1, 0])  # Default avoidance direction

    # Multi agent start setup
    def setup_flight(self):
        self.drone.reset()

        # Resetting data
        self.info = {i: 0 for i in self.possible_agents}
        self.reward = {i: 0 for i in self.possible_agents}
        self.done = {i: 0 for i in self.possible_agents} 
        self.truncations = {i: 0 for i in self.possible_agents}     
        self.obj = {i: 0 for i in self.possible_agents}   
        self.current_step = 0
        
        # Clear trajectories for new episode
        self.trajectories = {agent: [] for agent in self.possible_agents}

        # PettingZoo parameters
        self.agents = self.possible_agents[:]

        # For each drone
        for i in self.possible_agents:
            self.drone.enableApiControl(True, vehicle_name=i)
            self.drone.armDisarm(True, vehicle_name=i)

            # Prevent drone from falling after reset
            self.drone.moveToZAsync(-1, 1, vehicle_name=i)

        # Set x start position
        self.agent_start_pos = 0
        
        # Generate individual destinations for each drone
        x_dest = 100  # Target x position (forward)
        y_dest, z_dest = self.generate_destinations()
        
        # Store individual targets for each drone
        self.target_positions = {}
        for i in range(self.num):
            self.target_positions[self.possible_agents[i]] = np.array([x_dest, y_dest[i], z_dest[i]])
        
        # Set y,z start at a min distance
        y_pos, z_pos = self.generate_pos()

        print("Starting y positions:", y_pos)
        print("Target positions:", {k: v for k, v in self.target_positions.items()})

        # Store starting positions
        self.start_positions = {}
        for i in range(0,self.num):
            pose = airsim.Pose(airsim.Vector3r(self.agent_start_pos,y_pos[i],z_pos[i]))
            self.drone.simSetVehiclePose(pose=pose, ignore_collision=True, vehicle_name=self.possible_agents[i])
            self.start_positions[self.possible_agents[i]] = np.array([self.agent_start_pos, y_pos[i], z_pos[i]])

        # Store previous distances for each drone
        self.target_dist_prev = {
            agent: np.linalg.norm(self.start_positions[agent] - self.target_positions[agent])
            for agent in self.possible_agents
        }

        if self.input_mode == "multi_rgb":
            self.obs_stack = np.zeros(self.image_shape)

        # Get collision time stamp    
        self.collision_time = {i: self.drone.simGetCollisionInfo(vehicle_name=i).time_stamp for i in self.possible_agents}


    def do_action(self, action, name):
        # Execute action - use world frame for continuous movement
        # Keep drone oriented forward (yaw = 0)
        self.drone.moveByVelocityAsync(
            float(action[0]), float(action[1]), float(action[2]), 
            duration=2.0,  # Longer duration to prevent stopping
            yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),  # Keep facing forward
            vehicle_name=name)

    # Multi agent observations as list of single obs
    def get_obs(self,done):
        obs = {}
        for i in self.agents:
            self.info[i] = {"collision": self.is_collision(i)}
            x,y,z = self.drone.simGetVehiclePose(i).position
            #y += int(i[-1])*2 # AirSim BUG: spawn offset must be considered! 

            # Still to implement multi agent
            if self.input_mode == "multi_rgb":
                obs_t = self.get_rgb_image()	
                obs_t_gray = cv2.cvtColor(obs_t, cv2.COLOR_BGR2GRAY)
                self.obs_stack[:,:,0] = self.obs_stack[:,:,1]
                self.obs_stack[:,:,1] = self.obs_stack[:,:,2]
                self.obs_stack[:,:,2] = obs_t_gray
                obs = np.hstack((
                    self.obs_stack[:,:,0],
                    self.obs_stack[:,:,1],
                    self.obs_stack[:,:,2]))
                obs = np.expand_dims(obs, axis=2)

            elif self.input_mode == "single_rgb":
                if done[i]!=1:
                    obs[i]={}
                    obs[i]['cam'] = self.get_rgb_image(i)
                    obs[i]['pos'] = np.array([x,y,z], dtype=np.float32)
                else:
                    obs[i]={}
                    obs[i]['cam'] = np.zeros((self.image_shape), dtype=np.uint8)
                    obs[i]['pos'] = np.zeros((3,), dtype=np.float32)

            # Still to implement multi agent
            elif self.input_mode == "depth":
                obs = self.get_depth_image(thresh=3.4).reshape(self.image_shape)
                obs = ((obs/3.4)*255).astype(int)

        for i in obs:
            print("Position of",i,":",obs[i]["pos"])        
        return obs, self.info

    # Multi agent reward
    def compute_reward(self, reward, done, act, current_positions):
        coord = {}

        if self.current_step >= self.max_steps:
            reward = {i: -200 for i in self.possible_agents}
            done = {i: 1 for i in self.possible_agents} 
            self.truncations = {i: 1 for i in self.possible_agents}     
            self.obj = {i: -1 for i in self.possible_agents}
            return reward, done   

        for i in self.agents:
            if done[i]!=1:
                reward[i] = 0

                # Get agent position
                x,y,z = self.drone.simGetVehiclePose(i).position
                coord[i] = (x,y,z)
                current_pos = np.array([x, y, z])
                
                # Get this drone's specific target and start
                target = self.target_positions[i]
                start = self.start_positions[i]

                # Distance to individual target
                target_dist_curr = np.linalg.norm(current_pos - target)
                target_dist_curr = max(target_dist_curr, 1e-6)
                
                # STRONG reward for getting closer to target
                progress = self.target_dist_prev[i] - target_dist_curr
                reward[i] += progress * 20.0  # Increased from 10.0 - very strong progress reward
                
                # Update previous distance
                self.target_dist_prev[i] = target_dist_curr
                
                # STRONG reward for staying on the planned path
                # Calculate perpendicular distance from current position to the planned straight line
                planned_direction = target - start
                planned_norm = np.linalg.norm(planned_direction)
                if planned_norm > 0:
                    planned_direction_normalized = planned_direction / planned_norm
                    # Vector from start to current position
                    current_from_start = current_pos - start
                    # Project onto planned path
                    projection_length = np.dot(current_from_start, planned_direction_normalized)
                    projection_point = start + projection_length * planned_direction_normalized
                    # Perpendicular distance from current position to planned path
                    path_deviation = np.linalg.norm(current_pos - projection_point)
                    
                    # STRONG penalty for deviating from path
                    reward[i] -= path_deviation * 2.0  # Increased from 0.5
                    
                    # Bonus reward for being very close to planned path (within 2 meters)
                    if path_deviation < 2.0:
                        reward[i] += 5.0 * (2.0 - path_deviation)  # Up to +10 bonus
                
                # Reward for forward progress along the planned path
                if projection_length > 0:
                    reward[i] += 0.5  # Reward for moving forward along path
                
                # Small constant reward for staying alive
                reward[i] += 0.2
                
                # Check distance to other drones for collision avoidance rewards
                min_distance_to_others = float('inf')
                for other_agent in self.agents:
                    if other_agent != i:
                        other_pos = np.array([
                            self.drone.simGetVehiclePose(other_agent).position.x_val,
                            self.drone.simGetVehiclePose(other_agent).position.y_val,
                            self.drone.simGetVehiclePose(other_agent).position.z_val
                        ])
                        dist_to_other = np.linalg.norm(current_pos - other_pos)
                        min_distance_to_others = min(min_distance_to_others, dist_to_other)
                
                # Reward structure for collision avoidance (3m minimum distance for safety)
                if min_distance_to_others < float('inf'):
                    if min_distance_to_others < 2.0:
                        # CRITICAL ZONE - too close, massive penalty
                        reward[i] -= 100.0 * (2.0 - min_distance_to_others)
                    elif min_distance_to_others < 3.0:
                        # DANGER ZONE - below safe minimum, very strong penalty
                        reward[i] -= 60.0 * (3.0 - min_distance_to_others)
                    elif min_distance_to_others < 3.5:
                        # WARNING ZONE - approaching minimum, strong penalty
                        reward[i] -= 30.0 * (3.5 - min_distance_to_others)
                    elif min_distance_to_others >= 3.5 and min_distance_to_others < 5.0:
                        # SAFE ZONE - above minimum, good separation
                        reward[i] += 5.0
                    elif min_distance_to_others >= 5.0:
                        # OPTIMAL ZONE - excellent separation
                        reward[i] += 10.0
                
                # Safety check: clip reward to prevent NaN or extreme values
                if np.isnan(reward[i]) or np.isinf(reward[i]):
                    reward[i] = -10.0
                else:
                    reward[i] = np.clip(reward[i], -300, 300)
                    
                # MASSIVE penalty for collision with obstacles
                if self.is_collision(i):
                    reward[i] = -200
                    done[i] = 1
                    self.truncations[i] = 1
                    self.obj[i] = -1
                    print(f"################### {i} CRASHED! ###################")

                # LARGE reward for reaching target
                if target_dist_curr < 5:  # Reduced from 8 to require closer arrival
                    reward[i] += 150
                    done[i] = 1
                    self.truncations[i] = 1
                    self.obj[i] = 1
                    print(f"################### {i} ARRIVED AT TARGET! Distance: {target_dist_curr:.2f}m ###################")

        # Additional penalty if drones get dangerously close to each other (3m minimum for safety)
        if len(self.agents) > 1:
            for pair in list(combinations(self.agents, 2)):
                distance = self.msd(coord[pair[0]], coord[pair[1]])
                if distance < 2.0:
                    # CRITICAL - way too close, extreme penalty
                    penalty = 100.0 * (2.0 - distance)
                    reward[pair[0]] -= penalty
                    reward[pair[1]] -= penalty
                elif distance < 3.0:
                    # BELOW MINIMUM - strong penalty
                    penalty = 70.0 * (3.0 - distance)
                    reward[pair[0]] -= penalty
                    reward[pair[1]] -= penalty
                elif distance < 3.5:
                    # APPROACHING MINIMUM - moderate penalty
                    penalty = 40.0 * (3.5 - distance)
                    reward[pair[0]] -= penalty
                    reward[pair[1]] -= penalty

        # MASSIVE bonus if all drones reach their objectives
        if all([k==1 for k in self.obj.values()]):
            reward = {k:v+200 for k,v in reward.items()}
            print("################### !!! ALL DRONES ARRIVED !!! ###################")
        elif all([k==-1 for k in self.obj.values()]):
            reward = {k:v-150 for k,v in reward.items()}
            print("################### ALL DRONES CRASHED :( ###################")

        return reward, done

    def msd(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

    # Multi agent collision
    def is_collision(self, name):
        current_collision_time = self.drone.simGetCollisionInfo(vehicle_name=name).time_stamp
        return True if current_collision_time != self.collision_time[name] else False
    
    # Multi agent rgb view
    def get_rgb_image(self, name):
        rgb_image_request = airsim.ImageRequest(
            0, airsim.ImageType.Scene, False, False)
        responses = self.drone.simGetImages([rgb_image_request], vehicle_name=name)
        img1d = np.fromstring(responses[0].image_data_uint8, dtype=np.uint8)
        img2d = np.reshape(img1d, (responses[0].height, responses[0].width, 3)) 

        # Sometimes no image returns from api
        try:
            return img2d.reshape(self.image_shape)
        except:
            return np.zeros((self.image_shape))

    # Still to implement multi agent
    def get_depth_image(self, thresh = 2.0):
        depth_image_request = airsim.ImageRequest(
            1, airsim.ImageType.DepthPerspective, True, False)
        responses = self.drone.simGetImages([depth_image_request])
        depth_image = np.array(responses[0].image_data_float, dtype=np.float32)
        depth_image = depth_image.reshape(responses[0].height, responses[0].width)
        depth_image[depth_image>thresh]=thresh

        if len(depth_image) == 0:
            depth_image = np.zeros(self.image_shape)

        return depth_image
    
    def save_trajectory_visualization(self):
        """Save 3D visualization of drone trajectories for the episode"""
        try:
            from mpl_toolkits.mplot3d import Axes3D
            
            fig = plt.figure(figsize=(15, 10))
            
            # 3D view
            ax1 = fig.add_subplot(221, projection='3d')
            # Top view (XY plane)
            ax2 = fig.add_subplot(222)
            # Side view (XZ plane)
            ax3 = fig.add_subplot(223)
            # Front view (YZ plane)
            ax4 = fig.add_subplot(224)
            
            colors = ['blue', 'red', 'green', 'orange', 'purple', 'cyan']
            
            for idx, (drone_name, trajectory) in enumerate(self.trajectories.items()):
                if len(trajectory) == 0:
                    continue
                    
                traj_array = np.array(trajectory)
                color = colors[idx % len(colors)]
                
                # Get start and target positions
                start = self.start_positions[drone_name]
                target = self.target_positions[drone_name]
                
                # 3D view
                ax1.plot(traj_array[:, 0], traj_array[:, 1], traj_array[:, 2], 
                        c=color, linewidth=2, label=f'{drone_name}', alpha=0.7)
                ax1.scatter(start[0], start[1], start[2], c=color, marker='o', s=100)
                ax1.scatter(target[0], target[1], target[2], c=color, marker='*', s=200)
                # Planned path
                ax1.plot([start[0], target[0]], [start[1], target[1]], [start[2], target[2]], 
                        c=color, linestyle='--', linewidth=1, alpha=0.3)
                
                # Top view (XY)
                ax2.plot(traj_array[:, 0], traj_array[:, 1], c=color, linewidth=2, label=f'{drone_name}')
                ax2.scatter(start[0], start[1], c=color, marker='o', s=100)
                ax2.scatter(target[0], target[1], c=color, marker='*', s=200)
                ax2.plot([start[0], target[0]], [start[1], target[1]], 
                        c=color, linestyle='--', linewidth=1, alpha=0.3)
                
                # Side view (XZ)
                ax3.plot(traj_array[:, 0], traj_array[:, 2], c=color, linewidth=2, label=f'{drone_name}')
                ax3.scatter(start[0], start[2], c=color, marker='o', s=100)
                ax3.scatter(target[0], target[2], c=color, marker='*', s=200)
                ax3.plot([start[0], target[0]], [start[2], target[2]], 
                        c=color, linestyle='--', linewidth=1, alpha=0.3)
                
                # Front view (YZ)
                ax4.plot(traj_array[:, 1], traj_array[:, 2], c=color, linewidth=2, label=f'{drone_name}')
                ax4.scatter(start[1], start[2], c=color, marker='o', s=100)
                ax4.scatter(target[1], target[2], c=color, marker='*', s=200)
                ax4.plot([start[1], target[1]], [start[2], target[2]], 
                        c=color, linestyle='--', linewidth=1, alpha=0.3)
            
            # 3D view settings
            ax1.set_xlabel('X (Forward)')
            ax1.set_ylabel('Y (Lateral)')
            ax1.set_zlabel('Z (Altitude)')
            ax1.set_title(f'3D Trajectory - Episode {self.episode_count}')
            ax1.legend()
            ax1.grid(True)
            
            # Top view settings
            ax2.set_xlabel('X (Forward)')
            ax2.set_ylabel('Y (Lateral)')
            ax2.set_title('Top View (XY)')
            ax2.legend()
            ax2.grid(True)
            ax2.axis('equal')
            
            # Side view settings
            ax3.set_xlabel('X (Forward)')
            ax3.set_ylabel('Z (Altitude)')
            ax3.set_title('Side View (XZ)')
            ax3.legend()
            ax3.grid(True)
            
            # Front view settings
            ax4.set_xlabel('Y (Lateral)')
            ax4.set_ylabel('Z (Altitude)')
            ax4.set_title('Front View (YZ)')
            ax4.legend()
            ax4.grid(True)
            ax4.axis('equal')
            
            plt.tight_layout()
            
            # Save figure
            filename = os.path.join(self.output_dir, f'trajectory_episode_{self.episode_count:04d}.png')
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            print(f"Trajectory visualization saved: {filename}")
            
        except Exception as e:
            print(f"Error saving trajectory visualization: {e}")
    
    def save_trajectory_animation(self):
        """Save animated 3D visualization showing drone trajectories evolving over time"""
        try:
            from mpl_toolkits.mplot3d import Axes3D
            from matplotlib.animation import FuncAnimation, PillowWriter
            
            # Check if we have trajectory data
            if not any(len(traj) > 0 for traj in self.trajectories.values()):
                print("No trajectory data to animate")
                return
            
            # Find the maximum trajectory length
            max_len = max(len(traj) for traj in self.trajectories.values() if len(traj) > 0)
            
            if max_len < 2:
                print("Insufficient trajectory data for animation")
                return
            
            # Create figure with 3D plot
            fig = plt.figure(figsize=(16, 12))
            ax = fig.add_subplot(111, projection='3d')
            
            colors = ['blue', 'red', 'green', 'orange', 'purple', 'cyan']
            
            # Initialize plot elements
            lines = {}
            points = {}
            trails = {}
            time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, fontsize=14, 
                                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            # Plot start and target positions
            for idx, (drone_name, trajectory) in enumerate(self.trajectories.items()):
                if len(trajectory) == 0:
                    continue
                
                color = colors[idx % len(colors)]
                start = self.start_positions[drone_name]
                target = self.target_positions[drone_name]
                
                # Start position (circle)
                ax.scatter(start[0], start[1], start[2], c=color, marker='o', 
                          s=150, label=f'{drone_name} start', edgecolors='black', linewidths=2)
                
                # Target position (star)
                ax.scatter(target[0], target[1], target[2], c=color, marker='*', 
                          s=300, edgecolors='black', linewidths=2)
                
                # Planned path (dashed line)
                ax.plot([start[0], target[0]], [start[1], target[1]], [start[2], target[2]], 
                       c=color, linestyle='--', linewidth=1.5, alpha=0.3)
                
                # Initialize trajectory line (will be updated in animation)
                line, = ax.plot([], [], [], c=color, linewidth=2, alpha=0.6)
                lines[drone_name] = line
                
                # Initialize current position marker
                point, = ax.plot([], [], [], c=color, marker='o', markersize=12, 
                                markeredgecolor='black', markeredgewidth=2)
                points[drone_name] = point
                
                # Initialize trail (fading trajectory)
                trail, = ax.plot([], [], [], c=color, linewidth=1, alpha=0.3)
                trails[drone_name] = trail
            
            # Set axis labels and title
            ax.set_xlabel('X (Forward)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Y (Lateral)', fontsize=12, fontweight='bold')
            ax.set_zlabel('Z (Altitude)', fontsize=12, fontweight='bold')
            ax.set_title(f'Drone Swarm Trajectory Animation - Episode {self.episode_count}', 
                        fontsize=16, fontweight='bold', pad=20)
            ax.legend(loc='upper right', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Set axis limits based on all trajectories
            all_positions = []
            for traj in self.trajectories.values():
                if len(traj) > 0:
                    all_positions.extend(traj)
            
            if all_positions:
                all_positions = np.array(all_positions)
                x_min, x_max = all_positions[:, 0].min(), all_positions[:, 0].max()
                y_min, y_max = all_positions[:, 1].min(), all_positions[:, 1].max()
                z_min, z_max = all_positions[:, 2].min(), all_positions[:, 2].max()
                
                # Add padding
                x_pad = (x_max - x_min) * 0.1
                y_pad = (y_max - y_min) * 0.1
                z_pad = (z_max - z_min) * 0.1
                
                ax.set_xlim(x_min - x_pad, x_max + x_pad)
                ax.set_ylim(y_min - y_pad, y_max + y_pad)
                ax.set_zlim(z_min - z_pad, z_max + z_pad)
            
            # Animation update function
            def update(frame):
                # Update time text
                time_text.set_text(f'Timestep: {frame}/{max_len}')
                
                for drone_name, trajectory in self.trajectories.items():
                    if len(trajectory) == 0:
                        continue
                    
                    traj_array = np.array(trajectory)
                    
                    # Determine how much of the trajectory to show
                    end_idx = min(frame + 1, len(traj_array))
                    
                    if end_idx > 0:
                        # Update trajectory line
                        lines[drone_name].set_data(traj_array[:end_idx, 0], traj_array[:end_idx, 1])
                        lines[drone_name].set_3d_properties(traj_array[:end_idx, 2])
                        
                        # Update current position marker
                        current_pos = traj_array[end_idx - 1]
                        points[drone_name].set_data([current_pos[0]], [current_pos[1]])
                        points[drone_name].set_3d_properties([current_pos[2]])
                        
                        # Update trail (last 10 positions with fading effect)
                        trail_start = max(0, end_idx - 10)
                        trails[drone_name].set_data(traj_array[trail_start:end_idx, 0], 
                                                   traj_array[trail_start:end_idx, 1])
                        trails[drone_name].set_3d_properties(traj_array[trail_start:end_idx, 2])
                
                # Rotate view slightly for better 3D perception
                ax.view_init(elev=20, azim=frame * 0.5)
                
                return list(lines.values()) + list(points.values()) + list(trails.values()) + [time_text]
            
            # Create animation
            print(f"Creating animation with {max_len} frames...")
            anim = FuncAnimation(fig, update, frames=max_len, interval=50, blit=False, repeat=True)
            
            # Save as GIF
            gif_filename = os.path.join(self.output_dir, f'trajectory_animation_episode_{self.episode_count:04d}.gif')
            writer = PillowWriter(fps=20)
            anim.save(gif_filename, writer=writer, dpi=100)
            plt.close(fig)
            
            print(f"✓ Trajectory animation saved: {gif_filename}")
            
        except ImportError as e:
            print(f"Warning: Could not create animation. Missing dependency: {e}")
            print("Install Pillow for GIF support: pip install Pillow")
        except Exception as e:
            print(f"Error saving trajectory animation: {e}")
            import traceback
            traceback.print_exc()
