import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from scipy.integrate import solve_ivp

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

# --- Global Mission Constants ---
INTERCEPTOR_HIT = 5000.0
TARGET_HIT = 10000.0
BOUNDARY_HIT = 2000.0
FOV_PENALTY = 2000.0

class TrainingVisualizerCallback(BaseCallback):
    def __init__(self, check_freq, env):
        super().__init__()
        self.check_freq = check_freq
        self.env = env
        self.history = []

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            obs, _ = self.env.reset()
            m_path, i_path = [], []
            done = False

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                m_path.append(self.env.unwrapped.missile_state[0:2].copy())
                i_path.append(self.env.unwrapped.interceptor_state[0:2].copy())
                done = terminated or truncated

            self.history.append({
                "step": self.n_calls,
                "missile": np.array(m_path),
                "interceptor": np.array(i_path)
            })
            print(f"Captured snapshot at step {self.n_calls}")
        return True

class MissileDuelEnv(gym.Env):
    def __init__(self, agent_type='guidance', low_level_models=None):
        """
        agent_type: 'guidance', 'evasion', or 'high_level'
        low_level_models: Tuple of (guidance_model, evasion_model) used ONLY if agent_type is 'high_level'
        """
        super(MissileDuelEnv, self).__init__()
        self.agent_type = agent_type
        self.low_level_models = low_level_models

        # Normalization Factors
        self.Norm_DIST = 50000.0
        self.Norm_VEL  = 2000.0
        self.Norm_ANG  = np.pi
        self.Norm_RATE = 2.0 

        # Physical Constants
        self.g = 9.81
        self.rho = 1.225
        self.S = 0.1
        self.dt = 0.1

        # Missile Properties
        self.m_m = 5000.0
        self.Iz_m = 5000 * (1/4 + 15**2/12)
        self.T_m = 180000.0
        self.max_pitch_rate = np.deg2rad(30.0)
        self.max_fov = np.deg2rad(60.0) # 60 degree seeker limit

        # Interceptor Properties
        self.m_i = 350.0
        self.Iz_i = 350.0 * (0.35 + 5.9**2/12)
        self.T_i = 50000

        self.target = np.array([50000.0, 0.0])
        self.success_radius = 500.0
        self.intercept_radius = 15.0

        # --- HIERARCHICAL ACTION SPACE ---
        if self.agent_type == 'high_level':
            # 0: Activate Guidance Agent, 1: Activate Evasion Agent
            self.action_space = spaces.Discrete(2)
        else:
            # Low level agents use continuous pitch command
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        self.observation_space = spaces.Box(low=-2, high=2, shape=(10,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.missile_state = np.array([0.0, 10000.0, 800.0, 0.0, 0.0, 0.0])

        # Randomize interceptor slightly
        ix = self.np_random.uniform(10000.0, 30000.0)
        self.interceptor_state = np.array([ix, 0.0, 500.0, np.deg2rad(45), np.deg2rad(45), 0.0])

        # Trackings for rewards
        self.initial_dist = np.linalg.norm(self.target - self.missile_state[0:2])
        self.prev_dist_to_target = self.initial_dist
        self.prev_dist_to_interceptor = np.linalg.norm(self.interceptor_state[0:2] - self.missile_state[0:2])
        self.prev_action = 0.0

        return self._get_obs(), {}

    def _get_obs(self):
        xm, zm, Vm, gm, tm, qm = self.missile_state
        xi, zi, Vi, gi, ti, qi = self.interceptor_state
        rel_target = self.target - np.array([xm, zm])
        rel_int = np.array([xi, zi]) - np.array([xm, zm])
        
        return np.array([
            Vm/self.Norm_VEL, gm/self.Norm_ANG, tm/self.Norm_ANG, qm/self.Norm_RATE, 
            rel_target[0]/self.Norm_DIST, rel_target[1]/self.Norm_DIST,
            rel_int[0]/self.Norm_DIST, rel_int[1]/self.Norm_DIST, 
            Vi/self.Norm_VEL, gi/self.Norm_ANG
        ], dtype=np.float32)

    def _equations(self, t, y, Mm, Mi):
        def derivatives(s, T, m, Iz, M_ext):
            x, z, V, gamma, theta, q = s
            theta = np.mod(theta + np.pi, 2 * np.pi) - np.pi
            alpha = np.clip(theta - gamma, -np.deg2rad(45), np.deg2rad(45))

            q_dyn = 0.5 * self.rho * (max(V, 1.0)**2) * self.S
            M = V/334
            if M > 1.01:
                L = q_dyn * 4 * alpha / np.sqrt(max(M**2 - 1, 0.01))
            else:
                L = q_dyn * (2 * np.pi * alpha)
            D = q_dyn * (0.02 + 0.1 * (2 * np.pi * alpha)**2)
           
            dx = V * np.cos(gamma)
            dz = V * np.sin(gamma)
            dV = (T * np.cos(alpha) - D - m * self.g * np.sin(gamma)) / m
            dgamma = (T * np.sin(alpha) + L - m * self.g * np.cos(gamma)) / (m * max(V, 1.0))
            dtheta = q
            dq = M_ext / Iz
            return [dx, dz, dV, dgamma, dtheta, dq]

        dm = derivatives(y[0:6], self.T_m, self.m_m, self.Iz_m, Mm) 
        di = derivatives(y[6:12], self.T_i, self.m_i, self.Iz_i, Mi)
        return dm + di
       
    def step(self, action):
        # --- HIERARCHICAL DELEGATION ---
        if self.agent_type == 'high_level':
            # Delegate to frozen low-level models based on discrete choice
            obs = self._get_obs()
            if action == 0:
                low_level_action, _ = self.low_level_models[0].predict(obs, deterministic=True)
            else:
                low_level_action, _ = self.low_level_models[1].predict(obs, deterministic=True)
        else:
            low_level_action = action

        # Apply action
        q_target = low_level_action[0] * self.max_pitch_rate
        q_current = self.missile_state[5]
        
        # Simple autopilot lag (simulating the 2nd order lag from paper via torque)
        Kp = 500000.0
        Mm = np.clip(Kp * (q_target - q_current), -3000000.0, 3000000.0)

        # Interceptor logic
        Mi = 1000 * self.m_i * (np.arctan2(self.missile_state[1]-self.interceptor_state[1],
                                        self.missile_state[0]-self.interceptor_state[0]) -
                                self.interceptor_state[4]) - 0.1 * self.Iz_i * self.interceptor_state[5]

        # Physics solver
        y0 = np.concatenate([self.missile_state, self.interceptor_state])
        # try:
        sol = solve_ivp(self._equations, [0, self.dt], y0, args=(Mm, Mi), method='RK45')
        new_state = sol.y[:, -1]
        # except:
        #     return self._get_obs(), -500.0, True, False, {}
       
        self.missile_state = new_state[0:6]
        self.interceptor_state = new_state[6:12]

        xm, zm, Vm, gm, tm, qm = self.missile_state
        xi, zi = self.interceptor_state[0:2]
        
        dist_to_target = np.linalg.norm(self.target - np.array([xm, zm]))
        dist_to_interceptor = np.linalg.norm(np.array([xi, zi]) - np.array([xm, zm]))

        # Calculate LOS constraints (FOV and ZEM)
        los_angle_target = np.arctan2(self.target[1] - zm, self.target[0] - xm)
        fov_error = abs(tm - los_angle_target)
        zem = dist_to_target * np.sin(abs(los_angle_target - gm)) # Approximation of Zero-Effort-Miss

        # --- REWARD SHAPING based on Agent Type ---
        reward = 0.0
        terminated = False

        if self.agent_type == 'guidance':
            # Paper metrics: guidance accuracy (ZEM), flight time penalty, energy consumption penalty
            reward -= 0.05 # Time penalty
            reward -= (abs(low_level_action[0]) ** 2) * 0.1 # Energy penalty
            reward += (self.prev_dist_to_target - dist_to_target) / self.Norm_DIST # Progress
            reward -= (zem / self.Norm_DIST) * 0.5 # ZEM Penalty
            
        elif self.agent_type == 'evasion':
            # Paper metrics: evasion agent maximizes distance from interceptor
            delta_i = dist_to_interceptor - self.prev_dist_to_interceptor
            reward += delta_i / self.Norm_DIST
            reward -= abs(self.missile_state[5]) * 0.1 # Small penalty for tumbling

        elif self.agent_type == 'high_level':
            # Paper metrics: pure sparse terminal rewards for mission success
            reward -= 0.01 # Small time penalty to encourage speed
            
        self.prev_dist_to_target = dist_to_target
        self.prev_dist_to_interceptor = dist_to_interceptor
        self.prev_action = low_level_action[0]

        # --- TERMINAL CONDITIONS ---
        if dist_to_interceptor < self.intercept_radius:
            reward -= INTERCEPTOR_HIT
            terminated = True
        elif dist_to_target < self.success_radius:
            reward += TARGET_HIT
            terminated = True
        elif fov_error > self.max_fov:
            reward -= FOV_PENALTY
            terminated = True
        elif zm <= 0 or zm > 40000 or xm > 60000 or xm < -5000:
            reward -= BOUNDARY_HIT
            terminated = True

        return self._get_obs(), float(reward), terminated, False, {}

# =====================================================================
# TRAINING PIPELINE: HIERARCHICAL REINFORCEMENT LEARNING
# =====================================================================
if __name__ == "__main__":
    TIMESTEPS = 50000 # Keep low for testing, increase for actual training

    print("--- 1. Training Low-Level GUIDANCE Agent ---")
    env_guidance = MissileDuelEnv(agent_type='guidance')
    model_guidance = PPO("MlpPolicy", env_guidance, verbose=0)
    model_guidance.learn(total_timesteps=TIMESTEPS)
    model_guidance.save("ppo_guidance")

    print("--- 2. Training Low-Level EVASION Agent ---")
    env_evasion = MissileDuelEnv(agent_type='evasion')
    model_evasion = PPO("MlpPolicy", env_evasion, verbose=0)
    model_evasion.learn(total_timesteps=TIMESTEPS)
    model_evasion.save("ppo_evasion")

    print("--- 3. Training High-Level SELECTOR Agent ---")
    # Load the frozen low-level models
    trained_guidance = PPO.load("ppo_guidance")
    trained_evasion = PPO.load("ppo_evasion")
    
    # Initialize the High-Level Env with the tuple of frozen models
    env_high_level = MissileDuelEnv(
        agent_type='high_level', 
        low_level_models=(trained_guidance, trained_evasion)
    )
    
    visual_callback = TrainingVisualizerCallback(check_freq=5000, env=env_high_level)
    
    model_high_level = PPO("MlpPolicy", env_high_level, verbose=1, tensorboard_log="./ppo_hierarchical_logs/")
    model_high_level.learn(total_timesteps=TIMESTEPS * 2, callback=visual_callback)
    model_high_level.save("ppo_hierarchical_master")
    
    print("Training Complete! The hierarchical agent successfully delegated tasks.")