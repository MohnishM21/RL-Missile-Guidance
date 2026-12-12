from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib import animation, rcParams
from IPython.display import HTML
from stable_baselines3.common.callbacks import BaseCallback
import gymnasium as gym
from gymnasium import spaces
import os
import torch

    # # %%
    # # Add the torch lib folder to the DLL search path
    # torch_dll_path = os.path.join(os.path.dirname(torch.__file__), 'lib')
    # if os.path.exists(torch_dll_path):
    #     os.add_dll_directory(torch_dll_path)
       
interceptor_hit = 5.0
target_hit = 10.0
boundary_hit = 2.0

class TrainingVisualizerCallback(BaseCallback):
        def __init__(self, check_freq, env):
            super().__init__()
            self.check_freq = check_freq
            self.env = env
            self.history = [] # Stores [episode_index, missile_path, interceptor_path]

        def _on_step(self) -> bool:
            if self.n_calls % self.check_freq == 0:
                # Run one test episode
                obs, _ = self.env.reset()
                m_path, i_path = [], []
                done = False

                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, self.reward, terminated, truncated, _ = self.env.step(action)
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
    def __init__(self):
        super(MissileDuelEnv, self).__init__()
        self.Norm_DIST = 50000.0
        self.Norm_VEL  = 2000.0
        self.Norm_ANG  = np.pi
        self.Norm_RATE = 2.0 

        self.max_pitch_rate = np.deg2rad(30.0)
        self.g = 9.81
        self.rho = 1.225
        self.S = 0.1
        self.dt = 0.1

        # Missile Properties
        self.m_m = 5000.0
        self.Iz_m = 5000 * (1/4 + 15**2/12)
        self.T_m = 180000.0

        # Interceptor Properties
        self.m_i = 350.0
        self.Iz_i = 350.0 * (0.35 + 5.9**2/12)
        # self.T_i = 50000
        self.T_i = 0

        self.target = np.array([50000.0, 0.0])
        self.success_radius = 500.0
        self.intercept_radius = 200.0

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(10,), dtype=np.float32)
        self.reward = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.missile_state = np.array([0.0, 10000.0, 800.0, 0.0, 0.0, 0.0], dtype=np.float64)
        
        # ix = self.np_random.uniform(15000.0, 35000.0)
        ix = 30000
        self.interceptor_state = np.array([ix, 0.0, 00.0, np.deg2rad(45), np.deg2rad(45), 0.0], dtype=np.float64) ###################################################################INTERCEPTOR Vi

        self.initial_dist = np.linalg.norm(self.missile_state[0:2] - self.target)
        self.prev_dist_to_target = self.initial_dist
        self.prev_dist_to_interceptor = np.linalg.norm(self.missile_state[0:2] - self.interceptor_state[0:2])

        return self._get_obs(), {}

    def _get_obs(self):
        xm, zm, Vm, gm, tm, qm = self.missile_state
        xi, zi, Vi, gi, ti, qi = self.interceptor_state




        
        rel_target = self.target - np.array([xm, zm])
        rel_int = np.array([xi, zi]) - np.array([xm, zm])
        
        obs = np.array([
            Vm / self.Norm_VEL, gm / self.Norm_ANG, tm / self.Norm_ANG, qm / self.Norm_RATE, 
            rel_target[0] / self.Norm_DIST, rel_target[1] / self.Norm_DIST,
            rel_int[0] / self.Norm_DIST, rel_int[1] / self.Norm_DIST, 
            Vi / self.Norm_VEL, gi / self.Norm_ANG
        ], dtype=np.float32)

        obs = np.nan_to_num(obs, nan=0.0, posinf=2.0, neginf=-2.0)
        return np.clip(obs, -2.0, 2.0)

    def _equations(self, t, y, Mm, Mi):
        def derivatives(s, T, m, Iz, M_ext):
            x, z, V, gamma, theta, q = s
            theta = np.mod(theta + np.pi, 2 * np.pi) - np.pi
            alpha = np.clip(theta - gamma, -np.deg2rad(45), np.deg2rad(45))

            q_dyn = 0.5 * self.rho * (max(V, 1.0)**2) * self.S
            M = V / 334.0
            if M > 1.01:
                L = q_dyn * 4 * alpha / np.sqrt(max((M**2 - 1), 0.01))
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
        q_target = action[0] * self.max_pitch_rate
        q_current = self.missile_state[5]
        
        Kp = 500000.0
        Mm = np.clip(Kp * (q_target - q_current), -3000000.0, 3000000.0)

        # Stable Interceptor Tracking Logic
        target_angle = np.arctan2(self.missile_state[1] - self.interceptor_state[1],
                                  self.missile_state[0] - self.interceptor_state[0])
        angle_error = np.mod(target_angle - self.interceptor_state[4] + np.pi, 2 * np.pi) - np.pi
        
        Kp_i, Kd_i = 40000.0, 4000.0
        Mi = np.clip(Kp_i * angle_error - Kd_i * self.interceptor_state[5], -2000000.0, 2000000.0)

        y0 = np.concatenate([self.missile_state, self.interceptor_state])
        
        try:
            sol = solve_ivp(self._equations, [0, self.dt], y0, args=(Mm, Mi), method='RK45')
            new_state = sol.y[:, -1]
            
            if np.isnan(new_state).any() or np.isinf(new_state).any():
                raise ValueError("Numerical divergence detected.")
                
            self.missile_state = new_state[0:6]
            self.interceptor_state = new_state[6:12]
        except Exception:
            # Safe recovery handling: terminate cleanly with a non-exploding penalty
            return self._get_obs(), -15.0, True, False, {}

        xm, zm = self.missile_state[0:2]
        xi, zi = self.interceptor_state[0:2]
        
        dist_to_target = np.linalg.norm(self.missile_state[0:2] - self.target)
        dist_to_interceptor = np.linalg.norm(self.missile_state[0:2] - self.interceptor_state[0:2])

        # Balanced Reward Structure
        self.reward = 0.0
        
        self.reward -= 0.025
        # Balanced Dense Target Reward
        # progress = self.prev_dist_to_target - dist_to_target
        # self.reward += 0.1 * (progress / 100.0) 
        # self.prev_dist_to_target = dist_to_target

        #Small self.reward for successfully expanding the gap with the interceptor
        # evasion_progress = dist_to_interceptor - self.prev_dist_to_interceptor
        # if dist_to_interceptor < 5000.0:  # Only self.reward evasion when under threat
        #      self.reward += 0.01 * (evasion_progress / 100.0)
        # self.prev_dist_to_interceptor = dist_to_interceptor

        # Small balanced penalty for tumbling
        self.reward -= abs(self.missile_state[5]**2) * 0.05

        terminated = False

        # if dist_to_interceptor < self.intercept_radius:
        #     self.reward -= 20.0  # Safe scaled penalty
        #     terminated = True
        # elif dist_to_target < self.success_radius:
        #     reward_hit_max = 50.0  # Large achievement self.reward
        #     self.reward += reward_hit_max 
        #     terminated = True

        if zm <= 0 or zm > 40000 or xm > 60000 or xm < -5000:
        # Define a 'spread' for your Gaussian. 
        # If your map is 60,000 units, a sigma of 5,000 to 10,000 is a good 'scent'.
            sigma = 20000.0 

            if zm <= 0 :
                # CRITICAL: Removed the 'dist_to_interceptor' check here so the agent 
                # always gets credit for accuracy, even if the interceptor is far away.
                
                # Gaussian centered on target
                self.reward += 170 * np.exp(-(dist_to_target**2) / (2 * sigma**2))
                terminated = True
            else:
                self.reward -= 10.0
                terminated = True

        return self._get_obs(), self.reward, terminated, False, {}


    # Initialize Env and Callback
env = MissileDuelEnv()
visual_callback = TrainingVisualizerCallback(check_freq=5000, env=env)
model_path = "missile_ppo_model_NOINTERCEPTOR_rewardhit73.zip"
log_path = "./ppo_missile_tensorboard73/"

    # Force a 'Pitch Down' action
    # obs, _ = env.reset()
    # for _ in range(100):
    # obs, rew, done, _, _ = env.step([-1.0]) # Force max downward torque
    # print(f"Theta: {env.missile_state[4]:.2f}, Z: {env.missile_state[1]:.2f}")

# # Check if the model already exists ########################################$$$$$$$$$$$$$$$$$$$$$$$$$$$TRAINING NEW
if os.path.exists(model_path):
    print("Loading existing model...")
    # Load the model and link it to the current environment
    model = PPO.load(model_path, env=env, tensorboard_log=log_path)
else:
    print("Creating a new model from scratch...")
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4, tensorboard_log=log_path, ent_coef = 0.01)

    # Train the model
model.learn(total_timesteps=100000, callback=visual_callback, tb_log_name="run_inter_400", reset_num_timesteps=False)  ##################$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ LOWER TIME STEPS FOR CHECKING NORMALI

    # SAVE the model after training so you can resume next time
model.save(model_path)
print(f"Model saved to {model_path}")
    # Define Model
    # model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-3,tensorboard_log=log_path)

    # Train
    # print("Training started. Snapshots will be taken every 5k steps...")
    # model.learn(total_timesteps=100000, callback=visual_callback, tb_log_name="run1")

# %%
def plot_static_history(history):
        plt.figure(figsize=(12, 6))
        # Generate colors based on the number of snapshots
        colors = plt.cm.plasma(np.linspace(0, 1, len(history)))

        for i, snap in enumerate(history):
            m = snap['missile']
            inter = snap['interceptor']
           
            # Plot Missile (Solid Line)
            plt.plot(m[:, 0], m[:, 1], color=colors[i],
                    label=f"Step {snap['step']} (M)", linewidth=2)
           
            # Plot Interceptor (Dashed Line) - Same color as its missile pair
            plt.plot(inter[:, 0], inter[:, 1], color=colors[i],
                    linestyle='--', alpha=0.6, label=f"Step {snap['step']} (I)")

        plt.scatter(50000, 0, c='red', marker='X', s=200, label="Target", zorder=5)
        plt.title("Missile (Solid) vs Interceptor (Dashed) Evolution")
        plt.xlabel("Downrange (m)")
        plt.ylabel("Altitude (m)")
       
        # Legend can get crowded, so we'll show every few steps or just the first/last
        plt.legend(loc='upper right', ncol=2, fontsize='x-small', framealpha=0.5)
        plt.grid(True, alpha=0.3)
        plt.show()

    # Run the updated plotting function
plot_static_history(visual_callback.history)

    # %%
def create_evolution_gif(history, filename="training_evolution.gif"):
        fig, ax = plt.subplots(figsize=(12, 6))
       
        # Setup axis limits based on your environment
        ax.set_xlim(-1000, 60000)
        ax.set_ylim(-1000, 15000)
        ax.grid(True, alpha=0.3)
        ax.set_title("Missile (Solid) vs Interceptor (Dashed) Over Training")
       
        # Static target
        ax.scatter(50000, 0, c='red', marker='X', s=200, label='Target', zorder=5)

        # Colors for different training stages
        colors = plt.cm.plasma(np.linspace(0, 1, len(history)))
       
        m_lines = []
        i_lines = []
       
        # Initialize lines for each captured snapshot
        for i, snap in enumerate(history):
            m_line, = ax.plot([], [], color=colors[i], label=f"Step {snap['step']}", linewidth=2)
            i_line, = ax.plot([], [], color=colors[i], linestyle='--', alpha=0.5)
            m_lines.append(m_line)
            i_lines.append(i_line)

        def update(frame):
            artists = []
            for i, snap in enumerate(history):
                m_data = snap['missile']
                i_data = snap['interceptor']
               
                # Show path up to current frame
                if frame < len(m_data):
                    m_lines[i].set_data(m_data[:frame, 0], m_data[:frame, 1])
                else:
                    m_lines[i].set_data(m_data[:, 0], m_data[:, 1])
                   
                if frame < len(i_data):
                    i_lines[i].set_data(i_data[:frame, 0], i_data[:frame, 1])
                else:
                    i_lines[i].set_data(i_data[:, 0], i_data[:, 1])
                   
                artists.extend([m_lines[i], i_lines[i]])
            return artists

        # Find the longest episode to set the frame count
        max_frames = max(len(s['missile']) for s in history)

        ani = animation.FuncAnimation(fig, update, frames=max_frames, blit=True, interval=20)
       
        print(f"Saving animation to {filename}... this might take a minute.")
        # Use 'pillow' writer (standard with matplotlib)
        gif_metadata = {
        "Title": "Missile vs Interceptor RL Training Evolution",
        "Author": "SMY",
        "Description": f"Number of timesteps : {model.num_timesteps}\n Name of model : {model_path}\n Reward Description (Interceptor, Target, Boundary) : {-interceptor_hit}, {target_hit}, {-boundary_hit}\n Misc : ",
        "copyright": "",
    }
        ani.save(filename, writer='pillow', fps=30, metadata=gif_metadata)
        plt.close()
        print("Done! Open the GIF file in your project folder.")

    # Call it using your history
if len(visual_callback.history) > 0:
        create_evolution_gif(visual_callback.history, "training_evolution10.gif")
    # %%

def evaluate_and_plot(model_path, env_class):
    """
    Loads a trained PPO model, runs a single deterministic episode,
    and plots the missile and interceptor trajectories.
    """
    print(f"Loading model from {model_path}...")
    env = env_class()
    
    # Load the model. We don't need to pass the env here if we're just predicting,
    # but it doesn't hurt.
    model = PPO.load(model_path)

    # Reset environment for a new test episode
    obs, _ = env.reset()
    done = False

    # Track histories
    missile_path = []
    interceptor_path = []

    # Run the episode until termination or truncation
    while not done:
        # Use deterministic=True for evaluation to see the best learned policy
        action, _ = model.predict(obs, deterministic=True)
        obs, self.reward, terminated, truncated, _ = env.step(action)
        
        # Unpack states directly from the unwrapped environment
        missile_path.append(env.unwrapped.missile_state[0:2].copy())
        interceptor_path.append(env.unwrapped.interceptor_state[0:2].copy())
        
        done = terminated or truncated

    # Convert to numpy arrays for slicing
    m_arr = np.array(missile_path)
    i_arr = np.array(interceptor_path)

    # --- Plotting ---
    plt.figure(figsize=(12, 6))
    
    # Plot continuous paths
    plt.plot(m_arr[:, 0], m_arr[:, 1], color='blue', linewidth=2, label="Evasive Missile")
    plt.plot(i_arr[:, 0], i_arr[:, 1], color='red', linestyle='--', linewidth=2, label="Interceptor")

    # Mark starting positions
    plt.scatter(m_arr[0, 0], m_arr[0, 1], color='blue', marker='o', s=80, label="Missile Launch")
    plt.scatter(i_arr[0, 0], i_arr[0, 1], color='red', marker='o', s=80, label="Interceptor Launch")
    
    # Mark ending positions (where the simulation terminated)
    plt.scatter(m_arr[-1, 0], m_arr[-1, 1], color='cyan', marker='s', s=60, label="Missile End")
    plt.scatter(i_arr[-1, 0], i_arr[-1, 1], color='orange', marker='s', s=60, label="Interceptor End")

    # Mark the static target
    target_pos = env.unwrapped.target
    plt.scatter(target_pos[0], target_pos[1], c='green', marker='X', s=200, label="Target", zorder=5)

    # Environment boundaries / Context
    plt.title("Deterministic Evaluation: Missile vs. Interceptor Trajectory")
    plt.xlabel("Downrange (m)")
    plt.ylabel("Altitude (m)")
    
    # Match the axes roughly to the env's logical bounds for scale
    plt.xlim(-5000, 60000)
    plt.ylim(0, 45000)
    
    plt.grid(True, alpha=0.4)
    plt.legend(loc='upper right', framealpha=0.8)
    plt.tight_layout()
    plt.show()

# Run the evaluation using the model path from your script
evaluate_and_plot(model_path, MissileDuelEnv)

# %%
