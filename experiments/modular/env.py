import gymnasium as gym
from gymnasium import spaces
import numpy as np

from config import *
from guidance import PNInterceptor
from rewards import compute_reward
from utils import normalize, wrap_angle


class MissileEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self, curriculum_stage=2):
        super().__init__()

        self.stage = CURRICULUM_STAGES[curriculum_stage]

        self.dt = DT

        self.action_space = spaces.Box(
            low=-MAX_TURN_RATE,
            high=MAX_TURN_RATE,
            shape=(1,),
            dtype=np.float32,
        )

        obs_dim = 14

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.reset()

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.step_count = 0

        # ==================================================
        # OFFENSIVE MISSILE
        # ==================================================

        self.x = MISSILE_INIT_X
        self.y = MISSILE_INIT_Y

        self.speed = MISSILE_SPEED
        self.heading = MISSILE_INIT_HEADING

        # ==================================================
        # TARGET
        # ==================================================

        self.target_x = TARGET_X
        self.target_y = TARGET_Y

        # ==================================================
        # INTERCEPTOR SPAWN
        # ==================================================

        spawn_x = np.random.uniform(
            TARGET_X - INTERCEPTOR_SPAWN_MAX,
            TARGET_X - INTERCEPTOR_SPAWN_MIN,
        )

        spawn_y = 0.0

        self.interceptor = PNInterceptor(
            spawn_x,
            spawn_y,
            self.stage["speed"],
            self.stage["pn_gain"],
        )

        # ==================================================
        # TRAJECTORIES
        # ==================================================

        self.missile_traj = []
        self.interceptor_traj = []

        obs = self._get_obs()

        info = {}

        return obs, info

    def _get_obs(self):

        dx_target = self.target_x - self.x
        dy_target = self.target_y - self.y

        range_target = np.hypot(dx_target, dy_target)
        los_target = np.arctan2(dy_target, dx_target)

        dx_i = self.interceptor.x - self.x
        dy_i = self.interceptor.y - self.y

        range_i = np.hypot(dx_i, dy_i)
        los_i = np.arctan2(dy_i, dx_i)

        rel_vx = (
            self.interceptor.speed * np.cos(self.interceptor.heading)
            - self.speed * np.cos(self.heading)
        )

        rel_vy = (
            self.interceptor.speed * np.sin(self.interceptor.heading)
            - self.speed * np.sin(self.heading)
        )

        los_rate_i = (dx_i * rel_vy - dy_i * rel_vx) / (range_i**2 + 1e-6)

        closing_velocity = -(
            dx_i * rel_vx + dy_i * rel_vy
        ) / (range_i + 1e-6)

        obs = np.array([

            normalize(self.x, X_MIN, X_MAX),
            normalize(self.y, Y_MIN, Y_MAX),

            normalize(self.speed, 0, 500),
            normalize(self.heading, -np.pi, np.pi),

            normalize(dx_target, -25000, 25000),
            normalize(dy_target, -10000, 10000),
            normalize(range_target, 0, 30000),
            normalize(los_target, -np.pi, np.pi),

            normalize(dx_i, -25000, 25000),
            normalize(dy_i, -10000, 10000),
            normalize(range_i, 0, 30000),
            normalize(los_i, -np.pi, np.pi),
            normalize(los_rate_i, -1.0, 1.0),
            normalize(closing_velocity, -1000, 1000),

        ], dtype=np.float32)

        return obs

    def step(self, action):

        self.step_count += 1

        turn_rate = float(action[0])

        prev_target_range = np.hypot(
            self.target_x - self.x,
            self.target_y - self.y,
        )

        # ==================================================
        # MISSILE UPDATE
        # ==================================================

        self.heading += turn_rate * self.dt
        self.heading = wrap_angle(self.heading)

        self.x += self.speed * np.cos(self.heading) * self.dt
        self.y += self.speed * np.sin(self.heading) * self.dt

        # ==================================================
        # INTERCEPTOR UPDATE
        # ==================================================

        if self.stage["enabled"]:

            missile_vx = self.speed * np.cos(self.heading)
            missile_vy = self.speed * np.sin(self.heading)

            self.interceptor.step(
                self.x,
                self.y,
                missile_vx,
                missile_vy,
                self.dt,
            )

        # ==================================================
        # STORE TRAJECTORIES
        # ==================================================

        self.missile_traj.append((self.x, self.y))
        self.interceptor_traj.append(
            (self.interceptor.x, self.interceptor.y)
        )

        # ==================================================
        # DISTANCES
        # ==================================================

        target_range = np.hypot(
            self.target_x - self.x,
            self.target_y - self.y,
        )

        interceptor_range = np.hypot(
            self.interceptor.x - self.x,
            self.interceptor.y - self.y,
        )

        # ==================================================
        # REWARD
        # ==================================================

        reward = compute_reward(
            prev_target_range,
            target_range,
            interceptor_range,
            turn_rate,
        )

        terminated = False
        truncated = False

        info = {}

        # ==================================================
        # TARGET HIT
        # ==================================================

        if target_range < TARGET_HIT_RADIUS:
            reward += TARGET_HIT_REWARD
            terminated = True
            info["result"] = "target_hit"

        # ==================================================
        # INTERCEPTED
        # ==================================================

        elif interceptor_range < INTERCEPT_RADIUS:
            reward += INTERCEPTED_PENALTY
            terminated = True
            info["result"] = "intercepted"

        # ==================================================
        # CRASH
        # ==================================================

        elif self.y < Y_MIN:
            reward += CRASH_PENALTY
            terminated = True
            info["result"] = "crashed"

        # ==================================================
        # OUT OF BOUNDS
        # ==================================================

        elif (
            self.x < X_MIN
            or self.x > X_MAX
            or self.y > Y_MAX
        ):
            reward += OUT_OF_BOUNDS_PENALTY
            terminated = True
            info["result"] = "out_of_bounds"

        # ==================================================
        # TIME LIMIT
        # ==================================================

        elif self.step_count >= MAX_STEPS:
            truncated = True
            info["result"] = "timeout"

        obs = self._get_obs()

        return obs, reward, terminated, truncated, info
