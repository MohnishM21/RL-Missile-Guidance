"""
Hierarchical Reinforcement Learning for Missile Evasion and Guidance
=====================================================================
Implementation of the Hierarchical PPO (H-PPO) method from:

  Yan, M. et al. "A hierarchical reinforcement learning method for missile
  evasion and guidance." Scientific Reports 12, 18888 (2022).
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9640633/

KEY ARCHITECTURE (Paper §"Agent architecture"):
  ┌──────────────────────────────────────────────────────┐
  │              HIGH LEVEL: Policy Selector             │
  │  obs = [guidance_obs | evasion_obs]  (12-dim)        │
  │  action ∈ {0=Guidance, 1=Evasion}   (discrete)      │
  └────────────────┬─────────────────┬───────────────────┘
                   │                 │
          action=0 │                 │ action=1
                   ▼                 ▼
    ┌──────────────────┐   ┌──────────────────────┐
    │  Guidance Agent  │   │    Evasion Agent      │
    │  (frozen after   │   │    (frozen after      │
    │  Phase 1 train)  │   │    Phase 2 train)     │
    │  obs: state1     │   │    obs: state2        │
    │  (missile-target │   │    (missile-inter-    │
    │   LOS kinematic) │   │     ceptor kinematic) │
    └────────┬─────────┘   └──────────┬────────────┘
             └──────────┬─────────────┘
                        ▼
              continuous pitch-rate ∈ [-1, 1]
                        ▼
               6-DOF Aerodynamic Physics

TRAINING ORDER:
  Phase 1 → Train GuidanceEnv   → save guidance_ppo.zip
  Phase 2 → Train EvasionEnv    → save evasion_ppo.zip
  Phase 3 → Train HierarchicalEnv (selector) → save selector_ppo.zip
             (low-level models are frozen — only selector is trained)

PAPER MAPPING:
  - state1 (Paper §"Low-level policies"):
      [dm, λm, ṁd, λ̇m] = missile-target range, LOS angle, range rate, LOS rate
  - state2: [di, λi, ḋi, λ̇i] = missile-interceptor equivalents
  - Guidance rewards (Paper Eq. 19-24): rimpact, rZEM, rout, ra, rt
  - Evasion rewards  (Paper Eq. 25-27): rintercepted, rout, ra
  - Selector rewards (Paper Eq. 28-29): rimpact+rintercepted+rout, rshaping=-k
"""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib import animation
import gymnasium as gym
from gymnasium import spaces
import os

# ─────────────────────────────────────────────────────────────────
# GLOBAL REWARD SCALE CONSTANTS (for GIF metadata)
# ─────────────────────────────────────────────────────────────────
interceptor_hit = 1.0   # guidance: rintercepted magnitude  (Paper Eq. 25)
target_hit      = 10.0   # guidance: rimpact magnitude       (Paper Eq. 19)
boundary_hit    = 5.0   # penalty for leaving flight bounds


# ═══════════════════════════════════════════════════════════════════
# BASE PHYSICS ENGINE
# Shared 6-DOF aerodynamic model and LOS kinematic helpers.
# All three environments inherit this class.
# ═══════════════════════════════════════════════════════════════════
class MissilePhysicsBase(gym.Env):
    """
    Provides:
      • 6-DOF aerodynamic equations (_equations / _step_physics)
      • Interceptor proportional-navigation moment (_interceptor_moment)
      • Missile pitch-rate controller (_missile_moment)
      • LOS-based kinematic states (_compute_los_states)
        — implements Paper Eq. 4-7
      • Observation builders for each agent level
        (_guidance_obs / _evasion_obs / _selector_obs)
    """

    def __init__(self):
        super().__init__()

        # ── Normalisation constants ─────────────────────────────────
        self.NORM_DIST     = 60000.0   # [m]   maximum expected range
        self.NORM_VEL      = 2000.0    # [m/s] maximum airspeed
        self.NORM_ANG      = np.pi     # [rad]
        self.NORM_RDOT     = 2000.0    # [m/s] range-rate normaliser
        self.NORM_LOS_RATE = 1.0       # [rad/s] LOS-rate normaliser

        # ── Simulation parameters ───────────────────────────────────
        self.max_pitch_rate = np.deg2rad(30.0)
        self.g   = 9.81
        self.rho = 1.225
        self.S   = 0.1
        self.dt  = 0.1
        self.max_fov = np.deg2rad(60.0)   # FOV half-angle (Paper Eq. 21)Gu

        # ── Missile physical properties ─────────────────────────────
        self.m_m  = 5000.0
        self.Iz_m = 5000.0 * (1/4 + 15**2/12)
        self.T_m  = 180000.0

        # ── Interceptor physical properties ─────────────────────────
        self.m_i  = 350.0
        self.Iz_i = 350.0 * (0.35 + 5.9**2/12)
        self.T_i  = 50000.0

        # ── Scenario constants ──────────────────────────────────────
        self.target           = np.array([50000.0, 0.0])
        self.success_radius   = 500.0    # dm < this → hit target
        self.intercept_radius = 300.0     # di < this → intercepted

    # ─────────────────────────────────────────────────────────────
    # 6-DOF AERODYNAMICS
    # ─────────────────────────────────────────────────────────────
    def _aero_derivatives(self, s, T, m, Iz, M_ext):
        """
        State vector s = [x, z, V, gamma, theta, q]
        Returns ds/dt for one body (missile or interceptor).
        """
        x, z, V, gamma, theta, q = s
        theta = np.mod(theta + np.pi, 2*np.pi) - np.pi
        alpha = np.clip(theta - gamma, -np.deg2rad(45), np.deg2rad(45))

        q_dyn = 0.5 * self.rho * max(V, 1.0)**2 * self.S
        Mach  = V / 334.0
        if Mach > 1.01:
            L = q_dyn * 4 * alpha / np.sqrt(max(Mach**2 - 1, 0.01))
        else:
            L = q_dyn * (2 * np.pi * alpha)
        D = q_dyn * (0.02 + 0.1 * (2*np.pi*alpha)**2)

        return [
            V * np.cos(gamma),                                          # ẋ
            V * np.sin(gamma),                                          # ż
            (T*np.cos(alpha) - D - m*self.g*np.sin(gamma)) / m,        # V̇
            (T*np.sin(alpha) + L - m*self.g*np.cos(gamma)) /           # γ̇
                (m * max(V, 1.0)),
            q,                                                          # θ̇
            M_ext / Iz,                                                 # q̇
        ]

    def _equations(self, t, y, Mm, Mi):
        """Concatenated ODE for missile + interceptor (used by solve_ivp)."""
        dm = self._aero_derivatives(y[0:6],  self.T_m, self.m_m, self.Iz_m, Mm)
        di = self._aero_derivatives(y[6:12], self.T_i, self.m_i, self.Iz_i, Mi)
        return dm + di

    def _step_physics(self, missile_state, interceptor_state, Mm, Mi):
        """Integrate one timestep using manual RK4 for massive speedup."""
        y0 = np.concatenate([missile_state, interceptor_state])
        dt = self.dt

        # Hardcoded RK4 bypasses the heavy scipy overhead
        k1 = np.array(self._equations(0, y0, Mm, Mi))
        k2 = np.array(self._equations(0 + dt/2, y0 + dt*k1/2, Mm, Mi))
        k3 = np.array(self._equations(0 + dt/2, y0 + dt*k2/2, Mm, Mi))
        k4 = np.array(self._equations(0 + dt, y0 + dt*k3, Mm, Mi))

        ns = y0 + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        if np.isnan(ns).any() or np.isinf(ns).any():
            raise ValueError("Numerical divergence detected")
            
        return ns[0:6], ns[6:12]

    def _missile_moment(self, action, missile_state):
        """Convert normalised pitch-rate action ∈ [-1,1] to aerodynamic moment."""
        q_target  = float(action[0]) * self.max_pitch_rate
        Kp        = 500000.0
        return np.clip(Kp * (q_target - missile_state[5]), -3e6, 3e6)

    def _interceptor_moment(self, missile_state, interceptor_state):
        """PD angle-tracking controller for the interceptor (PNG equivalent)."""
        target_angle = np.arctan2(
            missile_state[1] - interceptor_state[1],
            missile_state[0] - interceptor_state[0],
        )
        angle_error = np.mod(
            target_angle - interceptor_state[4] + np.pi, 2*np.pi
        ) - np.pi
        Kp_i, Kd_i = 40000.0, 4000.0
        return np.clip(Kp_i * angle_error - Kd_i * interceptor_state[5], -2e6, 2e6)

    # ─────────────────────────────────────────────────────────────
    # LOS KINEMATICS  (Paper Eq. 4-7)
    # ─────────────────────────────────────────────────────────────
    def _compute_los_states(self, missile_state, interceptor_state):
        """
        Returns scalar kinematic quantities used by both low-level agents.

        Missile-target (Paper Eq. 6-7):
            dm_dot  = -Vm * cos(λm - γm)
            λm_dot  = -Vm * sin(λm - γm) / dm

        Interceptor-missile (Paper Eq. 4-5):
            di_dot  = -Vi*cos(λi-γi) - Vm*cos(π - λi - γm)
            λi_dot  = [Vi*sin(λi-γi) - Vm*sin(π-λi-γm)] / di
        """
        xm, zm, Vm, gm = (missile_state[0], missile_state[1],
                           missile_state[2], missile_state[3])
        xi, zi, Vi, gi = (interceptor_state[0], interceptor_state[1],
                           interceptor_state[2], interceptor_state[3])

        # ── Missile → Target LOS ──────────────────────────────────
        dx_t  = self.target[0] - xm
        dz_t  = self.target[1] - zm
        dm    = np.linalg.norm([dx_t, dz_t])
        lm    = np.arctan2(dz_t, dx_t)
        dm_dot = -Vm * np.cos(lm - gm)
        lm_dot = -Vm * np.sin(lm - gm) / max(dm, 1.0)

        # ── Interceptor → Missile LOS ─────────────────────────────
        dx_i  = xm - xi
        dz_i  = zm - zi
        di    = np.linalg.norm([dx_i, dz_i])
        li    = np.arctan2(dz_i, dx_i)
        di_dot = (-Vi * np.cos(li - gi)
                  - Vm * np.cos(np.pi - li - gm))
        li_dot = ((Vi * np.sin(li - gi)
                   - Vm * np.sin(np.pi - li - gm))
                  / max(di, 1.0))

        return dm, lm, dm_dot, lm_dot, di, li, di_dot, li_dot

    # ─────────────────────────────────────────────────────────────
    # OBSERVATION BUILDERS
    # ─────────────────────────────────────────────────────────────
    def _norm_clip(self, arr):
        return np.clip(
            np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=2.0, neginf=-2.0),
            -2.0, 2.0,
        )

    def _guidance_obs(self, missile_state, interceptor_state):
        """
        Low-level Guidance Agent observation  (Paper §"Low-level policies").
        state1 = [dm, λm, ṁd, λ̇m] + [Vm, γm]   →  6-dim
        """
        dm, lm, dm_dot, lm_dot, _, _, _, _ = self._compute_los_states(
            missile_state, interceptor_state)
        Vm, gm = missile_state[2], missile_state[3]
        return self._norm_clip(np.array([
            dm     / self.NORM_DIST,
            lm     / self.NORM_ANG,
            dm_dot / self.NORM_RDOT,
            lm_dot / self.NORM_LOS_RATE,
            Vm     / self.NORM_VEL,
            gm     / self.NORM_ANG,
        ]))

    def _evasion_obs(self, missile_state, interceptor_state):
        """
        Low-level Evasion Agent observation  (Paper §"Low-level policies").
        state2 = [di, λi, ḋi, λ̇i] + [Vm, γm]   →  6-dim
        """
        _, _, _, _, di, li, di_dot, li_dot = self._compute_los_states(
            missile_state, interceptor_state)
        Vm, gm = missile_state[2], missile_state[3]
        return self._norm_clip(np.array([
            di     / self.NORM_DIST,
            li     / self.NORM_ANG,
            di_dot / self.NORM_RDOT,
            li_dot / self.NORM_LOS_RATE,
            Vm     / self.NORM_VEL,
            gm     / self.NORM_ANG,
        ]))

    def _selector_obs(self, missile_state, interceptor_state):
        """
        High-level Selector observation  (Paper §"High-level policy").
        state = state1 ⊕ state2   →  12-dim
        """
        return np.concatenate([
            self._guidance_obs(missile_state, interceptor_state),
            self._evasion_obs(missile_state,  interceptor_state),
        ])


# ═══════════════════════════════════════════════════════════════════
# PHASE 1  ─  LOW-LEVEL GUIDANCE ENVIRONMENT
# Trains the missile to reach the target with no active interceptor.
# Paper §"Guidance agent", Tables 3-5, Eq. 19-24.
# ═══════════════════════════════════════════════════════════════════
class GuidanceEnv(MissilePhysicsBase):
    """
    Observation: state1 = [dm, λm, ṁd, λ̇m, Vm, γm]  (6-dim, Box)
    Action:      normalised pitch-rate ∈ [-1, 1]       (1-dim, Box)

    Reward components (Paper Eq. 19-24):
      rimpact  : +1    when dm < success_radius          (terminal)
      rZEM     : -kz*dm                                  (terminal)
      rout     : -1    when |λm - γm| > FOV              (terminal)
      ra       : -ka*(a/amax)²   energy penalty          (every step)
      rt       : -0.01           time penalty            (every step)
    """

    def __init__(self):
        super().__init__()
        self.action_space      = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(6,), dtype=np.float32)
        # Reward hyperparameters (Paper Table 2)
        self.kz = 0.0001   # ZEM accuracy weight
        self.ka = 0.001    # energy weight
        self.kt = 0.05     # time weight  →  rt = -kt * 0.01/step → -0.0005

        self.current_success_radius = 5000.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Randomise initial position so agent generalises (Paper Table 3)
        x0   = self.np_random.uniform(0.0, 10000.0)
        z0   = self.np_random.uniform(5000.0, 15000.0)
        lm0  = np.arctan2(self.target[1] - z0, self.target[0] - x0)
        gm0  = lm0 + self.np_random.uniform(-np.pi/6, np.pi/6)
        self.missile_state = np.array(
            [x0, z0, 800.0, gm0, gm0, 0.0], dtype=np.float64)
        # Interceptor far away — irrelevant in guidance-only training
        self.interceptor_state = np.array(
            [200000.0, 0.0, 600.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.steps = 0
        return self._guidance_obs(self.missile_state, self.interceptor_state), {}

    def step(self, action):
        Mm = self._missile_moment(action, self.missile_state)
        Mi = 0.0   # interceptor inactive

        try:
            self.missile_state, self.interceptor_state = self._step_physics(
                self.missile_state, self.interceptor_state, Mm, Mi)
        except Exception:
            return (self._guidance_obs(self.missile_state, self.interceptor_state),
                    -10.0, True, False, {})

        xm, zm = self.missile_state[0], self.missile_state[1]
        dm, lm, _, _, _, _, _, _ = self._compute_los_states(
            self.missile_state, self.interceptor_state)
        gm = self.missile_state[3]

        reward, terminated = 0.0, False
        self.current_success_radius = max(500.0, self.current_success_radius - 0.05)

        # ── Terminal rewards ──────────────
        if dm < self.current_success_radius:         # <-- Use the dynamic curriculum radius
            reward += target_hit                     
            reward -= self.kz * dm                   
            terminated = True

        if abs(lm - gm) > self.max_fov:             
            reward -= boundary_hit
            reward -= self.kz * dm                   # <--- ADD THIS: Penalize distance on FOV loss
            terminated = True

        # ── Shaping rewards (Paper Eq. 22, "rt = -0.01") ─────────
        reward -= self.ka * action[0]**2             
        reward -= self.kt * 0.01                     

        # ── Boundary (6-DOF flight envelope) ─────────────────────
        if zm <= 0 or zm > 40000 or xm > 60000 or xm < -5000:
            reward -= boundary_hit
            reward -= self.kz * dm                   # <--- ADD THIS: Penalize distance on crash
            terminated = True

        self.steps += 1
        return (self._guidance_obs(self.missile_state, self.interceptor_state),
                reward, terminated, self.steps >= 2000, {})


# ═══════════════════════════════════════════════════════════════════
# PHASE 2  ─  LOW-LEVEL EVASION ENVIRONMENT
# Trains the missile to survive against an active interceptor.
# Paper §"Evasion agent", Tables 6-7, Eq. 25-27.
# ═══════════════════════════════════════════════════════════════════
class EvasionEnv(MissilePhysicsBase):
    """
    Observation: state2 = [di, λi, ḋi, λ̇i, Vm, γm]  (6-dim, Box)
    Action:      normalised pitch-rate ∈ [-1, 1]       (1-dim, Box)

    Reward components (Paper Eq. 25-27):
      rintercepted : -1    when di < intercept_radius    (terminal)
      rout         : -1    when |λm - γm| > FOV          (terminal)
      ra           : -ka*(a/amax)²  energy shaping       (every step)
    """

    def __init__(self):
        super().__init__()
        self.action_space      = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(6,), dtype=np.float32)
        self.ka = 0.001   # energy weight (Paper Table 2)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Missile at random initial position (Paper Table 6)
        x0  = self.np_random.uniform(0.0, 5000.0)
        z0  = self.np_random.uniform(5000.0, 15000.0)
        lm0 = np.arctan2(self.target[1] - z0, self.target[0] - x0)
        gm0 = lm0 + self.np_random.uniform(-np.pi/6, np.pi/6)
        self.missile_state = np.array(
            [x0, z0, 800.0, gm0, gm0, 0.0], dtype=np.float64)

        # Interceptor at random range/angle from missile (Paper Table 6)
        # di ∈ [4,6] km,  λi ∈ [π/3, π]
        di_init = self.np_random.uniform(4000.0, 6000.0)
        li_init = self.np_random.uniform(np.pi/3, np.pi)
        xi = self.missile_state[0] - di_init * np.cos(li_init)
        zi = self.missile_state[1] - di_init * np.sin(li_init)
        # Interceptor heading pointed at the missile
        ai_head = np.arctan2(self.missile_state[1] - zi, self.missile_state[0] - xi)
        self.interceptor_state = np.array(
            [xi, zi, 600.0, ai_head, ai_head, 0.0], dtype=np.float64)
        self.steps = 0
        return self._evasion_obs(self.missile_state, self.interceptor_state), {}

    def step(self, action):
        Mm = self._missile_moment(action, self.missile_state)
        Mi = self._interceptor_moment(self.missile_state, self.interceptor_state)

        try:
            self.missile_state, self.interceptor_state = self._step_physics(
                self.missile_state, self.interceptor_state, Mm, Mi)
        except Exception:
            return (self._evasion_obs(self.missile_state, self.interceptor_state),
                    -10.0, True, False, {})

        xm, zm = self.missile_state[0], self.missile_state[1]
        dm, lm, _, _, di, _, _, _ = self._compute_los_states(
            self.missile_state, self.interceptor_state)
        gm = self.missile_state[3]

        reward, terminated = 0.0, False

        # ── Terminal rewards (Paper Eq. 25, 26) ──────────────────
        if di < self.intercept_radius:               # rintercepted
            reward -= interceptor_hit
            terminated = True

        if abs(lm - gm) > self.max_fov:             # rout — don't lose target
            reward -= boundary_hit
            terminated = True

        # ── Shaping reward (Paper Eq. 27) ─────────────────────────
        reward -= self.ka * action[0]**2             # ra — energy

        # ── Boundary ──────────────────────────────────────────────
        if zm <= 0 or zm > 40000 or xm > 60000 or xm < -5000:
            reward -= boundary_hit
            terminated = True

        self.steps += 1
        return (self._evasion_obs(self.missile_state, self.interceptor_state),
                reward, terminated, self.steps >= 2000, {})


# ═══════════════════════════════════════════════════════════════════
# PHASE 3  ─  HIGH-LEVEL HIERARCHICAL ENVIRONMENT (Policy Selector)
# The two frozen low-level models are embedded here.
# Paper §"High-level policy", Eq. 28-29.
# ═══════════════════════════════════════════════════════════════════
class HierarchicalEnv(MissilePhysicsBase):
    """
    The full missile engagement environment.  The selector chooses
    which frozen low-level agent to activate at each decision step.

    Observation: state = state1 ⊕ state2  (12-dim, Box)
                 — Paper §"High-level policy"
    Action:      0 = Guidance Agent, 1 = Evasion Agent  (Discrete(2))

    Reward (Paper Eq. 28-29):
      rterminal  = rimpact + rintercepted + rout
      rshaping   = -k  when evasion is selected
                   ("selector activates evasion as little as possible")
    """

    def __init__(self, guidance_model, evasion_model):
        super().__init__()
        self.guidance_model = guidance_model   # frozen PPO (GuidanceEnv)
        self.evasion_model  = evasion_model    # frozen PPO (EvasionEnv)

        # Discrete action space (Paper §"High-level policy")
        self.action_space      = spaces.Discrete(2)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(12,), dtype=np.float32)

        # Shaping hyperparameter k (Paper Eq. 29, set to 0.001)
        self.k_evasion_penalty = 0.001

        # Expose for visualiser
        self.last_selector_action = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.missile_state = np.array(
            [0.0, 10000.0, 800.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ix = self.np_random.uniform(15000.0, 35000.0)
        self.interceptor_state = np.array(
            [ix, 0.0, 600.0, np.deg2rad(45), np.deg2rad(45), 0.0], dtype=np.float64)
        self.steps = 0
        self.last_selector_action = 0
        return self._selector_obs(self.missile_state, self.interceptor_state), {}

    def step(self, action):
        """
        action ∈ {0, 1} from the high-level policy selector.
        Dispatches to the frozen low-level model and executes physics.
        """
        self.last_selector_action = int(action)

        # ── Query the chosen low-level model (Paper Fig. 5) ──────
        if action == 0:   # Guidance Agent
            sub_obs   = self._guidance_obs(self.missile_state, self.interceptor_state)
            ll_action, _ = self.guidance_model.predict(sub_obs, deterministic=True)
        else:             # Evasion Agent
            sub_obs   = self._evasion_obs(self.missile_state, self.interceptor_state)
            ll_action, _ = self.evasion_model.predict(sub_obs, deterministic=True)

        Mm = self._missile_moment(ll_action, self.missile_state)
        Mi = self._interceptor_moment(self.missile_state, self.interceptor_state)

        try:
            self.missile_state, self.interceptor_state = self._step_physics(
                self.missile_state, self.interceptor_state, Mm, Mi)
        except Exception:
            return (self._selector_obs(self.missile_state, self.interceptor_state),
                    -10.0, True, False, {})

        xm, zm = self.missile_state[0], self.missile_state[1]
        dm, lm, _, _, di, _, _, _ = self._compute_los_states(
            self.missile_state, self.interceptor_state)
        gm = self.missile_state[3]

        # ── High-level reward (Paper Eq. 28-29) ──────────────────
        reward, terminated = 0.0, False

        if dm < self.success_radius:               # rimpact  (Eq. 28)
            reward += target_hit
            terminated = True

        if di < self.intercept_radius:             # rintercepted (Eq. 28)
            reward -= interceptor_hit
            terminated = True

        if abs(lm - gm) > self.max_fov:           # rout (Eq. 28)
            reward -= boundary_hit
            terminated = True

        # rshaping: penalise using evasion (Eq. 29)
        if action == 1:
            reward -= self.k_evasion_penalty

        if zm <= 0 or zm > 40000 or xm > 60000 or xm < -5000:
            reward -= boundary_hit
            terminated = True

        self.steps += 1
        return (self._selector_obs(self.missile_state, self.interceptor_state),
                reward, terminated, self.steps >= 2500, {})


# ═══════════════════════════════════════════════════════════════════
# VISUALISATION CALLBACK
# Captures snapshots of the selector's trajectories during training.
# ═══════════════════════════════════════════════════════════════════
class HierarchicalVisualizerCallback(BaseCallback):
    """
    Runs one test episode every `check_freq` optimisation steps.
    Records missile path, interceptor path, and selector decisions.
    """

    def __init__(self, check_freq, env):
        super().__init__()
        self.check_freq = check_freq
        self.env        = env
        self.history    = []

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            obs, _ = self.env.reset()
            m_path, i_path, sel_path = [], [], []
            done = False

            while not done:
                selector_action, _ = self.model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = self.env.step(selector_action)
                m_path.append(self.env.unwrapped.missile_state[0:2].copy())
                i_path.append(self.env.unwrapped.interceptor_state[0:2].copy())
                sel_path.append(int(selector_action))
                done = terminated or truncated

            self.history.append({
                "step":        self.n_calls,
                "missile":     np.array(m_path),
                "interceptor": np.array(i_path),
                "selector":    sel_path,           # 0=Guidance, 1=Evasion
            })
            evasion_pct = 100.0 * sum(sel_path) / max(len(sel_path), 1)
            print(f"[Snapshot @ step {self.n_calls}]  "
                  f"length={len(sel_path)}  evasion_usage={evasion_pct:.1f}%")
        return True


# ═══════════════════════════════════════════════════════════════════
# TRAINING PIPELINE
# Three sequential training phases as described in the paper.
# ═══════════════════════════════════════════════════════════════════

GUIDANCE_MODEL_PATH = "guidance_1_ppo.zip"
EVASION_MODEL_PATH  = "evasion_1ppo.zip"
SELECTOR_MODEL_PATH = "selector_1ppo.zip"
LOG_PATH            = "./hrl_missile_tensorboard/"

# ──────────────────────────────────────────────────────────────────
# PHASE 1: Train Low-Level Guidance Agent
# Paper §"Guidance agent training": 500 episodes, 2048 steps each
# ──────────────────────────────────────────────────────────────────
print("=" * 65)
print("PHASE 1  ─  Low-Level GUIDANCE Agent")
print("  obs: state1=[dm,λm,dm_dot,λm_dot,Vm,γm]   action: pitch-rate")
print("=" * 65)

guidance_env = GuidanceEnv()

if os.path.exists(GUIDANCE_MODEL_PATH):
    print("Loading existing guidance model...")
    guidance_model = PPO.load(
        GUIDANCE_MODEL_PATH, env=guidance_env, tensorboard_log=LOG_PATH)
else:
    guidance_model = PPO(
        "MlpPolicy", guidance_env,
        verbose=1,
        learning_rate=1e-4,
        ent_coef=0.1,           # <-- INCREASED from 0.01. This acts as an "exploration bonus", preventing the agent from doing the same thing every time.
        vf_coef=0.5,             
        n_steps=2048,
        batch_size=640,          
        n_epochs=5,              
        gamma=0.995,             
        gae_lambda=0.95,         
        clip_range=0.1,          
        tensorboard_log=LOG_PATH,
        policy_kwargs=dict(
            net_arch=[64, 64],   
            activation_fn=__import__('torch').nn.Tanh,  
            log_std_init=0.5,    # <-- ADD THIS. It increases the initial standard deviation of the action distribution. The missile will pitch wildly in early episodes, practically guaranteeing a lucky hit.
        ),
    )
    print("Training guidance model...")
    guidance_model.learn(total_timesteps=500_000, tb_log_name="phase1_guidance")
    guidance_model.save(GUIDANCE_MODEL_PATH)
    print(f"Guidance model saved → {GUIDANCE_MODEL_PATH}")

# ──────────────────────────────────────────────────────────────────
# PHASE 2: Train Low-Level Evasion Agent
# Paper §"Evasion agent training": 500 episodes, 2048 steps each
# ──────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("PHASE 2  ─  Low-Level EVASION Agent")
print("  obs: state2=[di,λi,di_dot,λi_dot,Vm,γm]   action: pitch-rate")
print("=" * 65)

evasion_env = EvasionEnv()

if os.path.exists(EVASION_MODEL_PATH):
    print("Loading existing evasion model...")
    evasion_model = PPO.load(
        EVASION_MODEL_PATH, env=evasion_env, tensorboard_log=LOG_PATH)
else:
    evasion_model = PPO(
        "MlpPolicy", evasion_env,
        verbose=1,
        learning_rate=1e-4,
        ent_coef=0.01,
        vf_coef=0.5,
        n_steps=2048,
        batch_size=640,
        n_epochs=5,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.1,
        tensorboard_log=LOG_PATH,
        policy_kwargs=dict(
            net_arch=[64, 64],
            activation_fn=__import__('torch').nn.Tanh,
        ),
    )
    print("Training evasion model...")
    evasion_model.learn(total_timesteps=500_000, tb_log_name="phase2_evasion")
    evasion_model.save(EVASION_MODEL_PATH)
    print(f"Evasion model saved → {EVASION_MODEL_PATH}")

# ──────────────────────────────────────────────────────────────────
# PHASE 3: Train High-Level Policy Selector
# Low-level models are FROZEN.  Only the selector is trained.
# Paper §"High-level agent training": 100 episodes, discrete actions.
# Key differences from low-level PPO (Paper Table 9):
#   • nreuse=1 (small, to avoid over-fast convergence)
#   • Large minibatch (smooth convergence)
#   • Separate actor/critic networks (no parameter sharing, Paper §"High-level policy")
# ──────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("PHASE 3  ─  High-Level POLICY SELECTOR  (frozen low-level models)")
print("  obs: state=[state1|state2]  (12-dim)   action: {0=Guidance,1=Evasion}")
print("=" * 65)

hierarchical_env = HierarchicalEnv(guidance_model, evasion_model)
visual_callback  = HierarchicalVisualizerCallback(
    check_freq=5000, env=hierarchical_env)

if os.path.exists(SELECTOR_MODEL_PATH):
    print("Loading existing selector model...")
    selector_model = PPO.load(
        SELECTOR_MODEL_PATH, env=hierarchical_env, tensorboard_log=LOG_PATH)
else:
    selector_model = PPO(
        "MlpPolicy", hierarchical_env,
        verbose=1,
        learning_rate=1e-4,
        ent_coef=0.005,
        n_steps=2048,
        batch_size=2048,         # large minibatch for smooth discrete convergence (Paper Table 9)
        n_epochs=1,              # nreuse=1 to prevent premature convergence (Paper Table 9)
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.1,
        tensorboard_log=LOG_PATH,
        policy_kwargs=dict(
            # Separate actor/critic networks — no parameter sharing (Paper §"High-level policy")
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
            share_features_extractor=False,
        ),
    )

print("Training policy selector...")
selector_model.learn(
    total_timesteps=200_000,
    callback=visual_callback,
    tb_log_name="phase3_selector",
    reset_num_timesteps=False,
)
selector_model.save(SELECTOR_MODEL_PATH)
print(f"Selector model saved → {SELECTOR_MODEL_PATH}")


# ═══════════════════════════════════════════════════════════════════
# VISUALISATION  ─  Static trajectory history
# ═══════════════════════════════════════════════════════════════════
def plot_static_history(history):
    """
    Plot missile (solid) and interceptor (dashed) trajectories
    for each training snapshot.  Colour indicates selector mode:
      Blue segments = Guidance Agent active
      Red  segments = Evasion Agent active
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    colors = plt.cm.plasma(np.linspace(0, 1, len(history)))

    # ── Left: trajectory evolution over training ──────────────────
    ax = axes[0]
    for i, snap in enumerate(history):
        m, inter = snap['missile'], snap['interceptor']
        ax.plot(m[:, 0],     m[:, 1],     color=colors[i], linewidth=2,
                label=f"Step {snap['step']} (M)")
        ax.plot(inter[:, 0], inter[:, 1], color=colors[i], linewidth=1,
                linestyle='--', alpha=0.5, label=f"Step {snap['step']} (I)")
    ax.scatter(*hierarchical_env.target, c='red', marker='X', s=200,
               label='Target', zorder=5)
    ax.set_title("Trajectory Evolution over H-PPO Training")
    ax.set_xlabel("Downrange (m)")
    ax.set_ylabel("Altitude (m)")
    ax.legend(loc='upper right', ncol=2, fontsize='x-small', framealpha=0.5)
    ax.grid(True, alpha=0.3)

    # ── Right: selector decision timeline for last snapshot ───────
    if history:
        ax2 = axes[1]
        last = history[-1]
        sel  = np.array(last['selector'])
        t    = np.arange(len(sel)) * hierarchical_env.dt
        ax2.step(t, sel, where='post', color='royalblue', linewidth=1.5)
        ax2.fill_between(t, sel, step='post', alpha=0.3, color='royalblue')
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['Guidance', 'Evasion'])
        ax2.set_xlabel("Time (s)")
        ax2.set_title(f"Policy Selector Decisions  (step {last['step']})")
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("hrl_trajectory_history.png", dpi=120)
    plt.show()
    print("Saved → hrl_trajectory_history.png")


# ═══════════════════════════════════════════════════════════════════
# VISUALISATION  ─  Animated GIF
# ═══════════════════════════════════════════════════════════════════
def create_evolution_gif(history, filename="hrl_training_evolution.gif"):
    """
    Animates all captured snapshots simultaneously.
    Missile segments are coloured by selector decision:
      Solid blue  = Guidance Agent was active
      Solid red   = Evasion Agent was active
    """
    if not history:
        print("No history to animate.")
        return

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(-2000, 62000)
    ax.set_ylim(-1000, 20000)
    ax.grid(True, alpha=0.3)
    ax.set_title("H-PPO: Missile (solid) vs Interceptor (dashed) — Training Evolution")
    ax.scatter(*hierarchical_env.target, c='red', marker='X',
               s=200, label='Target', zorder=5)

    stage_colors = plt.cm.plasma(np.linspace(0, 1, len(history)))
    m_lines, i_lines = [], []

    for i, snap in enumerate(history):
        ml, = ax.plot([], [], color=stage_colors[i], linewidth=2,
                      label=f"Step {snap['step']}")
        il, = ax.plot([], [], color=stage_colors[i], linewidth=1,
                      linestyle='--', alpha=0.5)
        m_lines.append(ml)
        i_lines.append(il)

    ax.legend(loc='upper right', ncol=2, fontsize='x-small', framealpha=0.5)

    def update(frame):
        artists = []
        for i, snap in enumerate(history):
            md = snap['missile']
            id_ = snap['interceptor']
            end = min(frame, len(md))
            m_lines[i].set_data(md[:end, 0], md[:end, 1])
            i_lines[i].set_data(id_[:end, 0], id_[:end, 1])
            artists += [m_lines[i], i_lines[i]]
        return artists

    max_frames = max(len(s['missile']) for s in history)
    ani = animation.FuncAnimation(fig, update, frames=max_frames,
                                   blit=True, interval=20)

    print(f"Saving animation → {filename} ...")
    gif_meta = {
        "Title":       "H-PPO Missile Evasion & Guidance",
        "Author":      "Hierarchical PPO (Yan et al., 2022)",
        "Description": (
            f"Timesteps: {selector_model.num_timesteps} | "
            f"Phases: Guidance→Evasion→Selector | "
            f"Rewards (interceptor,target,boundary): "
            f"{-interceptor_hit},{target_hit},{-boundary_hit}"
        ),
    }
    ani.save(filename, writer='pillow', fps=30, metadata=gif_meta)
    plt.close()
    print("Done! GIF saved.")


# ═══════════════════════════════════════════════════════════════════
# RUN VISUALISATION
# ═══════════════════════════════════════════════════════════════════
if visual_callback.history:
    plot_static_history(visual_callback.history)
    create_evolution_gif(visual_callback.history)
else:
    print("No snapshots captured during training — try reducing check_freq.")