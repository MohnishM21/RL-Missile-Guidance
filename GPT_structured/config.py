import numpy as np

# ==========================================================
# ENVIRONMENT
# ==========================================================

DT = 0.05
MAX_TIME = 120.0
MAX_STEPS = int(MAX_TIME / DT)

# ==========================================================
# WORLD BOUNDS
# ==========================================================

X_MIN = -5000
X_MAX = 25000

Y_MIN = 0
Y_MAX = 10000

# ==========================================================
# OFFENSIVE MISSILE
# ==========================================================

MISSILE_SPEED = 300.0
MISSILE_INIT_X = 0.0
MISSILE_INIT_Y = 1000.0
MISSILE_INIT_HEADING = 0.0

MAX_TURN_RATE_DEG = 25.0
MAX_TURN_RATE = np.deg2rad(MAX_TURN_RATE_DEG)

# ==========================================================
# TARGET
# ==========================================================

TARGET_X = 15000.0
TARGET_Y = 0.0
TARGET_HIT_RADIUS = 50.0

# ==========================================================
# INTERCEPTOR
# ==========================================================

INTERCEPTOR_SPEED = 350.0
INTERCEPT_RADIUS = 40.0

PN_GAIN = 4.0

INTERCEPTOR_SPAWN_MIN = 3000.0
INTERCEPTOR_SPAWN_MAX = 12000.0

# ==========================================================
# REWARD PARAMETERS
# ==========================================================

TARGET_PROGRESS_SCALE = 0.08     # from 0.003 initially
SURVIVAL_REWARD = 0.02
CONTROL_PENALTY = 0.001

THREAT_RADIUS = 1500.0
THREAT_PENALTY_SCALE = 40.0

TARGET_HIT_REWARD = 2000.0
# INTERCEPTED_PENALTY = -2000.0
# CRASH_PENALTY = -1000.0
# OUT_OF_BOUNDS_PENALTY = -1000.0

# NEW
INTERCEPTED_PENALTY = -300.0
CRASH_PENALTY = -200.0
OUT_OF_BOUNDS_PENALTY = -200.0

# ==========================================================
# CURRICULUM
# ==========================================================

CURRICULUM_STAGES = [
    {
        "name": "No Interceptor",
        "enabled": False,
        "pn_gain": 0.0,
        "speed": 0.0,
    },
    {
        "name": "Weak Interceptor",
        "enabled": True,
        "pn_gain": 2.0,
        "speed": 320.0,
    },
    {
        "name": "Full Interceptor",
        "enabled": True,
        "pn_gain": 4.0,
        "speed": 350.0,
    },
]

# ==========================================================
# PPO
# ==========================================================

TOTAL_TIMESTEPS = 1_000_000

PPO_KWARGS = dict(
    learning_rate=3e-4,
    n_steps=4096,
    batch_size=256,
    gamma=0.995,
    gae_lambda=0.98,
    clip_range=0.2,
    ent_coef=0.005,
    verbose=1,
    tensorboard_log="logs/",
    policy_kwargs=dict(
        net_arch=[256, 256]
    )
)

# ==========================================================
# VISUALIZATION
# ==========================================================

ENABLE_ANIMATION = False

PLOT_INTERVAL = 25
EVAL_EPISODES = 50