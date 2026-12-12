import numpy as np

from config import *


def compute_reward(
    previous_target_range,
    current_target_range,
    interceptor_range,
    action,
):

    reward = 0.0

    # ==============================================
    # TARGET APPROACH REWARD
    # ==============================================

    progress = previous_target_range - current_target_range
    reward += TARGET_PROGRESS_SCALE * progress

    # ==============================================
    # SURVIVAL REWARD
    # ==============================================

    reward += SURVIVAL_REWARD

    # ==============================================
    # THREAT PENALTY
    # ==============================================

    if interceptor_range < THREAT_RADIUS:
        reward -= THREAT_PENALTY_SCALE / (interceptor_range + 1.0)

    # ==============================================
    # CONTROL SMOOTHNESS
    # ==============================================

    reward -= CONTROL_PENALTY * (action ** 2)

    return reward