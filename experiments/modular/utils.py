import numpy as np


def normalize(value, min_val, max_val):
    return 2.0 * (value - min_val) / (max_val - min_val) - 1.0


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi
