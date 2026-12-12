import matplotlib.pyplot as plt
import imageio

from config import *


def plot_trajectory(env, title="Trajectory"):

    missile_x = [p[0] for p in env.missile_traj]
    missile_y = [p[1] for p in env.missile_traj]

    interceptor_x = [p[0] for p in env.interceptor_traj]
    interceptor_y = [p[1] for p in env.interceptor_traj]

    plt.figure(figsize=(12, 6))

    plt.plot(missile_x, missile_y, label="Offensive Missile")
    plt.plot(interceptor_x, interceptor_y, label="Interceptor")

    plt.scatter([env.target_x], [env.target_y], s=100, label="Target")

    plt.xlim(X_MIN, X_MAX)
    plt.ylim(Y_MIN, Y_MAX)

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")

    plt.title(title)
    plt.grid(True)
    plt.legend()

    plt.show()


def save_animation(frames, output_path="trajectory.gif"):

    imageio.mimsave(output_path, frames, fps=20)