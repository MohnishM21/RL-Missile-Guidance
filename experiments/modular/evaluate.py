import numpy as np

from env import MissileEnv
from visualize import plot_trajectory
from config import *


def evaluate_model(model, episodes=50, render=True):

    env = MissileEnv(curriculum_stage=2)

    results = {
        "target_hit": 0,
        "intercepted": 0,
        "crashed": 0,
        "timeout": 0,
        "out_of_bounds": 0,
    }

    for ep in range(episodes):

        obs, _ = env.reset()

        done = False

        while not done:

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

        result = info["result"]
        results[result] += 1

        if render:
            plot_trajectory(env, title=f"Episode {ep+1}: {result}")

    print("\n==============================")
    print("FINAL EVALUATION")
    print("==============================")

    for k, v in results.items():
        print(f"{k}: {v}")

    hit_probability = results["target_hit"] / episodes

    print(f"\nHit Probability: {100*hit_probability:.2f}%")