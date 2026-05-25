from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
# from stable_baselines3.common.callbacks import BaseCallback

from env import MissileEnv
from visualize import plot_trajectory
from evaluate import evaluate_model
from config import *


# class TrajectoryCallback(BaseCallback):

#     def __init__(self, plot_interval=25):
#         super().__init__()
#         self.plot_interval = plot_interval
#         self.episode_count = 0

#     def _on_step(self):

#         infos = self.locals.get("infos", [])

#         for info in infos:

#             if "episode" in info:
#                 self.episode_count += 1

#                 if self.episode_count % self.plot_interval == 0:

#                     env = self.training_env.envs[0].unwrapped
#                         ## DELTED FOR SIMPLICITY
#                     # plot_trajectory(
#                     #     env,
#                     #     title=f"Training Episode {self.episode_count}"
#                     # )

#         return True


if __name__ == "__main__":

    env = MissileEnv(curriculum_stage=2)
    env = Monitor(env)

    model = PPO(
        "MlpPolicy",
        env,
        device="cuda",
        **PPO_KWARGS
    )

    TRAIN_CHUNK = 200_000

    current_steps = 0

    while current_steps < TOTAL_TIMESTEPS:

        model.learn(
            total_timesteps=TRAIN_CHUNK,
            reset_num_timesteps=False,
            progress_bar=True,
        )

        current_steps += TRAIN_CHUNK

        print(f"\nCompleted {current_steps} timesteps\n")

        evaluate_model(
            model,
            episodes=1,
            render=True,
        )

    model.save("ppo_missile")

    evaluate_model(
        model,
        episodes=EVAL_EPISODES,
        render=True,
    )