# RL Missile Guidance: learning to evade an interceptor and hit a target

**A PPO agent learns to steer a supersonic missile 50 km to a ground target while an interceptor chases it, in a flight-dynamics environment written from scratch.**

<p align="center">
  <img src="media/flat_ppo_training.gif" alt="Missile (solid) and interceptor (dashed) trajectories as training progresses" width="85%">
</p>

<p align="center"><sub>Missile (solid) and interceptor (dashed) trajectories at successive points in training.</sub></p>

## Results so far

![Trajectories every 20k training steps](media/flat_ppo_trajectories.png)

- **Flat PPO learns the task in 100k steps.** At 20k and 40k steps the policy climbs to about 13 km and flies out of bounds at 60 km downrange. At 60k and 80k it dives but lands 3–6 km short. By 100k steps the missile reaches the target, and the interceptor's turn falls behind it.
- **The hierarchical version does not work yet.** ([plot](media/hppo_trajectories.png)) After 200k selector steps, the high-level policy chooses the guidance agent every time and never switches to evasion. Late-training trajectories climb away from the target. Fixing this collapse is the first item on the roadmap.
- **Not yet measured:** hit and intercept rates over many randomized episodes, and a comparison with proportional navigation. Until those exist, the plots above are single evaluation episodes, not statistics.

## Key features

- **Flight dynamics from scratch.** Longitudinal point-mass model with pitch dynamics: state `x, z, V, γ, θ, q`, integrated with SciPy's RK45 at 0.1 s.
- **Aerodynamics.** Lift uses thin-airfoil theory below Mach 1 (`2πα`) and the supersonic linear result above it (`4α/√(M²−1)`). Drag is a parabolic polar, and angle of attack is limited to ±45°.
- **Pitch-rate action.** The agent commands a pitch rate of up to ±30°/s, and a proportional torque loop tracks it.
- **Adversary.** A 350 kg interceptor launches at 45° from a random point 15–35 km downrange and flies PD pursuit toward the missile.
- **Reward.** Dense progress toward the target, a bonus for opening distance from the interceptor when it is within 5 km, a small penalty on pitch rate, and terminal rewards: +30 for reaching within 500 m of the target, −20 for interception (within 15 m), −10 for leaving the flight envelope.
- **Hierarchical PPO.** A reimplementation of Yan et al. (2022). A guidance agent and an evasion agent are trained separately, then frozen, and a discrete selector learns when to hand control to each.
- **Training visualization.** A callback records an evaluation episode during training and renders the trajectory plot and GIF shown above.

## Tech stack

| Part | Tools |
|---|---|
| Environment | Gymnasium (custom `gym.Env`), NumPy, SciPy (RK45) |
| Learning | Stable-Baselines3 PPO, PyTorch |
| Logging and plots | TensorBoard, Matplotlib, Pillow |

## Setup

```bash
git clone https://github.com/MohnishM21/RL-Missile-Guidance.git
cd RL-Missile-Guidance
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Train the flat PPO agent** (100k steps; resumes from a saved model if one exists):

```bash
python flat_ppo/train.py
tensorboard --logdir ppo_missile_tensorboard67
```

**Train the hierarchical agent** (guidance 500k steps, evasion 500k, selector 200k):

```bash
python hierarchical/train_hppo.py
tensorboard --logdir hrl_missile_tensorboard
```

Both scripts write a trajectory plot and a training GIF when they finish.

## Repository layout

```
flat_ppo/train.py            single-agent PPO environment and training
hierarchical/train_hppo.py   H-PPO: guidance, evasion and selector agents
hierarchical/models/         trained guidance, evasion and selector policies
experiments/                 earlier iterations (rl_v1 to rl_v5, variants, a modular rewrite)
models/                      trained flat-PPO checkpoints from those iterations
media/                       GIFs and plots used in this README, plus earlier outputs
requirements.txt
```

## Roadmap

- [ ] Evaluate both agents over 500 randomized episodes and report hit, intercept and out-of-bounds rates
- [ ] Add a proportional-navigation baseline in the same environment
- [ ] Fix the selector collapse in H-PPO (selector entropy bonus, or reward the switch to evasion when the interceptor closes)
- [ ] Randomize the missile's launch state as well as the interceptor's
- [ ] Fix seeds and save configs so every plot can be reproduced from one command
- [ ] Extend to 3D dynamics

## Reference

M. Yan et al., "A hierarchical reinforcement learning method for missile evasion and guidance," *Scientific Reports* 12, 18888 (2022). https://doi.org/10.1038/s41598-022-21756-6
