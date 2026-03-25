import os
import gymnasium as gym

os.environ.setdefault("MPLCONFIGDIR", "/workspace/.cache/matplotlib")
os.makedirs("/workspace/.cache/matplotlib", exist_ok=True)

import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecTransposeImage
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.logger import configure

LOG_DIR  = "/workspace/logs/carracing_ppo"
TB_ROOT  = "/workspace/tb/carracing_ppo"
RUN_DIR  = os.path.join(TB_ROOT, "run1")

def make_env():
    def _init():
        env = gym.make("CarRacing-v3", domain_randomize=True)
        env.reset(options={"randomize": True})
        env = Monitor(env, LOG_DIR)
        return env
    return _init

def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(RUN_DIR, exist_ok=True)

    vec_env = DummyVecEnv([make_env()])
    vec_env = VecMonitor(vec_env)
    vec_env = VecTransposeImage(vec_env)

    model = PPO(
        "CnnPolicy",
        vec_env,
        verbose=1,
        device="auto",
        n_steps=256,
        batch_size=64,
    )

    model.set_logger(configure(RUN_DIR, ["stdout", "tensorboard"]))

    model.learn(total_timesteps=100_000, log_interval=1)
    model.save("/workspace/ppo_carracing")

    x, y = ts2xy(load_results(LOG_DIR), "timesteps")
    plt.figure()
    plt.plot(x, y)
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward")
    plt.title("PPO on CarRacing-v3 (domain_randomize)")
    plt.savefig("/workspace/carracing_reward.png", dpi=200)

    vec_env.close()

if __name__ == "__main__":
    main()
