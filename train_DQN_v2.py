# DQN RL (Task 7)
# Marco Nasirpour

import time
from collections import deque
import random
import numpy as np
import gymnasium as gym
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter


# Parameters
TOTAL_STEPS = 300_000         
GAMMA = 0.99
LR = 5e-5                      
BATCH_SIZE = 64                
BUFFER_SIZE = 200_000
TRAIN_START = 20_000
LEARN_EVERY = 4
TARGET_UPDATE = 5_000         
EPS_START = 1.0
EPS_END = 0.10                
EPS_DECAY_STEPS = 200_000      
REWARD_CLIP = 1.0             
SEED = 1


# Helper Functions

# preprocess takes the raw CarRacing frame, converts it to grayscale, resizes it to 84x84, and stores it as uint8.
def preprocess(obs_rgb):
    gray = cv2.cvtColor(obs_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return gray.astype(np.uint8)


# stackreset clears previous frames, preprocesses the first frame, duplicates it 4 times, then stacks the frames.
frames = deque(maxlen=4)

def stackreset(obs):
    frames.clear()
    p = preprocess(obs)
    for _ in range(4):
        frames.append(p)
    return np.stack(frames, axis=0)


# stackstep preprocesses the new frame, adds it to the buffer, and returns the stacked state.
def stackstep(obs):
    frames.append(preprocess(obs))
    return np.stack(frames, axis=0)


# linearly decreases epsilon for epsilon-greedy action selection.
def linear_epsilon(step):
    if step >= EPS_DECAY_STEPS:
        return EPS_END
    return EPS_START + (EPS_END - EPS_START) * (step / EPS_DECAY_STEPS)


# CNN Q-network -> processes stacked image frames and outputs Q-values for each discrete action.
class Net(nn.Module):
    def __init__(self, n_actions):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
            nn.Flatten()
        )

        with torch.no_grad():
            n = self.cnn(torch.zeros(1, 4, 84, 84)).shape[1]

        self.q = nn.Sequential(
            nn.Linear(n, 512), nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        z = self.cnn(x)
        q_values = self.q(z)
        return q_values


# ReplayBuffer stores transitions so DQN can learn from past experience.
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def add(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return s, a, r, s2, d

    def __len__(self):
        return len(self.buf)


class DQN:
    def __init__(self):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        self.device = torch.device("cpu")
        #Create the racing env
        self.env = gym.make("CarRacing-v3", continuous=False, domain_randomize=False)
        obs, _ = self.env.reset(seed=SEED)

        self.n_actions = self.env.action_space.n

        # Q-network
        self.q = Net(self.n_actions).to(self.device)
        self.qt = Net(self.n_actions).to(self.device)
        self.qt.load_state_dict(self.q.state_dict())
        self.qt.eval()

        self.opt = optim.Adam(self.q.parameters(), lr=LR)
        self.rb = ReplayBuffer(BUFFER_SIZE)

        self.state = stackreset(obs)

        self.step_count = 0
        self.ep_return = 0.0
        self.ep_len = 0
        self.episode = 0

        run_name = time.strftime("dqn_carracing%Y%m%d_%H%M%S")
        self.writer = SummaryWriter(log_dir=f"runs/{run_name}")
        self.writer.add_text("info/env", "CarRacing-v3")
        self.writer.add_text("info/device", str(self.device))

    def get_action(self, state):
        # Take a random action with probability epsilon if not then perform greedy Q action.
        epsilon = linear_epsilon(self.step_count)
        if random.random() < epsilon:
            action = self.env.action_space.sample()
        else:
            with torch.no_grad():
                x = torch.from_numpy(state).float().unsqueeze(0).to(self.device) / 255.0
                q_values = self.q(x)
                action = int(q_values.argmax(dim=1).item())

        return action, epsilon

    def rollout_step(self):
        # Take one step in the env and store the transition in memory.
        self.step_count += 1
        action, epsilon = self.get_action(self.state)
        obs2, r, term, trunc, _ = self.env.step(action)
        done = term or trunc
        next_state = stackstep(obs2)
        r_clipped = np.clip(r, -REWARD_CLIP, REWARD_CLIP)
        self.rb.add(self.state, action, r_clipped, next_state, done)
        self.ep_return += r

        self.ep_len += 1
        self.state = next_state

        self.writer.add_scalar("train/epsilon", epsilon, self.step_count)

        if done:
            self.episode += 1
            self.writer.add_scalar("rollout/episode_return", self.ep_return, self.step_count)
            self.writer.add_scalar("rollout/episode_length", self.ep_len, self.step_count)
            self.writer.add_scalar("rollout/episode_return_by_episode", self.ep_return, self.episode)

            obs, _ = self.env.reset()
            self.state = stackreset(obs)
            self.ep_return = 0.0
            self.ep_len = 0

    def learn_step(self):
        # Sample some data and run a DQN update.
        if self.step_count <= TRAIN_START:
            return

        if self.step_count % LEARN_EVERY != 0:
            return

        if len(self.rb) < BATCH_SIZE:
            return

        S, A, R, S2, D = self.rb.sample(BATCH_SIZE)

        S = torch.from_numpy(S).float().to(self.device) / 255.0
        S2 = torch.from_numpy(S2).float().to(self.device) / 255.0
        A = torch.from_numpy(A).long().to(self.device)
        R = torch.from_numpy(R).float().to(self.device)
        D = torch.from_numpy(D.astype(np.float32)).float().to(self.device)

        # Q(s,a) from the online network for the chosen actions
        qsa = self.q(S).gather(1, A.unsqueeze(1)).squeeze(1)

        # Bellman target -> r + gamma * max_a' Q_target(s', a')
        # Double DQN target now.
        with torch.no_grad():
            next_actions = self.q(S2).argmax(dim=1, keepdim=True)
            next_q = self.qt(S2).gather(1, next_actions).squeeze(1)
            target = R + GAMMA * (1.0 - D) * next_q

        loss = nn.functional.smooth_l1_loss(qsa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        self.writer.add_scalar("train/loss", float(loss.item()), self.step_count)
        self.writer.add_scalar("train/q_mean", float(qsa.mean().item()), self.step_count)
        self.writer.add_scalar("train/target_mean", float(target.mean().item()), self.step_count)

    def update_target(self):
        # Periodically copy the network.
        if self.step_count % TARGET_UPDATE == 0:
            self.qt.load_state_dict(self.q.state_dict())

    def learn(self):
        # Main DQN training loop
        while self.step_count < TOTAL_STEPS:
            self.rollout_step()
            self.learn_step()
            self.update_target()

        self.env.close()
        self.writer.close()
        torch.save(self.q.state_dict(), "dqn_model.pt")


def main():
    model = DQN()
    model.learn()


if __name__ == "__main__":
    main()