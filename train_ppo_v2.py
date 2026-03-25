# PPO RL(Task 6)
#Marco Nasirpour


import time
from collections import deque
import numpy as np
import gymnasium as gym
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter


# Parameters
TOTAL_STEPS = 400_000         
ROLLOUT_LEN = 2048
EPOCHS = 5                     
MINIBATCH_SIZE = 256          
GAMMA = 0.99
LAMBDA = 0.95
LR = 1e-4                      
CLIP = 0.2
VF_COEF = 0.5
ENT_COEF = 0.005              
MAX_GRAD_NORM = 0.5
REWARD_CLIP = 1.0           
SEED = 1


# Helper Functions

#preprocess takes in the raw data from CarRacing, converts to grayscale, rezises the image, and stores that value.
def preprocess(obs_rgb):
    gray = cv2.cvtColor(obs_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return gray.astype(np.uint8)

#stackreset clears prev frames, preprocess first frame, duplicates it 4 times to then stack the frames.
frames = deque(maxlen=4)
def stackreset(obs):
    frames.clear()
    p = preprocess(obs)
    for x in range(4):
        frames.append(p)
    return np.stack(frames, axis=0)

#stackstep preprocess new frames, adds them to the buffer to be returned after.
def stackstep(obs):
    frames.append(preprocess(obs))
    return np.stack(frames, axis=0)


# CNN Actor-Critic network -> processes stacked image frames and outputs action logits and a value estimate.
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
        self.pi = nn.Sequential(
            nn.Linear(n, 256), nn.ReLU(),
            nn.Linear(256, n_actions)
        )
        self.v = nn.Sequential(
            nn.Linear(n, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        z = self.cnn(x)
        logits = self.pi(z)
        value = self.v(z).squeeze(1)
        return logits, value

#gae computes the advantages and returns which PPO uses to update the policy and value network.
def gae(rews, vals, dones, last_val):
    T = len(rews)
    adv = np.zeros(T, dtype=np.float32) #stores advantage for each timestep(was this action better or worse than expected)
    gae_val = 0.0
    for t in reversed(range(T)):
        if t == T - 1:
            next_val = last_val
        else:
            next_val = vals[t + 1]
        next_not_done = 1.0 - dones[t]
        delta = rews[t] + GAMMA * next_val * next_not_done - vals[t] # TD error ->delta_t = r_t + gamma * next_val - V(s_t)
        gae_val = delta + GAMMA * LAMBDA * next_not_done * gae_val # GAE -> A_t = delta_t + gamma * lambda * A_{t+1}
        adv[t] = gae_val
    ret = adv + vals #Q(s,a)=A(s,a)+V(s)
    return adv, ret


class PPO:
    def __init__(self):
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        #Create the racing env
        self.env = gym.make("CarRacing-v3", continuous=False, domain_randomize=False)
        obs, _ = self.env.reset(seed=SEED)

        #build PPO network
        self.n_actions = self.env.action_space.n
        self.net = Net(self.n_actions).to(self.device)
        self.opt = optim.Adam(self.net.parameters(), lr=LR)

        # Convert first stacked frame, keep track of parameters
        self.state = stackreset(obs)
        self.step_count = 0
        self.ep_return = 0.0
        self.ep_len = 0
        self.episode = 0

        #TesnorBoard
        run_name = time.strftime("ppo_carracing%Y%m%d_%H%M%S")
        self.writer = SummaryWriter(log_dir=f"runs/{run_name}")
        self.writer.add_text("info/env", "CarRacing-v3")
        self.writer.add_text("info/device", str(self.device))

    #get_action, current state inserted into network
    def get_action(self, state):
        
        with torch.no_grad():
            x = torch.from_numpy(state).float().unsqueeze(0).to(self.device) / 255.0
            logits, v = self.net(x)
            dist = Categorical(logits=logits)
            a = dist.sample()
            logp = dist.log_prob(a)

        action = int(a.item())
        logprob = float(logp.item())
        value = float(v.item())
        return action, logprob, value

    #Evalate a bach of states and actions
    def evaluate(self, S_t, A_t):
        logits, v = self.net(S_t)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(A_t)
        entropy = dist.entropy().mean()
        return v, logp, entropy

    #Collect a rollout from the env
    def rollout(self):
        S = np.zeros((ROLLOUT_LEN, 4, 84, 84), dtype=np.uint8)
        A = np.zeros((ROLLOUT_LEN,), dtype=np.int64)
        OLDLOGP = np.zeros((ROLLOUT_LEN,), dtype=np.float32)
        R = np.zeros((ROLLOUT_LEN,), dtype=np.float32)
        D = np.zeros((ROLLOUT_LEN,), dtype=np.float32)
        V = np.zeros((ROLLOUT_LEN,), dtype=np.float32)

        #collect single rollout from env
        for t in range(ROLLOUT_LEN):
            self.step_count += 1
            S[t] = self.state
            action, logp, val = self.get_action(self.state)
            A[t] = action
            OLDLOGP[t] = logp
            V[t] = val
            obs2, r, term, trunc, _ = self.env.step(action)
            done = term or trunc

            # clip reward for more stable PPO updates
            r_clipped = np.clip(r, -REWARD_CLIP, REWARD_CLIP)

            # store reward and done flag
            R[t] = float(r_clipped)
            if done:
                D[t] = 1.0
            else:
                D[t] = 0.0

            # keep logging the true environment return
            self.ep_return += r

            #Update epsiode reward/length 
            self.ep_len += 1
            self.state = stackstep(obs2)

            #if espidoe ends log the result and reset env
            if done:
                self.episode += 1
                self.writer.add_scalar("rollout/episode_return", self.ep_return, self.step_count)
                self.writer.add_scalar("rollout/episode_length", self.ep_len, self.step_count)
                self.writer.add_scalar("rollout/episode_return_by_episode", self.ep_return, self.episode)

                obs, _ = self.env.reset()
                self.state = stackreset(obs)
                self.ep_return = 0.0
                self.ep_len = 0
            #stop if training is done
            if self.step_count >= TOTAL_STEPS:
                break

        collected = t + 1
        return S[:collected], A[:collected], OLDLOGP[:collected], R[:collected], D[:collected], V[:collected]

    
    def learn(self):
        #train until steps is reached
        while self.step_count < TOTAL_STEPS:
            S, A, OLDLOGP, R, D, V = self.rollout()

            # Estimate value of the state
            with torch.no_grad():
                x = torch.from_numpy(self.state).float().unsqueeze(0).to(self.device) / 255.0
                _, last_v = self.net(x)
                last_val = float(last_v.item())

            # compute PPO advantages and returns
            adv, ret = gae(R, V, D, last_val)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # Convert arrays into PyTorch tensors
            S_t = torch.from_numpy(S).float().to(self.device) / 255.0
            A_t = torch.from_numpy(A).long().to(self.device)
            OLDLOGP_t = torch.from_numpy(OLDLOGP).float().to(self.device)
            ADV_t = torch.from_numpy(adv).float().to(self.device)
            RET_t = torch.from_numpy(ret).float().to(self.device)
            last_policy_loss = 0.0
            last_value_loss = 0.0
            last_entropy = 0.0

            # Run multiple PPO updates
            for _ in range(EPOCHS):
                v, logp, entropy = self.evaluate(S_t, A_t)

                #Compute PPO ratio
                ratio = torch.exp(logp - OLDLOGP_t)
                surr1 = ratio * ADV_t
                surr2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * ADV_t
                policy_loss = -(torch.min(surr1, surr2)).mean()
                value_loss = 0.5 * (RET_t - v).pow(2).mean()

                # Total PPO loss = policy loss + value loss - entropy bonus
                loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), MAX_GRAD_NORM)
                self.opt.step()

                #save new values
                last_policy_loss = float(policy_loss.item())
                last_value_loss = float(value_loss.item())
                last_entropy = float(entropy.item())

            #log data to TensorBoard
            self.writer.add_scalar("train/policy_loss", last_policy_loss, self.step_count)
            self.writer.add_scalar("train/value_loss", last_value_loss, self.step_count)
            self.writer.add_scalar("train/entropy", last_entropy, self.step_count)

        self.env.close()
        self.writer.close()
        torch.save(self.net.state_dict(), "ppo_model.pt")


def main():
    model = PPO()
    model.learn()


if __name__ == "__main__":
    main()