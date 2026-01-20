import torch
import  torch.optim as optim
import sys
import os

from env.chess_env import ChessEnv
from agent.policy_net import PolicyNet
from agent.policy_agent import PolicyAgent

def train(num_episodes=1000):
    env=ChessEnv()

    action_size= len(env.action_space)
    policy_net=PolicyNet(action_size)
    agent=PolicyAgent(policy_net)

    optimizer= optim.Adam(policy_net.parameters(),lr=1e-3)

    for episode in range(num_episodes):
        state = env.reset()
        done = False

        episode_log_probs = []

        while not done:
            state_tensor = torch.tensor(state).unsqueeze(0)
            mask = env.get_legal_action_mask()
            mask_tensor = torch.tensor(mask).unsqueeze(0)

            action_idx, log_prob = agent.select_action(state_tensor,mask_tensor)

            episode_log_probs.append(log_prob)

            state, reward, done = env.step(action_idx)

        loss =0
        for log_prob in episode_log_probs:
            loss += -log_prob * reward

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % 2 ==0:
            print(
                f'episode {episode}\t | '
                f'reward: {reward:.2f}\t | '
                f'moves: {len(episode_log_probs)} | ',
                f'loss: {loss.item():.4f}'
            )


if __name__ == "__main__":
    train(15)

