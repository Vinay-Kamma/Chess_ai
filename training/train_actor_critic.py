import torch
import torch.optim as optim

from env.chess_env import ChessEnv
from agent.actor_critic_net import ActorCriticNet
from agent.actor_critic_agent import ActorCriticAgent

GAMMA = 0.99

def train(num_episodes=1000):
    env = ChessEnv()

    action_size = len(env.action_space)
    net = ActorCriticNet(action_size)
    agent = ActorCriticAgent(net)

    optimizer = optim.Adam(net.parameters(), lr=1e-4)

    for episode in range(num_episodes):
        state = env.reset()
        done = False

        episode_log_probs = []
        episode_values = []

        while not done:
            state_tensor = torch.tensor(state).unsqueeze(0)
            legal_mask = torch.tensor(env.get_legal_action_mask()).unsqueeze(0)

            action_idx, log_prob, value = agent.select_action(
                state_tensor, legal_mask
            )

            episode_log_probs.append(log_prob)
            episode_values.append(value)

            state, reward, done = env.step(action_idx)

        # Actor–Critic update
        actor_loss = 0
        critic_loss = 0

        for t, (log_prob, value) in enumerate(zip(episode_log_probs, episode_values)):
            discounted_return = (GAMMA ** (T - t - 1)) * reward
            advantage = discounted_return - value

            actor_loss += -log_prob * advantage.detach()
            critic_loss += advantage.pow(2)


        loss = actor_loss + critic_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % 2 == 0:
            print(
                f"Episode {episode} | "
                f"Reward: {reward} | "
                f"Moves: {len(episode_log_probs)} | "
                f"Loss: {loss.item():.3f}"
            )

if __name__ == "__main__":
    train(100)
