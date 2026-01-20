import torch
from  env.chess_env import ChessEnv
from agent.actor_critic_net import ActorCriticNet


env = ChessEnv()
state = env.reset()

action_size = len(env.action_space)
net = ActorCriticNet(action_size)

state_tensor = torch.tensor(state).unsqueeze(0)

policy_logits, value = net(state_tensor)


print("State shape:", state_tensor.shape)
print("Policy logits shape:", policy_logits.shape)
print("Value shape:", value.shape)
print("Value sample:", value.item())