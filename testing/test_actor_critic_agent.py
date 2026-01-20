import torch

from env.chess_env import ChessEnv
from agent.actor_critic_net import ActorCriticNet
from agent.actor_critic_agent import ActorCriticAgent

env = ChessEnv()
state = env.reset()

state_tensor = torch.tensor(state).unsqueeze(0)
action_size= len(env.action_space)
mask = env.get_legal_action_mask()
mask_tensor = torch.tensor(mask).unsqueeze(0)
net = ActorCriticNet(action_size)

agent = ActorCriticAgent(net)

action_idx,log_prob,value = agent.select_action(state_tensor,mask_tensor)

move = env.action_space[action_idx]

print("Selected move:", move)
print("Is legal:", move in env.board.legal_moves)
print("Log prob:", log_prob.item())
print("Value:", value.item())