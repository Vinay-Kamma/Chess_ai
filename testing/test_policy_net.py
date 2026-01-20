import torch
from env.chess_env import ChessEnv
from agent.policy_net import PolicyNet
from agent.policy_agent import PolicyAgent

env = ChessEnv()
state = env.reset()

state_tensor = torch.tensor(state).unsqueeze(0)  # (1, 12, 8, 8)
mask = env.get_legal_action_mask()

mask_tensor = torch.tensor(mask).unsqueeze(0)
action_size = len(env.action_space)
net = PolicyNet(action_size)

agent = PolicyAgent(net)

action_idx, log_prob = agent.select_action(state_tensor,mask_tensor)

move = env.action_space[action_idx]





print("Selected move:", move)
print("Is legal:", move in env.board.legal_moves)
print("Log probability:", log_prob.item())