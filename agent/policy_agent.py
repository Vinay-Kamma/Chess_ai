import torch
from torch.distributions import Categorical

class PolicyAgent:
    def __init__(self,policy_net):
        self.policy_net=policy_net

    def select_action(self,state_tensor,mask_tensor):
        logits = self.policy_net(state_tensor)

        masked_logits = logits.clone()
        masked_logits[mask_tensor==0]=-1e9

        probs = torch.softmax(masked_logits,dim=-1)

        dist = Categorical(probs)
        action = dist.sample()

        log_prob = dist.log_prob(action)

        return action.item(), log_prob