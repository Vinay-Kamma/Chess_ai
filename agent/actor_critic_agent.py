import torch
from torch.distributions import Categorical


class ActorCriticAgent:
    def __init__(self, actor_critic_net):
        self.actor_critic_net = actor_critic_net

    def select_action(self,state_tensor,mask_tensor):
        policy_logits, value = self.actor_critic_net(state_tensor)

        masked_logits = policy_logits.clone()
        masked_logits[mask_tensor==0]=-1e9

        probs = torch.softmax(masked_logits,dim=-1)

        dist = Categorical(probs)

        action = dist.sample()

        log_prob = dist.log_prob(action) 

        return action.item(), log_prob, value.squeeze()
    