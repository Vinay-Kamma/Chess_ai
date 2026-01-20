import torch
from torch.distributions import Categorical

class EvalActorCritic:
    def __init__(self, actor_critic_net):
        self.actor_critic_net=actor_critic_net

    @torch.no_grad()
    def select_action(self, state_tensor, mask_tensor, temperature=0.2):
        policy_logits, _ = self.actor_critic_net(state_tensor)

        masked_logits = policy_logits.clone()
        masked_logits[mask_tensor == 0] = -1e9

        if temperature <= 0:
            # Pure greedy
            action = torch.argmax(masked_logits, dim=-1)
            return action.item()

        # Temperature scaling
        scaled_logits = masked_logits / temperature
        probs = torch.softmax(scaled_logits, dim=-1)

        action = torch.argmax(probs, dim=-1)
        return action.item()
