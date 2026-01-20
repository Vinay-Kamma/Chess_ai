import torch
import torch.nn as nn
import torch.nn.functional as F

class ActorCriticNet(nn.Module):
    def __init__(self,action_size):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=12,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.fc = nn.Linear(64*8*8,256)

        self.policy_head = nn.Linear(256,action_size)
        self.value_head = nn.Linear(256,1)

    def forward(self,x):
        x=F.relu(self.conv1(x))
        x=F.relu(self.conv2(x))
        x=x.view(x.size(0),-1)
        x=F.relu(self.fc(x))

        policy_logits=self.policy_head(x)
        value = self.value_head(x)

        return policy_logits,value
        