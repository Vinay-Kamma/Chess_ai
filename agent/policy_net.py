import torch
import torch.nn as nn
import torch.nn.functional as F

class PolicyNet(nn.Module):
    def __init__(self, action_size):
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

        self.fc= nn.Linear(64*8*8,action_size)

    def forward(self,x):

        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x=F.relu(x)
        x=x.view(x.size(0),-1)
        logits=self.fc(x)

        return logits
    
