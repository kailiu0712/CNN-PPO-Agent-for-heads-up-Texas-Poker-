"""Local implementations of Table 2 representation comparisons."""
import torch
from torch import nn
from model import Policy


class NoHistory(Policy):
    def __init__(self):
        super().__init__(4)

    def forward(self,cards,hist,legal):
        # Preserve the street and position in the betting sequence via the
        # current action slot. Discard all prior actions and historical masks.
        h = torch.zeros_like(hist)
        used = hist[:,:,3].any(-1)
        idx = (used*torch.arange(24,device=hist.device)).amax(1)
        h[torch.arange(len(h)),idx,3] = legal.byte()
        return super().forward(cards,h,legal)


class SingleStream(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind=='vector':
            # Hole and board bitmaps plus 24 action indicator / size pairs.
            self.register_buffer('sizes',torch.tensor([0.,0.,0.,.5,.75,1.,1.5,2.,3.]))
            self.encoder = nn.Sequential(nn.Linear(152,448),nn.ReLU(),nn.Linear(448,444),
                                         nn.ReLU(),nn.Linear(444,256),nn.ReLU())
            n = 256
        else:
            # One shared CNN over 6 card planes + 24 padded betting planes.
            self.encoder = nn.Sequential(nn.Conv2d(30,16,3,padding=1),nn.ReLU(),
                        nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Flatten(),
                        nn.Linear(832,320),nn.ReLU(),nn.Linear(320,336),nn.ReLU())
            n = 336
        self.actor = nn.Linear(n,9)
        self.critic = nn.Linear(n,1)

    def forward(self,cards,hist,legal):
        if self.kind=='vector':
            # A completed slot without a raise is a call/check in live hands.
            actions = hist[:,:,2].float()
            x = torch.cat([cards[:,[0,4]].flatten(1).float(),
                           actions.sum(-1),actions@self.sizes],1)
        else:
            x = torch.cat([cards,nn.functional.pad(hist,(0,4))],1).float()
        z = self.encoder(x)
        return self.actor(z).masked_fill(~legal,-1e9),self.critic(z).flatten()


def alternative(state):
    if state=='no_history':
        return NoHistory()
    if state in ('joint','vector'):
        return SingleStream(state)
    raise ValueError(state)
