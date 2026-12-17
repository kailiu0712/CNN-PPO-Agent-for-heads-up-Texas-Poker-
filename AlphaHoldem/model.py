import torch
from torch import nn


class Policy(nn.Module):
    def __init__(self, width=1):
        super().__init__()
        # Shared convolution across suits, then symmetric pooling.
        self.suit = nn.Sequential(nn.Conv2d(6, 12, (1, 3), padding=(0, 1)), nn.ReLU(),
                                  nn.Conv2d(12, 8, 1), nn.ReLU())
        self.ranks = nn.Sequential(nn.Conv1d(14, 24, 3, padding=1), nn.ReLU(),
                                   nn.Flatten(), nn.Linear(312, 64*width), nn.ReLU())
        self.history = nn.Sequential(nn.Conv2d(24, 16, (4, 1)), nn.ReLU(),
                                     nn.Flatten(), nn.Linear(144, 48*width), nn.ReLU())
        self.body = nn.Sequential(nn.Linear(112*width, 96*width), nn.ReLU(),
                                  nn.Linear(96*width, 64*width), nn.ReLU())
        self.actor = nn.Linear(64*width, 9)
        self.critic = nn.Linear(64*width, 1)

    def forward(self, cards, hist, legal):
        c = cards.float()
        ranks = self.ranks(torch.cat((c.sum(2), self.suit(c).sum(2)), 1))
        x = self.body(torch.cat((ranks, self.history(hist.float())), 1))
        return self.actor(x).masked_fill(~legal, -1e9), self.critic(x).flatten()


def warm_start(net, count, epochs):
    from expert import dataset
    data = tuple(map(torch.from_numpy, dataset(count)))
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    for epoch in range(epochs):
        total = 0
        for idx in torch.randperm(len(data[0])).split(512):
            c, h, m, a = (x[idx] for x in data)
            logits, _ = net(c, h, m)
            loss = nn.functional.cross_entropy(logits, a.long())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        print("imitation", epoch+1, total/len(data[0]), flush=True)
    nn.init.zeros_(net.critic.weight)
    nn.init.zeros_(net.critic.bias)
