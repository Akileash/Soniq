import torch, torch.nn as nn
from soniq.rl.core import F_PAIR, F_CAND, F_GLOB, NC, NH


class Net(nn.Module):
    """Scores every candidate spot (and "stop", "listen again") from what each past hearing says about it."""

    def __init__(self, h=32, H=64):
        super().__init__()
        self.p1, self.p2 = nn.Linear(F_PAIR, h), nn.Linear(h, h)
        self.c1, self.c2, self.c3 = nn.Linear(2 * h + F_CAND + F_GLOB, H), nn.Linear(H, H), nn.Linear(H, 1)
        self.v1, self.v2, self.v3 = nn.Linear(F_GLOB + 6 + H, H), nn.Linear(H, H), nn.Linear(H, 1)

    def forward(self, pair, cand, glob, mask, priv):
        # only rows that hold a real hearing for a usable spot (about a fifth of them)
        B, C, H, _ = pair.shape
        use = (pair[..., 7] > 0) & mask[:, :, None]
        idx = use.reshape(-1).nonzero()[:, 0]
        y = torch.relu(self.p2(torch.relu(self.p1(pair.reshape(B * C * H, -1)[idx]))))
        to = idx // H
        tot = torch.zeros(B * C, y.shape[1]).index_add(0, to, y) / 4
        top = torch.zeros(B * C, y.shape[1]).scatter_reduce(0, to[:, None].expand_as(y), y, "amax", include_self=True)
        z = torch.cat([tot, top], -1).reshape(B, C, -1)
        g = glob[:, None].expand(-1, cand.shape[1], -1)
        y = torch.relu(self.c2(torch.relu(self.c1(torch.cat([z, cand, g], -1)))))
        logits = self.c3(y)[..., 0].masked_fill(~mask, -1e9)
        m = mask[..., None].float()
        v = self.v3(torch.relu(self.v2(torch.relu(self.v1(torch.cat([glob, priv, (y.detach() * m).sum(1) / m.sum(1)], -1))))))[:, 0]
        return logits, v
