import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUNet(nn.Module):
    """Baseline: cuDNN GRU, zero initial state, linear head."""
    def __init__(self, din, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(din, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.out(self.rnn(x)[0]).squeeze(-1)


def _g(x):                      # positive activation of minGRU (Feng et al. 2024): x + 0.5 for x >= 0, sigmoid(x) otherwise
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def _log_g(x):
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))


class MinGRU(nn.Module):
    """minGRU: z_t = sigmoid(W_z x_t), h~_t = g(W_h x_t), h_t = (1 - z_t) h_{t-1} + z_t h~_t, h_0 = 0.5 (constant), no reset gate, gates independent of the hidden state.
    Training on windows: log-space parallel scan (Heinsen); evaluation on a whole sequence: the exact sequential recurrence (a log-space scan over 10 000 steps loses float32 precision)."""
    def __init__(self, din, hidden=64):
        super().__init__()
        self.lin = nn.Linear(din, 2 * hidden)
        self.hidden = hidden

    def parallel(self, x):
        k, hp = self.lin(x).chunk(2, dim=-1)
        log_z, log_1mz, log_h = -F.softplus(-k), -F.softplus(k), _log_g(hp)
        a = F.pad(torch.cumsum(log_1mz, dim=1), (0, 0, 1, 0))                      # (B, T+1, H), a_0 = 0
        lv = torch.cat([torch.full_like(log_z[:, :1], 0.5).log(), log_z + log_h], dim=1)
        return torch.exp(a + torch.logcumsumexp(lv - a, dim=1))[:, 1:]

    def sequential(self, x):
        k, hp = self.lin(x).chunk(2, dim=-1)
        z, ht = torch.sigmoid(k), _g(hp)
        h = torch.full_like(z[:, 0], 0.5); out = []
        for t in range(x.shape[1]):
            h = (1 - z[:, t]) * h + z[:, t] * ht[:, t]
            out.append(h)
        return torch.stack(out, dim=1)


class MinGRUNet(nn.Module):
    def __init__(self, din, hidden=64):
        super().__init__()
        self.rnn = MinGRU(din, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, mode="parallel"):
        h = self.rnn.parallel(x) if mode == "parallel" else self.rnn.sequential(x)
        return self.out(h).squeeze(-1)
