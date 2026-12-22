"""Policy/value network.

Training uses PyTorch. Self-play and play use a NumPy copy of the same weights:
for a network this small, evaluating one position in NumPy takes microseconds,
while a PyTorch/GPU call costs far more in overhead.
"""

from __future__ import annotations

import numpy as np

from .engine import Rules, State

BUCKETS = 16          # one-hot pit counts 0..15 (15 = "15 or more")
VERSION = 2           # 1: fixed rows, policy over own row (before houses could change hands)
                      # 2: board read from the mover's first house round, ownership per pit,
                      #    policy over house numbers 0..2*pits-1


def input_size(rules: Rules, version: int = VERSION) -> int:
    per_pit = BUCKETS + 1 if version == 1 else BUCKETS + 2
    return 2 * rules.pits * per_pit + 3


def policy_size(rules: Rules, version: int = VERSION) -> int:
    return rules.pits if version == 1 else 2 * rules.pits


def encode(state: State, version: int = VERSION) -> np.ndarray:
    """Features from the point of view of the player to move.

    Version 2 reads the board round from the mover's first house, so feature k is
    the mover's house number k while k < their number of houses.
    """
    r = state.rules
    n = r.pits
    n2 = 2 * n
    me = state.to_move
    board = state.board
    if version == 1:
        order = list(range(me * n, me * n + n)) + list(range((1 - me) * n, (1 - me) * n + n))
    else:
        mine = state.houses(me)
        start = mine[0] if mine else 0
        order = [(start + k) % n2 for k in range(n2)]
    x = np.zeros(input_size(r, version), dtype=np.float32)
    total = r.total_seeds
    for k, i in enumerate(order):
        c = board[i]
        x[k * BUCKETS + min(c, BUCKETS - 1)] = 1.0
        x[n2 * BUCKETS + k] = c / r.seeds / 4.0
        if version != 1 and state.owners[i] == me:
            x[n2 * (BUCKETS + 1) + k] = 1.0
    tail = n2 * (BUCKETS + 1 if version == 1 else BUCKETS + 2)
    x[tail] = state.scores[me] / total
    x[tail + 1] = state.scores[1 - me] / total
    x[tail + 2] = state.move_count / r.max_moves
    return x


class NumpyNet:
    """Forward pass of PolicyValueNet using plain NumPy."""

    def __init__(self, weights: dict):
        self.version = weights.get("_version", 1)
        self.layers = [(weights[f"body.{i}.weight"].T.copy(), weights[f"body.{i}.bias"])
                       for i in range(0, 2 * weights["_depth"], 2)]
        self.pw, self.pb = weights["policy.weight"].T.copy(), weights["policy.bias"]
        self.vw, self.vb = weights["value.weight"].T.copy(), weights["value.bias"]

    def __call__(self, x: np.ndarray):
        h = x
        for w, b in self.layers:
            h = np.maximum(h @ w + b, 0.0)
        logits = h @ self.pw + self.pb
        value = np.tanh(h @ self.vw + self.vb)
        return logits, value


class UniformNet:
    """Stand-in before any training: uniform policy, value 0."""

    version = VERSION

    def __init__(self, rules: Rules):
        self.n = policy_size(rules)

    def __call__(self, x):
        return np.zeros(self.n, dtype=np.float32), np.zeros(1, dtype=np.float32)


# --------------------------------------------------------------------------- torch side

def build_torch_net(rules: Rules, hidden: int = 256, depth: int = 3, version: int = VERSION):
    import torch.nn as nn

    class PolicyValueNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers, d = [], input_size(rules, version)
            for _ in range(depth):
                layers += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            self.body = nn.Sequential(*layers)
            self.policy = nn.Linear(hidden, policy_size(rules, version))
            self.value = nn.Linear(hidden, 1)
            self.depth = depth
            self.version = version

        def forward(self, x):
            h = self.body(x)
            return self.policy(h), self.value(h).tanh().squeeze(-1)

    return PolicyValueNet()


def torch_to_numpy(net) -> dict:
    w = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    w["_depth"] = net.depth
    w["_version"] = getattr(net, "version", 1)
    return w


def save_checkpoint(path, net, rules: Rules, meta: dict):
    import torch
    torch.save({"state_dict": net.state_dict(), "rules": rules.to_dict(),
                "hidden": net.policy.in_features, "depth": net.depth,
                "version": getattr(net, "version", 1), "meta": meta}, path)


def load_checkpoint(path):
    """Returns (torch_net, rules, meta)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    rules = Rules.from_dict(ck["rules"])
    net = build_torch_net(rules, ck["hidden"], ck["depth"], ck.get("version", 1))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, rules, ck.get("meta", {})


def load_numpy_net(path):
    """Returns (NumpyNet, rules, meta) — no PyTorch needed at play time beyond loading."""
    net, rules, meta = load_checkpoint(path)
    return NumpyNet(torch_to_numpy(net)), rules, meta
