"""Self-play and evaluation workers (run in separate processes)."""

from __future__ import annotations

import numpy as np

from .engine import Rules, State, play, result_for
from .mcts import MCTS
from .net import NumpyNet, UniformNet, encode
from .players import MinimaxPlayer, match


def _net(weights, rules):
    return NumpyNet(weights) if weights is not None else UniformNet(rules)


def random_start(rules: Rules, rng) -> State:
    """A round opening with a random split of houses (1..2n-1 for player 1), placed anywhere, random first player."""
    n2 = 2 * rules.pits
    h0 = int(rng.integers(1, n2))
    start = int(rng.integers(n2))
    owners = [1] * n2
    for i in range(h0):
        owners[(start + i) % n2] = 0
    return State.initial(rules, first=int(rng.integers(2)), owners=owners)


def selfplay_worker(task):
    """Play games against itself. Returns (samples, game_stats).

    A fraction `uneven` of the games start from a random split of houses, as in later rounds of a match.
    """
    weights, rules_d, games, sims, temp_moves, seed = task[:6]
    uneven = task[6] if len(task) > 6 else 0.0
    rules = Rules.from_dict(rules_d)
    rng = np.random.default_rng(seed)
    mcts = MCTS(_net(weights, rules), sims=sims, rng=rng)
    xs, pis, zs, stats = [], [], [], []
    for _ in range(games):
        s = random_start(rules, rng) if rng.random() < uneven else State.initial(rules)
        hist = []
        while not s.over:
            root = mcts.search(s, noise=True)
            hist.append((encode(s, mcts.net.version), MCTS.visit_policy(root, mcts.net_policy_size), s.to_move))
            temp = 1.0 if s.move_count < temp_moves else 0.0
            s = play(s, mcts.choose(root, temp))
        for x, pi, player in hist:
            xs.append(x)
            pis.append(pi)
            zs.append(result_for(s, player))
        stats.append({"winner": s.winner, "length": s.move_count, "scores": s.scores[:],
                      "move_limit": s.end_reason == "move limit reached"})
    return (np.array(xs), np.array(pis), np.array(zs, dtype=np.float32)), stats


class _AZ:
    def __init__(self, weights, rules, sims, seed):
        self.mcts = MCTS(_net(weights, rules), sims=sims, rng=np.random.default_rng(seed))

    def choose(self, s):
        return self.mcts.choose(self.mcts.search(s)), {}


def eval_worker(task):
    """Play the network against a baseline. Returns (opponent, az_wins, opp_wins, draws)."""
    weights, rules_d, opponent, games, sims, seed = task
    rules = Rules.from_dict(rules_d)
    opp = MinimaxPlayer(1 if opponent == "greedy" else int(opponent.split("-")[1]), seed)
    return (opponent, *match(_AZ(weights, rules, sims, seed), opp, rules, games))
