"""Which simple rules of thumb hold up against the AI?

    .venv/bin/python strategy.py --games 3000 --sims 200            # every rule vs the AI
    .venv/bin/python strategy.py --games 200 --only small,net       # a quick check of a few rules

Every rule player looks only at its own possible moves and picks by a short list of
preferences, breaking ties at random. "No counting" rules can be followed at a glance;
"counting" rules need you to work out where your seeds go (captures, gifts, relays),
which is fully predictable. Each rule plays round 1 (6 houses each) against the AI,
moving first in half the games. A separate AI-vs-AI run records which kinds of moves
the AI itself prefers. Results go to analysis/strategy_results.json and are printed.
"""

import argparse
import json
import os
import random
import statistics
import time
from multiprocessing import Pool

import numpy as np

from nchoro.engine import Rules, State, legal_moves, play
from nchoro.mcts import MCTS
from nchoro.net import load_numpy_net

# --------------------------------------------------------------------------- move features

def features(s: State, m: int) -> dict:
    """What a human could see or count about move m (house number m, from the mover's first house)."""
    me, them = s.to_move, 1 - s.to_move
    houses = s.houses(me)
    pit = houses[m]
    trace = []
    t = play(s, m, trace)
    took = [0, 0]
    for e in trace:
        if e["type"] == "capture" and e.get("why") != "leftover":
            took[e["player"]] += e["count"]
    laps = sum(e["type"] == "pickup" for e in trace)
    my_h, opp_h = t.houses(me), t.houses(them)
    seeds_after = lambda hs: sum(t.board[i] for i in hs)
    f = {
        "seeds": s.board[pit],
        "k": m,                                   # 0 = first (upstream) house, nh-1 = last house
        "outer": m in (0, len(houses) - 1),
        "three": s.board[pit] == 3,
        "mine": took[me],
        "theirs": took[them],
        "net": took[me] - took[them],
        "gift": took[them] > 0,
        "laps": laps,
        "extra": (not t.over) and t.to_move == me,   # opponent has nothing left: you move again
        "opp_seeds": seeds_after(opp_h),
        "my_seeds": seeds_after(my_h),
        "my3": sum(t.board[i] == 3 for i in my_h),   # your traps: an opponent seed there gives you 4
        "opp3": sum(t.board[i] == 3 for i in opp_h),
        "opp_empty": sum(t.board[i] == 0 for i in opp_h),
        "final": t.scores[me] - t.scores[them] if t.over else None,
    }
    return f, t


def reply_threat(t: State, me: int) -> int:
    """Best net capture the opponent can make with their next move (0 if it is your move again or the round is over)."""
    if t.over or t.to_move == me:
        return 0
    best = -99
    for m in legal_moves(t):
        trace = []
        play(t, m, trace)
        net = sum(e["count"] if e["player"] == t.to_move else -e["count"]
                  for e in trace if e["type"] == "capture")
        best = max(best, net)
    return max(best, 0)


# --------------------------------------------------------------------------- the rules
# Each rule: (description, needs counting?, list of (key, "max"|"min")). Keys are features above,
# plus "careful" = net capture minus the opponent's best reply (two moves of counting).

RULES = {
    "random":        ("Any move at random", False, []),
    # no counting
    "small":         ("Play your house with the fewest seeds", False, [("seeds", "min")]),
    "big":           ("Play your house with the most seeds", False, [("seeds", "max")]),
    "first-house":   ("Play the first house you own (leftmost on your row)", False, [("k", "min")]),
    "last-house":    ("Play the last house you own (rightmost on your row)", False, [("k", "max")]),
    "inner":         ("Never play your two end houses if you can help it", False, [("outer", "min")]),
    "outer":         ("Prefer your two end houses", False, [("outer", "max")]),
    "keep-3s":       ("Never play a house holding exactly 3", False, [("three", "min")]),
    "keep-3s+small": ("Never play a 3; otherwise your smallest house", False, [("three", "min"), ("seeds", "min")]),
    "keep-3s+big":   ("Never play a 3; otherwise your biggest house", False, [("three", "min"), ("seeds", "max")]),
    # one move of counting
    "greedy":        ("Take the biggest capture for yourself", True, [("mine", "max")]),
    "net":           ("Biggest capture minus what you hand over", True, [("net", "max")]),
    "no-gifts":      ("Never hand your opponent a 4", True, [("gift", "min")]),
    "long-relay":    ("Make the longest relay", True, [("laps", "max")]),
    "starve":        ("Leave your opponent as few seeds as possible", True, [("opp_seeds", "min")]),
    "hoard":         ("Keep as many seeds on your side as possible", True, [("my_seeds", "max")]),
    "traps":         ("Leave as many 3s on your side as possible", True, [("my3", "max")]),
    "extra-turn":    ("Empty your opponent's side so you move again", True, [("extra", "max")]),
    # combinations
    "net+small":     ("Best net capture; then your smallest house", True, [("net", "max"), ("seeds", "min")]),
    "net+big":       ("Best net capture; then your biggest house", True, [("net", "max"), ("seeds", "max")]),
    "net+starve":    ("Best net capture; then starve your opponent", True, [("net", "max"), ("opp_seeds", "min")]),
    "net+hoard":     ("Best net capture; then keep seeds on your side", True, [("net", "max"), ("my_seeds", "max")]),
    "net+traps":     ("Best net capture; then keep 3s on your side", True, [("net", "max"), ("my3", "max")]),
    "net+relay":     ("Best net capture; then the longest relay", True, [("net", "max"), ("laps", "max")]),
    "net+keep-3s":   ("Best net capture; then don't play a 3", True, [("net", "max"), ("three", "min")]),
    "extra+net+small": ("Take an extra turn if you can; then best net; then smallest", True,
                        [("extra", "max"), ("net", "max"), ("seeds", "min")]),
    # two moves of counting
    "careful":       ("Best net capture after the opponent's best reply", True, [("careful", "max")]),
    "careful+small": ("Careful; then your smallest house", True, [("careful", "max"), ("seeds", "min")]),
    "careful+starve": ("Careful; then starve your opponent", True, [("careful", "max"), ("opp_seeds", "min")]),
}


class RulePlayer:
    def __init__(self, name, seed):
        self.name = name
        self.keys = RULES[name][2]
        self.rng = random.Random(seed)
        self.need_careful = any(k == "careful" for k, _ in self.keys)

    def choose(self, s: State) -> int:
        moves = legal_moves(s)
        if len(moves) == 1 or not self.keys:
            return self.rng.choice(moves)
        scored = []
        for m in moves:
            f, t = features(s, m)
            if self.need_careful:
                f["careful"] = f["net"] - reply_threat(t, s.to_move)
            scored.append((tuple(f[k] if d == "max" else -f[k] for k, d in self.keys), m))
        best = max(v for v, _ in scored)
        return self.rng.choice([m for v, m in scored if v == best])


# --------------------------------------------------------------------------- workers

def vs_ai(task):
    """Rule player vs the AI, alternating who moves first. Returns per-game (result, margin) from the rule's side."""
    name, games, ai_path, sims, seed, openings = task
    net, rules, _ = load_numpy_net(ai_path)
    mcts = MCTS(net, sims=sims, rng=np.random.default_rng(seed))
    rp = RulePlayer(name, seed)
    orng = random.Random(seed * 7919 + 1)
    out = []
    for g in range(games):
        rule_side = (seed + g) % 2                # player 0 moves first: the rule player is first half the time
        s = State.initial(rules)
        while not s.over:
            if s.move_count < openings:           # random opening moves for both sides, so games differ
                m = orng.choice(legal_moves(s))
            elif s.to_move == rule_side:
                m = rp.choose(s)
            else:
                m = mcts.choose(mcts.search(s))
            s = play(s, m)
        margin = s.scores[rule_side] - s.scores[1 - rule_side]
        out.append((1 if margin > 0 else -1 if margin < 0 else 0, margin, rule_side))
    return name, out


def ai_selfplay(task):
    """AI vs AI from 2 random opening moves. Records, for every real choice, the features of all moves and the pick."""
    games, ai_path, sims, seed = task
    net, rules, _ = load_numpy_net(ai_path)
    mcts = MCTS(net, sims=sims, rng=np.random.default_rng(seed))
    rng = random.Random(seed)
    decisions = []
    for _ in range(games):
        s = State.initial(rules)
        while not s.over:
            moves = legal_moves(s)
            if s.move_count < 2:
                m = rng.choice(moves)
            else:
                m = mcts.choose(mcts.search(s))
                if len(moves) > 1:
                    fs = {}
                    for mv in moves:
                        f, t = features(s, mv)
                        f["threat"] = reply_threat(t, s.to_move)
                        fs[mv] = f
                    decisions.append({"player": s.to_move, "move_count": s.move_count, "pick": m,
                                      "nh": len(s.houses(s.to_move)), "options": fs})
            s = play(s, m)
    return decisions


# --------------------------------------------------------------------------- analysis of the AI's own choices

def preferences(decisions):
    """For yes/no properties: when some moves have it and some don't, how often does the AI pick one that has it,
    compared with picking at random among the moves? Lift > 1: the AI seeks it out; < 1: avoids it."""
    props = {
        "plays the smallest house": lambda f, fs: f["seeds"] == min(o["seeds"] for o in fs),
        "plays the biggest house": lambda f, fs: f["seeds"] == max(o["seeds"] for o in fs),
        "plays a 1-seed house": lambda f, fs: f["seeds"] == 1,
        "plays a 2-seed house": lambda f, fs: f["seeds"] == 2,
        "plays a 3-seed house": lambda f, fs: f["seeds"] == 3,
        "plays 12+ seeds (a full lap)": lambda f, fs: f["seeds"] >= 12,
        "plays its first (leftmost) house": lambda f, fs: f["k"] == 0,
        "plays its last (rightmost) house": lambda f, fs: f["k"] == f["nh"] - 1,
        "plays an end house": lambda f, fs: f["outer"],
        "captures something": lambda f, fs: f["mine"] > 0,
        "takes the biggest capture": lambda f, fs: f["mine"] == max(o["mine"] for o in fs) and f["mine"] > 0,
        "takes the best net capture": lambda f, fs: f["net"] == max(o["net"] for o in fs),
        "hands the opponent a 4": lambda f, fs: f["gift"],
        "relays 3+ laps": lambda f, fs: f["laps"] >= 3,
        "makes the longest relay": lambda f, fs: f["laps"] == max(o["laps"] for o in fs),
        "gets an extra turn": lambda f, fs: f["extra"],
        "leaves the opponent fewest seeds": lambda f, fs: f["opp_seeds"] == min(o["opp_seeds"] for o in fs),
        "keeps most seeds on its side": lambda f, fs: f["my_seeds"] == max(o["my_seeds"] for o in fs),
        "leaves most 3s on its side": lambda f, fs: f["my3"] == max(o["my3"] for o in fs),
        "leaves the opponent a capture": lambda f, fs: f["threat"] > 0,
        "leaves the smallest opponent threat": lambda f, fs: f["threat"] == min(o["threat"] for o in fs),
    }
    out = {}
    for name, fn in props.items():
        for side in (None, 0, 1):
            seen = hit = 0
            base = 0.0
            for d in decisions:
                if side is not None and d["player"] != side:
                    continue
                opts = list(d["options"].items())
                fs = [f for _, f in opts]
                for _, f in opts:
                    f["nh"] = d["nh"]
                flags = [bool(fn(f, fs)) for _, f in opts]
                if all(flags) or not any(flags):
                    continue
                seen += 1
                base += sum(flags) / len(flags)
                hit += flags[[mv for mv, _ in opts].index(d["pick"])]
            if seen:
                out.setdefault(name, {})[{None: "all", 0: "p1", 1: "p2"}[side]] = {
                    "situations": seen, "ai_rate": round(hit / seen, 3), "random_rate": round(base / seen, 3),
                    "lift": round((hit / seen) / (base / seen), 2) if base else None}
    return out


def seed_size_preference(decisions):
    """Share of the AI's picks by seeds in the house, against how often such houses were on offer."""
    picked, offered = {}, {}
    for d in decisions:
        for mv, f in d["options"].items():
            b = f["seeds"] if f["seeds"] < 8 else "8+"
            offered[b] = offered.get(b, 0) + 1
            if mv == d["pick"]:
                picked[b] = picked.get(b, 0) + 1
    return {str(b): {"offered": offered[b], "picked": picked.get(b, 0),
                     "pick_rate": round(picked.get(b, 0) / offered[b], 3)} for b in offered}


def position_preference(decisions):
    """Pick rate by house position, for the usual 6-house row (k = 0 is the leftmost house)."""
    picked, offered = [0] * 6, [0] * 6
    for d in decisions:
        if d["nh"] != 6:
            continue
        for mv, f in d["options"].items():
            offered[mv] += 1
            picked[mv] += mv == d["pick"]
    return [{"house": "abcdef"[k], "offered": offered[k], "pick_rate": round(picked[k] / offered[k], 3) if offered[k] else None}
            for k in range(6)]


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ai", default="models/nchoro/latest.pt")
    p.add_argument("--games", type=int, default=3000, help="games per rule against the AI")
    p.add_argument("--selfplay", type=int, default=10000, help="AI-vs-AI games for the preference analysis")
    p.add_argument("--sims", type=int, default=200, help="AI search per move")
    p.add_argument("--only", default="", help="comma-separated rule names")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--openings", type=int, default=4, help="random opening moves (both sides) before rules/AI take over")
    p.add_argument("--out", default="analysis/strategy_results.json")
    a = p.parse_args()
    names = [n for n in a.only.split(",") if n] or list(RULES)
    chunk = 100
    tasks = []
    for i, n in enumerate(names):
        for j in range(0, a.games, chunk):
            tasks.append((n, min(chunk, a.games - j), a.ai, a.sims, 1000 * i + j, a.openings))
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = {}
        for n, out in pool.imap_unordered(vs_ai, tasks):
            res.setdefault(n, []).extend(out)
        print(f"{sum(len(v) for v in res.values())} games vs the AI in {time.time() - t0:.0f}s", flush=True)
        t1 = time.time()
        sp = [(min(chunk, a.selfplay - j), a.ai, a.sims, 777 + j) for j in range(0, a.selfplay, chunk)]
        decisions = [d for chunk_d in pool.imap_unordered(ai_selfplay, sp) for d in chunk_d] if a.selfplay else []
        print(f"{a.selfplay} AI-vs-AI games ({len(decisions)} decisions) in {time.time() - t1:.0f}s", flush=True)

    table = []
    for n in names:
        out = res[n]
        def summ(rows):
            g = len(rows)
            if not g:
                return None
            w = sum(r[0] == 1 for r in rows); d = sum(r[0] == 0 for r in rows)
            m = [r[1] for r in rows]
            return {"games": g, "win": round(w / g, 4), "draw": round(d / g, 4), "loss": round(1 - (w + d) / g, 4),
                    "score": round((w + 0.5 * d) / g, 4), "margin": round(statistics.mean(m), 2),
                    "margin_se": round(statistics.pstdev(m) / g ** 0.5, 2),
                    "houses": round(statistics.mean(m) / 8, 2)}   # +8 seeds margin = +1 house for you, -1 for them
        table.append({"rule": n, "text": RULES[n][0], "counting": RULES[n][1],
                      "all": summ(out), "first": summ([r for r in out if r[2] == 0]),
                      "second": summ([r for r in out if r[2] == 1])})
    table.sort(key=lambda r: -r["all"]["margin"])
    result = {"ai": a.ai, "sims": a.sims, "games_per_rule": a.games, "openings": a.openings, "rules": table}
    if decisions:
        result["ai_preferences"] = preferences(decisions)
        result["ai_seed_sizes"] = seed_size_preference(decisions)
        result["ai_positions"] = position_preference(decisions)
        result["ai_decisions"] = len(decisions)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)

    print(f"\n{'rule':<17}{'count?':<7}{'win':>6}{'draw':>6}{'margin':>8}{'±':>5}{'1st':>7}{'2nd':>7}")
    for r in table:
        x = r["all"]
        print(f"{r['rule']:<17}{'yes' if r['counting'] else 'no':<7}{x['win']:6.1%}{x['draw']:6.1%}"
              f"{x['margin']:+8.1f}{x['margin_se']:5.1f}{r['first']['margin']:+7.1f}{r['second']['margin']:+7.1f}")
    if decisions:
        print("\nAI preferences (lift: >1 seeks out, <1 avoids)")
        for k, v in result["ai_preferences"].items():
            x = v.get("all")
            if x:
                print(f"  {k:<38} AI {x['ai_rate']:.0%} vs random {x['random_rate']:.0%}  lift {x['lift']}")


if __name__ == "__main__":
    main()
