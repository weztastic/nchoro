"""The browser version (artifact/engine.js) must play exactly like the Python engine.

Replays random games through both engines and compares every trace and state,
and compares network outputs on real positions. Needs `node` on the PATH.
"""

import glob
import json
import os
import random
import shutil
import subprocess

import numpy as np
import pytest

from nchoro.engine import Rules, State, legal_moves, next_round, play
from nchoro.net import NumpyNet, encode, load_checkpoint, torch_to_numpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "artifact", "engine.js")

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

NODE_REPLAY = """
const N = require(process.argv[1]);
const games = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = games.map(g => {
  const rules = N.makeRules(g.rules);
  let s = N.initial(rules);
  const steps = [];
  g.rounds.forEach((moves, r) => {
    if (r > 0) s = N.nextRound(s);
    for (const m of moves) {
      const legal = N.legalMoves(s);
      const trace = [];
      s = N.play(s, m, trace);
      steps.push({ legal, trace, board: s.board, scores: s.scores, to_move: s.toMove, winner: s.winner,
                   owners: s.owners, round: s.round });
    }
  });
  return steps;
});
process.stdout.write(JSON.stringify(out));
"""

NODE_NET = """
const N = require(process.argv[1]);
const inp = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const dec = b => new Float32Array(new Uint8Array(Buffer.from(b, 'base64')).buffer);
const L = l => ({ in: l.in, out: l.out, w: dec(l.w), b: dec(l.b) });
const W = inp.weights;
const net = N.makeNet({ layers: W.layers.map(L), policy: L(W.policy), value: L(W.value), version: W.version });
const rules = N.makeRules(W.rules);
const out = inp.states.map(st => {
  const s = Object.assign(N.initial(rules), st);
  const x = N.encode(s, net.version);
  const r = net(x);
  return { x: Array.from(x), logits: Array.from(r.logits), value: r.value };
});
process.stdout.write(JSON.stringify(out));
"""


def node(script, payload):
    res = subprocess.run(["node", "-e", script, ENGINE], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def random_games(rules, count, seed, max_rounds=1):
    """Random matches of up to `max_rounds` rounds: [(moves per round, steps)]."""
    rng = random.Random(seed)
    games = []
    for _ in range(count):
        s, rounds, steps = State.initial(rules), [], []
        for r in range(max_rounds):
            if r > 0:
                s = next_round(s)
                if s is None:
                    break
            moves = []
            while not s.over:
                legal = legal_moves(s)
                m = rng.choice(legal)
                trace = []
                s = play(s, m, trace)
                moves.append(m)
                steps.append({"legal": legal, "trace": trace, "board": s.board, "scores": s.scores,
                              "to_move": s.to_move, "winner": s.winner, "owners": s.owners, "round": s.round})
            rounds.append(moves)
        games.append((rounds, steps))
    return games


@pytest.mark.parametrize("rules", [
    Rules(),
    Rules(sowing="single", capture_counts=(2, 3), capture_side="opponent", capture_chain=True,
          instant_capture=False, skip_origin=True),
    Rules(feeding=True, end_at=0, max_laps=50),
    Rules(instant_capture=False, skip_origin=True, sweep_own=True, leftover="sides"),
    Rules(leftover="sides"),
], ids=["default", "oware-like", "feeding", "previous-rules", "sides"])
def test_js_engine_replays_python_games_identically(rules):
    games = random_games(rules, 150, seed=42, max_rounds=8)
    payload = [{"rules": rules.to_dict(), "rounds": rounds} for rounds, _ in games]
    js = node(NODE_REPLAY, payload)
    for (moves, py_steps), js_steps in zip(games, js):
        assert js_steps == py_steps


def test_js_network_matches_python():
    ckpts = sorted(glob.glob(os.path.join(ROOT, "models", "*", "latest.pt")))
    if not ckpts:
        pytest.skip("no trained model")
    import sys
    sys.path.insert(0, os.path.join(ROOT, "artifact"))
    from build import export_weights
    weights = export_weights(ckpts[0])
    net, rules, _ = load_checkpoint(ckpts[0])
    np_net = NumpyNet(torch_to_numpy(net))
    states = []
    for _, steps in random_games(rules, 5, seed=7):
        for st in steps[::3]:
            if st["winner"] is None:
                states.append(st)
    payload = {"weights": weights,
               "states": [{"board": s["board"], "scores": s["scores"], "toMove": s["to_move"],
                           "moveCount": i} for i, s in enumerate(states)]}
    js = node(NODE_NET, payload)
    for i, (s, j) in enumerate(zip(states, js)):
        st = State(rules, s["board"], s["scores"], s["to_move"], i)
        x = encode(st, np_net.version)
        np.testing.assert_allclose(j["x"], x, rtol=0, atol=1e-7)
        logits, value = np_net(x)
        np.testing.assert_allclose(j["logits"], logits, atol=1e-4)
        assert abs(j["value"] - float(value[0])) < 1e-4


def test_js_network_matches_python_with_won_houses():
    """An untrained version-2 network, on positions from later rounds where houses have changed hands."""
    import sys
    import tempfile
    import torch
    sys.path.insert(0, os.path.join(ROOT, "artifact"))
    from build import export_weights
    from nchoro.net import build_torch_net, save_checkpoint
    rules = Rules()
    torch.manual_seed(0)
    net = build_torch_net(rules, 32, 2)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v2.pt")
        save_checkpoint(path, net, rules, {"iteration": 0})
        weights = export_weights(path)
    assert weights["version"] == 2
    np_net = NumpyNet(torch_to_numpy(net))
    states = [st for _, steps in random_games(rules, 20, seed=3, max_rounds=6)
              for st in steps if st["round"] > 1 and st["winner"] is None][::7]
    assert len(states) > 20
    payload = {"weights": weights,
               "states": [{"board": s["board"], "scores": s["scores"], "toMove": s["to_move"],
                           "owners": s["owners"], "moveCount": 5} for s in states]}
    js = node(NODE_NET, payload)
    for s, j in zip(states, js):
        st = State(rules, s["board"], s["scores"], s["to_move"], 5, owners=s["owners"])
        x = encode(st, 2)
        np.testing.assert_allclose(j["x"], x, rtol=0, atol=1e-7)
        logits, value = np_net(x)
        assert len(logits) == 12
        np.testing.assert_allclose(j["logits"], logits, atol=1e-4)
        assert abs(j["value"] - float(value[0])) < 1e-4
