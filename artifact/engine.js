// Nchoro Amarachi style: rules engine + AlphaZero player, a line-for-line port of
// nchoro/engine.py, nchoro/net.py and nchoro/mcts.py. tests/test_js_parity.py checks
// that both versions produce identical games and network outputs.
(function (root) {
  "use strict";

  // ------------------------------------------------------------------ rules
  function makeRules(d) {
    const r = Object.assign({ pits: 6, seeds: 4, sowing: "relay", capture_counts: [4],
      capture_side: "both", capture_chain: false, instant_capture: true, skip_origin: false,
      sweep_own: false, feeding: false, end_at: 4,
      max_laps: 200, max_moves: 300, leftover: "last_capture" }, d || {});
    r.total = 2 * r.pits * r.seeds;
    r.captureSet = new Set(r.capture_counts);
    return r;
  }

  // owners: owner (0/1) of every pit; default: each player's own row. first: who moves first.
  function initial(rules, first, owners, round) {
    const n = rules.pits;
    first = first || 0;
    return { rules, board: new Array(2 * n).fill(rules.seeds), scores: [0, 0],
             toMove: first, moveCount: 0, winner: null, endReason: null,
             owners: owners ? owners.slice() : new Array(2 * n).fill(0).map((_, i) => i < n ? 0 : 1),
             lastCapturer: null, round: round || 1, first };
  }

  function copy(s) {
    return { rules: s.rules, board: s.board.slice(), scores: s.scores.slice(), toMove: s.toMove,
             moveCount: s.moveCount, winner: s.winner, endReason: s.endReason, owners: s.owners,
             lastCapturer: s.lastCapturer, round: s.round, first: s.first };
  }

  const owner = (s, pit) => s.owners[pit];

  // the player's houses (absolute pit indices) in sowing order, first (most upstream) house first
  function houses(s, player) {
    const own = s.owners, n2 = own.length;
    if (own.every(o => o === player)) return own.map((_, i) => i);
    let start = -1;
    for (let i = 0; i < n2; i++) if (own[i] === player && own[(i - 1 + n2) % n2] !== player) { start = i; break; }
    if (start < 0) return [];
    const out = [];
    while (own[start] === player && out.length < n2) { out.push(start); start = (start + 1) % n2; }
    return out;
  }

  function sideOk(s, pit, player) {
    const side = s.rules.capture_side;
    if (side === "both") return true;
    const mine = owner(s, pit) === player;
    return side === "own" ? mine : !mine;
  }

  // why: owner (mid-sowing 4 to the house's owner), last (last seed), chain, sweep, leftover
  function capture(s, pit, player, trace, why) {
    const count = s.board[pit];
    s.board[pit] = 0;
    s.scores[player] += count;
    s.lastCapturer = player;
    if (trace) trace.push({ type: "capture", pit, count, player, why });
  }

  function sow(s, pit, trace, touched) {
    const r = s.rules, board = s.board, n2 = 2 * r.pits, player = s.toMove;
    let origin = pit, hand = board[pit], pos = pit, laps = 1;
    board[pit] = 0;
    if (touched) touched.add(pit);
    if (trace) trace.push({ type: "pickup", pit, count: hand });
    for (;;) {
      while (hand) {
        pos = (pos + 1) % n2;
        if (r.skip_origin && pos === origin) continue;
        board[pos] += 1;
        hand -= 1;
        if (touched) touched.add(pos);
        if (trace) trace.push({ type: "sow", pit: pos });
        if (hand && r.instant_capture && r.captureSet.has(board[pos])) capture(s, pos, owner(s, pos), trace, "owner");
      }
      const count = board[pos];
      if (r.captureSet.has(count) && sideOk(s, pos, player)) {
        capture(s, pos, player, trace, "last");
        if (r.capture_chain) {
          let p = (pos - 1 + n2) % n2;
          for (let k = 0; k < n2 - 1; k++) {
            if (r.captureSet.has(board[p]) && sideOk(s, p, player)) {
              capture(s, p, player, trace, "chain");
              p = (p - 1 + n2) % n2;
            } else break;
          }
        }
        return;
      }
      if (r.sowing === "single" || count === 1) return;
      if (laps >= r.max_laps) {
        if (trace) trace.push({ type: "lap_limit" });
        return;
      }
      hand = count;
      board[pos] = 0;
      origin = pos;
      laps += 1;
      if (trace) trace.push({ type: "pickup", pit: pos, count: hand });
    }
  }

  function rowEmpty(s, player) {
    for (const i of houses(s, player)) if (s.board[i]) return false;
    return true;
  }

  // moves are indices into the mover's houses, counted from their first house
  function legalMoves(s) {
    if (s.winner !== null) return [];
    const me = s.toMove, hs = houses(s, me);
    let moves = [];
    hs.forEach((pit, k) => { if (s.board[pit]) moves.push(k); });
    if (s.rules.feeding && rowEmpty(s, 1 - me) && moves.length) {
      const feeding = moves.filter(m => {
        const t = copy(s);
        sow(t, hs[m], null);
        return !rowEmpty(t, 1 - me);
      });
      if (feeding.length) moves = feeding;
    }
    return moves;
  }

  function checkEnd(s, trace) {
    const r = s.rules;
    const left = s.board.reduce((a, b) => a + b, 0);
    let reason;
    if (left <= r.end_at) reason = `${left} seed${left === 1 ? "" : "s"} left on the board`;
    else if (s.moveCount >= r.max_moves) reason = "move limit reached";
    else return false;
    const n2 = 2 * r.pits;
    if (r.leftover === "last_capture" && s.lastCapturer !== null && left <= r.end_at) {
      const p = s.lastCapturer;          // whoever won the one-but-last house takes what is left
      for (let i = 0; i < n2; i++) if (s.board[i]) {
        if (trace) trace.push({ type: "capture", pit: i, count: s.board[i], player: p, why: "leftover" });
        s.scores[p] += s.board[i]; s.board[i] = 0;
      }
    }
    for (let i = 0; i < n2; i++) { s.scores[s.owners[i]] += s.board[i]; s.board[i] = 0; }
    const [a, b] = s.scores;
    s.winner = a > b ? 0 : b > a ? 1 : -1;
    s.endReason = reason;
    if (trace) trace.push({ type: "game_over", winner: s.winner, scores: s.scores.slice(), reason });
    return true;
  }

  function play(state, move, trace) {
    if (!legalMoves(state).includes(move)) throw new Error(`illegal move ${move}`);
    const s = copy(state), mover = s.toMove;
    const touched = new Set();
    sow(s, houses(s, mover)[move], trace, touched);
    if (s.rules.sweep_own) {
      for (const pit of houses(s, mover))
        if (touched.has(pit) && s.rules.captureSet.has(s.board[pit])) capture(s, pit, mover, trace, "sweep");
    }
    s.moveCount += 1;
    s.toMove = 1 - mover;
    if (checkEnd(s, trace)) return s;
    if (rowEmpty(s, s.toMove)) {
      if (trace) trace.push({ type: "pass", player: s.toMove });
      s.toMove = mover;
    }
    return s;
  }

  const resultFor = (s, player) => s.winner === -1 ? 0 : s.winner === player ? 1 : -1;

  // ------------------------------------------------------------------ rounds
  // houses each player owns next round: seeds / seeds per house (odd house: larger remainder, then winner)
  function housesWon(s) {
    const r = s.rules, total = 2 * r.pits;
    const h = [Math.floor(s.scores[0] / r.seeds), Math.floor(s.scores[1] / r.seeds)];
    while (h[0] + h[1] < total) {
      const rem = [s.scores[0] - h[0] * r.seeds, s.scores[1] - h[1] * r.seeds];
      const p = rem[0] > rem[1] ? 0 : rem[1] > rem[0] ? 1 : (s.winner === 0 || s.winner === 1 ? s.winner : 0);
      h[p] += 1;
    }
    return h;
  }

  function matchWinner(s) {
    const h = housesWon(s);
    return h[1] === 0 ? 0 : h[0] === 0 ? 1 : null;
  }

  // opening position of the next round, or null when the match is over
  function nextRound(s) {
    if (s.winner === null) throw new Error("the round is not over");
    if (matchWinner(s) !== null) return null;
    const n2 = 2 * s.rules.pits, h0 = housesWon(s)[0], mine = houses(s, 0);
    let start = mine.length ? mine[0] : 0;
    const gain = h0 - mine.length;
    if (gain > 0) start = ((start - gain) % n2 + n2) % n2;
    const owners = new Array(n2).fill(1);
    for (let i = 0; i < h0; i++) owners[(start + i) % n2] = 0;
    return initial(s.rules, 1 - s.first, owners, s.round + 1);
  }

  // ------------------------------------------------------------------ network
  const BUCKETS = 16;

  // version 1: fixed rows (models trained before houses could change hands)
  // version 2: board read round from the mover's first house, plus ownership per pit
  function encode(s, version) {
    version = version || 2;
    const r = s.rules, n = r.pits, n2 = 2 * n, me = s.toMove;
    const perPit = version === 1 ? BUCKETS + 1 : BUCKETS + 2;
    const x = new Float32Array(n2 * perPit + 3);
    const mine = version === 1 ? null : houses(s, me);
    const start = mine && mine.length ? mine[0] : 0;
    for (let k = 0; k < n2; k++) {
      const i = version === 1 ? (k < n ? me * n + k : (1 - me) * n + (k - n)) : (start + k) % n2;
      const c = s.board[i];
      x[k * BUCKETS + Math.min(c, BUCKETS - 1)] = 1;
      x[n2 * BUCKETS + k] = c / r.seeds / 4;
      if (version !== 1 && s.owners[i] === me) x[n2 * (BUCKETS + 1) + k] = 1;
    }
    const tail = n2 * perPit;
    x[tail] = s.scores[me] / r.total;
    x[tail + 1] = s.scores[1 - me] / r.total;
    x[tail + 2] = s.moveCount / r.max_moves;
    return x;
  }

  // weights: {layers: [{w: Float32Array(in*out), b, in, out}], policy: {...}, value: {...}}
  function dense(x, L, relu) {
    const out = new Float32Array(L.out);
    for (let j = 0; j < L.out; j++) out[j] = L.b[j];
    for (let i = 0; i < L.in; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const row = i * L.out;
      for (let j = 0; j < L.out; j++) out[j] += xi * L.w[row + j];
    }
    if (relu) for (let j = 0; j < L.out; j++) if (out[j] < 0) out[j] = 0;
    return out;
  }

  function makeNet(weights) {
    const f = function (x) {
      let h = x;
      for (const L of weights.layers) h = dense(h, L, true);
      const logits = dense(h, weights.policy, false);
      const value = Math.tanh(dense(h, weights.value, false)[0]);
      return { logits, value };
    };
    f.version = weights.version || 1;
    return f;
  }

  // ------------------------------------------------------------------ MCTS
  function Node(state, prior, mover) {
    this.state = state; this.prior = prior; this.mover = mover;
    this.children = null; this.n = 0; this.w = 0; this.terminal = null;
  }
  Node.prototype.q = function () { return this.n ? this.w / this.n : 0; };

  function MCTS(net, cPuct) {
    this.net = net;
    this.c = cPuct || 1.5;
  }

  MCTS.prototype.evaluate = function (node) {
    const s = node.state;
    if (s.winner !== null) { node.terminal = resultFor(s, s.toMove); return node.terminal; }
    const moves = legalMoves(s);
    const { logits, value } = this.net(encode(s, this.net.version || 2));
    let mx = -Infinity;
    for (const m of moves) mx = Math.max(mx, logits[m]);
    let sum = 0;
    const p = moves.map(m => { const e = Math.exp(logits[m] - mx); sum += e; return e; });
    node.children = new Map();
    moves.forEach((m, k) => node.children.set(m, new Node(null, p[k] / sum, s.toMove)));
    return value;
  };

  MCTS.prototype.root = function (state) {
    const root = new Node(state, 1, -1);
    this.evaluate(root);
    return root;
  };

  MCTS.prototype.simulate = function (root, sims) {
    for (let k = 0; k < sims; k++) {
      let node = root;
      const path = [root], moves = [];
      while (node.children) {
        const sq = Math.sqrt(node.n + 1);
        let best = null, bestMove = -1, bestScore = -1e9;
        for (const [m, ch] of node.children) {
          const sc = ch.q() + this.c * ch.prior * sq / (1 + ch.n);
          if (sc > bestScore) { best = ch; bestMove = m; bestScore = sc; }
        }
        if (!best.state) best.state = play(node.state, bestMove);
        node = best;
        path.push(node);
        moves.push([node.mover, bestMove]);
        if (node.terminal !== null) break;
      }
      const v = node.terminal !== null ? node.terminal : this.evaluate(node);
      const leaf = node.state.toMove;
      for (const nd of path) { nd.n += 1; nd.w += nd.mover === leaf ? v : -v; }
      // what the last simulation did, for explaining the search
      this.last = { moves, value: v, player: leaf, terminal: node.terminal !== null, nodes: path };
    }
  };

  MCTS.prototype.best = function (root) {
    let best = -1, bestN = -1;
    const ties = [];
    for (const [m, ch] of root.children) {
      if (ch.n > bestN) { bestN = ch.n; ties.length = 0; ties.push(m); }
      else if (ch.n === bestN) ties.push(m);
    }
    best = ties[Math.floor(Math.random() * ties.length)];
    return best;
  };

  const api = { makeRules, initial, legalMoves, play, resultFor, houses, housesWon, matchWinner, nextRound,
                encode, makeNet, MCTS, BUCKETS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Nchoro = api;
})(this);
