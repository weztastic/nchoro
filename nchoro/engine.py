"""Nchoro Amarachi style rules engine.

Pure game logic: no UI, no AI, no third-party dependencies.

Board layout (n = pits per side):

    index:   2n-1 ... n+1  n        <- player 1's row (top, runs right-to-left)
             0    1  ...   n-1      <- player 0's row (bottom, runs left-to-right)

Sowing goes to increasing indices (mod 2n), which is counter-clockwise when
drawn as above. At the start of a match player 0 owns pits 0..n-1 ("houses") and
player 1 owns pits n..2n-1. A match is played in rounds: the seeds a player ends a
round with, divided by 4, is the number of houses they own in the next round. Each
player's houses form one unbroken run around the board; houses a player wins are
added upstream of their first house, i.e. taken from the downstream end of the
opponent's run.

A move is the index of the house to sow from, counted from the mover's first
(most upstream) house: 0..houses-1. With the starting ownership that is simply
the pit's position in the player's own row.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass(frozen=True)
class Rules:
    pits: int = 6                          # pits per side
    seeds: int = 4                         # seeds per pit at start
    sowing: str = "relay"                  # "relay" | "single"
    capture_counts: tuple = (4,)           # last seed making a pit exactly one of these captures it
    capture_side: str = "both"             # "both" | "opponent" | "own" (for the last seed)
    capture_chain: bool = False            # also capture preceding pits with a capture count
    instant_capture: bool = True           # a pit reaching a capture count mid-sowing goes to its owner at once
    skip_origin: bool = False              # on a full lap, skip the pit the lap started from
    sweep_own: bool = False                # at turn end, also capture own pits that changed and hold a capture count
    feeding: bool = False                  # must give seeds to an opponent with an empty row, if possible
    end_at: int = 4                        # game ends when this many seeds or fewer are left after a turn
    max_laps: int = 200                    # safety: cut off a relay turn after this many laps
    max_moves: int = 300                   # safety: end the game after this many moves
    leftover: str = "last_capture"         # seeds left at the end: "last_capture" (all to whoever
                                           # captured last) | "sides" (to the owner of each house)

    def __post_init__(self):
        if self.sowing not in ("relay", "single"):
            raise ValueError(f"sowing must be 'relay' or 'single', not {self.sowing!r}")
        if self.capture_side not in ("both", "opponent", "own"):
            raise ValueError(f"capture_side must be 'both', 'opponent' or 'own', not {self.capture_side!r}")
        if self.leftover not in ("last_capture", "sides"):
            raise ValueError(f"leftover must be 'last_capture' or 'sides', not {self.leftover!r}")
        if self.end_at < 0:
            raise ValueError("end_at must be 0 or more")
        if self.pits < 2 or self.seeds < 1:
            raise ValueError("need at least 2 pits per side and 1 seed per pit")
        object.__setattr__(self, "capture_counts", tuple(sorted(set(self.capture_counts))))

    @property
    def total_seeds(self) -> int:
        return 2 * self.pits * self.seeds

    def to_dict(self) -> dict:
        d = asdict(self)
        d["capture_counts"] = list(self.capture_counts)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Rules":
        d = dict(d)
        if "capture_counts" in d:
            d["capture_counts"] = tuple(d["capture_counts"])
        d.setdefault("leftover", "sides")     # rule sets saved before this option existed
        return cls(**d)

    def describe(self) -> str:
        counts = "/".join(str(c) for c in self.capture_counts)
        return (f"{self.pits} pits x {self.seeds} seeds, {self.sowing} sowing, "
                f"capture exactly {counts} on {self.capture_side} side(s)"
                f"{', chained' if self.capture_chain else ''}"
                f"{', owner takes mid-sowing 4s' if self.instant_capture else ''}"
                f"{', origin skipped' if self.skip_origin else ''}"
                f"{', own changed 4s swept' if self.sweep_own else ''}"
                f"{', feeding' if self.feeding else ', no feeding'}, "
                f"ends at {self.end_at} or fewer seeds"
                f"{' (they go to the last capturer)' if self.leftover == 'last_capture' else ''}")


@dataclass
class State:
    rules: Rules
    board: list
    scores: list = field(default_factory=lambda: [0, 0])
    to_move: int = 0
    move_count: int = 0
    winner: Optional[int] = None           # round result: 0, 1, or -1 for a draw; None while running
    end_reason: Optional[str] = None
    owners: list = None                    # owner (0/1) of every pit; default: each player's own row
    last_capturer: Optional[int] = None    # who made the most recent capture this round
    round: int = 1                         # round number within the match
    first: int = 0                         # who moved first this round

    def __post_init__(self):
        if self.owners is None:
            n = self.rules.pits
            self.owners = [0] * n + [1] * n

    @classmethod
    def initial(cls, rules: Rules = Rules(), first: int = 0, owners: Optional[list] = None,
                round: int = 1) -> "State":
        return cls(rules=rules, board=[rules.seeds] * (2 * rules.pits), to_move=first,
                   owners=list(owners) if owners else None, round=round, first=first)

    def copy(self) -> "State":
        return State(self.rules, self.board[:], self.scores[:], self.to_move,
                     self.move_count, self.winner, self.end_reason, self.owners,
                     self.last_capturer, self.round, self.first)

    @property
    def over(self) -> bool:
        return self.winner is not None

    def houses(self, player: int) -> list:
        """The player's houses (absolute pit indices) in sowing order, first house first."""
        n2 = 2 * self.rules.pits
        own = self.owners
        if all(o == player for o in own):
            return list(range(n2))
        start = next((i for i in range(n2) if own[i] == player and own[i - 1] != player), None)
        if start is None:
            return []
        out = []
        while own[start] == player and len(out) < n2:
            out.append(start)
            start = (start + 1) % n2
        return out

    def row(self, player: int) -> list:
        return self.houses(player)

    def owner(self, pit: int) -> int:
        return self.owners[pit]

    def to_dict(self) -> dict:
        return {"rules": self.rules.to_dict(), "board": self.board, "scores": self.scores,
                "to_move": self.to_move, "move_count": self.move_count,
                "winner": self.winner, "end_reason": self.end_reason,
                "owners": self.owners, "round": self.round, "first": self.first,
                "houses": [self.houses(0), self.houses(1)],
                "legal_moves": legal_moves(self)}


# --------------------------------------------------------------------------- moves

def _sow(state: State, pit: int, trace: Optional[list], touched: Optional[set] = None) -> None:
    """Sow from absolute pit index `pit` in place, including relays and captures.

    If `touched` is a set, every pit that gains or loses seeds is added to it.
    """
    r = state.rules
    board = state.board
    n2 = 2 * r.pits
    player = state.to_move

    origin = pit
    hand = board[pit]
    board[pit] = 0
    if touched is not None:
        touched.add(pit)
    if trace is not None:
        trace.append({"type": "pickup", "pit": pit, "count": hand})
    pos = pit
    laps = 1

    while True:
        while hand:
            pos = (pos + 1) % n2
            if r.skip_origin and pos == origin:
                continue
            board[pos] += 1
            hand -= 1
            if touched is not None:
                touched.add(pos)
            if trace is not None:
                trace.append({"type": "sow", "pit": pos})
            if hand and r.instant_capture and board[pos] in r.capture_counts:
                _capture(state, pos, state.owner(pos), trace, "owner")   # not the last seed: the owner takes it

        count = board[pos]
        if count in r.capture_counts and _side_ok(state, pos, player):
            _capture(state, pos, player, trace, "last")
            if r.capture_chain:
                p = (pos - 1) % n2
                for _ in range(n2 - 1):
                    if board[p] in r.capture_counts and _side_ok(state, p, player):
                        _capture(state, p, player, trace, "chain")
                        p = (p - 1) % n2
                    else:
                        break
            return
        if r.sowing == "single" or count == 1:
            return
        if laps >= r.max_laps:
            if trace is not None:
                trace.append({"type": "lap_limit"})
            return
        # relay: pick up the pit the last seed landed in and keep going
        hand = count
        board[pos] = 0
        origin = pos
        laps += 1
        if trace is not None:
            trace.append({"type": "pickup", "pit": pos, "count": hand})


def _side_ok(state: State, pit: int, player: int) -> bool:
    side = state.rules.capture_side
    if side == "both":
        return True
    mine = state.owner(pit) == player
    return mine if side == "own" else not mine


def _capture(state: State, pit: int, player: int, trace: Optional[list], why: str) -> None:
    """`why`: owner (mid-sowing 4 to the house's owner), last (last seed), chain, sweep."""
    count = state.board[pit]
    state.board[pit] = 0
    state.scores[player] += count
    state.last_capturer = player
    if trace is not None:
        trace.append({"type": "capture", "pit": pit, "count": count, "player": player, "why": why})


def _row_empty(state: State, player: int) -> bool:
    return not any(state.board[i] for i in state.row(player))


def legal_moves(state: State) -> list:
    """Legal moves for the player to move: indices into their houses, counted from their first house."""
    if state.over:
        return []
    me = state.to_move
    houses = state.houses(me)
    moves = [k for k, pit in enumerate(houses) if state.board[pit]]
    if state.rules.feeding and _row_empty(state, 1 - me) and moves:
        feeding = []
        for m in moves:
            s = state.copy()
            _sow(s, houses[m], None)
            if not _row_empty(s, 1 - me):
                feeding.append(m)
        if feeding:
            moves = feeding
    return moves


def play(state: State, move: int, trace: Optional[list] = None) -> State:
    """Return the state after the player to move sows from their house number `move`.

    If `trace` is a list, animation events are appended to it:
    pickup / sow / capture (with `why`: owner / last / chain / sweep / leftover) / lap_limit / pass / game_over.
    Captures from the end-of-turn sweep come after the turn's own capture.
    """
    if move not in legal_moves(state):
        raise ValueError(f"illegal move {move} (legal: {legal_moves(state)})")
    s = state.copy()
    mover = s.to_move
    touched = set()
    _sow(s, s.houses(mover)[move], trace, touched)
    if s.rules.sweep_own:                  # own pits that changed this turn and now hold a capture count
        for pit in s.row(mover):
            if pit in touched and s.board[pit] in s.rules.capture_counts:
                _capture(s, pit, mover, trace, "sweep")
    s.move_count += 1
    s.to_move = 1 - mover
    if _check_end(s, trace):
        return s
    if _row_empty(s, s.to_move):           # opponent has nothing to play: the mover plays again
        if trace is not None:
            trace.append({"type": "pass", "player": s.to_move})
        s.to_move = mover
    return s


def _check_end(s: State, trace: Optional[list]) -> bool:
    r = s.rules
    left = sum(s.board)
    if left <= r.end_at:
        reason = f"{left} seed{'' if left == 1 else 's'} left on the board"
    elif s.move_count >= r.max_moves:
        reason = "move limit reached"
    else:
        return False
    if r.leftover == "last_capture" and s.last_capturer is not None and left <= r.end_at:
        p = s.last_capturer                # whoever won the one-but-last house takes what is left
        for i in range(2 * r.pits):
            if s.board[i]:
                if trace is not None:
                    trace.append({"type": "capture", "pit": i, "count": s.board[i], "player": p, "why": "leftover"})
                s.scores[p] += s.board[i]
                s.board[i] = 0
    for i in range(2 * r.pits):            # otherwise seeds belong to the owner of the house they're in
        s.scores[s.owners[i]] += s.board[i]
        s.board[i] = 0
    a, b = s.scores
    s.winner = 0 if a > b else 1 if b > a else -1
    s.end_reason = reason
    if trace is not None:
        trace.append({"type": "game_over", "winner": s.winner, "scores": s.scores[:], "reason": reason})
    return True


# --------------------------------------------------------------------------- rounds

def houses_won(state: State) -> list:
    """Houses each player owns in the next round: seeds at the end of this round / seeds per house.

    Scores are always whole houses unless a round was cut short by a safety limit; then the
    odd house goes to whoever has the larger remainder (the round winner on a tie).
    """
    r = state.rules
    total = 2 * r.pits
    h = [state.scores[0] // r.seeds, state.scores[1] // r.seeds]
    while sum(h) < total:
        rem = [state.scores[p] - h[p] * r.seeds for p in (0, 1)]
        p = 0 if rem[0] > rem[1] else 1 if rem[1] > rem[0] else (state.winner if state.winner in (0, 1) else 0)
        h[p] += 1
    return h


def match_winner(state: State) -> Optional[int]:
    """After a finished round: the match winner if the other player has no houses left, else None."""
    h = houses_won(state)
    return 0 if h[1] == 0 else 1 if h[0] == 0 else None


def next_round(state: State) -> Optional[State]:
    """The opening position of the next round, or None if the match is over.

    The player who gains houses takes them upstream of their first house; the other player
    loses them from the downstream end of their run. The starting player alternates.
    """
    if not state.over:
        raise ValueError("the round is not over")
    if match_winner(state) is not None:
        return None
    n2 = 2 * state.rules.pits
    h0 = houses_won(state)[0]
    mine = state.houses(0)
    start = mine[0] if mine else 0
    gain = h0 - len(mine)
    if gain > 0:
        start = (start - gain) % n2
    owners = [1] * n2
    for i in range(h0):
        owners[(start + i) % n2] = 0
    return State.initial(state.rules, first=1 - state.first, owners=owners, round=state.round + 1)


def result_for(state: State, player: int) -> float:
    """+1 win, -1 loss, 0 draw from `player`'s point of view (game must be over)."""
    if state.winner == -1:
        return 0.0
    return 1.0 if state.winner == player else -1.0


def render(state: State) -> str:
    """Plain-text board, for terminals and debugging. Player 2's houses are marked with '."""
    n = state.rules.pits
    cell = lambda i: f"{state.board[i]:>2}{chr(39) if state.owners[i] else ' '}"
    top = "".join(cell(i) for i in reversed(range(n, 2 * n)))
    bot = "".join(cell(i) for i in range(n))
    letters = "".join(f"{chr(ord('a') + i):>2} " for i in range(n))
    return (f"   P2 captured: {state.scores[1]}\n"
            f"   {top}\n   {bot}\n   {letters}\n"
            f"   P1 captured: {state.scores[0]}")
