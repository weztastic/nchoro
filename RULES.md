# Nchoro Amarachi style rules (as implemented)

Defaults in `nchoro/engine.py` (`Rules()`). Items marked ⚠ are provisional — see `OPEN_QUESTIONS.md`.

## Setup
1. Board: 2 rows of 6 pits ("houses"), 4 seeds in every house (48 in total).
2. At the start of a match each player owns the 6 houses in the row nearest to them.

## Your turn
3. **You choose which house to start from:** any non-empty house you own, including houses you won on
   the far side. Take all its seeds and sow them counter-clockwise, one per house.
4. On a full lap (12 or more seeds), the starting house gets a seed too — nothing is skipped.
5. **Instant capture:** whenever a seed you sow (other than the last) brings a house to **exactly 4**, that
   house's **owner** takes the 4 seeds immediately — you if it's one of your houses, your opponent if it's
   theirs. Sowing then carries on; the house is now empty.
6. Look at where the **last seed of the lap** landed:
   - house (yours **or** your opponent's) now holds **exactly 4** → **you** capture those 4, turn **ends**;
   - house was empty (now 1) → turn **ends**, no capture;
   - otherwise (now 2, 3, 5 or more) → pick up all its seeds and keep sowing from the next house (**relay**).

   So you can take a 4 from any of your own houses, but from an opponent's house only with your last seed.

## Passing
7. If the player whose turn it is has no seeds in any of their houses, they can't play: the **other player
   plays again** (for as long as that stays so).
8. ⚠ No obligation to feed an opponent whose houses are empty.

## End of a round
9. Every capture takes exactly 4 seeds, so the round always comes down to exactly 4 seeds on the board.
   At that point the round ends and **whoever made the last capture (won the one-but-last house) also
   takes those last 4**. Every player's total is therefore a whole number of houses (4 seeds each).
10. Most seeds wins the round. 24–24 is a drawn round.

## Rounds and the match
11. **Houses carry over:** you own as many houses in the next round as your seeds divided by 4.
    With 28 seeds you start the next round with 7 houses, your opponent with 5.
12. **Won houses are taken upstream:** a player gaining houses adds them just before their first house
    in sowing order — top left as they look at the board. The opponent loses them from the far end of
    their own run of houses. Each player's houses always stay one unbroken run.
13. Every house starts each round with 4 seeds again.
14. Players **take turns moving first**, round by round.
15. The match ends when a player has **no houses left**; the other player wins the match.

## Safety limits (for the computer, not traditional)
16. ⚠ A turn that relays for 200 laps is cut off and simply ends. Endless relays are proven to exist — see `OPEN_QUESTIONS.md`.
17. A round that reaches 300 moves (passes not counted) ends; seeds on the board go to the owner of the
    house they're in. If that leaves an odd house, it goes to the player with the larger remainder
    (the round winner on a tie).

## Switchable options (for experiments)

| Option | Default | Alternatives |
|---|---|---|
| `sowing` | `relay` | `single` (one lap, then the turn ends) |
| `capture_counts` | `(4,)` | any set, e.g. `(2, 3)` for Oware |
| `capture_side` | `both` | `opponent`, `own` |
| `capture_chain` | off | on: also capture preceding pits holding a capture count |
| `instant_capture` | on | off: pits passing through 4 stay on the board |
| `skip_origin` | off | on: a full lap skips the pit it started from |
| `sweep_own` | off | on: at turn end, also take your own pits you changed to 4 |
| `pits` / `seeds` | 6 / 4 | anything |
| `feeding` | off | on |
| `end_at` | 4 | round ends with this many seeds or fewer left |
| `leftover` | `last_capture` | `sides`: each player takes the seeds left in their own houses |
| `max_laps` / `max_moves` | 200 / 300 | anything |
