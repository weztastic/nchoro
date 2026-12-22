"""Hand-worked positions for each rule. Run: .venv/bin/python -m pytest -q"""

import random

from nchoro.engine import Rules, State, houses_won, legal_moves, match_winner, next_round, play
from nchoro.net import encode, input_size

N = 6


def make(board, rules=Rules(), to_move=0, owners=None):
    assert len(board) == 2 * rules.pits
    return State(rules=rules, board=list(board), to_move=to_move, owners=owners)


SEVEN_FIVE = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0]   # player 1 has won pit 11 (top left from their side)


def test_turn_ends_when_last_seed_lands_in_empty_pit():
    s = make([1, 0, 0, 0, 0, 0, 5, 5, 5, 5, 5, 5])
    t = play(s, 0)
    assert t.board[:N] == [0, 1, 0, 0, 0, 0]
    assert t.scores == [0, 0]
    assert t.to_move == 1


def test_last_seed_making_opponent_pit_four_captures():
    s = make([0, 0, 0, 0, 0, 1, 3, 5, 5, 5, 5, 5])
    t = play(s, 5)
    assert t.board[6] == 0
    assert t.scores == [4, 0]


def test_last_seed_making_own_pit_four_captures():
    s = make([1, 3, 0, 0, 0, 0, 5, 5, 5, 5, 5, 5])
    t = play(s, 0)
    assert t.board[:N] == [0, 0, 0, 0, 0, 0]
    assert t.scores == [4, 0]


def test_own_side_four_relays_when_capture_side_is_opponent():
    s = make([1, 3, 0, 0, 0, 0, 5, 5, 5, 5, 5, 5], Rules(capture_side="opponent"))
    t = play(s, 0)
    assert t.board[:N] == [0, 0, 1, 1, 1, 1]
    assert t.scores == [0, 0]


def test_relay_picks_up_and_continues():
    # 0 -> sows 1,2; pit 2 now holds 2 -> pick up, sow 3,4; pit 4 was empty -> stop
    s = make([2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 5])
    trace = []
    t = play(s, 0, trace)
    assert t.board == [0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 5]
    assert [e["type"] for e in trace] == ["pickup", "sow", "sow", "pickup", "sow", "sow"]


def test_own_pit_reaching_four_mid_sowing_is_taken_at_once():
    # pit 1 goes 3 -> 4 mid-lap: taken immediately; the last seed lands in empty pit 2
    s = make([2, 3, 0, 0, 0, 0, 5, 5, 5, 5, 5, 5])
    trace = []
    t = play(s, 0, trace)
    assert t.board[:3] == [0, 0, 1]
    assert t.scores == [4, 0]
    assert [e["type"] for e in trace] == ["pickup", "sow", "capture", "sow"]


def test_untouched_own_four_is_not_swept():
    s = make([1, 0, 4, 0, 0, 0, 5, 5, 5, 5, 5, 5])
    t = play(s, 0)               # a -> b (empty), turn ends; pit c was never touched
    assert t.board[:3] == [0, 1, 4]
    assert t.scores == [0, 0]


def test_opponent_pit_reaching_four_mid_sowing_goes_to_the_opponent():
    s = make([0, 0, 0, 0, 0, 2, 3, 0, 5, 5, 5, 5])
    t = play(s, 5)               # f -> 6 (3 -> 4: player 2 takes it), 7 (empty): turn ends
    assert t.board[6:8] == [0, 1]
    assert t.scores == [0, 4]


def test_last_seed_four_on_opponent_side_goes_to_the_mover():
    s = make([0, 0, 0, 0, 0, 2, 0, 3, 5, 5, 5, 5])
    t = play(s, 5)               # f -> 6 (0 -> 1), 7 (3 -> 4, last seed): player 1 takes it
    assert t.board[6:8] == [1, 0]
    assert t.scores == [4, 0]


def test_seeds_landing_in_an_instantly_captured_pit_start_again_from_zero():
    s = make([5, 3, 0, 0, 0, 0, 5, 5, 0, 0, 0, 0])
    trace = []
    t = play(s, 0, trace)        # a -> b (taken), c, d, e, f: f was empty -> turn ends
    assert t.board[:6] == [0, 0, 1, 1, 1, 1]
    assert t.scores == [4, 0]


def test_mid_sowing_pass_through_without_instant_capture():
    s = make([0, 0, 0, 0, 0, 2, 3, 0, 5, 5, 5, 5], Rules(instant_capture=False))
    t = play(s, 5)
    assert t.board[6:8] == [4, 1]
    assert t.scores == [0, 0]


def test_sweep_option_comes_after_the_last_seed_capture():
    # a: 3 seeds -> b (3->4 passing), c, d (3->4 last seed: captured), then b is swept
    s = make([3, 3, 0, 3, 0, 0, 5, 5, 5, 5, 5, 5], Rules(instant_capture=False, sweep_own=True))
    trace = []
    t = play(s, 0, trace)
    caps = [(e["pit"], e["count"]) for e in trace if e["type"] == "capture"]
    assert caps == [(3, 4), (1, 4)]
    assert t.scores == [8, 0]


def test_untouched_by_sweep_or_instant_capture_when_both_are_off():
    s = make([2, 3, 0, 0, 0, 0, 5, 5, 5, 5, 5, 5], Rules(instant_capture=False))
    t = play(s, 0)
    assert t.board[:3] == [0, 4, 1]
    assert t.scores == [0, 0]


def test_full_lap_sows_into_the_starting_pit():
    s = make([12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Rules(sowing="single"))
    t = play(s, 0)
    assert t.board == [1] * 12


def test_origin_skip_option():
    s = make([12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Rules(sowing="single", skip_origin=True))
    t = play(s, 0)
    assert t.board == [0, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]


def test_single_sowing_stops_after_one_lap():
    s = make([2, 0, 1, 0, 0, 0, 5, 5, 5, 5, 5, 5], Rules(sowing="single"))
    t = play(s, 0)
    assert t.board[:N] == [0, 1, 2, 0, 0, 0]


def test_feeding_rule_forces_a_move_into_opponents_row():
    s = make([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], Rules(feeding=True))
    assert legal_moves(s) == [5]
    assert legal_moves(make(s.board)) == [0, 5]


def test_round_ends_at_four_seeds_and_the_last_capturer_takes_them():
    # f captures 4 from pit 6 (the one-but-last house), so player 1 also takes the 4 left in pit 11
    s = make([0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 4])
    s.scores = [22, 18]
    trace = []
    t = play(s, 5, trace)
    assert t.over
    assert t.scores == [30, 18]
    assert t.board == [0] * 12
    assert [(e["pit"], e["player"]) for e in trace if e["type"] == "capture"] == [(6, 0), (11, 0)]
    assert trace[-1]["type"] == "game_over"


def test_last_four_go_to_the_owner_who_took_a_mid_sowing_four():
    # player 1 sows through player 2's 3: player 2 takes that house, so player 2 also gets the last 4
    s = make([3, 0, 0, 0, 0, 2, 3, 0, 0, 0, 0, 0])
    s.scores = [20, 20]
    t = play(s, 5)
    assert t.over
    assert t.scores == [20, 28]


def test_leftover_sides_option_gives_each_player_their_own_side():
    s = make([0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 4], Rules(leftover="sides"))
    s.scores = [22, 18]
    t = play(s, 5)
    assert t.scores == [26, 22]
    assert t.winner == 0


def test_game_continues_with_more_than_four_seeds():
    s = make([1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 3], to_move=1)
    t = play(s, 5)               # pit 11 -> sows 0,1,2: pit 2 was empty, turn ends
    assert not t.over
    assert t.board[:3] == [2, 1, 1]
    assert t.to_move == 0


def test_player_with_empty_side_passes_and_mover_plays_again():
    s = make([1, 0, 0, 0, 2, 3, 0, 0, 0, 0, 0, 0])
    trace = []
    t = play(s, 0, trace)        # a -> b; player 2's side is empty
    assert not t.over
    assert t.to_move == 0
    assert trace[-1] == {"type": "pass", "player": 1}
    assert t.move_count == 1


def test_end_at_threshold_is_configurable():
    s = make([0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 4], Rules(end_at=2))
    assert not play(s, 5).over


def test_oware_style_chain_capture():
    rules = Rules(sowing="single", capture_counts=(2, 3), capture_side="opponent", capture_chain=True,
                  instant_capture=False, skip_origin=True)
    s = make([0, 0, 0, 0, 0, 3, 1, 2, 1, 5, 5, 5], rules)
    t = play(s, 5)               # sows 6,7,8 -> 2,3,2: all three captured backwards
    assert t.board[6:9] == [0, 0, 0]
    assert t.scores == [7, 0]


def test_random_games_conserve_seeds_and_terminate():
    rng = random.Random(0)
    for rules in (Rules(), Rules(sowing="single"), Rules(feeding=True),
                  Rules(instant_capture=False, skip_origin=True, sweep_own=True),
                  Rules(capture_side="opponent", capture_chain=True)):
        for _ in range(200):
            s = State.initial(rules)
            while not s.over:
                s = play(s, rng.choice(legal_moves(s)))
                assert sum(s.board) + sum(s.scores) == rules.total_seeds
                assert s.over or legal_moves(s)
            assert s.move_count <= rules.max_moves


def test_endless_relay_is_cut_off():
    # reachable from the opening (P1 b, P2 e, P1 d, P2 c, P1 a, P2 f, P1 e); player 2's pit c loops forever
    s = make([1, 0, 1, 0, 1, 0, 2, 1, 3, 1, 0, 2], to_move=1)
    trace = []
    play(s, 2, trace)
    assert any(e["type"] == "lap_limit" for e in trace)
    assert sum(e["type"] == "pickup" for e in trace) == Rules().max_laps


# --------------------------------------------------------------------------- houses and rounds

def test_houses_run_from_the_first_upstream_house():
    s = make([4] * 12, owners=SEVEN_FIVE)
    assert s.houses(0) == [11, 0, 1, 2, 3, 4, 5]
    assert s.houses(1) == [6, 7, 8, 9, 10]
    assert legal_moves(s) == list(range(7))
    assert legal_moves(make([4] * 12, to_move=1, owners=SEVEN_FIVE)) == list(range(5))


def test_sowing_from_a_won_house_on_the_far_side():
    s = make([0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 5, 2], owners=SEVEN_FIVE)
    t = play(s, 0)               # house 0 is pit 11: sows pits 0 and 1, pit 1 was empty -> turn ends
    assert t.board[11] == 0 and t.board[:2] == [1, 1]
    assert t.to_move == 1


def test_mid_sowing_four_in_a_won_house_goes_to_its_new_owner():
    s = make([0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 2, 3], to_move=1, owners=SEVEN_FIVE)
    t = play(s, 4)               # player 2's last house (pit 10) -> pit 11 (3 -> 4, owned by player 1), pit 0
    assert t.scores == [4, 0]
    assert t.board[11] == 0 and t.board[0] == 1


def test_last_seed_four_in_a_house_lost_to_the_opponent_still_goes_to_the_mover():
    s = make([0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 1, 3], to_move=1, owners=SEVEN_FIVE)
    t = play(s, 4)               # pit 10 -> pit 11 (3 -> 4, last seed): player 2 takes it
    assert t.scores == [0, 4]


def test_a_player_with_seeds_only_in_lost_houses_passes():
    s = make([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5], owners=SEVEN_FIVE)
    trace = []
    t = play(s, 1)               # pit 0 -> pit 1; player 2's houses (6..10) are all empty
    assert t.to_move == 0
    assert legal_moves(t) == [0, 2]


def test_houses_won_counts_seeds_in_fours():
    s = make([0] * 12)
    for scores, winner, h in (([28, 20], 0, [7, 5]), ([24, 24], -1, [6, 6]),
                              ([26, 22], 0, [7, 5]), ([25, 23], 0, [6, 6])):
        s.scores, s.winner = scores, winner
        assert houses_won(s) == h


def test_next_round_gives_won_houses_upstream_and_alternates_the_start():
    end = make([0] * 12)
    end.scores, end.winner = [28, 20], 0
    r2 = next_round(end)
    assert r2.round == 2 and r2.first == 1 and r2.to_move == 1
    assert r2.board == [4] * 12 and r2.scores == [0, 0]
    assert r2.houses(0) == [11, 0, 1, 2, 3, 4, 5] and r2.houses(1) == [6, 7, 8, 9, 10]

    r2.scores, r2.winner = [16, 32], 1          # player 2 wins 3 houses back, upstream of pit 6
    r3 = next_round(r2)
    assert r3.first == 0
    assert r3.houses(0) == [11, 0, 1, 2] and r3.houses(1) == [3, 4, 5, 6, 7, 8, 9, 10]


def test_player_two_gains_houses_upstream_of_their_own_row():
    end = make([0] * 12)
    end.scores, end.winner = [20, 28], 1
    r2 = next_round(end)
    assert r2.houses(1) == [5, 6, 7, 8, 9, 10, 11] and r2.houses(0) == [0, 1, 2, 3, 4]


def test_drawn_round_from_six_each_changes_no_houses():
    end = make([0] * 12)
    end.scores, end.winner = [24, 24], -1
    assert next_round(end).owners == [0] * 6 + [1] * 6


def test_houses_follow_seeds_not_round_result():
    # 7 houses vs 5, round drawn 24-24: player 2 is back to 6, taking pit 5 (upstream of their pit 6)
    end = make([0] * 12, owners=SEVEN_FIVE)
    end.scores, end.winner = [24, 24], -1
    r = next_round(end)
    assert r.houses(0) == [11, 0, 1, 2, 3, 4] and r.houses(1) == [5, 6, 7, 8, 9, 10]


def test_match_ends_when_a_player_has_no_houses():
    end = make([0] * 12)
    end.scores, end.winner = [48, 0], 0
    assert match_winner(end) == 0
    assert next_round(end) is None
    end.scores = [44, 4]
    assert match_winner(end) is None


def test_encoding_reads_from_the_movers_first_house():
    s = make([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0], to_move=1, owners=SEVEN_FIVE)
    x = encode(s)
    assert len(x) == input_size(s.rules)
    counts = [int(x[k * 16:(k + 1) * 16].argmax()) for k in range(12)]
    assert counts == [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]     # player 2's first house is pit 6
    own = x[12 * 17:12 * 18]
    assert list(own) == [1] * 5 + [0] * 7


def test_random_matches_conserve_seeds_keep_houses_whole_and_finish():
    rng = random.Random(1)
    finished = 0
    for _ in range(60):
        s = State.initial(Rules())
        for _round in range(40):
            while not s.over:
                s = play(s, rng.choice(legal_moves(s)))
                assert sum(s.board) + sum(s.scores) == 48
                assert s.over or legal_moves(s)
            if s.end_reason != "move limit reached":
                assert s.scores[0] % 4 == 0 and s.scores[1] % 4 == 0
            nxt = next_round(s)
            if nxt is None:
                finished += 1
                break
            h = [len(nxt.houses(0)), len(nxt.houses(1))]
            assert h == houses_won(s) and sum(h) == 12
            s = nxt
    assert finished > 0
