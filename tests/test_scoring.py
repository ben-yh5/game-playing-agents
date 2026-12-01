from sim.scoring import BadmintonScore, TennisScore


def test_badminton_game_needs_two_clear_and_caps_at_30():
    s = BadmintonScore()
    for _ in range(20):
        s.point(0); s.point(1)
    assert s.points == [20, 20]
    s.point(0)
    assert s.games == [0, 0]
    for _ in range(8):
        s.point(1); s.point(0)
    s.point(1)
    assert s.points == [29, 29]
    s.point(1)
    assert s.games == [0, 1] and s.points == [0, 0]


def test_badminton_rally_winner_serves_from_side_by_parity():
    s = BadmintonScore()
    s.point(1)
    assert s.server == 1 and s.side == -1   # 1 point: odd -> left court
    s.point(1)
    assert s.side == 1


def test_tennis_deuce_advantage_and_game():
    s = TennisScore()
    for _ in range(3):
        s.point(0); s.point(1)
    assert s.display()["points"] == ["40", "40"]
    s.point(1)
    assert s.display()["points"] == ["40", "AD"]
    s.point(1)
    assert s.games == [0, 1] and s.game_server == 1


def test_tennis_tiebreak_serve_rotation_and_set():
    s = TennisScore()
    for _ in range(6):
        for _ in range(4): s.point(0)
        for _ in range(4): s.point(1)
    assert s.tiebreak
    first = s.server
    servers = []
    for i in range(6):
        servers.append(s.server)
        s.point(i % 2)
    assert servers == [first, 1 - first, 1 - first, first, first, 1 - first]
    for _ in range(7):
        s.point(0)
    assert s.sets == [1, 0] and not s.tiebreak


def test_short_matches_are_one_game_one_short_set_or_one_set():
    from sim.scoring import make_score

    for sport, points in (("table_tennis", 11), ("badminton", 21)):
        s = make_score(sport, short=True)
        for _ in range(points):
            s.point(0)
        assert s.winner == 0, sport
    t = make_score("tennis", short=True)
    for _ in range(4 * 4):                   # four love games
        t.point(0)
    assert t.winner == 0 and t.sets == [1, 0]
    v = make_score("volleyball", short=True)
    for _ in range(15):
        v.point(1)
    assert v.winner == 1, "one set, to 15"


def test_a_drawn_short_soccer_match_is_decided_by_the_next_goal():
    from sim.scoring import make_score

    s = make_score("soccer_3v3", short=True)
    s.point(0, "goal")
    s.point(1, "goal")
    s.point(2, "half_time")
    s.point(2, "full_time")
    assert s.winner is None and s.display()["ot"]
    s.point(2, "half_time")
    s.point(1, "goal")
    assert s.winner == 1
