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
