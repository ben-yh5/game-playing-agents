import numpy as np
import pytest

from server import bots as B, rate


@pytest.mark.parametrize("sport", B.SPORT_NAMES)
def test_a_random_bot_is_drawn_from_its_id_with_a_good_style(sport):
    a, b = B.random_bot(sport, 7), B.random_bot(sport, 7)
    assert a == b and a != B.random_bot(sport, 8)
    assert B.plays(a, sport)
    s = B.style(a, sport)
    assert ((0 <= s) & (s <= 1)).all()
    good = np.array(B.GOOD[sport]["styles"])
    assert np.abs(good - s).max(1).min() < 0.5, "near one of the evolved styles"
    assert B.bodies(a).shape == (B.team_size(sport), 7)


def test_ratings_count_points_against_the_baseline_bot():
    bots = [B.random_bot("table_tennis", s) for s in (1, 2)]
    shares = rate.shares("table_tennis", bots, envs=2, seconds=8.0)
    assert len(shares) == 2 and all(0 <= x <= 1 for x in shares)
    assert B.elo(0.5) == 1500 and B.elo(0.76) > B.elo(0.6) > 1500 > B.elo(0.3)
