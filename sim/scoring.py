"""Real match scoring, used by the viewer server (training just counts points)."""


class BadmintonScore:
    """Rally scoring to 21 (win by 2, capped at 30), best of 3 games; rally winner serves."""

    def __init__(self):
        self.points = [0, 0]
        self.games = [0, 0]
        self.server = 0
        self.winner = None

    @property
    def side(self):
        # serve from the right court on an even score
        return 1 if self.points[self.server] % 2 == 0 else -1

    def point(self, w):
        if self.winner is not None or w not in (0, 1):
            return
        self.points[w] += 1
        self.server = w
        a, b = self.points[w], self.points[1 - w]
        if (a >= 21 and a - b >= 2) or a == 30:
            self.games[w] += 1
            self.points = [0, 0]
            if self.games[w] == 2:
                self.winner = w

    def display(self):
        return {"points": [str(p) for p in self.points], "games": list(self.games), "sets": None,
                "server": self.server, "winner": self.winner}


class TennisScore:
    """Games and sets with a 7-point tiebreak at 6-6, best of 3 sets."""

    NAMES = ["0", "15", "30", "40"]

    def __init__(self):
        self.points = [0, 0]
        self.games = [0, 0]
        self.sets = [0, 0]
        self.game_server = 0
        self.tiebreak = False
        self.tb_first = 0
        self.winner = None

    @property
    def server(self):
        if not self.tiebreak:
            return self.game_server
        n = sum(self.points)          # first point by tb_first, then two each
        return self.tb_first if ((n + 1) // 2) % 2 == 0 else 1 - self.tb_first

    @property
    def side(self):
        return 1 if sum(self.points) % 2 == 0 else -1

    def point(self, w):
        if self.winner is not None or w not in (0, 1):
            return
        self.points[w] += 1
        a, b = self.points[w], self.points[1 - w]
        need = 7 if self.tiebreak else 4
        if a >= need and a - b >= 2:
            self._game(w)

    def _game(self, w):
        tb = self.tiebreak
        self.points = [0, 0]
        self.games[w] += 1
        a, b = self.games[w], self.games[1 - w]
        if tb or (a >= 6 and a - b >= 2):
            self.sets[w] += 1
            self.games = [0, 0]
            self.tiebreak = False
            if self.sets[w] == 2:
                self.winner = w
            # after a tiebreak, the player who received first in it serves first
            self.game_server = 1 - self.tb_first if tb else 1 - self.game_server
            return
        self.game_server = 1 - self.game_server
        if self.games == [6, 6]:
            self.tiebreak = True
            self.tb_first = self.game_server

    def display(self):
        p = self.points
        if self.tiebreak:
            pts = [str(x) for x in p]
        elif p[0] >= 3 and p[1] >= 3:
            if p[0] == p[1]:
                pts = ["40", "40"]
            else:
                lead = 0 if p[0] > p[1] else 1
                pts = ["AD", "40"] if lead == 0 else ["40", "AD"]
        else:
            pts = [self.NAMES[min(x, 3)] for x in p]
        return {"points": pts, "games": list(self.games), "sets": list(self.sets),
                "server": self.server, "winner": self.winner, "tiebreak": self.tiebreak}


class PickleballScore:
    """Singles side-out scoring: only the server scores, games to 11 (win by 2), best of 3.

    The server serves from the right court on an even score of their own. The player
    who received first in a game serves first in the next."""

    def __init__(self):
        self.points = [0, 0]
        self.games = [0, 0]
        self.server = 0
        self.game_first = 0
        self.winner = None

    @property
    def side(self):
        return 1 if self.points[self.server] % 2 == 0 else -1

    def point(self, w):
        if self.winner is not None or w not in (0, 1):
            return
        if w != self.server:            # side out
            self.server = w
            return
        self.points[w] += 1
        a, b = self.points[w], self.points[1 - w]
        if a >= 11 and a - b >= 2:
            self.games[w] += 1
            self.points = [0, 0]
            self.game_first = self.server = 1 - self.game_first
            if self.games[w] == 2:
                self.winner = w

    def display(self):
        return {"points": [str(p) for p in self.points], "games": list(self.games), "sets": None,
                "server": self.server, "winner": self.winner}


class TableTennisScore:
    """Games to 11 (win by 2), best of 5 (ITTF Laws 2.11-2.13).

    Serve passes to the receiver after every 2 points, and after every point from 10-10.
    Whoever served first in a game receives first in the next. Singles has no service
    court, so the side is always the same; ends are not changed."""

    side = 1

    def __init__(self):
        self.points = [0, 0]
        self.games = [0, 0]
        self.game_first = 0
        self.winner = None

    @property
    def server(self):
        n = sum(self.points)
        turn = n // 2 if n < 20 else n - 10       # from 10-10 one serve each
        return self.game_first if turn % 2 == 0 else 1 - self.game_first

    def point(self, w):
        if self.winner is not None or w not in (0, 1):
            return
        self.points[w] += 1
        a, b = self.points[w], self.points[1 - w]
        if a >= 11 and a - b >= 2:
            self.games[w] += 1
            self.points = [0, 0]
            self.game_first = 1 - self.game_first
            if self.games[w] == 3:
                self.winner = w

    def display(self):
        return {"points": [str(p) for p in self.points], "games": list(self.games), "sets": None,
                "server": self.server, "winner": self.winner}


class SoccerScore:
    """Goals over two halves. The env runs the (stopped) clock and decides the kick-offs;
    the match winner is 2 for a draw."""

    server = None

    def __init__(self):
        self.goals = [0, 0]
        self.half = 0
        self.winner = None

    def point(self, w, reason):
        if self.winner is not None:
            return
        if reason == "goal":
            self.goals[w] += 1
        elif reason == "half_time":
            self.half = 1
        elif reason == "full_time":
            a, b = self.goals
            self.winner = 0 if a > b else 1 if b > a else 2

    def display(self):
        return {"points": [str(g) for g in self.goals], "games": [], "sets": None, "server": None,
                "winner": self.winner, "half": self.half}


class VolleyballScore:
    """Beach volleyball: rally scoring, sets to 21 (a deciding third set to 15), win by 2
    with no cap, best of 3 (FIVB Beach Rules 6.1-6.3). The env rotates the servers; this
    tracks points and sets, and which team serves first in a set: the one that did not
    serve first in the previous set (the third set's coin toss is replaced by the same rule)."""

    def __init__(self):
        self.points = [0, 0]
        self.sets = [0, 0]
        self.server = 0            # serving team
        self.set_first = 0
        self.new_set = False       # the last point ended a set
        self.winner = None

    def point(self, w, reason=None):
        self.new_set = False
        if self.winner is not None or w not in (0, 1):
            return
        self.points[w] += 1
        self.server = w
        target = 15 if sum(self.sets) == 2 else 21
        if self.points[w] >= target and self.points[w] - self.points[1 - w] >= 2:
            self.sets[w] += 1
            self.points = [0, 0]
            self.new_set = True
            self.set_first = self.server = 1 - self.set_first
            if self.sets[w] == 2:
                self.winner = w

    def display(self):
        return {"points": [str(p) for p in self.points], "games": list(self.sets), "sets": list(self.sets),
                "server": self.server, "winner": self.winner}


class BasketballScore:
    """FIBA 3x3 (art. 6): 1 point inside the arc, 2 behind it; the first team to 21 wins, else
    the higher score after 10 minutes (the env runs the clock); a tie goes to overtime, won by
    the first team to score 2 points in it."""

    server = None

    def __init__(self):
        self.points = [0, 0]
        self.ot = None             # score when overtime began
        self.winner = None

    def point(self, w, reason):
        if self.winner is not None:
            return
        if reason in ("one_point", "two_points"):
            self.points[w] += 1 if reason == "one_point" else 2
            if self.points[w] >= 21 or (self.ot is not None and self.points[w] - self.ot[w] >= 2):
                self.winner = w
        elif reason == "full_time" and self.ot is None:
            a, b = self.points
            if a == b:
                self.ot = list(self.points)
            else:
                self.winner = 0 if a > b else 1

    def display(self):
        return {"points": [str(p) for p in self.points], "games": [], "sets": None, "server": None,
                "winner": self.winner, "ot": self.ot is not None}


def make_score(sport_name):
    return {"badminton": BadmintonScore, "tennis": TennisScore, "pickleball": PickleballScore,
            "table_tennis": TableTennisScore, "soccer_3v3": SoccerScore,
            "volleyball": VolleyballScore, "basketball": BasketballScore}[sport_name]()
