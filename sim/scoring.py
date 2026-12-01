"""Match scoring: the real formats by default, and the short ones the site plays (make_score)."""


class BadmintonScore:
    """Rally scoring to 21 (win by 2, capped at 30), best of 3 games; rally winner serves."""

    def __init__(self, games_to_win=2):
        self.to_win = games_to_win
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
            if self.games[w] == self.to_win:
                self.winner = w

    def display(self):
        return {"points": [str(p) for p in self.points], "games": list(self.games), "sets": None,
                "server": self.server, "winner": self.winner}


class TennisScore:
    """Games and sets with a 7-point tiebreak at 6-6, best of 3 sets (or sets of set_games
    games with the tiebreak at set_games all, as in short sets)."""

    NAMES = ["0", "15", "30", "40"]

    def __init__(self, sets_to_win=2, set_games=6):
        self.to_win = sets_to_win
        self.set_games = set_games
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
        if tb or (a >= self.set_games and a - b >= 2):
            self.sets[w] += 1
            self.games = [0, 0]
            self.tiebreak = False
            if self.sets[w] == self.to_win:
                self.winner = w
            # after a tiebreak, the player who received first in it serves first
            self.game_server = 1 - self.tb_first if tb else 1 - self.game_server
            return
        self.game_server = 1 - self.game_server
        if self.games == [self.set_games, self.set_games]:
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


class TableTennisScore:
    """Games to 11 (win by 2), best of 5 (ITTF Laws 2.11-2.13).

    Serve passes to the receiver after every 2 points, and after every point from 10-10.
    Whoever served first in a game receives first in the next. Singles has no service
    court, so the side is always the same; ends are not changed."""

    side = 1

    def __init__(self, games_to_win=3):
        self.to_win = games_to_win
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
            if self.games[w] == self.to_win:
                self.winner = w

    def display(self):
        return {"points": [str(p) for p in self.points], "games": list(self.games), "sets": None,
                "server": self.server, "winner": self.winner}


class SoccerScore:
    """Goals over two halves. The env runs the (stopped) clock and decides the kick-offs;
    the match winner is 2 for a draw, or with golden_goal a draw plays on until the next goal."""

    server = None

    def __init__(self, golden_goal=False):
        self.goals = [0, 0]
        self.half = 0
        self.winner = None
        self.golden_goal = golden_goal
        self.extra = False

    def point(self, w, reason):
        if self.winner is not None:
            return
        if reason == "goal":
            self.goals[w] += 1
            if self.extra:
                self.winner = w
        elif reason == "half_time":
            self.half = 1
        elif reason == "full_time" and not self.extra:
            a, b = self.goals
            if a == b and self.golden_goal:
                self.extra = True
            else:
                self.winner = 0 if a > b else 1 if b > a else 2

    def display(self):
        return {"points": [str(g) for g in self.goals], "games": [], "sets": None, "server": None,
                "winner": self.winner, "half": self.half, "ot": self.extra}


class VolleyballScore:
    """Beach volleyball: rally scoring, sets to 21 (a deciding third set to 15), win by 2
    with no cap, best of 3 (FIVB Beach Rules 6.1-6.3). The env rotates the servers; this
    tracks points and sets, and which team serves first in a set: the one that did not
    serve first in the previous set (the third set's coin toss is replaced by the same rule)."""

    def __init__(self, sets_to_win=2, set_to=21, last_set_to=15):
        self.points = [0, 0]
        self.sets = [0, 0]
        self.server = 0            # serving team
        self.to_win, self.set_to, self.last_set_to = sets_to_win, set_to, last_set_to
        self.set_first = 0
        self.new_set = False       # the last point ended a set
        self.winner = None

    def point(self, w, reason=None):
        self.new_set = False
        if self.winner is not None or w not in (0, 1):
            return
        self.points[w] += 1
        self.server = w
        target = self.last_set_to if sum(self.sets) == 2 * self.to_win - 2 else self.set_to
        if self.points[w] >= target and self.points[w] - self.points[1 - w] >= 2:
            self.sets[w] += 1
            self.points = [0, 0]
            self.new_set = True
            self.set_first = self.server = 1 - self.set_first
            if self.sets[w] == self.to_win:
                self.winner = w

    def display(self):
        return {"points": [str(p) for p in self.points], "games": list(self.sets), "sets": list(self.sets),
                "server": self.server, "winner": self.winner}


class BasketballScore:
    """FIBA 3x3 (art. 6): 1 point inside the arc, 2 behind it; the first team to 21 wins, else
    the higher score after 10 minutes (the env runs the clock); a tie goes to overtime, won by
    the first team to score 2 points in it."""

    server = None

    def __init__(self, game_to=21):
        self.points = [0, 0]
        self.ot = None             # score when overtime began
        self.game_to = game_to
        self.winner = None

    def point(self, w, reason):
        if self.winner is not None:
            return
        if reason in ("one_point", "two_points"):
            self.points[w] += 1 if reason == "one_point" else 2
            if self.points[w] >= self.game_to or (self.ot is not None and self.points[w] - self.ot[w] >= 2):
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


# the site's short matches: one game, one short set, one set to 15, golden goal for a drawn game
SHORT = {"badminton": lambda: BadmintonScore(games_to_win=1),
         "tennis": lambda: TennisScore(sets_to_win=1, set_games=4),
         "table_tennis": lambda: TableTennisScore(games_to_win=1),
         "soccer_3v3": lambda: SoccerScore(golden_goal=True),
         "volleyball": lambda: VolleyballScore(sets_to_win=1, last_set_to=15),
         "basketball": lambda: BasketballScore()}


def make_score(sport_name, short=False):
    if short:
        return SHORT[sport_name]()
    return {"badminton": BadmintonScore, "tennis": TennisScore,
            "table_tennis": TableTennisScore, "soccer_3v3": SoccerScore,
            "volleyball": VolleyballScore, "basketball": BasketballScore}[sport_name]()
