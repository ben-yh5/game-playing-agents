// Match scoring: the real formats, and the short ones the site plays (make_score). A port of
// sim/scoring.py.

export interface Display {
  points: string[]; games: number[]; sets: number[] | null; server: number | null; winner: number | null;
  [k: string]: unknown;
}

export interface Score {
  winner: number | null;
  readonly server: number | null;
  readonly side?: number;
  new_set?: boolean;
  set_first?: number;
  point(w: number, reason?: string): void;
  display(): Display;
}

/** Rally scoring to 21 (win by 2, capped at 30), best of 3 games; rally winner serves. */
class BadmintonScore implements Score {
  points = [0, 0];
  games = [0, 0];
  server = 0;
  winner: number | null = null;
  constructor(private to_win = 2) {}
  // serve from the right court on an even score
  get side() {
    return this.points[this.server] % 2 === 0 ? 1 : -1;
  }
  point(w: number) {
    if (this.winner !== null || (w !== 0 && w !== 1)) return;
    this.points[w] += 1;
    this.server = w;
    const a = this.points[w], b = this.points[1 - w];
    if ((a >= 21 && a - b >= 2) || a === 30) {
      this.games[w] += 1;
      this.points = [0, 0];
      if (this.games[w] === this.to_win) this.winner = w;
    }
  }
  display() {
    return { points: this.points.map(String), games: [...this.games], sets: null, server: this.server, winner: this.winner };
  }
}

/** Games and sets with a 7-point tiebreak at set_games all, best of 2 * sets_to_win - 1 sets. */
class TennisScore implements Score {
  static NAMES = ['0', '15', '30', '40'];
  points = [0, 0];
  games = [0, 0];
  sets = [0, 0];
  game_server = 0;
  tiebreak = false;
  tb_first = 0;
  winner: number | null = null;
  constructor(private to_win = 2, private set_games = 6) {}
  get server() {
    if (!this.tiebreak) return this.game_server;
    const n = this.points[0] + this.points[1];      // first point by tb_first, then two each
    return Math.floor((n + 1) / 2) % 2 === 0 ? this.tb_first : 1 - this.tb_first;
  }
  get side() {
    return (this.points[0] + this.points[1]) % 2 === 0 ? 1 : -1;
  }
  point(w: number) {
    if (this.winner !== null || (w !== 0 && w !== 1)) return;
    this.points[w] += 1;
    const a = this.points[w], b = this.points[1 - w];
    if (a >= (this.tiebreak ? 7 : 4) && a - b >= 2) this.game(w);
  }
  private game(w: number) {
    const tb = this.tiebreak;
    this.points = [0, 0];
    this.games[w] += 1;
    const a = this.games[w], b = this.games[1 - w];
    if (tb || (a >= this.set_games && a - b >= 2)) {
      this.sets[w] += 1;
      this.games = [0, 0];
      this.tiebreak = false;
      if (this.sets[w] === this.to_win) this.winner = w;
      // after a tiebreak, the player who received first in it serves first
      this.game_server = tb ? 1 - this.tb_first : 1 - this.game_server;
      return;
    }
    this.game_server = 1 - this.game_server;
    if (this.games[0] === this.set_games && this.games[1] === this.set_games) {
      this.tiebreak = true;
      this.tb_first = this.game_server;
    }
  }
  display() {
    const p = this.points;
    let pts: string[];
    if (this.tiebreak) pts = p.map(String);
    else if (p[0] >= 3 && p[1] >= 3) pts = p[0] === p[1] ? ['40', '40'] : p[0] > p[1] ? ['AD', '40'] : ['40', 'AD'];
    else pts = p.map((x) => TennisScore.NAMES[Math.min(x, 3)]);
    return { points: pts, games: [...this.games], sets: [...this.sets], server: this.server, winner: this.winner, tiebreak: this.tiebreak };
  }
}

/** Games to 11 (win by 2), best of 5 (ITTF Laws 2.11-2.13). Serve passes after every 2 points, and
 * after every point from 10-10; whoever served first in a game receives first in the next. */
class TableTennisScore implements Score {
  readonly side = 1;
  points = [0, 0];
  games = [0, 0];
  game_first = 0;
  winner: number | null = null;
  constructor(private to_win = 3) {}
  get server() {
    const n = this.points[0] + this.points[1];
    const turn = n < 20 ? Math.floor(n / 2) : n - 10;     // from 10-10 one serve each
    return turn % 2 === 0 ? this.game_first : 1 - this.game_first;
  }
  point(w: number) {
    if (this.winner !== null || (w !== 0 && w !== 1)) return;
    this.points[w] += 1;
    const a = this.points[w], b = this.points[1 - w];
    if (a >= 11 && a - b >= 2) {
      this.games[w] += 1;
      this.points = [0, 0];
      this.game_first = 1 - this.game_first;
      if (this.games[w] === this.to_win) this.winner = w;
    }
  }
  display() {
    return { points: this.points.map(String), games: [...this.games], sets: null, server: this.server, winner: this.winner };
  }
}

/** Goals over two halves; the env runs the clock. A draw is 2, or with golden_goal plays on to the next goal. */
class SoccerScore implements Score {
  readonly server = null;
  goals = [0, 0];
  half = 0;
  winner: number | null = null;
  extra = false;
  constructor(private golden_goal = false) {}
  point(w: number, reason?: string) {
    if (this.winner !== null) return;
    if (reason === 'goal') {
      this.goals[w] += 1;
      if (this.extra) this.winner = w;
    } else if (reason === 'half_time') this.half = 1;
    else if (reason === 'full_time' && !this.extra) {
      const [a, b] = this.goals;
      if (a === b && this.golden_goal) this.extra = true;
      else this.winner = a > b ? 0 : b > a ? 1 : 2;
    }
  }
  display() {
    return { points: this.goals.map(String), games: [], sets: null, server: null, winner: this.winner, half: this.half, ot: this.extra };
  }
}

/** Beach volleyball: rally scoring, sets to 21 (a deciding set to 15), win by 2, best of 3 (FIVB
 * 6.1-6.3). Each set is served first by the team that did not serve first in the previous one. */
class VolleyballScore implements Score {
  points = [0, 0];
  sets = [0, 0];
  server = 0;
  set_first = 0;
  new_set = false;            // the last point ended a set
  winner: number | null = null;
  constructor(private to_win = 2, private set_to = 21, private last_set_to = 15) {}
  point(w: number) {
    this.new_set = false;
    if (this.winner !== null || (w !== 0 && w !== 1)) return;
    this.points[w] += 1;
    this.server = w;
    const target = this.sets[0] + this.sets[1] === 2 * this.to_win - 2 ? this.last_set_to : this.set_to;
    if (this.points[w] >= target && this.points[w] - this.points[1 - w] >= 2) {
      this.sets[w] += 1;
      this.points = [0, 0];
      this.new_set = true;
      this.set_first = this.server = 1 - this.set_first;
      if (this.sets[w] === this.to_win) this.winner = w;
    }
  }
  display() {
    return { points: this.points.map(String), games: [...this.sets], sets: [...this.sets], server: this.server, winner: this.winner };
  }
}

/** FIBA 3x3: 1 point inside the arc, 2 behind it; first to 21, else the higher score after 10 minutes
 * (the env runs the clock); a tie goes to overtime, won by the first team to score 2 in it. */
class BasketballScore implements Score {
  readonly server = null;
  points = [0, 0];
  ot: number[] | null = null;   // score when overtime began
  winner: number | null = null;
  constructor(private game_to = 21) {}
  point(w: number, reason?: string) {
    if (this.winner !== null) return;
    if (reason === 'one_point' || reason === 'two_points') {
      this.points[w] += reason === 'one_point' ? 1 : 2;
      if (this.points[w] >= this.game_to || (this.ot !== null && this.points[w] - this.ot[w] >= 2)) this.winner = w;
    } else if (reason === 'full_time' && this.ot === null) {
      const [a, b] = this.points;
      if (a === b) this.ot = [...this.points];
      else this.winner = a > b ? 0 : 1;
    }
  }
  display() {
    return { points: this.points.map(String), games: [], sets: null, server: null, winner: this.winner, ot: this.ot !== null };
  }
}

// the site's short matches: one game, one short set, one set to 15, golden goal for a drawn game
const SHORT: Record<string, () => Score> = {
  badminton: () => new BadmintonScore(1),
  tennis: () => new TennisScore(1, 4),
  table_tennis: () => new TableTennisScore(1),
  soccer_3v3: () => new SoccerScore(true),
  volleyball: () => new VolleyballScore(1, 21, 15),
  basketball: () => new BasketballScore(),
};

export function make_score(sport: string, short = false): Score {
  if (short) return SHORT[sport]();
  return {
    badminton: () => new BadmintonScore(), tennis: () => new TennisScore(), table_tennis: () => new TableTennisScore(),
    soccer_3v3: () => new SoccerScore(), volleyball: () => new VolleyballScore(), basketball: () => new BasketballScore(),
  }[sport]!();
}
