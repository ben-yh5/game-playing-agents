// Knockout tournaments: 16 bots, seeded by rating, four rounds of short matches. A port of
// server/tournament.py, kept in the browser.
//
// The entrants are the bots the user picked, then random bots. Matches are played in this worker
// (the same sessions the live view uses, much faster than real time). Nothing of a match is stored
// but its seed and when it ended: a replay plays it again. The entrants' bots are kept with the
// tournament, so editing a bot later doesn't change its replays.
import type { Bot, Ev, Frame, Match, Tournament } from '../types';
import { BadRequest, resolve } from './bots';
import * as kv from './kv';
import type { Advancing, MatchInfo } from './session';

export const SIZE = 16;
const ROUNDS = 4;
// bracket order of the seeds, so 1 and 2 can only meet in the final
const SEEDING = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15];
const ROUND_NAMES = ['Round of 16', 'Quarterfinals', 'Semifinals', 'Final'];
const MAX_SECONDS = 1800.0;    // of play: a match that somehow never ends is cut off
export const TAIL = 2.0;       // seconds of play kept after the winning point

export interface Played extends Match { seed: number; end?: number }
export interface Stored extends Tournament { rounds: Played[][]; bots: Record<string, Bot> }

export type MakeSession = (sport: string, ids: string[], bots: Bot[], seed: number) => Advancing;

const key = (id: string) => `t/${id}`;
export const save = (t: Stored) => kv.set(key(t.id), t);

export async function load(id: string): Promise<Stored> {
  const t = await kv.get<Stored>(key(id));
  if (!t) throw new BadRequest(`no tournament ${id}`);
  return t;
}

export async function remove(id: string) {
  await load(id);
  await kv.del(key(id));
}

export function summary(t: Stored) {
  const champ = t.rounds[ROUNDS - 1][0];
  const win = champ.winner === null ? null : champ.ab[champ.winner];
  return { id: t.id, sport: t.sport, created: t.created, status: t.status, champion: t.entrants.find((e) => e.id === win)?.name ?? null };
}

export const all = () => kv.all<Stored>('t/');

export async function listing(sport: string) {
  return (await all()).filter((t) => t.sport === sport).sort((a, b) => b.created - a.created).map(summary);
}

const int = (n: number) => Math.floor(Math.random() * n);

/** A tournament of the picked bots (ids, at most 16) filled up with random bots. */
export async function create(sport: string, picked: string[]): Promise<Stored> {
  if (new Set(picked).size !== picked.length || picked.length > SIZE) throw new BadRequest(`pick up to ${SIZE} different bots`);
  const ids = [...picked];
  while (ids.length < SIZE) ids.push(`rand/${sport}/${1 + int(1e9)}`);   // no rated pool here: unrated random bots
  const bots = await Promise.all(ids.map((i) => resolve(i, sport)));
  // (no ratings: the seeds follow the order picked, then the random bots)
  const entrants = ids.map((id, k) => ({ id, name: bots[k].name, rating: null, seed: k + 1 }));
  const by_seed = Object.fromEntries(entrants.map((e) => [e.seed, e.id]));
  const order = SEEDING.map((s) => by_seed[s]);
  const rounds = Array.from({ length: ROUNDS }, (_, r) => Array.from({ length: SIZE >> (r + 1) }, (_, j): Played => ({
    ab: r === 0 ? [order[2 * j], order[2 * j + 1]] : [null, null], winner: null, score: null, status: 'waiting', seed: int(2 ** 31),
  })));
  const stamp = new Date().toISOString().replace(/\D/g, '').slice(4, 14);
  const t: Stored = { id: `${stamp.slice(0, 4)}-${stamp.slice(4)}-${int(65536).toString(16).padStart(4, '0')}`, sport,
    created: Date.now() / 1000, status: 'playing', entrants, rounds, round_names: ROUND_NAMES,
    bots: Object.fromEntries(ids.map((id, k) => [id, bots[k]])) };
  await save(t);
  return t;
}

/** Fill round r + 1 from round r's winners. */
export function advance(t: Stored, r: number) {
  if (r + 1 < ROUNDS) t.rounds[r].forEach((m, j) => (t.rounds[r + 1][j >> 1].ab[j % 2] = m.ab[m.winner!]));
  else t.status = 'done';
}

/** The match's score in a line per side: points won in a one-game (one-set) match, games in tennis,
 * goals or basketball points. */
function tally(sport: string, points: Extract<Ev, { type: 'point' }>[]) {
  if (sport === 'soccer_3v3' || sport === 'basketball') return points[points.length - 1].score.points.map(Number);
  if (sport === 'tennis') {
    const games = [0, 0];
    let prev = { games: [0, 0], sets: [0, 0] };
    for (const { score: sc } of points) {
      for (const i of [0, 1]) if (sc.games[i] > prev.games[i] || sc.sets![i] > prev.sets[i]) games[i] += 1;
      prev = { games: sc.games, sets: sc.sets! };
    }
    return games;
  }
  return [0, 1].map((i) => points.filter((p) => p.winner === i).length);
}

/** Play one match to the end, a slice at a time (yield lets the live view's pulls in between): the
 * winner (0/1), its score and when it ended. */
export async function play(session: Advancing, sport: string, yieldNow: () => Promise<boolean>) {
  const points: Extract<Ev, { type: 'point' }>[] = [];
  let first: number | null = null;
  for (;;) {
    const [fr, ev] = session.advance(600);
    first ??= fr[0].t;
    for (const e of ev) {
      if (e.type === 'point') points.push(e);
      if (e.type === 'match_over') return { winner: e.winner, score: tally(sport, points), end: e.t };
    }
    if (fr[fr.length - 1].t - first > MAX_SECONDS) throw new Error(`${sport} match did not finish`);
    if (await yieldNow()) return null;     // the tournament was deleted
  }
}

/** A tournament match, played again from its seed up to TAIL seconds after the winning point. */
export class Replay implements Advancing {
  private done = false;
  constructor(private session: Advancing, private until: number) {}
  match_info(): MatchInfo {
    return this.session.match_info();
  }
  advance(n: number): [Frame[], Ev[]] {
    if (this.done) return [[], []];
    const [fr, ev] = this.session.advance(n);
    this.done = fr.length > 0 && fr[fr.length - 1].t >= this.until;
    return [fr.filter((f) => f.t <= this.until), ev.filter((e) => e.t <= this.until)];
  }
}
