// Who plays: bots. A port of server/bots.py (and server/custom.py, with the bots made on the site
// kept in the browser).
//
// A racket bot is a person: name, age, body (sim/traits) and style (sim/scripted STYLE). A team bot is a
// club: a name, a roster of people and a team style (sim/team_scripted STYLES).
// A random bot is drawn from its id, "rand/<sport>/<seed>", so nothing is stored. Its style is one of the
// best styles evolved in the old style tournaments (sim/good_styles.json) with some variation, so random
// bots play well; its people are drawn from the adult population. Racket bots play every racket sport.
import GOOD from '../../../sim/good_styles.json';
import { seeded, type Rng } from '../sim/rng';
import { STYLE } from '../sim/scripted';
import { SPORTS } from '../sim/sports';
import { STYLES } from '../sim/team_scripted';
import { TEAM_SPORTS } from '../sim/team_sports';
import * as tr from '../sim/traits';
import type { Body, Bot, Person } from '../types';
import * as kv from './kv';
import { player_name, roster, team_name } from './names';

const STYLE_SPREAD = 0.12;    // how far a random bot's style strays from the evolved one it starts from
const BODY_KEYS = ['height', 'span', 'hand', 'reaction', 'misread', 'fatigue', 'agility'] as const;
export const SPORT_NAMES = [...Object.keys(SPORTS), ...Object.keys(TEAM_SPORTS)];

export const is_team = (sport: string) => sport in TEAM_SPORTS;
const team_size = (sport: string) => (is_team(sport) ? TEAM_SPORTS[sport].n : 1);
export const style_names = (sport: string): string[] => (is_team(sport) ? STYLES[TEAM_SPORTS[sport].kind] : STYLE);

const r3 = (x: number) => Math.round(x * 1000) / 1000;
const clip = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

function body_dict(b: number[]): Body {
  const p = tr.pad(b);
  return Object.fromEntries(BODY_KEYS.map((k, j) => [k, k === 'hand' ? Math.round(p[j]) : r3(p[j])])) as unknown as Body;
}

const age = (rng: Rng) => clip(Math.round(27 + 5 * rng.normal()), 17, 42);

export function random_bot(sport: string, seed: number): Bot {
  const rng = seeded(`${sport}/${seed}`);
  const good = (GOOD as Record<string, { styles: number[][] }>)[sport].styles;
  const base = good[Math.floor(rng.uniform() * good.length)];
  const style = Object.fromEntries(style_names(sport).map((k, j) => [k, r3(clip(base[j] + STYLE_SPREAD * rng.normal(), 0, 1))]));
  const bot = { id: `rand/${sport}/${seed}`, kind: is_team(sport) ? sport : 'racket', style };
  if (is_team(sport)) {
    const n = team_size(sport);
    const names = roster(seed, n);
    const bodies = tr.sample(rng, n);
    return { ...bot, name: team_name(seed, seed), players: names.map((name, j) => ({ name, age: age(rng), body: body_dict(bodies[j]) })) };
  }
  return { ...bot, name: player_name(seed), age: age(rng), body: body_dict(tr.sample(rng, 1)[0]) };
}

export const plays = (bot: Bot, sport: string) => bot.kind === (is_team(sport) ? sport : 'racket');

/** each player's body as the sim's list */
export const bodies = (bot: Bot) => (bot.players ?? [bot as Person]).map((p) => BODY_KEYS.map((k) => +p.body[k]));
export const style = (bot: Bot, sport: string) => style_names(sport).map((k) => bot.style[k]);
export const label = (bot: Bot) => (bot.age !== undefined ? `${bot.name} · ${bot.age}` : bot.name);

/** A rating from the share of points won against the baseline bot (1500 = its equal). */
export function elo(share: number) {
  const p = clip(share, 0.02, 0.98);
  return Math.round(1500 + 400 * Math.log10(p / (1 - p)));
}

export class BadRequest extends Error {}

/** The bot an id names ("rand/<sport>/<seed>" or "custom/<id>"), checked to play this sport. */
export async function resolve(aid: string, sport: string): Promise<Bot> {
  let bot: Bot;
  if (aid.startsWith('rand/')) {
    const [, s, seed] = aid.split('/');
    if (!SPORT_NAMES.includes(s) || !/^\d+$/.test(seed)) throw new BadRequest(`unknown bot ${aid}`);
    bot = random_bot(s, +seed);
  } else if (aid.startsWith('custom/')) bot = await get(aid.slice(7));
  else throw new BadRequest(`unknown bot ${aid}`);
  if (!plays(bot, sport)) throw new BadRequest(`${bot.name} doesn't play ${sport.replace('_', ' ')}`);
  return bot;
}

// ---------------------------------------------------------------- bots made on the site
// Each is checked against the human ranges of sim/traits; ages are part of who they are and never change.

const RANGES: Record<string, number[]> = {
  height: [1.40, 2.20], reaction: tr.REACTION.slice(2), misread: tr.MISREAD.slice(2), fatigue: tr.FATIGUE.slice(2),
  agility: tr.AGILITY.slice(2),
};
const SPAN = [0.9, 1.1];        // arm span over height
const AGE = [12, 80];
const KINDS = ['racket', ...SPORT_NAMES.filter(is_team)];

export const all_bots = async () => (await kv.get<Bot[]>('bots')) ?? [];

export async function get(bid: string) {
  const b = (await all_bots()).find((b) => b.id === `custom/${bid}`);
  if (!b) throw new BadRequest(`no bot ${bid}`);
  return b;
}

function within(name: string, x: unknown, lo: number, hi: number) {
  const v = Number(x);
  if (!(v >= lo && v <= hi)) throw new BadRequest(`${name} must be between ${lo} and ${hi}`);
  return v;
}

function named(x: unknown, what: string) {
  const s = String(x ?? '').trim();
  if (s.length < 1 || s.length > 24) throw new BadRequest(`${what} needs a name of 1 to 24 characters`);
  return s;
}

function person(p: any, what: string): Person {
  const b = p?.body ?? {};
  const body: any = Object.fromEntries(Object.entries(RANGES).map(([k, [lo, hi]]) => [k, within(k, b[k] ?? -1, lo, hi)]));
  body.span = within('arm span', b.span ?? 0, SPAN[0] * body.height, SPAN[1] * body.height);
  if (b.hand !== -1 && b.hand !== 1) throw new BadRequest('hand must be -1 (left) or 1 (right)');
  body.hand = b.hand;
  return { name: named(p?.name, what), age: Math.trunc(within('age', p?.age ?? 0, AGE[0], AGE[1])),
    body: Object.fromEntries(BODY_KEYS.map((k) => [k, body[k]])) as unknown as Body };
}

/** The bot's fields, checked; throws naming the first bad one. */
function check(b: any): Bot {
  const kind = b?.kind;
  if (!KINDS.includes(kind)) throw new BadRequest(`kind must be one of ${KINDS.join(', ')}`);
  const names = style_names(kind === 'racket' ? 'tennis' : kind);
  const s = b.style ?? {};
  if (Object.keys(s).length !== names.length || !names.every((k) => k in s)) throw new BadRequest(`a style sets ${names.join(', ')}`);
  const out = { kind, style: Object.fromEntries(names.map((k) => [k, within(k, s[k], 0, 1)])) };
  if (kind === 'racket') {
    const p = person(b, 'a bot');
    return { ...out, ...p };
  }
  const ps = b.players ?? [];
  if (ps.length !== team_size(kind)) throw new BadRequest(`a ${kind} team has ${team_size(kind)} players`);
  return { ...out, name: named(b.name, 'a team'), players: ps.map((p: any) => person(p, 'every player')) };
}

const hex = () => Array.from(crypto.getRandomValues(new Uint8Array(4)), (x) => x.toString(16).padStart(2, '0')).join('');

/** Add a bot (or replace the one with its id; a random bot's id is dropped: it becomes yours). */
export async function save(b: any): Promise<Bot> {
  const bid = String(b?.id ?? '').startsWith('custom/') ? b.id : `custom/${hex()}`;
  const out = { id: bid, ...check(b) };
  await kv.set('bots', [...(await all_bots()).filter((x) => x.id !== bid), out]);
  return out;
}

export async function remove(bid: string) {
  const id = `custom/${bid.replace(/^custom\//, '')}`;
  await get(id.slice(7));
  await kv.set('bots', (await all_bots()).filter((x) => x.id !== id));
}
