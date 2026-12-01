// Shared by the pages: the store of bots and tournaments the server keeps up to date, words for
// styles, and the page base class.
import type { Bot, Tournament, TournamentSummary } from './types';

export const prettySport = (s: string) =>
  s === 'soccer_3v3' ? 'Soccer' : (s.charAt(0).toUpperCase() + s.slice(1)).replace('_', ' ');
export const trait = (t: string) => t.replace(/_/g, ' ');
export const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
export const TEAM_SPORTS = ['soccer_3v3', 'volleyball', 'basketball'];
/** what kind of bot plays a sport: one racket bot plays every racket sport */
export const kindOf = (sport: string) => (TEAM_SPORTS.includes(sport) ? sport : 'racket');

/** watch a match on Live: two agent ids (none: an even pair the server picks) or a tournament replay */
export type Watch = (sport: string, what: { ids?: [string, string]; replay?: { id: string; round: number; match: number } }) => void;
/** open a bot in the editor (a copy unless it is one of yours) */
export type Edit = (sport: string, bot: Bot) => void;

// ---------------------------------------------------------------------------- words for styles

export const WORDS: Record<string, [string, string]> = {
  aggression: ['patient', 'aggressive'], power: ['soft hands', 'big hitter'], margin: ['paints the lines', 'safe margins'],
  touch: ['deep game', 'touch player'], width: ['down the middle', 'wide angles'], position: ['baseliner', 'net rusher'],
  pressing: ['sits back', 'presses high'], directness: ['patient build-up', 'direct'], shooting_range: ['shoots close', 'shoots from range'],
  line_height: ['deep line', 'high line'], dribbling: ['passes', 'dribbles'],
  serve_power: ['soft serves', 'big serves'], risk: ['safe', 'risky'], attack_power: ['shots and tips', 'hard spikes'],
  defense_depth: ['defends up', 'defends deep'],
  three_point: ['attacks the rim', 'shoots threes'], pace: ['slow', 'fast'], passing: ['isolation', 'ball movement'],
  def_pressure: ['sags off', 'pressures'], crash_boards: ['gets back', 'crashes the boards'],
};
export const words = (k: string): [string, string] => WORDS[k] ?? [`less ${trait(k)}`, `more ${trait(k)}`];

/** a style's two or three most distinctive traits, in words */
export function styleWords(style: Record<string, number>, k = 3) {
  const names = Object.keys(style);
  const order = names.sort((a, b) => Math.abs(style[b] - 0.5) - Math.abs(style[a] - 0.5));
  const out = order.slice(0, k).filter((n) => Math.abs(style[n] - 0.5) >= 0.15).map((n) => words(n)[style[n] > 0.5 ? 1 : 0]);
  return out.join(', ') || 'all-rounder';
}

/** labelled horizontal bars, one per trait (0.5 = the baseline bot, marked) */
export function styleBars(style: Record<string, number>) {
  return `<div class="traits">${Object.entries(style).map(([n, v]) => `<div class="trait"><span>${trait(n)}</span>
    <b><i style="width:${Math.round(v * 100)}%"></i></b></div>`).join('')}</div>`;
}

// ---------------------------------------------------------------------------- the store

export class Store {
  /** bots made on the site */
  bots: Bot[] = [];
  /** per sport: its tournaments (newest first); tournaments in full, by id */
  lists = new Map<string, TournamentSummary[]>();
  full = new Map<string, Tournament>();
  private asked = new Set<string>();
  private listeners: (() => void)[] = [];

  constructor(readonly send: (o: object) => void) {}

  onChange(f: () => void) {
    this.listeners.push(f);
  }

  changed() {
    for (const f of this.listeners) f();
  }

  /** this sport's tournaments (asked for the first time; [] until they arrive) */
  tournaments(sport: string) {
    if (!this.asked.has(sport)) {
      this.asked.add(sport);
      this.send({ type: 'tournaments', sport });
    }
    return this.lists.get(sport) ?? [];
  }

  tournament(id: string) {
    if (!this.full.has(id) && !this.asked.has(id)) {
      this.asked.add(id);
      this.send({ type: 'tournament', id });
    }
    return this.full.get(id);
  }

  gotTournament(t: Tournament) {
    this.full.set(t.id, t);
    const list = this.lists.get(t.sport) ?? [];
    const champ = t.rounds[t.rounds.length - 1][0];
    const win = champ.winner === null ? null : champ.ab[champ.winner];
    const row = { id: t.id, sport: t.sport, created: t.created, status: t.status,
      champion: t.entrants.find((e) => e.id === win)?.name ?? null };
    this.lists.set(t.sport, [row, ...list.filter((x) => x.id !== t.id)].sort((a, b) => b.created - a.created));
    this.changed();
  }

  dropTournament(id: string, sport: string) {
    this.full.delete(id);
    this.lists.set(sport, (this.lists.get(sport) ?? []).filter((x) => x.id !== id));
    this.changed();
  }

  /** your bots that play this sport */
  botsFor(sport: string) {
    return this.bots.filter((b) => b.kind === kindOf(sport));
  }
}

/** redraw at most twice a second, and only while the page is on screen */
export abstract class Page {
  protected dirty = true;
  sport = '';
  visible = false;

  constructor(protected root: HTMLElement, protected store: Store, protected watch: Watch, protected edit: Edit) {
    store.onChange(() => (this.dirty = true));
    setInterval(() => this.tick(), 500);
  }

  show(sport: string, on: boolean) {
    if (sport !== this.sport || on !== this.visible) this.dirty = true;
    this.sport = sport;
    this.visible = on;
    this.tick();
  }

  refresh() {
    this.dirty = true;
    this.tick();
  }

  private tick() {
    // never redraw under someone typing
    if (!this.visible || !this.dirty || this.root.contains(document.activeElement) && document.activeElement?.tagName === 'INPUT') return;
    this.dirty = false;
    const scroll = this.root.scrollTop;
    this.render();
    this.root.scrollTop = scroll;
  }

  protected abstract render(): void;
}
