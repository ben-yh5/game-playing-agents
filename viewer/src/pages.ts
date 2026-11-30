// The tournament pages: Players (pick any two and watch them), Seasons (who won, which
// styles are winning) and Lab (start, continue, pause tournaments). They share one store of
// tournaments that the server keeps up to date.
import { chart, endings, fmtTime, pct, REASON_COLORS } from './dashboard';
import { C } from './look';
import type { CustomPlayer, EvoPlayer, Run, SeasonData, SeasonRow } from './types';

export const prettySport = (s: string) =>
  s === 'soccer_3v3' ? 'Soccer' : (s.charAt(0).toUpperCase() + s.slice(1)).replace('_', ' ');
const trait = (t: string) => t.replace(/_/g, ' ');
export const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

/** a match to watch: two agent ids ("scripted" or evo/<run>/<season>/<id>) and why it's interesting */
export type Watch = (sport: string, ids: [string, string], caption: string) => void;

export const playerId = (run: string, season: number, p: { id: number }) => `evo/${run}/${season}/${p.id}`;

// ---------------------------------------------------------------------------- words for styles

export const WORDS: Record<string, [string, string]> = {
  aggression: ['patient', 'aggressive'], power: ['soft hands', 'big hitter'], margin: ['paints the lines', 'safe margins'],
  touch: ['deep game', 'touch player'], width: ['down the middle', 'wide angles'], position: ['baseliner', 'net rusher'],
};

/** a style's two or three most distinctive traits, in words */
export function styleWords(names: string[], style?: number[], k = 3) {
  if (!style) return '';
  const order = names.map((_, i) => i).sort((a, b) => Math.abs(style[b] - 0.5) - Math.abs(style[a] - 0.5));
  const words = order.slice(0, k).filter((i) => Math.abs(style[i] - 0.5) >= 0.15).map((i) => {
    const [lo, hi] = WORDS[names[i]] ?? [`low ${trait(names[i])}`, `high ${trait(names[i])}`];
    return style[i] > 0.5 ? hi : lo;
  });
  return words.join(', ') || 'all-rounder';
}

/** labelled horizontal bars, one per trait (0.5 = the baseline bot, marked) */
export function styleBars(names: string[], style?: number[]) {
  if (!style) return '';
  return `<div class="traits">${names.map((n, i) => `<div class="trait"><span>${trait(n)}</span>
    <b><i style="width:${Math.round(style[i] * 100)}%"></i></b></div>`).join('')}</div>`;
}

function oneBody(b: number[], short = false) {
  const parts = [`${Math.round(b[0] * 100)} cm`];
  if (b[2] < 0) parts.push(short ? 'lefty' : 'left-handed');
  else if (!short) parts.push('right-handed');
  if (b[3] && !short) parts.push(`reacts ${Math.round(b[3] * 1000)} ms`);
  if (b[5]) parts.push(`tires ${Math.round(b[5] * 100)}%`);
  return parts.join(' · ');
}

/** a player's body in a line; a team's players one per line, by name */
export function bodyLine(p: { body?: number[][]; roster?: string[] }) {
  const body = p.body ?? [];
  if (!body.length) return '';
  if (body.length === 1) return oneBody(body[0]);
  return `<div class="roster">${body.map((b, j) => `<div><b>${esc(p.roster?.[j] ?? `player ${j + 1}`)}</b> ${oneBody(b, true)}</div>`).join('')}</div>`;
}

// ---------------------------------------------------------------------------- the store

export class Store {
  runs = new Map<string, Run>();
  private seasons = new Map<string, SeasonData>();
  private asked = new Set<string>();
  /** per sport: the tournament the pages show; per tournament: the season (0 = follow the latest) */
  chosen = new Map<string, string>();
  seasonOf = new Map<string, number>();
  private listeners: (() => void)[] = [];

  /** players made on the site (server/custom.py) */
  custom: CustomPlayer[] = [];

  constructor(readonly send: (o: object) => void) {}

  onChange(f: () => void) {
    this.listeners.push(f);
  }

  changed() {
    for (const f of this.listeners) f();
  }

  applyDelta(changes: (Run & { added?: boolean; removed?: boolean })[]) {
    for (const c of changes) {
      if (c.removed) {
        this.runs.delete(c.name);
        continue;
      }
      const old = this.runs.get(c.name);
      if (c.added || !old) {
        this.runs.set(c.name, c);
        continue;
      }
      Object.assign(old, { status: c.status, progress: c.progress, meta: c.meta, segments: c.segments });
      if (c.standings) old.standings = c.standings;
      old.seasons = [...(old.seasons ?? []), ...(c.seasons ?? [])];
    }
    this.changed();
  }

  /** a season in full (asked for from the server the first time; undefined until it arrives) */
  season(name: string, n: number) {
    const key = `${name}/${n}`;
    const d = this.seasons.get(key);
    if (!d && !this.asked.has(key)) {
      this.asked.add(key);
      this.send({ type: 'season', name, season: n });
    }
    return d;
  }

  gotSeason(name: string, data: SeasonData) {
    this.seasons.set(`${name}/${data.season}`, data);
    this.changed();
  }

  /** this sport's tournaments: running ones first, then the longest-played */
  tournaments(sport: string) {
    return [...this.runs.values()].filter((r) => r.sport === sport).sort((a, b) =>
      Number(b.status === 'running') - Number(a.status === 'running') || (b.progress?.done ?? 0) - (a.progress?.done ?? 0) || a.name.localeCompare(b.name));
  }

  current(sport: string) {
    const list = this.tournaments(sport);
    return list.find((r) => r.name === this.chosen.get(sport)) ?? list[0];
  }

  latest(r: Run) {
    return r.progress?.done ?? 0;
  }

  /** the season the pages show for a tournament */
  viewed(r: Run) {
    const s = this.seasonOf.get(r.name) ?? 0;
    return s > 0 ? Math.min(s, this.latest(r)) : this.latest(r);
  }
}

// ---------------------------------------------------------------------------- shared bits

/** tournament chips (only when there's more than one) and the season stepper */
function header(store: Store, r: Run, rerender: () => void) {
  const el = document.createElement('div');
  el.className = 'pg-head';
  const list = store.tournaments(r.sport);
  const latest = store.latest(r);
  const s = store.viewed(r);
  const following = !(store.seasonOf.get(r.name) ?? 0);
  el.innerHTML = `
    ${list.length > 1 ? `<div class="seg chips">${list.map((t) => `<button data-t="${t.name}" class="${t.name === r.name ? 'on' : ''}">${t.name}</button>`).join('')}</div>` : ''}
    <div class="stepper"><button data-s="-1" title="previous season">‹</button><span>Season <b>${s}</b> <small>of ${latest}</small></span>
      <button data-s="1" title="next season">›</button><button data-s="0" class="${following ? 'on' : ''}" title="follow the newest season">Latest</button></div>
    <div class="pg-status"><i class="dot ${r.status}"></i>${r.status === 'running' ? 'playing' : 'paused'} · ${r.meta.pop} players · ${fmtTime(r.progress?.wall ?? 0)} played</div>`;
  for (const b of el.querySelectorAll<HTMLButtonElement>('[data-t]'))
    b.onclick = () => {
      store.chosen.set(r.sport, b.dataset.t!);
      rerender();
    };
  for (const b of el.querySelectorAll<HTMLButtonElement>('[data-s]'))
    b.onclick = () => {
      const d = Number(b.dataset.s);
      const to = d === 0 ? latest : Math.max(1, Math.min(latest, s + d));
      store.seasonOf.set(r.name, to === latest ? 0 : to);      // at the newest season: follow it
      rerender();
    };
  return el;
}

function empty(sport: string, what: string, r?: Run) {
  if (r) return `<div class="empty"><b>${r.name} is ${r.status === 'running' ? 'playing its first season' : 'paused before its first season'}.</b><br>${what}</div>`;
  return `<div class="empty"><b>No ${prettySport(sport).toLowerCase()} tournament yet.</b><br>${what}<br><br>
    <a class="btn primary" href="#/${sport}/lab">Start one in Lab</a></div>`;
}

/** redraw at most twice a second, and only while the page is on screen */
export abstract class Page {
  protected dirty = true;
  sport = '';
  visible = false;

  constructor(protected root: HTMLElement, protected store: Store, protected watch: Watch) {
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

// ---------------------------------------------------------------------------- Players

export class PlayersPage extends Page {
  private query = '';
  private sortBy = -1;                // -1 = rank, else a trait index (highest first)
  private picks: { id: string; name: string }[] = [];
  private limit = 48;

  protected render() {
    const r = this.store.current(this.sport);
    this.root.innerHTML = '';
    if (!r || !this.store.latest(r)) {
      this.root.innerHTML = empty(this.sport, 'Players appear here after a tournament plays its first season.', r);
      return;
    }
    const n = this.store.viewed(r);
    const d = this.store.season(r.name, n);
    this.root.appendChild(header(this.store, r, () => this.refresh()));
    if (!d) {
      this.root.insertAdjacentHTML('beforeend', '<div class="empty">loading players…</div>');
      return;
    }
    const names = d.style_names ?? [];
    const tools = document.createElement('div');
    tools.className = 'pl-tools';
    tools.innerHTML = `<input id="plSearch" placeholder="Search ${d.players.length} players by name" value="${esc(this.query)}" />
      <div class="seg chips"><span class="muted">Sort</span><button data-k="-1" class="${this.sortBy < 0 ? 'on' : ''}">rank</button>${names
        .map((t, i) => `<button data-k="${i}" class="${this.sortBy === i ? 'on' : ''}">${trait(t)}</button>`).join('')}</div>`;
    const search = tools.querySelector<HTMLInputElement>('#plSearch')!;
    search.oninput = () => {
      this.query = search.value;
      this.limit = 48;
      this.drawGrid(r, n, d);
    };
    for (const b of tools.querySelectorAll<HTMLButtonElement>('[data-k]'))
      b.onclick = () => {
        this.sortBy = Number(b.dataset.k);
        this.refresh();
      };
    this.root.append(tools, Object.assign(document.createElement('div'), { className: 'pl-grid' }), this.footer(r));
    this.drawGrid(r, n, d);
  }

  private drawGrid(r: Run, n: number, d: SeasonData) {
    const grid = this.root.querySelector<HTMLElement>('.pl-grid')!;
    const names = d.style_names ?? [];
    const q = this.query.trim().toLowerCase();
    let ps = d.players.filter((p) => !q || [p.name, ...(p.roster ?? [])].some((x) => x.toLowerCase().includes(q)));
    if (this.sortBy >= 0) ps = [...ps].sort((a, b) => (b.style?.[this.sortBy] ?? 0) - (a.style?.[this.sortBy] ?? 0));
    const rounds = (d.cfg?.rounds as number) ?? 0;
    grid.innerHTML = ps.slice(0, this.limit).map((p) => {
      const id = playerId(r.name, n, p);
      const pick = this.picks.findIndex((x) => x.id === id);
      return `<button class="card${pick >= 0 ? ` pick${pick}` : ''}" data-id="${id}" data-name="${esc(p.name)}">
        <div class="card-top"><span class="rank">#${p.rank}</span><b>${esc(p.name)}</b>${p.born === n - 1 && n > 1 ? '<small class="new">rookie</small>' : ''}</div>
        <div class="muted">${p.score}/${rounds} wins · ${styleWords(names, p.style)}</div>
        <div class="muted small">${bodyLine(p)}</div>
        ${styleBars(names, p.style)}
      </button>`;
    }).join('') + (ps.length > this.limit ? `<button class="more" id="plMore">Show more (${ps.length - this.limit})</button>` : '')
      + (ps.length ? '' : '<div class="empty">No player by that name.</div>');
    for (const c of grid.querySelectorAll<HTMLButtonElement>('.card'))
      c.onclick = () => this.pick(c.dataset.id!, c.dataset.name!);
    const more = grid.querySelector<HTMLButtonElement>('#plMore');
    if (more) more.onclick = () => {
      this.limit += 96;
      this.drawGrid(r, n, d);
    };
  }

  private pick(id: string, name: string) {
    const at = this.picks.findIndex((x) => x.id === id);
    if (at >= 0) this.picks.splice(at, 1);
    else if (this.picks.length < 2) this.picks.push({ id, name });
    else this.picks[1] = { id, name };
    this.refresh();
  }

  private footer(r: Run) {
    const f = document.createElement('div');
    f.className = 'pl-foot panel';
    const slot = (i: number) => this.picks[i]
      ? `<span class="slot"><i class="chip c${i}"></i><b>${esc(this.picks[i].name)}</b><button data-x="${i}" title="remove">×</button></span>`
      : `<span class="slot muted"><i class="chip c${i}"></i>${i ? 'pick a second player (or play the bot)' : 'pick a player'}</span>`;
    f.innerHTML = `${slot(0)}<span class="muted">vs</span>${slot(1)}
      <button id="plPlay" class="primary" ${this.picks.length ? '' : 'disabled'}>${this.picks.length === 1 ? 'Play vs baseline bot' : 'Play match'}</button>`;
    for (const b of f.querySelectorAll<HTMLButtonElement>('[data-x]'))
      b.onclick = () => {
        this.picks.splice(Number(b.dataset.x), 1);
        this.refresh();
      };
    f.querySelector<HTMLButtonElement>('#plPlay')!.onclick = () => {
      const [a, b] = this.picks;
      if (!a) return;
      this.watch(r.sport, [a.id, b?.id ?? 'scripted'], b ? `${a.name} vs ${b.name}` : `${a.name} vs the baseline bot`);
    };
    return f;
  }
}

// ---------------------------------------------------------------------------- Seasons

export class SeasonsPage extends Page {
  private showAll = false;

  protected render() {
    const r = this.store.current(this.sport);
    this.root.innerHTML = '';
    if (!r || !this.store.latest(r)) {
      this.root.innerHTML = empty(this.sport, 'Each season, every player plays a Swiss tournament; the bottom of the table retires and the top have children.', r);
      return;
    }
    const n = this.store.viewed(r);
    const d = this.store.season(r.name, n);
    const rows = r.seasons ?? [];
    this.root.appendChild(header(this.store, r, () => this.refresh()));
    if (!d) {
      this.root.insertAdjacentHTML('beforeend', '<div class="empty">loading season…</div>');
      return;
    }
    const names = d.style_names ?? [];
    const champ = d.players[0];
    const second = d.players[1];
    const rounds = (d.cfg?.rounds as number) ?? 0;

    // the champion, and what's changing in how the winners play
    const top = document.createElement('div');
    top.className = 'sn-top';
    top.innerHTML = `
      <div class="champ card">
        <div class="muted small">Season ${n} champion</div>
        <h2>${esc(champ.name)}</h2>
        <div class="muted">${champ.score}/${rounds} wins · age ${n - champ.born} · ${styleWords(names, champ.style)}</div>
        <div class="muted small">${bodyLine(champ)}</div>
        ${styleBars(names, champ.style)}
        <div class="row"><button class="primary" id="snFinal">Watch vs #2 ${esc(second?.name ?? '')}</button><button id="snBot">vs baseline bot</button></div>
      </div>
      <div class="meta card">${this.metaText(rows, n, names)}</div>`;
    top.querySelector<HTMLButtonElement>('#snFinal')!.onclick = () =>
      this.watch(r.sport, [playerId(r.name, n, champ), playerId(r.name, n, second)], `Season ${n}: champion vs runner-up`);
    top.querySelector<HTMLButtonElement>('#snBot')!.onclick = () =>
      this.watch(r.sport, [playerId(r.name, n, champ), 'scripted'], `Season ${n} champion vs the baseline bot`);
    this.root.appendChild(top);

    // two charts that matter; the rest folded away
    const s = (f: (x: SeasonRow) => number | null | undefined) =>
      rows.map((x) => [x.season, f(x)] as [number, number | null | undefined]).filter((p): p is [number, number] => p[1] !== null && p[1] !== undefined && Number.isFinite(p[1]));
    const palette = ['#e4572e', '#2a7fb8', '#2f9e6e', '#9b6ad6', '#d9a03f', C.ink, '#7a7a7a'];
    const main = document.createElement('div');
    main.className = 'charts two';
    main.append(
      chart('How the top 10% play (0.5 = the baseline bot)', names.map((t, i) => ({ name: trait(t), color: palette[i % palette.length], pts: s((x) => x.top10_style?.[i]) })), { yMin: 0, yMax: 1, ref: 0.5, markX: n, h: 150 }),
      chart('Win share vs the baseline bot', [
        { name: 'champion', color: C.ink, pts: s((x) => x.champ_vs_bot) },
        { name: 'top 10%', color: '#2a7fb8', pts: s((x) => x.top10_vs_bot) },
      ], { yMin: 0, yMax: 1, ref: 0.5, markX: n, h: 150 }),
    );
    this.root.appendChild(main);

    this.root.appendChild(this.standings(r, n, d));

    const adv = document.createElement('details');
    adv.className = 'advanced';
    adv.innerHTML = '<summary>More stats</summary>';
    const grid = document.createElement('div');
    grid.className = 'charts';
    const lines = Object.entries(d.lineages ?? {}).slice(0, 5);
    grid.append(
      chart('Style of all players', names.map((t, i) => ({ name: trait(t), color: palette[i % palette.length], pts: s((x) => x.mean_style?.[i]) })), { yMin: 0, yMax: 1, ref: 0.5, markX: n }),
      chart('Champion vs past champions', [{ name: 'win share', color: '#e4572e', pts: s((x) => x.champ_vs_hof) }], { yMin: 0, yMax: 1, ref: 0.5, markX: n }),
      chart("Today's players vs season 1's", [{ name: 'win share', color: '#2f9e6e', pts: s((x) => x.pop_vs_season1) }], { yMin: 0, yMax: 1, ref: 0.5, markX: n }),
      chart('Rally length (hits / point)', [{ name: 'hits', color: '#2f9e6e', pts: s((x) => x.hits_per_point) }], { yMin: 0, markX: n }),
      chart('How points end', endings(rows).map((k, i) => ({ name: trait(k), color: REASON_COLORS[k] ?? palette[i % palette.length], pts: s((x) => x.reasons?.[k] ?? 0) })), { yMin: 0, yMax: 1, markX: n }),
      chart('Fitness: share of speed lost when tired (average)', [{ name: 'fatigue', color: C.ink, pts: s((x) => x.mean_fatigue) }], { yMin: 0, markX: n }),
      chart('Diversity of styles', [{ name: 'spread', color: C.ink, pts: s((x) => x.diversity) }], { yMin: 0, markX: n }),
      chart('Average age (seasons)', [{ name: 'age', color: C.ink, pts: s((x) => x.mean_age) }], { yMin: 0, markX: n }),
    );
    adv.append(grid);
    adv.insertAdjacentHTML('beforeend', `<div class="muted small">Biggest bloodlines this season: ${lines.map(([k, v]) => `${esc(d.lineage_names?.[k] ?? k)} ${pct(v)}`).join(' · ') || '–'}</div>`);
    this.root.appendChild(adv);
  }

  /** which traits the winners have moved toward, recently and since season 1 */
  private metaText(rows: SeasonRow[], n: number, names: string[]) {
    const at = (s: number) => rows.find((x) => x.season === s)?.top10_style;
    const now = at(n);
    if (!now) return '<div class="muted">The meta shows here once there are a few seasons.</div>';
    const shift = (from: number) => {
      const then = at(from);
      if (!then || from >= n) return '';
      const moves = names.map((t, i) => ({ t, d: now[i] - then[i] })).filter((m) => Math.abs(m.d) >= 0.05)
        .sort((a, b) => Math.abs(b.d) - Math.abs(a.d)).slice(0, 3);
      return moves.length ? moves.map((m) => `<span class="mv ${m.d > 0 ? 'up' : 'down'}">${m.d > 0 ? 'more' : 'less'} ${trait(m.t)}</span>`).join(' ') : '<span class="muted">steady</span>';
    };
    const leaders = names.map((t, i) => ({ t, v: now[i] })).sort((a, b) => Math.abs(b.v - 0.5) - Math.abs(a.v - 0.5)).slice(0, 3);
    return `<div class="muted small">The meta: how the top 10% play</div>
      <h3>${styleWords(names, now)}</h3>
      <div class="muted">${leaders.map((l) => `${trait(l.t)} ${l.v.toFixed(2)}`).join(' · ')}</div>
      <div class="meta-row"><span class="muted">Last 10 seasons</span> ${shift(Math.max(1, n - 10))}</div>
      <div class="meta-row"><span class="muted">Since season 1</span> ${shift(1)}</div>`;
  }

  private standings(r: Run, n: number, d: SeasonData) {
    const names = d.style_names ?? [];
    const shown = this.showAll ? d.players : d.players.slice(0, 16);
    const el = document.createElement('div');
    el.className = 'card';
    const bars = (st?: number[]) => (st ? `<span class="sbars">${st.map((v, i) =>
      `<span title="${trait(names[i] ?? '')} ${v.toFixed(2)}"><i style="height:${Math.round(v * 100)}%"></i></span>`).join('')}</span>` : '');
    el.innerHTML = `<div class="card-title">Final table</div><table class="standings">
      <tr><th>#</th><th>player</th><th>wins</th><th>pt diff</th><th title="${names.map(trait).join(', ')}">style</th><th></th><th></th></tr>
      ${shown.map((p: EvoPlayer) => `<tr><td>${p.rank}</td><td><b>${esc(p.name)}</b>${p.born === n - 1 && n > 1 ? ' <small class="new">rookie</small>' : ''}</td>
        <td>${p.score}</td><td>${p.diff > 0 ? '+' : ''}${p.diff}</td><td>${bars(p.style)}</td><td class="muted small">${styleWords(names, p.style, 2)}</td>
        <td><button data-p="${p.id}">${p.rank === 1 ? 'watch vs bot' : 'watch vs #1'}</button></td></tr>`).join('')}
      </table>${d.players.length > 16 ? `<button class="more">${this.showAll ? 'Show top 16' : `Show all ${d.players.length}`}</button>` : ''}`;
    const champ = d.players[0];
    for (const b of el.querySelectorAll<HTMLButtonElement>('[data-p]')) {
      const p = d.players.find((x) => x.id === Number(b.dataset.p))!;
      b.onclick = () => p === champ
        ? this.watch(r.sport, [playerId(r.name, n, p), 'scripted'], `Season ${n} champion vs the baseline bot`)
        : this.watch(r.sport, [playerId(r.name, n, p), playerId(r.name, n, champ)], `#${p.rank} ${p.name} challenges the champion`);
    }
    const more = el.querySelector<HTMLButtonElement>('.more');
    if (more) more.onclick = () => {
      this.showAll = !this.showAll;
      this.refresh();
    };
    return el;
  }
}

// ---------------------------------------------------------------------------- Lab

interface Field { key: string; label: string; hint: string; def: number | ''; step: number; min: number; max: number }

const FIELDS: Field[] = [
  { key: 'pop', label: 'Players', hint: 'players (teams in team sports) per season; even', def: 64, step: 2, min: 4, max: 4096 },
  { key: 'rounds', label: 'Swiss rounds', hint: 'matches each player plays per season', def: 6, step: 1, min: 1, max: 32 },
  { key: 'points', label: 'Match length', hint: 'first to this many points (goals in soccer); blank = sport default', def: '', step: 1, min: 1, max: 99 },
  { key: 'survive', label: 'Survivors', hint: 'top share of the table that returns unchanged', def: 0.5, step: 0.05, min: 0.05, max: 0.95 },
  { key: 'newcomers', label: 'Newcomers', hint: 'share of each season that is brand-new random players', def: 0.1, step: 0.01, min: 0, max: 0.9 },
  { key: 'sigma', label: 'Mutation size', hint: 'how far a child\'s style strays from its parents\' (styles run 0 to 1)', def: 0.08, step: 0.01, min: 0, max: 1 },
  { key: 'sigma_spread', label: 'Mutation spread', hint: 'how much the mutation size varies between children', def: 0.5, step: 0.1, min: 0, max: 2 },
  { key: 'crossover', label: 'Crossover', hint: 'chance a child mixes two parents\' styles', def: 0.3, step: 0.05, min: 0, max: 1 },
  { key: 'hof_size', label: 'Hall of fame', hint: 'past champions each champion is measured against', def: 10, step: 1, min: 0, max: 50 },
];

export class LabPage extends Page {
  private form: HTMLElement | null = null;

  protected render() {
    if (this.form && this.root.contains(this.form)) return;      // keep an open form as typed
    const list = this.store.tournaments(this.sport);
    this.root.innerHTML = `<div class="pg-head"><h2>${prettySport(this.sport)} tournaments</h2>
      <button id="labNew" class="primary">New tournament</button></div>
      <div class="muted lab-intro">A tournament is a population that plays season after season: a Swiss tournament,
        then the bottom retires, the top return and have children with slightly changed styles, and some
        newcomers join. It runs on the desktop until you pause it.</div>`;
    this.root.querySelector<HTMLButtonElement>('#labNew')!.onclick = () => this.openForm(null);
    if (!list.length) this.root.insertAdjacentHTML('beforeend', '<div class="empty">No tournaments yet.</div>');
    for (const r of list) this.root.appendChild(this.item(r));
  }

  private item(r: Run) {
    const el = document.createElement('div');
    el.className = 'card lab-item';
    const p = r.progress;
    const seg = r.segments?.[r.segments.length - 1];
    const running = r.status === 'running';
    const eta = running && p?.eta ? ` · about ${fmtTime(p.eta)} to season ${seg?.to}` : '';
    const last = r.seasons?.[r.seasons.length - 1];
    el.innerHTML = `<div class="lab-top"><i class="dot ${r.status}"></i><b>${r.name}</b>
        <span class="muted">${running ? `playing${eta}` : 'paused'}</span><span class="grow"></span></div>
      <div class="muted small">season ${p?.done ?? 0} · ${r.meta.pop} players · ${fmtTime(p?.wall ?? 0)} played${last ? ` · champion ${esc(r.standings?.players[0]?.name ?? last.champion.name)} · champion vs bot ${pct(last.champ_vs_bot)}` : ''}</div>
      ${running && seg && p ? `<div class="bar"><i style="width:${Math.max(0, ((p.done - seg.from + 1) / (seg.to - seg.from + 1)) * 100).toFixed(1)}%"></i></div>` : ''}
      <details><summary class="muted small">Settings history</summary>${this.history(r)}</details>`;
    const actions = el.querySelector('.lab-top')!;
    const add = (label: string, cls: string, f: () => void) => {
      const b = document.createElement('button');
      b.textContent = label;
      b.className = cls;
      b.onclick = f;
      actions.appendChild(b);
    };
    if (running)
      add('Pause', 'danger', () => {
        if (confirm(`Pause ${r.name}? The season in progress is dropped; finished seasons are kept and you can continue later.`))
          this.store.send({ type: 'stop_run', name: r.name });
      });
    else {
      if (p?.done) add('Play more seasons', 'primary', () => this.openForm(r));
      add('Delete', 'danger', () => {
        if (confirm(`Delete ${r.name} permanently? All ${p?.done ?? 0} seasons and its players are removed. This can't be undone.`))
          this.store.send({ type: 'delete_run', name: r.name });
      });
    }
    return el;
  }

  private history(r: Run) {
    let prev: Record<string, unknown> | null = null;
    let code: string | undefined;
    const rows = (r.segments ?? []).map((s) => {
      const changed = FIELDS.filter((f) => !prev || prev[f.key] !== s.config[f.key]).map((f) => `${f.label.toLowerCase()} ${s.config[f.key]}`);
      if (s.code && s.code !== code) changed.unshift(`code ${s.code}`);       // the game changed under it
      prev = s.config;
      code = s.code;
      return `<tr><td>seasons ${s.from}–${s.to}</td><td>${s.started}</td><td>${changed.join(' · ') || 'same settings'}</td></tr>`;
    });
    return `<table class="cmp-table">${rows.join('')}</table>`;
  }

  /** start a tournament (r = null) or play more seasons of r, optionally with new settings */
  private openForm(r: Run | null) {
    const f = document.createElement('div');
    f.className = 'card lab-form';
    const stamp = new Date().toISOString().slice(5, 16).replace(/[-:T]/g, '');
    const values = (r?.meta ?? {}) as Record<string, unknown>;
    f.innerHTML = `<div class="lab-top"><b>${r ? `Play more seasons of ${r.name}` : `New ${prettySport(this.sport).toLowerCase()} tournament`}</b><span class="grow"></span><button id="lfClose">Cancel</button></div>
      ${r ? '' : `<label>Name <input id="lfName" value="${this.sport.replace('_', '')}-${stamp}" /></label>`}
      <label>Seasons to play <input id="lfSeasons" type="number" value="50" min="1" /></label>
      <div class="hint">${r ? `continues from season ${r.progress?.done ?? 0}; change any setting for these seasons` : 'you can always play more later, with different settings'}</div>
      ${FIELDS.map((x) => `<label title="${x.hint}">${x.label}<input data-k="${x.key}" type="number" step="${x.step}" min="${x.min}" max="${x.max}" value="${values[x.key] ?? x.def}" placeholder="default" /></label><div class="hint">${x.hint}</div>`).join('')}
      <div class="lab-top"><span class="grow"></span><button id="lfGo" class="primary">${r ? 'Play' : 'Start tournament'}</button></div>`;
    this.root.insertBefore(f, this.root.children[1] ?? null);
    this.form = f;
    const close = () => {
      this.form = null;
      this.refresh();
    };
    f.querySelector<HTMLButtonElement>('#lfClose')!.onclick = close;
    f.querySelector<HTMLButtonElement>('#lfGo')!.onclick = () => {
      const spec: Record<string, unknown> = { seasons: Number(f.querySelector<HTMLInputElement>('#lfSeasons')!.value) };
      for (const i of f.querySelectorAll<HTMLInputElement>('input[data-k]')) if (i.value !== '') spec[i.dataset.k!] = Number(i.value);
      if (r) this.store.send({ type: 'continue_run', spec: { ...spec, name: r.name } });
      else this.store.send({ type: 'start_run', spec: { ...spec, name: f.querySelector<HTMLInputElement>('#lfName')!.value, sport: this.sport } });
      close();
    };
  }
}
