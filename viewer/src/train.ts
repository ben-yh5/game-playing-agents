// Train page for one sport: its tournaments (open-ended evolution), live charts and
// standings, a form to start a tournament, and "play more seasons" with new settings.
import { fmtTime, renderEvolution, renderSeason, type SeasonData, type Watch } from './dashboard';
import type { Run } from './types';

export const prettySport = (s: string) => (s.charAt(0).toUpperCase() + s.slice(1)).replace('_', ' ');

interface Field {
  key: string;
  label: string;
  hint: string;
  def: number | '';
  step: number;
  min: number;
  max: number;
  onlyNew?: boolean;
}

const FIELDS: Field[] = [
  { key: 'pop', label: 'Players', hint: 'players (teams in team sports) per season; even', def: 256, step: 2, min: 4, max: 4096 },
  { key: 'rounds', label: 'Swiss rounds', hint: 'matches each player plays per season', def: 8, step: 1, min: 1, max: 32 },
  { key: 'points', label: 'Match length', hint: 'first to this many points (goals in soccer); blank = sport default', def: '', step: 1, min: 1, max: 99 },
  { key: 'survive', label: 'Survivors', hint: 'top share of the table that returns unchanged', def: 0.5, step: 0.05, min: 0.05, max: 0.95 },
  { key: 'newcomers', label: 'Newcomers', hint: 'share of each season that is brand-new random players', def: 0.1, step: 0.01, min: 0, max: 0.9 },
  { key: 'sigma', label: 'Mutation size', hint: '"temperature": how far a child strays from its parent (0 = exact copies)', def: 0.03, step: 0.005, min: 0, max: 1 },
  { key: 'sigma_spread', label: 'Mutation spread', hint: 'how much the mutation size varies between children', def: 0.5, step: 0.1, min: 0, max: 2 },
  { key: 'crossover', label: 'Crossover', hint: 'chance a child mixes two parents', def: 0.3, step: 0.05, min: 0, max: 1 },
  { key: 'hof_size', label: 'Hall of fame', hint: 'past champions each champion is measured against', def: 10, step: 1, min: 0, max: 50 },
  { key: 'hidden', label: 'Brain size', hint: 'neurons per layer; fixed once the tournament starts', def: 32, step: 4, min: 4, max: 256, onlyNew: true },
];

export class TrainPage {
  private runs = new Map<string, Run>();
  private selected: string | null = null;
  private sport = '';
  private list: HTMLElement;
  private detail: HTMLElement;
  private form: HTMLElement;
  private dirty = false;
  // the season being inspected; follows the newest season unless you pick another
  private view = { name: '', season: 0, data: null as SeasonData | null, follow: true, showAll: false };

  constructor(root: HTMLElement, private send: (o: object) => void, private onWatch: Watch) {
    root.innerHTML = `
      <aside class="runlist panel">
        <div class="rl-head"><b id="tlTitle">Tournaments</b><button id="newRunBtn" class="primary">New tournament</button></div>
        <div id="runList"></div>
      </aside>
      <main id="runDetail"></main>
      <div id="newRun" class="panel" hidden></div>`;
    this.list = root.querySelector('#runList')!;
    this.detail = root.querySelector('#runDetail')!;
    this.form = root.querySelector('#newRun')!;
    root.querySelector<HTMLButtonElement>('#newRunBtn')!.onclick = () => this.openNew();
    // redraw at most twice a second however fast updates arrive
    setInterval(() => {
      // don't redraw under someone typing a season number
      if (this.dirty && !(document.activeElement as HTMLElement | null)?.matches?.('#seasonInput')) {
        this.dirty = false;
        this.render();
      }
    }, 500);
  }

  setSport(sport: string) {
    if (sport === this.sport) return;
    this.sport = sport;
    this.selected = null;
    this.form.hidden = true;
    this.dirty = true;
  }

  setAll(runs: Run[]) {
    this.runs = new Map(runs.map((r) => [r.name, r]));
    this.dirty = true;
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
      if (c.kind === 'evolution') old.seasons = [...(old.seasons ?? []), ...(c.seasons ?? [])];
    }
    this.dirty = true;
  }

  showSeason(name: string, data: SeasonData) {
    if (name !== this.view.name) return;
    this.view.data = data;
    this.view.season = data.season;
    this.dirty = true;
  }

  private requestSeason(season: number) {
    this.view.season = season;
    this.send({ type: 'season', name: this.view.name, season });
  }

  select(name: string) {
    this.selected = name;
    this.dirty = true;
  }

  private mine() {
    return [...this.runs.values()]
      .filter((r) => r.kind === 'evolution' && r.sport === this.sport)
      .sort((a, b) => Number(b.status === 'running') - Number(a.status === 'running') || b.name.localeCompare(a.name));
  }

  private render() {
    const runs = this.mine();
    (document.getElementById('tlTitle') as HTMLElement).textContent = `${prettySport(this.sport)} tournaments`;
    if (!this.selected || !runs.some((r) => r.name === this.selected)) this.selected = runs[0]?.name ?? null;

    this.list.innerHTML = '';
    for (const r of runs) {
      const p = r.progress;
      const seg = r.segments?.[r.segments.length - 1];
      const item = document.createElement('button');
      item.className = `rl-item${r.name === this.selected ? ' sel' : ''}`;
      const running = r.status === 'running';
      const frac = running && seg && p ? (p.done - seg.from + 1) / (seg.to - seg.from + 1) : 0;
      const eta = running && p?.eta ? ` · ~${fmtTime(p.eta)} left` : '';
      item.innerHTML = `<div class="rl-top"><i class="dot ${r.status}"></i><b>${r.name}</b></div>
        <div class="rl-sub">season ${p?.done ?? 0} · ${(r.meta as { pop?: number }).pop} players</div>
        ${running ? `<div class="bar"><i style="width:${(Math.max(0, frac) * 100).toFixed(1)}%"></i></div>` : ''}
        <div class="rl-sub">${running ? `playing to season ${seg?.to}${eta}` : 'paused'}</div>`;
      item.onclick = () => this.select(r.name);
      this.list.appendChild(item);
    }
    if (!runs.length) this.list.innerHTML = `<div class="empty">No ${prettySport(this.sport).toLowerCase()} tournaments yet.<br>Start one with <b>New tournament</b>.</div>`;

    const scroll = this.detail.scrollTop;
    this.detail.innerHTML = '';
    const r = this.selected ? this.runs.get(this.selected) : undefined;
    if (r) this.detail.append(this.header(r), renderEvolution(r, this.view.season || undefined), this.seasonPanel(r), this.history(r));
    else this.detail.innerHTML = `<div class="empty">Each tournament is a population that plays one season after another:
      a Swiss tournament, then the bottom retires, the top returns, mutated children and brand-new players fill the gap.
      Run as many seasons as you like, change the settings, and run more.</div>`;
    this.detail.scrollTop = scroll;
  }

  private header(r: Run) {
    const h = document.createElement('div');
    h.className = 'rd-head';
    const p = r.progress;
    const seg = r.segments?.[r.segments.length - 1];
    const eta = r.status === 'running' && p?.eta ? ` · about ${fmtTime(p.eta)} left` : '';
    h.innerHTML = `<div><h2>${r.name}</h2>
        <div class="rl-sub"><i class="dot ${r.status}"></i>${r.status === 'running' ? `playing seasons ${seg?.from}–${seg?.to}` : 'paused'}
        · season ${p?.done ?? 0} · ${fmtTime(p?.wall ?? 0)} played${eta}</div></div>
      <div class="rd-actions"></div>`;
    const actions = h.querySelector('.rd-actions')!;
    const st = r.standings;
    if (st?.players.length) {
      const c = st.players[0];
      const id = `evo/${r.name}/${st.season}/${c.id}`;
      const b = document.createElement('button');
      b.textContent = 'Watch champion';
      b.onclick = () => this.onWatch(r.sport, [id, 'scripted'], { [id]: `${r.name} · season ${st.season} #1 ${c.name}` });
      actions.appendChild(b);
    }
    if (r.status === 'running') {
      const b = document.createElement('button');
      b.textContent = 'Pause';
      b.className = 'danger';
      b.onclick = () => {
        if (confirm(`Pause ${r.name}? The season in progress is dropped; finished seasons are kept and you can continue later.`))
          this.send({ type: 'stop_run', name: r.name });
      };
      actions.appendChild(b);
    } else {
      const del = document.createElement('button');
      del.textContent = 'Delete';
      del.className = 'danger';
      del.onclick = () => {
        if (confirm(`Delete ${r.name} permanently? All ${r.progress?.done ?? 0} seasons and its players are removed. This can't be undone.`))
          this.send({ type: 'delete_run', name: r.name });
      };
      actions.appendChild(del);
      if (r.progress?.done) {
        const b = document.createElement('button');
        b.textContent = 'Play more seasons';
        b.className = 'primary';
        b.onclick = () => this.openContinue(r);
        actions.appendChild(b);
      }
    }
    return h;
  }

  /** pick any season by number and see its stats and full table */
  private seasonPanel(r: Run) {
    const latest = r.progress?.done ?? 0;
    const v = this.view;
    if (v.name !== r.name) {
      this.view = { name: r.name, season: 0, data: null, follow: true, showAll: false };
      if (latest) this.requestSeason(latest);
    } else if (v.follow && latest > v.season) {
      this.requestSeason(latest);
    }
    const el = document.createElement('div');
    el.className = 'season-panel';
    if (!latest) {
      el.innerHTML = '<div class="empty">No finished seasons yet.</div>';
      return el;
    }
    const go = (n: number) => {
      const s = Math.max(1, Math.min(latest, Math.round(n) || latest));
      this.view.follow = s === latest;
      this.view.showAll = false;
      this.requestSeason(s);
      this.dirty = true;
    };
    el.innerHTML = `<div class="season-pick"><b>Season</b>
        <button id="sPrev" title="previous season">◀</button>
        <input id="seasonInput" type="number" min="1" max="${latest}" value="${this.view.season}" />
        <button id="sNext" title="next season">▶</button>
        <span class="rl-sub">of ${latest}</span>
        <button id="sLatest" ${this.view.follow ? 'class="on"' : ''} title="follow the newest season">Latest</button></div>`;
    const input = el.querySelector<HTMLInputElement>('#seasonInput')!;
    input.onchange = () => go(Number(input.value));
    input.onkeydown = (e) => e.key === 'Enter' && input.blur();
    el.querySelector<HTMLButtonElement>('#sPrev')!.onclick = () => go(this.view.season - 1);
    el.querySelector<HTMLButtonElement>('#sNext')!.onclick = () => go(this.view.season + 1);
    el.querySelector<HTMLButtonElement>('#sLatest')!.onclick = () => go(latest);
    const d = this.view.data;
    if (d && d.season === this.view.season)
      el.appendChild(renderSeason(r, d, this.onWatch, this.view.showAll, () => {
        this.view.showAll = !this.view.showAll;
        this.dirty = true;
      }));
    else el.insertAdjacentHTML('beforeend', '<div class="rl-sub">loading season…</div>');
    return el;
  }

  /** which settings each block of seasons used */
  private history(r: Run) {
    const el = document.createElement('div');
    el.className = 'seg-hist';
    const segs = r.segments ?? [];
    if (!segs.length) return el;
    const shown = FIELDS.filter((f) => !f.onlyNew).map((f) => f.key);
    let prev: Record<string, unknown> | null = null;
    const rows = segs.map((s) => {
      const changed = shown
        .filter((k) => !prev || prev[k] !== s.config[k])
        .map((k) => `${FIELDS.find((f) => f.key === k)!.label.toLowerCase()} ${s.config[k]}`);
      prev = s.config;
      return `<tr><td>seasons ${s.from}–${s.to}</td><td>${s.started}</td><td>${changed.join(' · ') || 'same settings'}</td></tr>`;
    });
    el.innerHTML = `<div class="chart-title">Settings history</div><table class="cmp-table">${rows.join('')}</table>`;
    return el;
  }

  private fieldsHtml(values: Record<string, unknown>, isNew: boolean) {
    return FIELDS.filter((f) => isNew || !f.onlyNew).map((f) => {
      const v = values[f.key] ?? f.def;
      return `<label title="${f.hint}">${f.label}<input data-k="${f.key}" type="number" step="${f.step}" min="${f.min}" max="${f.max}"
        value="${v}" placeholder="default" /></label><div class="nr-hint">${f.hint}</div>`;
    }).join('');
  }

  private collect() {
    const spec: Record<string, number> = {};
    for (const i of this.form.querySelectorAll<HTMLInputElement>('input[data-k]'))
      if (i.value !== '') spec[i.dataset.k!] = Number(i.value);
    return spec;
  }

  private openNew() {
    const f = this.form;
    const stamp = new Date().toISOString().slice(5, 16).replace(/[-:T]/g, '');
    f.hidden = false;
    f.innerHTML = `
      <div class="nr-head"><b>New ${prettySport(this.sport).toLowerCase()} tournament</b><button id="nrClose">✕</button></div>
      <label>Name <input id="nrName" value="${this.sport.replace('_', '')}-${stamp}" /></label>
      <label>Seasons to play now <input id="nrSeasons" type="number" value="50" min="1" /></label>
      <div class="nr-hint">you can always play more later, with different settings</div>
      <label>Players are <select id="nrEngine">
        <option value="style">hand-coded, evolving their style (fast, human-like)</option>
        <option value="net">neural networks, evolving their weights</option></select></label>
      <div class="nr-hint">styles: aggression, power, risk, ... each player plays like a person; evolution finds which styles win</div>
      <div class="nr-sep"></div>
      ${this.fieldsHtml({ sigma: 0.08 }, true)}
      <div class="nr-foot"><button id="nrStart" class="primary">Start tournament</button></div>`;
    const engine = f.querySelector<HTMLSelectElement>('#nrEngine')!;
    const sigma = f.querySelector<HTMLInputElement>('input[data-k="sigma"]')!;
    const brain = f.querySelector<HTMLInputElement>('input[data-k="hidden"]')!.closest('label')!;
    const sync = () => {
      // styles live in [0, 1] and mutate in bigger steps than network weights; they have no brain size
      sigma.value = engine.value === 'style' ? '0.08' : '0.03';
      brain.hidden = (brain.nextElementSibling as HTMLElement).hidden = engine.value === 'style';
    };
    engine.onchange = sync;
    sync();
    f.querySelector<HTMLButtonElement>('#nrClose')!.onclick = () => (f.hidden = true);
    f.querySelector<HTMLButtonElement>('#nrStart')!.onclick = () => {
      const name = f.querySelector<HTMLInputElement>('#nrName')!.value;
      const seasons = Number(f.querySelector<HTMLInputElement>('#nrSeasons')!.value);
      const spec = { ...this.collect(), engine: engine.value };
      if (engine.value === 'style') delete (spec as Record<string, unknown>).hidden;
      this.send({ type: 'start_run', spec: { name, sport: this.sport, seasons, ...spec } });
      this.selected = name;
      f.hidden = true;
    };
  }

  private openContinue(r: Run) {
    const f = this.form;
    f.hidden = false;
    f.innerHTML = `
      <div class="nr-head"><b>Play more seasons of ${r.name}</b><button id="nrClose">✕</button></div>
      <label>More seasons <input id="nrSeasons" type="number" value="50" min="1" /></label>
      <div class="nr-hint">continues from season ${r.progress?.done ?? 0}; change any setting below for these seasons</div>
      <div class="nr-sep"></div>
      ${this.fieldsHtml(r.meta, false)}
      <div class="nr-foot"><button id="nrStart" class="primary">Play</button></div>`;
    f.querySelector<HTMLButtonElement>('#nrClose')!.onclick = () => (f.hidden = true);
    f.querySelector<HTMLButtonElement>('#nrStart')!.onclick = () => {
      const seasons = Number(f.querySelector<HTMLInputElement>('#nrSeasons')!.value);
      this.send({ type: 'continue_run', spec: { name: r.name, seasons, ...this.collect() } });
      f.hidden = true;
    };
  }
}
