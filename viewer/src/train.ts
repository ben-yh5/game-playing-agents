// Train page: every run with live status, charts that update as training writes
// them, a form to start new runs, and stop / watch buttons.
import { fmtTime, renderComparison, renderEvolution, renderPpo, type Watch } from './dashboard';
import type { Comparison, Run } from './types';

const SPORTS = ['table_tennis', 'tennis', 'badminton', 'pickleball'];
const pretty = (s: string) => s.replace('_', ' ');

export class TrainPage {
  private runs = new Map<string, Run>();
  private comparisons: Comparison[] = [];
  private selected: string | null = null;
  private list: HTMLElement;
  private detail: HTMLElement;
  private form: HTMLElement;
  private dirty = false;

  constructor(root: HTMLElement, private send: (o: object) => void, private onWatch: Watch) {
    root.innerHTML = `
      <aside class="runlist panel">
        <div class="rl-head"><b>Runs</b><button id="newRunBtn" class="primary">New run</button></div>
        <div id="runList"></div>
      </aside>
      <main id="runDetail"></main>
      <div id="newRun" class="panel" hidden></div>`;
    this.list = root.querySelector('#runList')!;
    this.detail = root.querySelector('#runDetail')!;
    this.form = root.querySelector('#newRun')!;
    root.querySelector<HTMLButtonElement>('#newRunBtn')!.onclick = () => this.openForm();
    // redraw at most twice a second however fast updates arrive
    setInterval(() => {
      if (this.dirty) {
        this.dirty = false;
        this.render();
      }
    }, 500);
  }

  setAll(runs: Run[], comparisons: Comparison[]) {
    this.runs = new Map(runs.map((r) => [r.name, r]));
    this.comparisons = comparisons;
    this.dirty = true;
  }

  applyDelta(changes: (Run & { added?: boolean })[], comparisons: Comparison[]) {
    for (const c of changes) {
      const old = this.runs.get(c.name);
      if (c.added || !old) {
        this.runs.set(c.name, c);
        continue;
      }
      old.status = c.status;
      old.progress = c.progress;
      if (c.standings) old.standings = c.standings;
      if (c.latest_ckpt !== undefined) old.latest_ckpt = c.latest_ckpt;
      if (c.kind === 'evolution') old.seasons = [...(old.seasons ?? []), ...(c.seasons ?? [])];
      else old.metrics = [...old.metrics, ...(c.metrics ?? [])];
    }
    this.comparisons = comparisons;
    this.dirty = true;
  }

  select(name: string) {
    this.selected = name;
    this.dirty = true;
  }

  private ordered() {
    const rank = { running: 0, stopped: 1, finished: 2 } as Record<string, number>;
    return [...this.runs.values()].sort((a, b) => (rank[a.status ?? 'finished'] - rank[b.status ?? 'finished']) || b.name.localeCompare(a.name));
  }

  private render() {
    const runs = this.ordered();
    if (!this.selected && runs.length) this.selected = runs[0].name;

    // run list
    this.list.innerHTML = '';
    for (const r of runs) {
      const p = r.progress;
      const item = document.createElement('button');
      item.className = `rl-item${r.name === this.selected ? ' sel' : ''}`;
      const frac = p ? Math.min(1, p.done / p.total) : 0;
      const what = r.kind === 'evolution' ? 'evolution' : r.sport.includes(',') ? 'multi-sport PPO' : 'PPO';
      const eta = r.status === 'running' && p?.eta ? ` · ~${fmtTime(p.eta)} left` : '';
      item.innerHTML = `<div class="rl-top"><i class="dot ${r.status}"></i><b>${r.name}</b></div>
        <div class="rl-sub">${r.sport.split(',').map(pretty).join(' + ')} · ${what}</div>
        <div class="bar"><i style="width:${(frac * 100).toFixed(1)}%"></i></div>
        <div class="rl-sub">${r.status}${p ? ` · ${p.done}/${p.total} ${r.kind === 'evolution' ? 'seasons' : 'updates'}` : ''}${eta}</div>`;
      item.onclick = () => this.select(r.name);
      this.list.appendChild(item);
    }
    for (const c of this.comparisons) {
      const item = document.createElement('button');
      const key = `compare:${c.name}`;
      item.className = `rl-item${key === this.selected ? ' sel' : ''}`;
      item.innerHTML = `<div class="rl-top"><i class="dot finished"></i><b>compare-${c.name}</b></div>
        <div class="rl-sub">specialists vs ${c.multi}</div>`;
      item.onclick = () => this.select(key);
      this.list.appendChild(item);
    }
    if (!runs.length && !this.comparisons.length)
      this.list.innerHTML = '<div class="empty">No runs yet. Start one with <b>New run</b>.</div>';

    // detail (keep the scroll position across live redraws)
    const scroll = this.detail.scrollTop;
    this.detail.innerHTML = '';
    if (this.selected?.startsWith('compare:')) {
      const c = this.comparisons.find((x) => `compare:${x.name}` === this.selected);
      if (c) this.detail.appendChild(renderComparison(c));
    } else {
      const r = this.selected ? this.runs.get(this.selected) : undefined;
      if (r) this.detail.append(this.header(r), r.kind === 'evolution' ? renderEvolution(r, this.onWatch) : renderPpo(r));
    }
    this.detail.scrollTop = scroll;
  }

  private header(r: Run) {
    const h = document.createElement('div');
    h.className = 'rd-head';
    const p = r.progress;
    const unit = r.kind === 'evolution' ? 'season' : 'update';
    const eta = r.status === 'running' && p?.eta ? ` · about ${fmtTime(p.eta)} left` : '';
    h.innerHTML = `<div><h2>${r.name}</h2>
        <div class="rl-sub"><i class="dot ${r.status}"></i>${r.status} · ${r.sport.split(',').map(pretty).join(' + ')}
        ${p ? ` · ${unit} ${p.done} of ${p.total} · ${fmtTime(p.wall)} elapsed${eta}` : ''}</div></div>
      <div class="rd-actions"></div>`;
    const actions = h.querySelector('.rd-actions')!;
    const watch = this.latest(r);
    if (watch) {
      const b = document.createElement('button');
      b.textContent = r.kind === 'evolution' ? 'Watch champion' : 'Watch latest';
      b.onclick = () => this.onWatch(watch.sport, watch.ids, watch.labels);
      actions.appendChild(b);
    }
    if (r.status === 'running') {
      const b = document.createElement('button');
      b.textContent = 'Stop';
      b.className = 'danger';
      b.onclick = () => {
        if (confirm(`Stop ${r.name}? Saved checkpoints and seasons are kept, but it can't be resumed.`))
          this.send({ type: 'stop_run', name: r.name });
      };
      actions.appendChild(b);
    }
    return h;
  }

  /** what "watch" plays: the newest checkpoint or champion against the scripted bot */
  private latest(r: Run): { sport: string; ids: [string, string]; labels: Record<string, string> } | null {
    const sport = r.sport.split(',')[0];
    if (r.kind === 'evolution') {
      const st = r.standings;
      if (!st?.players.length) return null;
      const c = st.players[0];
      const id = `evo/${r.name}/${st.season}/${c.id}`;
      return { sport, ids: [id, 'scripted'], labels: { [id]: `${r.name} · season ${st.season} #1 ${c.name}` } };
    }
    return r.latest_ckpt ? { sport, ids: [r.latest_ckpt, 'scripted'], labels: {} } : null;
  }

  private openForm() {
    const f = this.form;
    const stamp = new Date().toISOString().slice(5, 16).replace(/[-:T]/g, '');
    f.hidden = false;
    f.innerHTML = `
      <div class="nr-head"><b>New training run</b><button id="nrClose">✕</button></div>
      <label>Method <select id="nrKind">
        <option value="evolution">Evolution (seasons of tournaments)</option>
        <option value="ppo">PPO self-play, one sport</option>
        <option value="multi">PPO, one policy for several sports</option>
      </select></label>
      <div id="nrSports"></div>
      <label>Name <input id="nrName" /></label>
      <div id="nrParams"></div>
      <div class="nr-note" id="nrNote"></div>
      <div class="nr-foot"><button id="nrStart" class="primary">Start</button></div>`;
    const $ = <T extends HTMLElement>(id: string) => f.querySelector<T>(`#${id}`)!;
    const kind = $<HTMLSelectElement>('nrKind');
    const name = $<HTMLInputElement>('nrName');
    let nameTouched = false;
    name.oninput = () => (nameTouched = true);
    const sportsSel = () => [...f.querySelectorAll<HTMLInputElement>('#nrSports input:checked')].map((x) => x.value);
    const draw = () => {
      const k = kind.value;
      const multi = k === 'multi';
      $('nrSports').innerHTML = `<div class="nr-label">${multi ? 'Sports (pick two or more)' : 'Sport'}</div>` + SPORTS.map((s, i) =>
        `<label class="chk"><input type="${multi ? 'checkbox' : 'radio'}" name="nrSport" value="${s}" ${i === 0 || (multi && i === 1) ? 'checked' : ''}/>${pretty(s)}</label>`).join('');
      $('nrParams').innerHTML = k === 'evolution'
        ? `<label>Players <input id="nrPop" type="number" value="256" step="2" min="16" /></label>
           <label>Seasons <input id="nrSeasons" type="number" value="200" min="1" /></label>
           <label>Swiss rounds per season <input id="nrRounds" type="number" value="8" min="1" max="32" /></label>`
        : `<label>Updates <input id="nrUpdates" type="number" value="3000" min="1" /></label>
           <label>Parallel games per sport <input id="nrEnvs" type="number" value="1024" min="64" step="64" /></label>`;
      $('nrNote').textContent = k === 'evolution'
        ? 'About 20-30 s per season with 256 players on this laptop; longer once rallies get going.'
        : 'About 1.8 s per update per sport on this laptop (3000 updates ≈ 1.5 h per sport).';
      const fill = () => {
        if (!nameTouched) name.value = `${sportsSel().join('-').replace(/_/g, '')}-${k === 'evolution' ? 'evo' : k}-${stamp}`;
      };
      f.querySelectorAll('#nrSports input').forEach((x) => ((x as HTMLInputElement).onchange = fill));
      fill();
    };
    kind.onchange = draw;
    draw();
    $('nrClose').onclick = () => (f.hidden = true);
    $('nrStart').onclick = () => {
      const k = kind.value;
      const num = (id: string) => Number(f.querySelector<HTMLInputElement>(`#${id}`)?.value);
      const spec = k === 'evolution'
        ? { kind: 'evolution', sports: sportsSel(), name: name.value, pop: num('nrPop'), seasons: num('nrSeasons'), rounds: num('nrRounds') }
        : { kind: 'ppo', sports: sportsSel(), name: name.value, updates: num('nrUpdates'), num_envs: num('nrEnvs') };
      this.send({ type: 'start_run', spec });
      this.selected = name.value;
      f.hidden = true;
    };
  }
}
