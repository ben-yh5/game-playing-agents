// Charts and cards for training runs (used by the Train page).
import { C } from './look';
import type { Comparison, EvoPlayer, Metric, Run, SeasonRow, SportMetric } from './types';

interface Series {
  name: string;
  color: string;
  pts: [number, number][];
  dots?: boolean;
}

const REASON_COLORS: Record<string, string> = {
  winner: '#2f9e6e',
  out: '#e4572e',
  net: '#2a7fb8',
  double_fault: '#9b6ad6',
  timeout: '#9ca3af',
};
const FONT = '10px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';

function chart(title: string, series: Series[], opts: { yMin?: number; yMax?: number; ref?: number; markX?: number } = {}) {
  const wrap = document.createElement('div');
  wrap.className = 'chart';
  const h = document.createElement('div');
  h.className = 'chart-title';
  h.textContent = title;
  wrap.appendChild(h);
  const cv = document.createElement('canvas');
  wrap.appendChild(cv);
  const legend = document.createElement('div');
  legend.className = 'legend';
  if (series.length > 1)
    legend.innerHTML = series.map((s) => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join('');
  wrap.appendChild(legend);

  requestAnimationFrame(() => {
    const W = cv.clientWidth || 180;
    const H = 96;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr;
    cv.height = H * dpr;
    cv.style.height = `${H}px`;
    const g = cv.getContext('2d')!;
    g.scale(dpr, dpr);
    const all = series.flatMap((s) => s.pts);
    if (!all.length) {
      g.fillStyle = C.ink;
      g.globalAlpha = 0.5;
      g.font = FONT;
      g.fillText('no data yet', 8, H / 2);
      return;
    }
    const xs = all.map((p) => p[0]);
    const ys = all.map((p) => p[1]);
    const x0 = Math.min(...xs);
    const x1 = Math.max(...xs, x0 + 1);
    let y0 = opts.yMin ?? Math.min(...ys);
    let y1 = opts.yMax ?? Math.max(...ys);
    if (y1 - y0 < 1e-6) {
      y0 -= 0.5;
      y1 += 0.5;
    }
    const L = 34;
    const R = 6;
    const T = 6;
    const B = 16;
    const X = (x: number) => L + ((x - x0) / (x1 - x0)) * (W - L - R);
    const Y = (y: number) => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
    g.strokeStyle = C.ink;
    g.globalAlpha = 0.15;
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(L, T);
    g.lineTo(L, H - B);
    g.lineTo(W - R, H - B);
    g.stroke();
    if (opts.markX !== undefined && opts.markX >= x0 && opts.markX <= x1) {
      g.globalAlpha = 0.45;            // the season being viewed
      g.beginPath();
      g.moveTo(X(opts.markX), T);
      g.lineTo(X(opts.markX), H - B);
      g.stroke();
      g.globalAlpha = 0.15;
    }
    if (opts.ref !== undefined) {
      g.setLineDash([4, 4]);
      g.beginPath();
      g.moveTo(L, Y(opts.ref));
      g.lineTo(W - R, Y(opts.ref));
      g.stroke();
      g.setLineDash([]);
    }
    g.globalAlpha = 0.5;
    g.fillStyle = C.ink;
    g.font = FONT;
    const fmt = (v: number) =>
      Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(0)}M` : Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(0)}k` : Math.abs(v) >= 10 || Number.isInteger(v) ? v.toFixed(0) : v.toFixed(2);
    g.fillText(fmt(y1), 2, T + 8);
    g.fillText(fmt(y0), 2, H - B);
    g.fillText(fmt(x0), L, H - 3);
    g.textAlign = 'right';
    g.fillText(fmt(x1), W - R, H - 3);
    g.globalAlpha = 1;
    for (const s of series) {
      g.strokeStyle = s.color;
      g.fillStyle = s.color;
      g.lineWidth = 1.5;
      g.lineJoin = 'round';
      if (s.dots) {
        for (const [x, y] of s.pts) {
          g.beginPath();
          g.arc(X(x), Y(y), 2.6, 0, Math.PI * 2);
          g.fill();
        }
      } else {
        g.beginPath();
        s.pts.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))));
        g.stroke();
      }
    }
  });
  return wrap;
}

function pts(ms: Metric[], f: (m: Metric) => number | null | undefined): [number, number][] {
  const out: [number, number][] = [];
  for (const m of ms) {
    const v = f(m);
    if (v !== null && v !== undefined && Number.isFinite(v)) out.push([m.steps, v]);
  }
  return out;
}

export function fmtTime(s: number) {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : `${m}m ${Math.floor(s % 60)}s`;
}

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const msteps = (x: number | null) => (x === null ? 'not reached' : `${(x / 1e6).toFixed(0)}M steps`);

export function renderComparison(c: Comparison) {
  const card = document.createElement('div');
  card.className = 'run';
  card.innerHTML = `<div class="run-head"><b>Specialist vs multi-sport</b><span class="tag">${c.multi}</span></div>
    <div class="run-sub">compare-${c.name} · ${c.created}</div>`;
  for (const [sport, r] of Object.entries(c.sports)) {
    const h = r.head_to_head;
    const sub = document.createElement('div');
    sub.className = 'cmp';
    sub.innerHTML = `<div class="cmp-head">${sport}</div>
      <table class="cmp-table">
        <tr><td>Head to head</td><td>specialist wins ${pct(h.win)} ± ${pct(h.ci95)} <small>(${h.points} pts)</small></td></tr>
        <tr><td>vs scripted bot</td><td>specialist ${pct(r.vs_scripted.specialist.win)} · multi ${pct(r.vs_scripted.multi.win)}</td></tr>
        <tr><td>Reach 50% vs bot</td><td>specialist ${msteps(r.steps_to['0.5'].specialist)} · multi ${msteps(r.steps_to['0.5'].multi)}</td></tr>
        <tr><td>Reach 80% vs bot</td><td>specialist ${msteps(r.steps_to['0.8'].specialist)} · multi ${msteps(r.steps_to['0.8'].multi)}</td></tr>
      </table>`;
    sub.appendChild(
      chart(
        `Win rate vs scripted bot by ${sport} steps`,
        [
          { name: `specialist (${r.specialist})`, color: C.ink, pts: r.curves.specialist },
          { name: `multi-sport (${c.multi})`, color: '#e4572e', pts: r.curves.multi },
        ],
        { yMin: 0, yMax: 1, ref: 0.5 },
      ),
    );
    card.appendChild(sub);
  }
  return card;
}

function sportCharts(sport: string, ms: Metric[], get: (m: Metric) => SportMetric | undefined) {
  const pick = (f: (x: SportMetric) => number | null | undefined) => pts(ms, (m) => {
    const x = get(m);
    return x ? f(x) : null;
  });
  const prefix = sport ? `${sport}: ` : '';
  return [
    chart(
      `${prefix}win rate`,
      [
        { name: 'vs pool', color: '#e4572e', pts: pick((x) => x.win_rate) },
        { name: 'vs scripted', color: '#2a7fb8', pts: pick((x) => x.win_rate_scripted), dots: true },
      ],
      { yMin: 0, yMax: 1, ref: 0.5 },
    ),
    chart(`${prefix}rally length (hits / point)`, [{ name: 'hits', color: '#2f9e6e', pts: pick((x) => x.hits_per_point) }], { yMin: 0 }),
    chart(
      `${prefix}how points end`,
      Object.keys(REASON_COLORS).map((r) => ({ name: r.replace('_', ' '), color: REASON_COLORS[r], pts: pick((x) => x.reasons?.[r]) })),
      { yMin: 0, yMax: 1 },
    ),
  ];
}

export type Watch = (sport: string, ids: [string, string], labels: Record<string, string>) => void;

/** the ways points ended that actually happened (each sport has its own list) */
function endings(rows: SeasonRow[]) {
  const seen = new Set<string>();
  for (const r of rows) for (const [k, v] of Object.entries(r.reasons ?? {})) if (v > 0.005) seen.add(k);
  return [...seen];
}

export function renderEvolution(run: Run, mark?: number) {
  const ch: typeof chart = (t, ser, o = {}) => chart(t, ser, { ...o, markX: mark });
  const rows = run.seasons ?? [];
  const last = rows[rows.length - 1];
  const card = document.createElement('div');
  card.className = 'run';
  const pop = (run.meta as { pop?: number }).pop;
  card.innerHTML = `<div class="run-head"><b>${run.name}</b><span class="tag">${run.sport} · evolution</span></div>
    <div class="run-sub">${last ? `season ${last.season} · ${pop} players · ${fmtTime(last.wall)} · champion ${last.champion.name} (age ${last.champion.age})` : 'no seasons yet'}</div>`;
  const s = (f: (r: SeasonRow) => number | null) => {
    const out: [number, number][] = [];
    for (const r of rows) {
      const v = f(r);
      if (v !== null && Number.isFinite(v)) out.push([r.season, v]);
    }
    return out;
  };
  const grid = document.createElement('div');
  grid.className = 'charts';
  // bloodlines that ever held at least 8% of the population, one line each
  const names: Record<string, string> = {};
  const peak: Record<string, number> = {};
  for (const r of rows)
    for (const [k, v] of Object.entries(r.lineages ?? {})) {
      peak[k] = Math.max(peak[k] ?? 0, v);
      names[k] = r.lineage_names?.[k] ?? k;
    }
  const lines = Object.keys(peak).filter((k) => peak[k] >= 0.08).sort((a, b) => peak[b] - peak[a]).slice(0, 6);
  const palette = ['#e4572e', '#2a7fb8', '#2f9e6e', '#9b6ad6', '#d9a03f', C.ink];
  // style tournaments: which way each trait is being selected (0.5 is the baseline bot)
  const traits = last?.style_names ?? [];
  const tp = [...palette, '#7a7a7a'];
  if (traits.length)
    grid.append(
      ch('Style of the top 10%', traits.map((t, i) => ({ name: t.replace('_', ' '), color: tp[i % tp.length], pts: s((r) => r.top10_style?.[i] ?? null) })), { yMin: 0, yMax: 1, ref: 0.5 }),
      ch('Style of all players', traits.map((t, i) => ({ name: t.replace('_', ' '), color: tp[i % tp.length], pts: s((r) => r.mean_style?.[i] ?? null) })), { yMin: 0, yMax: 1, ref: 0.5 }),
    );
  grid.append(
    ch("Today's players vs season 1's", [{ name: 'win share', color: '#2f9e6e', pts: s((r) => r.pop_vs_season1 ?? null) }], { yMin: 0, yMax: 1, ref: 0.5 }),
    ch('Top 10% vs scripted bot', [{ name: 'win share', color: '#2a7fb8', pts: s((r) => r.top10_vs_bot ?? null) }], { yMin: 0, yMax: 1, ref: 0.5 }),
    ch("Newcomers' best finish (rank of the best random newcomer)", [{ name: 'rank', color: C.ink, pts: s((r) => r.best_newcomer_rank) }], { yMin: 1 }),
    ch('Biggest bloodlines (share of players)', lines.map((k, i) => ({ name: names[k], color: palette[i], pts: s((r) => r.lineages?.[k] ?? 0) })), { yMin: 0 }),
  );
  grid.append(
    ch('Champion vs scripted bot', [{ name: 'win share', color: '#2a7fb8', pts: s((r) => r.champ_vs_bot) }], { yMin: 0, yMax: 1, ref: 0.5 }),
    ch('Champion vs past champions', [{ name: 'win share', color: '#e4572e', pts: s((r) => r.champ_vs_hof) }], { yMin: 0, yMax: 1, ref: 0.5 }),
    ch('Rally length (hits / point)', [{ name: 'hits', color: '#2f9e6e', pts: s((r) => r.hits_per_point) }], { yMin: 0 }),
    ch('How points end', endings(rows).map((k, i) => ({
      name: k.replace('_', ' '), color: REASON_COLORS[k] ?? palette[i % palette.length], pts: s((r) => r.reasons?.[k] ?? 0),
    })), { yMin: 0, yMax: 1 }),
    ...(traits.length ? [ch('Fitness (share of speed lost when tired, average)', [{ name: 'fatigue', color: C.ink, pts: s((r) => r.mean_fatigue ?? null) }], { yMin: 0 })] : []),
    ch('Diversity (spread of genomes)', [{ name: 'diversity', color: C.ink, pts: s((r) => r.diversity) }], { yMin: 0 }),
    ch('Average age (seasons)', [{ name: 'age', color: C.ink, pts: s((r) => r.mean_age) }], { yMin: 0 }),
  );
  card.appendChild(grid);

  return card;
}

export function renderPpo(run: Run) {
  const ms = run.metrics;
  const last = ms[ms.length - 1];
  const sports = last?.per_sport ? Object.keys(last.per_sport) : run.sport.split(',');
  const multi = sports.length > 1;
  const card = document.createElement('div');
  card.className = 'run';
  card.innerHTML = `<div class="run-head"><b>${run.name}</b><span class="tag">${sports.join(' + ')}</span></div>
    <div class="run-sub">${last ? `${(last.steps / 1e6).toFixed(1)}M steps${multi ? ' per sport' : ''} · update ${last.update} · ${fmtTime(last.wall)} · pool ${last.pool_size}` : 'no updates logged yet'}</div>`;
  const grid = document.createElement('div');
  grid.className = 'charts';
  for (const sport of sports)
    grid.append(...sportCharts(multi ? sport : '', ms, (m) => (m.per_sport?.[sport] ?? (m as unknown as SportMetric))));
  grid.append(
    chart('Point length (s)', sports.map((sport, i) => ({
      name: sport, color: [C.ink, '#e4572e', '#2a7fb8'][i % 3],
      pts: pts(ms, (m) => (m.per_sport?.[sport] ?? (m as unknown as SportMetric)).point_len),
    })), { yMin: 0 }),
    chart('Policy entropy', [{ name: 'entropy', color: C.ink, pts: pts(ms, (m) => m.entropy) }]),
    chart(
      'Losses',
      [
        { name: 'policy', color: '#e4572e', pts: pts(ms, (m) => m.pi_loss) },
        { name: 'value', color: '#2a7fb8', pts: pts(ms, (m) => m.vf_loss) },
      ],
    ),
  );
  card.appendChild(grid);
  return card;
}

export interface SeasonData extends SeasonRow {
  vs_hof: { season: number; id: number; win: number }[];
  players: EvoPlayer[];
}

/** everything about one season: summary, champion checks, settings and the full table */
export function renderSeason(run: Run, d: SeasonData, onWatch: Watch, showAll: boolean, toggleAll: () => void) {
  const el = document.createElement('div');
  el.className = 'season-view';
  const P = d.players.length;
  const rounds = (d.cfg?.rounds as number) ?? 0;
  const top = d.players[0];
  const id = (pid: number) => `evo/${run.name}/${d.season}/${pid}`;
  const labels: Record<string, string> = {};
  for (const p of d.players) labels[id(p.id)] = `${run.name} · season ${d.season} #${p.rank} ${p.name}`;
  const pc = (x: number | null | undefined) => (x === null || x === undefined ? '–' : pct(x));
  const ends = Object.entries(d.reasons ?? {}).filter(([, v]) => v > 0.01).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${k.replace('_', ' ')} ${pct(v)}`).join(' · ');
  const lines = Object.entries(d.lineages ?? {}).slice(0, 4)
    .map(([k, v]) => `${d.lineage_names?.[k] ?? k} ${pct(v)}`).join(' · ');
  const cfg = Object.entries(d.cfg ?? {}).map(([k, v]) => `${k.replace('_', ' ')} ${v}`).join(' · ');
  const hof = (d.vs_hof ?? []).map((h) => `s${h.season} ${pct(h.win)}`).join(' · ');
  el.innerHTML = `
    <table class="cmp-table season-sum">
      <tr><td>Champion</td><td><b>${d.champion.name}</b> · ${d.champion.score}/${rounds} wins · age ${d.champion.age}</td></tr>
      <tr><td>Champion vs scripted bot</td><td>${pc(d.champ_vs_bot)}</td></tr>
      <tr><td>Champion vs past champions</td><td>${pc(d.champ_vs_hof)}${hof ? ` <small>(${hof})</small>` : ''}</td></tr>
      <tr><td>Today's players vs season 1's</td><td>${pc(d.pop_vs_season1)}</td></tr>
      <tr><td>Top 10% vs scripted bot</td><td>${pc(d.top10_vs_bot)}</td></tr>
      <tr><td>Rally length</td><td>${d.hits_per_point.toFixed(2)} hits per point</td></tr>
      <tr><td>How points ended</td><td>${ends || '–'}</td></tr>
      <tr><td>Best newcomer</td><td>${d.best_newcomer_rank ? `#${d.best_newcomer_rank} of ${P}` : '–'}</td></tr>
      <tr><td>Biggest bloodlines</td><td>${lines || '–'}</td></tr>
      <tr><td>Diversity · average age</td><td>${d.diversity.toFixed(3)} · ${d.mean_age.toFixed(1)} seasons</td></tr>
      <tr><td>Settings</td><td><small>${cfg}</small></td></tr>
    </table>`;
  const traits = d.style_names ?? [];
  const bars = (st?: number[]) => (st ? `<span class="sbars">${st.map((v, i) =>
    `<span title="${traits[i]?.replace('_', ' ')} ${v.toFixed(2)}"><i style="height:${Math.round(v * 100)}%"></i></span>`).join('')}</span>` : '');
  if (traits.length)
    el.querySelector('.season-sum')!.insertAdjacentHTML('afterbegin',
      `<tr><td>Champion's style</td><td>${bars(d.champion_style)} <small>${traits.map((t, i) => `${t.replace('_', ' ')} ${d.champion_style?.[i]?.toFixed(2)}`).join(' · ')}</small></td></tr>`);
  const shown = showAll ? d.players : d.players.slice(0, 50);
  const names = new Map(d.players.map((p) => [p.id, p.name]));
  const table = document.createElement('table');
  table.className = 'standings';
  table.innerHTML = `<tr><th>#</th><th>player</th><th>wins</th><th>pt diff</th><th>origin</th><th>bloodline</th>${traits.length ? `<th title="${traits.join(', ')}">style</th>` : ''}<th></th></tr>` + shown.map((p) => {
    const origin = p.born === 0 ? 'founder' : p.parents[0] < 0 ? `newcomer s${p.born}` : `child s${p.born}`;
    const rookie = p.born === d.season - 1 ? ' <small>rookie</small>' : '';
    const line = (p as EvoPlayer & { lineage?: number }).lineage;
    return `<tr><td>${p.rank}</td><td>${p.name}${rookie}</td><td>${p.score}</td><td>${p.diff > 0 ? '+' : ''}${p.diff}</td>
      <td>${origin}</td><td>${line !== undefined ? (d.lineage_names?.[String(line)] ?? names.get(line) ?? line) : ''}</td>
      ${traits.length ? `<td>${bars(p.style)}</td>` : ''}
      <td><button data-a="${p.id}">${p.rank === 1 ? 'watch vs bot' : 'watch vs #1'}</button></td></tr>`;
  }).join('');
  for (const b of table.querySelectorAll<HTMLButtonElement>('button[data-a]')) {
    const pid = Number(b.dataset.a);
    b.onclick = () => onWatch(run.sport, [id(pid), pid === top.id ? 'scripted' : id(top.id)], labels);
  }
  el.appendChild(table);
  if (P > 50) {
    const more = document.createElement('button');
    more.className = 'more';
    more.textContent = showAll ? 'Show top 50' : `Show all ${P}`;
    more.onclick = toggleAll;
    el.appendChild(more);
  }
  return el;
}
