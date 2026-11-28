// Training dashboard: small line charts from runs/<name>/metrics.jsonl.
import { C } from './look';
import type { Metric, Run } from './types';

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

function chart(title: string, series: Series[], opts: { yMin?: number; yMax?: number; ref?: number } = {}) {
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
    const fmt = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(0)}k` : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2));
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

function fmtTime(s: number) {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : `${m}m ${Math.floor(s % 60)}s`;
}

export function renderRuns(el: HTMLElement, runs: Run[]) {
  el.innerHTML = '';
  if (!runs.length) {
    el.innerHTML = `<div class="empty"><b>No training runs yet.</b><br>Training hasn't been started.
      Runs show up here once one writes <code>runs/&lt;name&gt;/metrics.jsonl</code>.</div>`;
    return;
  }
  for (const run of runs) {
    const ms = run.metrics;
    const last = ms[ms.length - 1];
    const card = document.createElement('div');
    card.className = 'run';
    card.innerHTML = `<div class="run-head"><b>${run.name}</b><span class="tag">${run.sport}</span></div>
      <div class="run-sub">${last ? `${(last.steps / 1e6).toFixed(2)}M steps · update ${last.update} · ${fmtTime(last.wall)} · ${Math.round(last.sps)} steps/s · pool ${last.pool_size}` : 'no updates logged yet'}</div>`;
    const grid = document.createElement('div');
    grid.className = 'charts';
    grid.append(
      chart(
        'Win rate',
        [
          { name: 'vs pool', color: '#e4572e', pts: pts(ms, (m) => m.win_rate) },
          { name: 'vs scripted', color: '#2a7fb8', pts: pts(ms, (m) => m.win_rate_scripted), dots: true },
        ],
        { yMin: 0, yMax: 1, ref: 0.5 },
      ),
      chart('Rally length (hits / point)', [{ name: 'hits', color: '#2f9e6e', pts: pts(ms, (m) => m.hits_per_point) }], { yMin: 0 }),
      chart('Point length (s)', [{ name: 'seconds', color: '#1f2328', pts: pts(ms, (m) => m.point_len) }], { yMin: 0 }),
      chart(
        'How points end',
        Object.keys(REASON_COLORS).map((r) => ({ name: r.replace('_', ' '), color: REASON_COLORS[r], pts: pts(ms, (m) => m.reasons?.[r]) })),
        { yMin: 0, yMax: 1 },
      ),
      chart('Policy entropy', [{ name: 'entropy', color: '#1f2328', pts: pts(ms, (m) => m.entropy) }]),
      chart(
        'Losses',
        [
          { name: 'policy', color: '#e4572e', pts: pts(ms, (m) => m.pi_loss) },
          { name: 'value', color: '#2a7fb8', pts: pts(ms, (m) => m.vf_loss) },
        ],
      ),
    );
    card.appendChild(grid);
    el.appendChild(card);
  }
}
