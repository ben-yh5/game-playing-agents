// Small line charts and formatting helpers for the tournament pages.
import { C } from './look';
import type { SeasonRow } from './types';

export interface Series {
  name: string;
  color: string;
  pts: [number, number][];
  dots?: boolean;
}

export const REASON_COLORS: Record<string, string> = {
  winner: '#2f9e6e',
  out: '#e4572e',
  net: '#2a7fb8',
  double_fault: '#9b6ad6',
  timeout: '#9ca3af',
};
const FONT = '10px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';

export function chart(title: string, series: Series[], opts: { yMin?: number; yMax?: number; ref?: number; markX?: number; h?: number } = {}) {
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

  // drawn at the canvas's real size, and again whenever that changes
  let drawnW = -1;
  new ResizeObserver(() => {
    if (cv.clientWidth && cv.clientWidth !== drawnW) draw();
  }).observe(cv);
  const draw = () => {
    const W = cv.clientWidth || 180;
    drawnW = W;
    const H = opts.h ?? 96;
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
  };
  return wrap;
}

export function fmtTime(s: number) {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : `${m}m ${Math.floor(s % 60)}s`;
}

export const pct = (x: number | null | undefined) => (x === null || x === undefined ? '–' : `${Math.round(x * 100)}%`);

/** the ways points ended that actually happened (each sport has its own list) */
export function endings(rows: SeasonRow[]) {
  const seen = new Set<string>();
  for (const r of rows) for (const [k, v] of Object.entries(r.reasons ?? {})) if (v > 0.005) seen.add(k);
  return [...seen];
}
