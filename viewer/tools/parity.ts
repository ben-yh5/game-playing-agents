// Checks the TypeScript racket sim against the Python one, step by step, from the traces of
// scripts/parity.py (run that first). Each decision step starts from Python's state: the bots'
// actions must match Python's, and stepping with Python's actions must give Python's next state.
// Run (in viewer/): npm run check:parity
import { readFileSync } from 'node:fs';
import * as env from '../src/sim/env';
import { CONSTANT } from '../src/sim/rng';
import * as scripted from '../src/sim/scripted';
import { SPORTS } from '../src/sim/sports';

const TOL = 2e-3;            // relative (absolute below 1): float32 in Python, float64 here
const BOOLS = new Set(['is_serve', 'net_touched', 'grounded']);
const load = (o: Record<string, any>): env.State => {
  const st: any = {};
  for (const [k, v] of Object.entries(o)) st[k] = BOOLS.has(k) ? !!v : v;
  return st;
};
const flat = (x: unknown): number[] => (Array.isArray(x) ? x.flatMap(flat) : [typeof x === 'boolean' ? +x : (x as number)]);
const off = (a: number, b: number) => Math.abs(a - b) / Math.max(1, Math.abs(b));

let failed = false;
for (const sport of process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(SPORTS)) {
  const sp = SPORTS[sport];
  const tr = JSON.parse(readFileSync(`tools/parity/${sport}.json`, 'utf8'));
  const worst: Record<string, number> = {};
  const bad: Record<string, number> = {};
  const first: string[] = [];
  const compare = (what: string, ts: unknown, py: unknown, n: number) => {
    const a = flat(ts), b = flat(py);
    let e = a.length === b.length ? 0 : Infinity;
    for (let j = 0; j < Math.min(a.length, b.length); j++) e = Math.max(e, off(a[j], b[j]));
    worst[what] = Math.max(worst[what] ?? 0, e);
    if (e > TOL) {
      bad[what] = (bad[what] ?? 0) + 1;
      if (first.length < 8) first.push(`step ${n} ${what}: ts ${JSON.stringify(ts)} py ${JSON.stringify(py)}`);
    }
  };
  tr.steps.forEach((s: any, n: number) => {
    const st = load(s.before);
    const acts = [scripted.action(sp, st, 0, CONSTANT), scripted.action(sp, st, 1, CONSTANT, s.style)];
    if (s.miss) acts[1][3] = -1;
    acts.forEach((a, i) => a.forEach((x, j) => compare(`act[${i}][${j}]`, x, s.act[i][j], n)));
    const { st: after } = env.step(sp, st, s.act, CONSTANT);
    for (const k of Object.keys(s.after)) compare(k, (after as any)[k], s.after[k], n);
    if (s.next) {
      const nx = env.next_point(sp, load(s.after));
      for (const k of Object.keys(s.next)) compare(`next ${k}`, (nx as any)[k], s.next[k], n);
    }
  });
  const n = tr.steps.length;
  console.log(`${sport}: ${n} steps, ${tr.steps.filter((s: any) => s.hit.some(Boolean)).length} hits, ${tr.steps.filter((s: any) => s.point_end).length} points`);
  for (const [k, e] of Object.entries(worst))
    if (e > 1e-5 || bad[k]) console.log(`  ${k.padEnd(14)} worst ${e.toExponential(1)}${bad[k] ? `, off in ${bad[k]} of ${n} steps` : ''}`);
  for (const f of first) console.log('   ', f);
  // a few steps may differ where a threshold lands within float32 rounding; more is a bug
  if (Object.values(bad).some((c) => c > n * 0.01)) {
    failed = true;
    console.log(`FAIL ${sport}`);
  }
}
process.exit(failed ? 1 : 0);
