// Team-sport port check against the Python sim, without a browser: replays the traces from
// scripts/team_parity.py (viewer/tools/parity/<sport>.json). Every decision step starts from
// Python's state: the TS bots' actions are compared with Python's, then Python's actions are
// stepped and the state and events compared with Python's; restarts likewise. Randomness is the
// CONSTANT rng, matching the constants the Python dump patches in. (Python steps its bots' actions
// with a little fixed noise on the launch slots, so shots and passes miss now and then.)
// Prints per sport the max error per state field / action component / event and the number of
// steps off by more than the tolerance (float32 rounding is ~1e-6 relative); fails on mismatches
// above MAX_BAD steps per field.
// Run: npm run check:team-parity   (first: uv run python scripts/team_parity.py)
import { readFileSync } from 'node:fs';
import { CONSTANT } from '../src/sim/rng';
import * as te from '../src/sim/team_env';
import { team_action } from '../src/sim/team_scripted';
import { TEAM_SPORTS, type TeamSport } from '../src/sim/team_sports';

const TOL = 1e-3;          // absolute + relative
const MAX_BAD = 0.01;      // share of steps a field may be off before the check fails
const SHOW = 4;            // mismatching steps printed per sport

type Json = number | boolean | Json[] | { [k: string]: Json };
type Rec = Record<string, Json>;
interface Step { before: Rec; bot: number[][]; act: number[][]; after: Rec; ev: Rec; restart?: { fn: 'next' | 'start'; team?: number; state: Rec } }
interface Trace { sport: string; over: Partial<TeamSport>; bodies: number[][]; style: number[]; init: Rec; bodied: Rec; steps: Step[] }

const num = (x: Json) => (typeof x === 'boolean' ? +x : (x as number));
const flat = (x: Json): number[] => (Array.isArray(x) ? x.flatMap(flat) : [num(x)]);
const clone = <T>(x: T): T => structuredClone(x);

class Stats {
  err = new Map<string, number>();
  bad = new Map<string, number>();
  shown = 0;
  /** compare a against b (the reference) under `name`; returns the fields that are off */
  cmp(group: string, a: Rec, b: Rec, step: number, where: string) {
    const off: string[] = [];
    for (const k of Object.keys(b)) {
      const x = flat(a[k] as Json), y = flat(b[k]);
      let e = x.length === y.length ? 0 : Infinity, isBad = !Number.isFinite(e);
      for (let i = 0; i < Math.min(x.length, y.length); i++) {
        const d = Math.abs(x[i] - y[i]);
        if (!(d <= TOL + TOL * Math.abs(y[i]))) isBad = true;
        if (d > e || Number.isNaN(d)) e = Number.isNaN(d) ? Infinity : d;
      }
      const key = `${group}.${k}`;
      this.err.set(key, Math.max(this.err.get(key) ?? 0, e));
      if (isBad) {
        this.bad.set(key, (this.bad.get(key) ?? 0) + 1);
        off.push(`${k}: ts ${JSON.stringify(a[k])} py ${JSON.stringify(b[k])}`);
      }
    }
    if (off.length && this.shown < SHOW) {
      this.shown++;
      console.log(`  step ${step} ${where}:\n    ${off.join('\n    ')}`);
    }
    return off.length;
  }
}

function check(name: string) {
  const tr: Trace = JSON.parse(readFileSync(`tools/parity/${name}.json`, 'utf8'));
  const sp: TeamSport = { ...TEAM_SPORTS[name], ...tr.over };
  const P = 2 * sp.n;
  const stats = new Stats();
  console.log(`${name}: ${tr.steps.length} steps`);
  const st0 = te.init_state(sp, CONSTANT, 0);
  stats.cmp('init', st0 as unknown as Rec, tr.init, -1, 'init_state');
  stats.cmp('init', te.with_bodies(sp, st0, tr.bodies) as unknown as Rec, tr.bodied, -1, 'with_bodies');
  let badSteps = 0, actSteps = 0;
  const t0 = performance.now();
  tr.steps.forEach((s, k) => {
    let bad = 0;
    const before = s.before as unknown as te.State;
    if (before.phase !== te.OVER) {
      actSteps++;
      const a = [...team_action(sp, clone(before), 0, CONSTANT), ...team_action(sp, clone(before), 1, CONSTANT, tr.style)];
      const ra: Rec = {}, rb: Rec = {};
      for (let c = 0; c < te.ACT_DIM; c++) {
        ra[`a${c}`] = a.map((r) => r[c]);
        rb[`a${c}`] = s.bot.map((r) => r[c]);
      }
      bad += stats.cmp('act', ra, rb, k, 'actions (rows: players)');
    }
    const { st, ev } = te.step(sp, clone(before), s.act, CONSTANT);
    bad += stats.cmp('state', st as unknown as Rec, s.after, k, 'step');
    bad += stats.cmp('ev', ev as unknown as Rec, s.ev, k, 'events');
    if (s.restart) {
      const after = clone(s.after) as unknown as te.State;
      const r = s.restart.fn === 'next' ? te.next_point(sp, after) : te.start_point(sp, after, s.restart.team!);
      bad += stats.cmp('restart', r as unknown as Rec, s.restart.state, k, `${s.restart.fn}_point`);
    }
    if (bad) badSteps++;
  });
  const ms = performance.now() - t0;
  let fail = false;
  for (const [key, e] of stats.err) {
    const b = stats.bad.get(key) ?? 0;
    const n = key.startsWith('act') ? actSteps : key.startsWith('restart') ? tr.steps.filter((s) => s.restart).length : tr.steps.length;
    const over = b > Math.max(1, MAX_BAD * n) || key.startsWith('init') && b > 0;
    if (over) fail = true;
    if (e > 0 || b) console.log(`  ${over ? 'FAIL' : '    '} ${key.padEnd(22)} max err ${e.toExponential(2)}  off in ${b}/${n}`);
  }
  console.log(`  ${badSteps}/${tr.steps.length} steps with any mismatch (P=${P}); replay ${(ms / 1000).toFixed(2)} s`);
  return !fail;
}

let ok = true;
for (const name of process.argv.slice(2).length ? process.argv.slice(2) : ['soccer_3v3', 'volleyball', 'basketball']) ok = check(name) && ok;
console.log(ok ? 'team parity OK' : 'team parity FAILED');
process.exit(ok ? 0 : 1);
