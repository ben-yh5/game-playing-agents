// Hand-written player: chase the predicted landing spot, aim with a solver. A port of sim/scripted.py.
//
// How it plays is set by a style: numbers in [0, 1] (0.5 is the baseline bot).
//   aggression  how often it goes for an attacking shot (smash, speed-up, winner) when it can
//   power       pace on its shots (faster is harder to return, and less accurate)
//   margin      how far inside the lines and above the net it aims (safe vs painting lines)
//   touch       how often it plays short (drops, pushes) instead of deep
//   width       how wide it aims, toward the sidelines
//   position    where it waits: deep behind the baseline (0) or up toward the net (1)
import * as env from './env';
import type { Rng } from './rng';
import type { Sport } from './sports';

export const STYLE = ['aggression', 'power', 'margin', 'touch', 'width', 'position'];
export const DEFAULT_STYLE = STYLE.map(() => 0.5);
const DEADBAND = 0.12;          // closer than this to where it wants to be, a player stands still

const N_ELEV = 13;              // coarse aim search, then a finer one around the pick
const linspace = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, k) => lo + ((hi - lo) * k) / (n - 1));
const GRID = linspace(-1.0, 1.0, N_ELEV);
const FINE = linspace(-1.0, 1.0, 9);

const clip = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

/** The elevation action that lands closest to target_dist past the net. own_first (table tennis
 * serve): the ball must first touch the server's own court, and target_dist is for the bounce after that. */
function solve_elevation(sp: Sport, contact: number[], a: number[], m: number, target_dist: number, serve: boolean,
  clearance: number, down = false, own_first = false) {
  const land = (e: number): [number, number] => {
    const aa = [...a];
    aa[5] = e;
    const { vel, w } = env.shot(sp, aa, m, contact[2], 0.0, 0.0, null, serve);
    if (!own_first) {
      const [x, , , zm] = env.predict_landing(sp, contact, vel, w);
      return [x * m, zm];
    }
    const { p, v, land: land1 } = env.fly_to_contact(sp, contact, vel, w);
    const [v2, w2] = env.floor_bounce(sp, v, w);
    const [x, , , zm] = env.predict_landing(sp, p, v2, w2);
    const x1 = land1[0] * m;
    const on_own = x1 < -0.15 && x1 > -sp.half + 0.05 && Math.abs(land1[1]) < sp.hw - 0.05;
    return [x * m, on_own ? zm : -1.0];
  };
  const best = (grid: number[]) => {
    const res = grid.map(land);
    const blocked = res.map(([x, zm]) => zm < clearance || x < 0.3);    // into the net, or never crosses it
    // smash: prefer a downward shot, if one clears the net
    const can_down = grid.some((g, k) => !blocked[k] && g <= -0.2);
    let pick = 0, low = Infinity;
    grid.forEach((g, k) => {
      const cost = Math.abs(res[k][0] - target_dist) + (blocked[k] ? 100.0 : 0.0) + (down && can_down && g > -0.2 ? 50.0 : 0.0);
      if (cost < low) [low, pick] = [cost, k];
    });
    return grid[pick];
  };
  const coarse = best(GRID);
  const step = GRID[1] - GRID[0];
  return best(FINE.map((f) => clip(coarse + f * step, -1.0, 1.0)));    // refine around the coarse pick
}

const FLIGHT_DT = 0.025, FLIGHT_N = 48;   // a ball's flight is looked ahead 1.2 s
const MOVE_T = 0.3;                       // time to get moving to a new shot and set for it (s)

/** FLIGHT_N ball positions every FLIGHT_DT, ignoring anything it may hit. */
function flight(sp: Sport, pos: number[], vel: number[], spin: number[]) {
  let p = pos, v = vel;
  const out: number[][] = [];
  for (let n = 0; n < FLIGHT_N; n++) {
    const a = env.ball_accel(sp, v, spin);
    const s = Math.hypot(v[0], v[1], v[2]);
    const den = 1.0 + sp.drag_k * s * FLIGHT_DT;
    v = v.map((x, j) => (x + (a[j] + sp.drag_k * s * x) * FLIGHT_DT) / den);
    p = p.map((x, j) => x + v[j] * FLIGHT_DT);
    out.push(p);
  }
  return out;
}

interface Meet {
  me: number[]; off: number[]; cz: number; radius: number; vmax: number; z_lo: number;
  volley_x?: [number, number]; after?: boolean; smash_h?: number;
}

/** Where to stand to meet an incoming ball (own frame), and whether it is letting it rise to smash it.
 *
 * The earliest point of the ball's flight that the player can get to in time and strike (within
 * reach, above z_lo), so a fast ball is met farther back and a slow one early. Points before the ball
 * lands (volleys, and every shot in badminton) count only where the player would stand between
 * volley_x = (lo, hi) along the court; points after its bounce only if after. A ball that will rise
 * more than smash_h above the table close to it (table tennis) is let up and smashed.
 * ball, vel, spin: what the player sees (world frame); bounced: it has bounced on our side already;
 * off: the hitting zone's offset from the feet. */
function meet(sp: Sport, st: env.State, i: number, ball: number[], vel: number[], spin: number[], bounced: boolean,
  { me, off, cz, radius, vmax, z_lo, volley_x = [1.0, 0.0], after = true, smash_h = 99.0 }: Meet): [number[], boolean] {
  const m = env.M[i];
  const { p, v, land } = env.fly_to_contact(sp, ball, vel, spin);
  const [v2, w2] = env.floor_bounce(sp, v, spin);
  // from now (before it lands, or after its bounce if it has bounced), then after the coming bounce
  const ps = [...flight(sp, ball, vel, spin), ...flight(sp, p, v2, w2)];
  const t_land = bounced ? 0.0 : land[2];
  const mis = st.body[i][4] * clip(t_land, 0.0, 2.0);
  const amax = sp.p_amax * st.body[i][6];
  let smash = -1, smash_t = Infinity, ok = -1, ok_t = Infinity, late = -1, late_v = Infinity;
  for (let k = 0; k < 2 * FLIGHT_N; k++) {
    const first = k < FLIGHT_N;
    const t = FLIGHT_DT * ((k % FLIGHT_N) + 1) + (first ? 0 : land[2]);
    const pre = first && !bounced && t < land[2];
    const post = (first ? bounced : !bounced) && after;
    const x = (ps[k][0] + st.misread[i][0] * mis) * m, y = (ps[k][1] + st.misread[i][1] * mis) * m;   // its own read of it
    const sx = Math.min(x - off[0] - 0.3, -sp.p_x_min), sy = y - off[1];                               // feet on our side
    const valid = post || (pre && sx > volley_x[0] && sx < volley_x[1]);
    const reach = Math.sqrt((x - sx - off[0]) ** 2 + (y - sy - off[1]) ** 2 + (ps[k][2] - cz) ** 2) < 0.85 * radius;
    if (!(valid && reach && ps[k][2] > z_lo)) continue;
    const d = Math.hypot(sx - me[0], sy - me[1]);
    const need = d < 2 * DEADBAND ? 0.0 : d / vmax + (0.5 * vmax) / amax;   // run there, speeding up first
    // the earliest it can get to in time, and the earliest of those it can smash
    if (need <= t) {
      if (t < ok_t) [ok_t, ok] = [t, k];
      if (t < smash_t && ps[k][2] - sp.table_z > smash_h && sx > -sp.half - 1.5) [smash_t, smash] = [t, k];
    }
    if (need - t < late_v) [late_v, late] = [need - t, k];   // none in time: the one it is least late for
  }
  const k = smash >= 0 ? smash : ok >= 0 ? ok : Math.max(late, 0);
  const x = (ps[k][0] + st.misread[i][0] * mis) * m, y = (ps[k][1] + st.misread[i][1] * mis) * m;
  return [[Math.min(x - off[0] - 0.3, -sp.p_x_min), y - off[1]], smash >= 0];
}

const interp = (x: number, xs: number[], ys: number[]) =>
  x <= xs[0] ? ys[0] : x >= xs[1] ? ys[1] : ys[0] + ((ys[1] - ys[0]) * (x - xs[0])) / (xs[1] - xs[0]);

/** How far from the end line to wait for the opponent's next shot (own frame x): back far enough to
 * react and get to it. How hard they can hit it depends on how high our ball sits up for them. */
function tt_wait(sp: Sport, st: env.State, i: number, ball: number[], vel: number[], spin: number[], react: number) {
  const m = env.M[i];
  const mine = st.last_hitter === i && st.phase === env.RALLY;
  const { v, land } = env.fly_to_contact(sp, ball, vel, spin);
  const [v2] = env.floor_bounce(sp, v, spin);
  const bounced = ball[0] * m > 0 && st.bounces >= (st.is_serve ? 2 : 1);    // on their court already
  let rise = bounced ? ball[2] - sp.table_z + Math.max(vel[2], 0.0) ** 2 / (2 * env.G)
    : land[0] * m > 0 ? v2[2] ** 2 / (2 * env.G) : 0.2;
  if (!mine) rise = 0.2;                   // until we have hit (or before it heads their way): a drive
  const pace = interp(rise, [0.3, 0.6], [9.0, 20.0]);   // a drive up to a smash
  // the distance a ball struck at that pace covers (quadratic drag) while we react and move
  const dist = Math.log1p(sp.drag_k * pace * (react + MOVE_T)) / sp.drag_k;
  const their = st.p_pos[1 - i][0] * m - 0.3;          // where they will meet it
  return clip(their - dist - 0.3, -(sp.half + sp.x_back) + 0.3, -sp.half - 0.2);
}

/** Style value x in [0, 1] -> lo at 0, mid at 0.5 (the baseline bot), hi at 1. */
const lv = (x: number, lo: number, mid: number, hi: number) => (x < 0.5 ? lo + (mid - lo) * 2.0 * x : mid + (hi - mid) * (2.0 * x - 1.0));

export function action(sp: Sport, st: env.State, i: number, rng: Rng, style: number[] = DEFAULT_STYLE): number[] {
  const [agg, pw, mar, tou, wid, pos] = style;
  const m = env.M[i];
  const own = (v: number[]) => [v[0] * m, v[1] * m, v[2]];
  const me = [st.p_pos[i][0] * m, st.p_pos[i][1] * m];
  // what this player perceives: late to react to a new shot, and its own read of the landing
  const seen = env.perceive(st, i);
  const ball = own(seen.ball), bvel = own(seen.vel);
  const pred = [seen.pred[0] * m, seen.pred[1] * m];
  const serving = st.phase === env.SERVE && st.server === i;
  const incoming = st.phase === env.RALLY && st.last_hitter !== i && !st.grounded;
  const tt = sp.table_z > 0;
  // (table tennis) the ball must touch our court first: twice for a serve (server's court, then ours)
  const before = st.bounces < (st.is_serve ? 2 : 1);

  // this player's own hitting zone (height, arm span, racket hand), in its own frame
  const centre = own(env.reach_centre(sp, st.body, st.p_pos, st.p_z)[i]);
  const radius = env.reach_radius(sp, st.body)[i];

  // --- movement target
  let home = [sp.floor_stops ? lv(pos, -4.2, -3.3, -2.4) : lv(pos, -sp.half - 2.0, -sp.half - 0.5, -sp.half + 1.5), 0.0];
  const run_vmax = sp.p_vmax * st.body[i][6] * (1.0 - st.body[i][5] * clip(st.t / env.TIRE_T, 0.0, 1.0));
  const base = { me, off: [centre[0] - me[0], centre[1] - me[1]], cz: centre[2], radius, vmax: run_vmax };
  let target: number[], let_up = false;
  if (sp.floor_stops) {
    // the shuttle is struck before it lands, as early as the player can get to it
    [target] = meet(sp, st, i, seen.ball, seen.vel, seen.spin, false, { ...base, z_lo: 0.3, volley_x: [-99.0, 0.0], after: false });
  } else if (tt) {
    // wait where there is time to react to their next shot (a style or plan leans nearer or farther)
    const wait_x = tt_wait(sp, st, i, seen.ball, seen.vel, seen.spin, st.body[i][3]) + lv(pos, -0.6, 0.0, 0.4);
    home = [Math.min(wait_x, -sp.half - 0.2), 0.0];
    [target, let_up] = meet(sp, st, i, seen.ball, seen.vel, seen.spin, !before, { ...base, z_lo: 0.35, smash_h: lv(agg, 0.6, 0.45, 0.32) });
  } else {
    // volleys from inside the service line (a serve must bounce)
    [target] = meet(sp, st, i, seen.ball, seen.vel, seen.spin, st.bounces >= 1,
      { ...base, z_lo: 0.3, volley_x: [st.is_serve ? 99.0 : -6.5, 0.0] });
  }
  if (!(incoming && pred[0] < 0.5)) target = home;
  const gap = [target[0] - me[0], target[1] - me[1]];
  const des = Math.hypot(gap[0], gap[1]) < DEADBAND ? [0, 0] : gap.map((g) => (g * 3.0) / sp.p_vmax);

  // --- shot choice
  let tx: number, ty: number, speed: number, smash = false, spin_a = 0, back = 0;
  if (sp.floor_stops) {
    const deep = rng.bernoulli(lv(tou, 0.9, 0.6, 0.25));
    smash = ball[2] > lv(agg, 2.5, 2.1, 1.9) && me[0] > -4.5 && rng.bernoulli(lv(agg, 0.2, 0.8, 1.0));
    tx = smash ? 3.5 : deep ? lv(mar, 6.4, 5.8, 5.3) : lv(mar, 2.3, 2.7, 3.2);
    const y_max = lv(wid, 0.6, 1.8, 2.4) * lv(mar, 1.08, 1.0, 0.85);
    ty = rng.uniform(-y_max, y_max);
    speed = smash ? lv(pw, 0.5, 0.7, 0.95) : deep ? lv(pw, 0.25, 0.45, 0.7) : 0.05;
  } else if (tt) {
    const h = ball[2] - sp.table_z;
    back = Math.max(-me[0] - sp.half - 0.8, 0.0);        // how far back past arm's length of the table
    // far from the table a ball is lifted high and deep (a lob) rather than driven or smashed
    smash = h > lv(agg, 0.6, 0.45, 0.32) - 0.05 && back < 0.7 && rng.bernoulli(lv(agg, 0.3, 0.7, 0.95));
    // a low ball over the table is pushed back with backspin; otherwise drive with topspin
    const push = h < 0.2 && ball[0] > -sp.half + 0.2 && rng.bernoulli(lv(tou, 0.25, 0.6, 0.9));
    tx = push ? rng.uniform(0.5, 1.1) : rng.uniform(0.8, lv(mar, 1.3, 1.2, 1.0));
    const y_max = lv(wid, 0.25, 0.55, 0.68) * lv(mar, 1.08, 1.0, 0.85);
    ty = rng.uniform(-y_max, y_max);
    const dv = lv(pw, -2.5, 0.0, 2.5);
    let v = smash ? 18.0 + dv : push ? 4.0 : rng.uniform(7.0, 11.0) + dv;
    let w = smash ? 200.0 : push ? -300.0 : rng.uniform(300.0, 650.0);
    const hz = clip((ball[2] - sp.hit_low_z) / (sp.hit_high_z - sp.hit_low_z), 0.0, 1.0);
    const vmax = sp.hit_vmax_low + (sp.hit_vmax_high - sp.hit_vmax_low) * hz;
    // a lob carries deep only in a narrow band of pace (drag is heavy): about 10 m/s from a metre
    // behind the end line, 12.5 from 3 m, 15 from 4 m (with heavy topspin)
    if (back > 0.0) {
      const dc = Math.max(-ball[0] - sp.half, 0.0);
      tx = rng.uniform(0.8, 1.15);
      v = 9.2 + 0.2 * dc + 0.3 * dc ** 2;
      w = 500.0;
    }
    speed = (2.0 * (v - sp.hit_vmin)) / (vmax - sp.hit_vmin) - 1.0;
    spin_a = (2.0 * (w - sp.spin_min)) / (sp.spin_max - sp.spin_min) - 1.0;
  } else {
    // a short ball (inside the baseline) or a high one is a chance to go for a winner
    const chance = me[0] > -sp.half + 1.0 || ball[2] > 1.6;
    const attack = chance && rng.bernoulli(lv(agg, 0.0, 0.4, 0.8));
    const drop = !attack && rng.bernoulli(lv(tou, 0.0, 0.05, 0.25));
    tx = drop ? rng.uniform(2.5, 4.5) : rng.uniform(7.5, lv(mar, 11.2, 10.5, 9.5));
    const y_max = lv(wid, 1.5, 2.8, 3.6) * lv(mar, 1.08, 1.0, 0.85) * (attack ? 1.25 : 1.0);
    ty = rng.uniform(-y_max, y_max);
    speed = drop ? -0.6 : lv(pw, -0.15, 0.15, 0.45) + (attack ? 0.45 : 0.0);
  }
  if (serving) {
    if (tt) {
      // anywhere on the receiver's court, short or long, with back- or topspin
      tx = rng.uniform(0.5, 1.15);
      ty = rng.uniform(-0.5, 0.5);
      speed = (2.0 * (rng.uniform(6.0, 9.0) - sp.serve_vmin)) / (sp.serve_vmax - sp.serve_vmin) - 1.0;
      spin_a = (2.0 * (rng.uniform(-300.0, 300.0) - sp.serve_spin_min)) / (sp.serve_spin_max - sp.serve_spin_min) - 1.0;
    } else {
      tx = sp.floor_stops ? 2.6 : 5.4;
      ty = st.side * (sp.floor_stops ? 1.2 : 2.0);
      speed = sp.floor_stops ? -0.5 : -0.3;
    }
  }

  // swing only once the ball is already in reach, so the aim uses the true contact point
  const to_ball = [ball[0] - centre[0], ball[1] - centre[1], ball[2] - centre[2]];
  const dist = Math.hypot(to_ball[0], to_ball[1], to_ball[2]);
  const entry = centre.map((c, j) => c + (to_ball[j] / (dist + 1e-6)) * Math.min(dist, 0.9 * radius));
  const leaving = to_ball[0] * bvel[0] + to_ball[1] * bvel[1] + to_ball[2] * bvel[2] > 0;
  let in_reach = dist < 0.75 * radius || (dist < radius && leaving);
  if (tt) {
    in_reach = in_reach && !before;                       // never strike before the bounce
    // a ball it means to smash is let rise to smash height first
    in_reach = in_reach && !(let_up && ball[2] - sp.table_z < lv(agg, 0.6, 0.45, 0.32) && bvel[2] > 0);
  }
  // a serve is struck where the toss comes back down to the contact height
  const contact = serving ? [ball[0], ball[1], env.serve_height(sp, st.body, i)] : in_reach ? ball : entry;
  const az = Math.atan2(ty - contact[1], tx - contact[0]);
  const a = new Array(env.ACT_DIM).fill(0);
  a[4] = speed;
  a[6] = clip(az / ((sp.az_max * Math.PI) / 180), -1.0, 1.0);
  a[7] = tt ? spin_a : 0.3;
  const c = own(contact);
  let a5: number;
  if (tt)
    a5 = serving ? solve_elevation(sp, c, a, m, tx, true, 0.03, false, true)
      : solve_elevation(sp, c, a, m, tx, false, 0.04 + 0.4 * back, smash);
  else {
    const clearance = (serving ? 0.15 : sp.floor_stops ? 0.3 : 0.5) * lv(mar, 0.4, 1.0, 2.0);
    a5 = solve_elevation(sp, c, a, m, tx, serving, clearance, smash && !serving);
  }

  // jump only for a ball that is nearly over us and just above our reach, not whenever a high ball is
  // on its way (that hopped up and down under every clear)
  const top = centre[2] + radius;
  const jump = incoming && ball[2] > top - 0.05 && ball[2] < top + 0.6 && Math.hypot(ball[0] - centre[0], ball[1] - centre[1]) < 0.9 * radius;
  a[0] = des[0];
  a[1] = des[1];
  a[2] = jump ? 1.0 : -1.0;
  a[3] = in_reach ? 1.0 : -1.0;
  a[5] = a5;
  return a;
}
