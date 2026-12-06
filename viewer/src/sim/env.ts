// Two-player racket-sport environment: a port of sim/env.py (the JAX sim, which stays the reference;
// scripts/parity.py and tools/parity.ts check that the two agree step by step).
//
// Agents act at 20 Hz; physics runs at 240 Hz. Each player sees the world rotated 180 degrees
// about z when it is player 1, so both always "stand" at x<0 facing +x.
//
// Action (8 numbers in [-1, 1], in the player's own frame):
//   0,1  desired velocity (unit disk -> max speed)
//   2    jump if > 0.5 (badminton)
//   3    swing if > 0 (hits when the ball is in reach and it is your turn)
//   4    shot speed      5 elevation      6 azimuth      7 spin (tennis, table tennis)
import type { Rng } from './rng';
import type { Sport } from './sports';
import * as tr from './traits';

export const G = 9.81;
export const DT = 1.0 / 240.0;
export const SUBSTEPS = 12;
export const DECISION_DT = DT * SUBSTEPS;
export const FRAME_EVERY = 4;           // render frames at 60 Hz
export const SERVE_DELAY = 0.3;
export const FAULT_PAUSE = 0.8;
export const ACT_DIM = 8;
export const HAND_OFFSET = 0.2;         // the reach centre sits this share of the reach toward the racket side
export const BACKHAND = 0.3;            // extra shot difficulty on the backhand side
export const HIST = 8;                  // decision steps of world history kept for reaction delays (0.4 s)
export const SNAP = 20;                 // ball pos/vel/spin, both players' pos/vel, landing prediction
export const TIRE_T = 15.0;             // seconds of rally after which a player is fully tired
export const PRED_DT = 1.0 / 60.0;
export const PRED_STEPS = 180;

// phases
export const SERVE = 0, RALLY = 1, OVER = 2, PAUSE = 3;
// reasons a point ended
export const R_NONE = 0, R_WINNER = 1, R_OUT = 2, R_NET = 3, R_DOUBLE_FAULT = 4, R_TIMEOUT = 5, R_VOLLEY = 6;
export const REASONS = ['none', 'winner', 'out', 'net', 'double_fault', 'timeout', 'volley'];

export const M = [1.0, -1.0];   // player i's mirror sign

export interface State {
  ball_pos: number[];
  ball_vel: number[];
  ball_spin: number[];
  p_pos: number[][];        // (2, 2)
  p_vel: number[][];        // (2, 2)
  p_z: number[];
  p_vz: number[];
  p_swing: number[];        // seconds since last contact
  last_hitter: number;
  bounces: number;          // floor contacts since the last hit
  is_serve: boolean;
  net_touched: boolean;
  grounded: boolean;
  phase: number;
  phase_t: number;
  t: number;
  server: number;
  side: number;             // +1 = server's right (deuce) court, -1 = left
  attempt: number;
  winner: number;           // -1 undecided, 0/1, 2 = no result (timeout)
  reason: number;
  point_idx: number;
  pred: number[];           // predicted next floor contact (x, y, seconds from now)
  body: number[][];         // (2, traits.DIM) height, arm span, hand (+1/-1, 0 none), reaction, misread, ...
  hist: number[][];         // (HIST, SNAP) what the world looked like, newest first
  misread: number[][];      // (2, 2) each player's misjudgement of the current shot's landing (unit)
}

export interface Events {
  hit: boolean[];
  serve: boolean;
  launch_speed: number;
  bounce: boolean;
  net: boolean;             // ball stopped by the net
  cord: boolean;            // ball clipped the tape and carried on
  clean_cross: boolean[];   // ball crossed cleanly after this player's shot
  fault: boolean;
  let: boolean;
  point_end: boolean;
}

/** One substep as the viewer sees it. */
export interface Frame {
  ball_pos: number[]; ball_vel: number[]; ball_spin: number[];
  p_pos: number[][]; p_vel: number[][]; p_z: number[]; p_swing: number[]; phase: number;
}

const clip = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
const norm3 = (v: number[]) => Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);

export function net_height(sp: Sport, y: number) {
  return sp.net_center + (sp.net_post - sp.net_center) * (y / sp.post_y) ** 2;
}

export function ball_accel(sp: Sport, vel: number[], spin: number[]) {
  const speed = norm3(vel);
  const a = [-sp.drag_k * speed * vel[0], -sp.drag_k * speed * vel[1], -G - sp.drag_k * speed * vel[2]];
  if (sp.lift_k > 0) {
    // Magnus lift with C_L = r|w| / (2 r|w| + v)  (Cross & Lindsey 2014 fit)
    const rw = sp.ball_r * norm3(spin);
    const c = (sp.lift_k * sp.ball_r * speed) / (2.0 * rw + speed + 1e-6);
    a[0] += c * (spin[1] * vel[2] - spin[2] * vel[1]);
    a[1] += c * (spin[2] * vel[0] - spin[0] * vel[2]);
    a[2] += c * (spin[0] * vel[1] - spin[1] * vel[0]);
  }
  return a;
}

/** Impulsive bounce on the court with Coulomb friction (slide or grip). */
export function floor_bounce(sp: Sport, vel: number[], spin: number[]): [number[], number[]] {
  const jn = (1.0 + sp.e_floor) * -vel[2];                // normal impulse / m
  const r = sp.ball_r;                                   // contact point at (0, 0, -r) from the centre
  const vtx = vel[0] - spin[1] * r, vty = vel[1] + spin[0] * r;
  const vt = Math.hypot(vtx, vty) + 1e-9;
  const a = sp.alpha;
  const jf = Math.min(sp.mu_floor * jn, (vt * a) / (1.0 + a));
  const jx = (-jf * vtx) / vt, jy = (-jf * vty) / vt;    // friction impulse / m
  const k = a * r * r;
  return [[vel[0] + jx, vel[1] + jy, vel[2] + jn], [spin[0] + (r * jy) / k, spin[1] - (r * jx) / k, spin[2]]];
}

/** Coarse forward sim to the next floor (or table) contact, ignoring net and players: (pos, vel)
 * just before the contact, land = (x, y, t_land) and the net margin. */
export function fly_to_contact(sp: Sport, pos: number[], vel: number[], spin: number[]) {
  let px = pos[0], py = pos[1], pz = pos[2], vx = vel[0], vy = vel[1], vz = vel[2];
  const [wx, wy, wz] = spin;
  const lift = sp.lift_k > 0 ? sp.lift_k * sp.ball_r : 0;
  const rw = sp.ball_r * Math.sqrt(wx * wx + wy * wy + wz * wz);
  const k = sp.drag_k, D = PRED_DT;
  let land = [px, py, PRED_STEPS * D], t = 0, zm = 99.0;
  for (let i = 0; i < PRED_STEPS; i++) {
    const s = Math.sqrt(vx * vx + vy * vy + vz * vz);
    // semi-implicit gravity/Magnus, implicit drag: stable at the coarse step
    let ax = 0, ay = 0, az = -G;
    if (lift) {
      const c = (lift * s) / (2.0 * rw + s + 1e-6);
      ax += c * (wy * vz - wz * vy);
      ay += c * (wz * vx - wx * vz);
      az += c * (wx * vy - wy * vx);
    }
    const den = 1.0 + k * s * D;
    const nvx = (vx + ax * D) / den, nvy = (vy + ay * D) / den, nvz = (vz + az * D) / den;
    const nx = px + nvx * D, ny = py + nvy * D, nz = pz + nvz * D;
    if (px * nx < 0 && zm > 50.0) {
      const f = px / (px - nx + 1e-9);
      zm = pz + f * (nz - pz) - net_height(sp, py + f * (ny - py));
    }
    let hit = nz <= sp.ball_r;
    if (sp.table_z > 0)
      hit = hit || (Math.abs(nx) <= sp.half && Math.abs(ny) <= sp.hw && nz <= sp.table_z + sp.ball_r && pz >= sp.table_z);
    if (hit) {
      land = [nx, ny, t + D];
      break;
    }
    px = nx; py = ny; pz = nz; vx = nvx; vy = nvy; vz = nvz;
    t += D;
  }
  return { p: [px, py, pz], v: [vx, vy, vz], land, zm };
}

/** Where the ball next touches the floor (or table): x, y, t_land and the ball's height over the
 * net when it first crosses x=0 (large if it never does). */
export function predict_landing(sp: Sport, pos: number[], vel: number[], spin: number[]) {
  const { land, zm } = fly_to_contact(sp, pos, vel, spin);
  return [land[0], land[1], land[2], zm];
}

// ---------------------------------------------------------------------------
// point setup

/** Centre of each player's hitting zone: scaled by height, shifted to the racket side. */
export function reach_centre(sp: Sport, body: number[][], p_pos: number[][], p_z: number[]) {
  return [0, 1].map((i) => [
    p_pos[i][0],
    p_pos[i][1] - M[i] * HAND_OFFSET * sp.reach_r * body[i][2],
    (sp.reach_z * body[i][0]) / tr.H_REF + p_z[i],
  ]);
}

export function reach_radius(sp: Sport, body: number[][]) {
  return [0, 1].map((i) => sp.reach_r + tr.ARM_FRAC * (body[i][1] - tr.H_REF));
}

export function serve_height(sp: Sport, body: number[][], server: number) {
  return sp.serve_contact_z * (sp.serve_overhead ? body[server][0] / tr.H_REF : 1.0);
}

export function with_bodies(st: State, bodies: number[][]): State {
  return { ...st, body: bodies.map((b) => [...b]) };
}

export function place_for_serve(sp: Sport, st: State, server: number, side: number, attempt: number): State {
  const ms = M[server], mr = M[1 - server];
  const srv = [sp.serve_pos_x * ms, -side * sp.serve_pos_y * ms];
  const rcv = [sp.recv_pos_x * mr, -side * sp.recv_pos_y * mr];
  const ball = [(sp.serve_pos_x + sp.serve_contact_dx) * ms, -side * sp.serve_pos_y * ms,
    serve_height(sp, st.body, server) + sp.toss_release];   // in the server's hand
  return {
    ...st,
    ball_pos: ball, ball_vel: [0, 0, 0], ball_spin: [0, 0, 0],
    p_pos: server === 0 ? [srv, rcv] : [rcv, srv], p_vel: [[0, 0], [0, 0]], p_z: [0, 0], p_vz: [0, 0],
    last_hitter: -1, bounces: 0, is_serve: false, net_touched: false, grounded: false,
    phase: SERVE, phase_t: 0, server, side, attempt, winner: -1, reason: R_NONE,
    pred: [ball[0], ball[1], 0.0],
  };
}

export function start_point(sp: Sport, st: State, server: number, side: number): State {
  return { ...place_for_serve(sp, st, server, side, 0), t: 0 };
}

export function init_state(sp: Sport, server = 0, side = 1): State {
  const z = (n: number) => new Array(n).fill(0);
  const st: State = {
    ball_pos: z(3), ball_vel: z(3), ball_spin: z(3), p_pos: [z(2), z(2)], p_vel: [z(2), z(2)],
    p_z: z(2), p_vz: z(2), p_swing: [9.0, 9.0], last_hitter: -1, bounces: 0, is_serve: false,
    net_touched: false, grounded: false, phase: SERVE, phase_t: 0, t: 0, server, side, attempt: 0,
    winner: -1, reason: R_NONE, point_idx: 0, pred: z(3), body: [[...tr.DEFAULT], [...tr.DEFAULT]],
    hist: Array.from({ length: HIST }, () => z(SNAP)), misread: [z(2), z(2)],
  };
  return start_point(sp, st, server, side);
}

// ---------------------------------------------------------------------------
// shots

/** Launch velocity and spin (world frame) for a player with mirror sign m (rng null: no aim noise). */
export function shot(sp: Sport, a: number[], m: number, contact_z: number, reach_frac: number, move_frac: number,
  rng: Rng | null, serve: boolean, extra = 0.0) {
  const f = (x: number) => (clip(x, -1.0, 1.0) + 1.0) * 0.5;
  const hz = clip((contact_z - sp.hit_low_z) / (sp.hit_high_z - sp.hit_low_z), 0.0, 1.0);
  const vmin = serve ? sp.serve_vmin : sp.hit_vmin;
  const vmax = serve ? sp.serve_vmax : sp.hit_vmax_low + (sp.hit_vmax_high - sp.hit_vmax_low) * hz;
  const emin = serve ? sp.serve_elev_min : sp.elev_min;
  const emax = serve ? sp.serve_elev_max : sp.elev_max;
  const smin = serve ? sp.serve_spin_min : sp.spin_min;
  const smax = serve ? sp.serve_spin_max : sp.spin_max;
  const rad = Math.PI / 180;

  const sf = f(a[4]);
  let speed = vmin + (vmax - vmin) * sf;
  let elev = (emin + (emax - emin) * f(a[5])) * rad;
  let az = sp.az_max * rad * clip(a[6], -1.0, 1.0);
  const spin = smin + (smax - smin) * f(a[7]);

  if (rng) {
    const difficulty = reach_frac ** 2 + 0.5 * move_frac + 0.5 * sf ** 2 + extra;
    const sig = (sp.sigma0 + sp.sigma1 * difficulty) * rad;
    elev += 0.6 * sig * rng.normal();      // vertical racket-face error is smaller
    az += sig * rng.normal();
    speed *= 1.0 + 0.03 * (1.0 + difficulty) * rng.normal();
  }

  const vel = [speed * Math.cos(elev) * Math.cos(az) * m, speed * Math.cos(elev) * Math.sin(az) * m, speed * Math.sin(elev)];
  const vh = Math.hypot(vel[0], vel[1]) + 1e-9;
  const w = sp.lift_k > 0 ? spin : 0;       // about z x v: topspin
  return { vel, w: [(-vel[1] / vh) * w, (vel[0] / vh) * w, 0], speed };
}

// ---------------------------------------------------------------------------
// one physics substep

const noEvents = (): Events => ({
  hit: [false, false], serve: false, launch_speed: 0, bounce: false, net: false, cord: false,
  clean_cross: [false, false], fault: false, let: false, point_end: false,
});

export function substep(sp: Sport, st: State, act: number[][], rng: Rng): [State, Events] {
  const rally = st.phase === RALLY;
  const movable = st.phase !== SERVE;

  // --- players
  const p_pos: number[][] = [], p_vel: number[][] = [], p_z: number[] = [], p_vz: number[] = [];
  for (let i = 0; i < 2; i++) {
    const b = st.body[i];
    // tiring: top speed drops by the player's fatigue share over a long rally
    const vmax = sp.p_vmax * b[6] * (1.0 - b[5] * clip(st.t / TIRE_T, 0.0, 1.0));
    const n = Math.max(Math.hypot(act[i][0], act[i][1]), 1.0);
    let dvx = (act[i][0] / n) * vmax * M[i] - st.p_vel[i][0], dvy = (act[i][1] / n) * vmax * M[i] - st.p_vel[i][1];
    const sc = Math.min(1.0, (sp.p_amax * b[6] * DT) / (Math.hypot(dvx, dvy) + 1e-9));
    dvx *= sc; dvy *= sc;
    let vx = movable ? st.p_vel[i][0] + dvx : 0, vy = movable ? st.p_vel[i][1] + dvy : 0;
    const x = st.p_pos[i][0] + vx * DT, y = st.p_pos[i][1] + vy * DT;
    const own = x * M[i];
    const own_c = clip(own, -(sp.half + sp.x_back), -sp.p_x_min);
    const y_c = clip(y, -(sp.hw + sp.y_side), sp.hw + sp.y_side);
    if (own_c !== own) vx = 0;
    if (y_c !== y) vy = 0;
    p_pos.push([own_c * M[i], y_c]);
    p_vel.push([vx, vy]);

    let vz = st.p_vz[i];
    if (sp.jump_v > 0 && act[i][2] > 0.5 && st.p_z[i] <= 0.0 && movable) vz = sp.jump_v;
    vz -= G * DT;
    const z = st.p_z[i] + vz * DT;
    p_vz.push(z <= 0.0 ? 0.0 : vz);
    p_z.push(Math.max(z, 0.0));
  }
  const p_swing = st.p_swing.map((s) => s + DT);

  // --- contacts
  const centre = reach_centre(sp, st.body, p_pos, p_z);
  const radius = reach_radius(sp, st.body);
  const dist = centre.map((c) => Math.hypot(st.ball_pos[0] - c[0], st.ball_pos[1] - c[1], st.ball_pos[2] - c[2]));
  // serve toss: the ball is held, then released (thrown up or dropped) and struck on its way down
  const toss_z = serve_height(sp, st.body, st.server);
  const released = st.phase === SERVE && st.phase_t >= SERVE_DELAY;
  const just = released && st.phase_t < SERVE_DELAY + DT;
  const v_toss = sp.toss_apex > sp.toss_release ? Math.sqrt(2 * G * (sp.toss_apex - sp.toss_release)) : 0.0;
  const ball_vel0 = just ? [0.0, 0.0, v_toss] : st.ball_vel;
  const ball_side = st.ball_pos[0] < 0 ? 0 : 1;
  let bounce_ok: boolean;
  if (sp.floor_stops) bounce_ok = true;
  // a stroke before the ball has bounced on the striker's court is allowed here and judged below
  // (obstruction); the serve bounces on both courts first
  else if (sp.table_z > 0) bounce_ok = st.bounces <= (st.is_serve ? 2 : 1);
  else bounce_ok = st.is_serve ? st.bounces === 1 : st.bounces <= 1;
  const can = [0, 1].map((i) => rally && st.last_hitter !== i && ball_side === i && !st.grounded && bounce_ok
    && act[i][3] > 0 && dist[i] < radius[i]);
  const any_hit = can[0] || can[1];
  const hitter = can[0] ? 0 : can[1] ? 1 : 0;
  const do_serve = released && !just && st.ball_pos[2] <= toss_z && ball_vel0[2] <= 0;

  let ball_vel = ball_vel0, ball_spin = st.ball_spin, launch = 0;
  if (do_serve) {
    const s = shot(sp, act[st.server], M[st.server], st.ball_pos[2], 0.0, 0.0, rng, true);
    [ball_vel, ball_spin, launch] = [s.vel, s.w, s.speed];
  } else if (any_hit) {
    const move_frac = Math.hypot(p_vel[hitter][0], p_vel[hitter][1]) / sp.p_vmax;
    // a ball on the side away from the racket hand is a backhand: a little less accurate
    const forehand_side = (st.ball_pos[1] - p_pos[hitter][1]) * (-M[hitter] * st.body[hitter][2]);
    const backhand = st.body[hitter][2] !== 0 && forehand_side < -0.1;
    const h = shot(sp, act[hitter], M[hitter], st.ball_pos[2], dist[hitter] / radius[hitter], move_frac, rng, false,
      backhand ? BACKHAND : 0.0);
    [ball_vel, ball_spin, launch] = [h.vel, h.w, h.speed];
  }
  const contact = any_hit || do_serve;
  const who = do_serve ? st.server : hitter;
  const last_hitter = contact ? who : st.last_hitter;
  const bounces = contact ? 0 : st.bounces;
  const is_serve = do_serve ? true : any_hit ? false : st.is_serve;
  let net_touched = contact ? false : st.net_touched;
  if (contact) p_swing[who] = 0.0;
  let phase = do_serve ? RALLY : st.phase;
  let phase_t = do_serve ? 0.0 : st.phase_t;
  const ev = noEvents();
  ev.hit = [contact && who === 0, contact && who === 1];
  ev.serve = do_serve;
  ev.launch_speed = launch;

  // --- ball flight
  const flying = (phase !== SERVE || released) && !st.grounded;
  let ball_pos = st.ball_pos;
  if (flying) {
    const acc = ball_accel(sp, ball_vel, ball_spin);
    ball_vel = [ball_vel[0] + acc[0] * DT, ball_vel[1] + acc[1] * DT, ball_vel[2] + acc[2] * DT];
    ball_pos = [st.ball_pos[0] + ball_vel[0] * DT, st.ball_pos[1] + ball_vel[1] * DT, st.ball_pos[2] + ball_vel[2] * DT];
  }

  // --- net
  const px = st.ball_pos[0];
  const crossing = flying && px * ball_pos[0] < 0;
  const fr = px / (px - ball_pos[0] + 1e-12);
  const yc = st.ball_pos[1] + fr * (ball_pos[1] - st.ball_pos[1]);
  const zc = st.ball_pos[2] + fr * (ball_pos[2] - st.ball_pos[2]);
  const margin = zc - net_height(sp, yc);
  let in_net_span = Math.abs(yc) <= sp.post_y;
  if (sp.table_z > 0) in_net_span = in_net_span && zc > sp.table_z;   // the net stands on the table
  const into_net = crossing && in_net_span && margin <= -sp.ball_r;
  const cord = crossing && in_net_span && margin > -sp.ball_r && margin <= sp.ball_r;
  const clean = crossing && !into_net && !cord;
  if (into_net) {
    // stopped by the net: drop back on the hitter's side
    ball_pos = [-Math.sign(ball_vel[0]) * 0.05, ball_pos[1], ball_pos[2]];
    ball_vel = [-0.1 * ball_vel[0], 0.3 * ball_vel[1], Math.min(ball_vel[2], 0.0)];
  }
  if (cord) ball_vel = [0.35 * ball_vel[0], ball_vel[1], 0.4 * Math.abs(ball_vel[2]) + 0.5];
  net_touched = net_touched || cord;

  // --- floor
  const floor = flying && ball_pos[2] <= sp.ball_r && ball_vel[2] < 0;
  if (floor) ball_pos = [ball_pos[0], ball_pos[1], sp.ball_r];
  let grounded = st.grounded, table = false, contact_ = floor;
  const settle = () => {
    // let a dead ball come to rest
    const tiny = contact_ && Math.abs(ball_vel[2]) < 0.3;
    if (tiny) ball_vel = [ball_vel[0], ball_vel[1], 0.0];
    grounded = grounded || (tiny && norm3(ball_vel) < 0.2);
  };
  if (sp.table_z > 0) {
    // table top: only a ball coming down onto it from above bounces there
    const over = Math.abs(ball_pos[0]) <= sp.half && Math.abs(ball_pos[1]) <= sp.hw;
    table = flying && over && ball_pos[2] <= sp.table_z + sp.ball_r && st.ball_pos[2] >= sp.table_z && ball_vel[2] < 0;
    if (table) ball_pos = [ball_pos[0], ball_pos[1], sp.table_z + sp.ball_r];
    contact_ = floor || table;
    if (contact_) [ball_vel, ball_spin] = floor_bounce(sp, ball_vel, ball_spin);
    settle();
  } else if (sp.floor_stops) {
    if (floor) ball_vel = [0, 0, 0];
    grounded = grounded || floor;
  } else {
    if (floor) [ball_vel, ball_spin] = floor_bounce(sp, ball_vel, ball_spin);
    settle();
  }

  // --- rules
  const s = ball_pos[0] > 0 ? 1 : 0;                   // side the ball touched
  const in_court = Math.abs(ball_pos[0]) <= sp.half && Math.abs(ball_pos[1]) <= sp.hw;
  const tsign = st.side * M[st.server];
  const in_box = s !== st.server && Math.abs(ball_pos[0]) >= sp.serve_near && Math.abs(ball_pos[0]) <= sp.serve_far
    && ball_pos[1] * tsign >= 0 && Math.abs(ball_pos[1]) <= sp.hw;
  const h_ = last_hitter;
  let winner = -1, reason = R_NONE, fault = false, let_ = false, new_bounces: number;

  if (sp.floor_stops) {
    // badminton: first floor contact always decides the rally
    if (floor && rally) {
      const hitter_wins = (is_serve && in_box) || (s !== h_ && in_court && !is_serve);
      const loser = hitter_wins ? 1 - h_ : h_;
      winner = 1 - loser;
      reason = hitter_wins ? R_WINNER : s === h_ ? R_NET : R_OUT;
    }
    new_bounces = bounces + +floor;
  } else if (sp.table_z > 0) {
    // table tennis: bounces count table touches. The serve touches the server's court and then
    // the receiver's (Law 2.6.3); a return touches the opponent's court directly (2.7.1)
    const own_side = s === h_;
    const need = is_serve ? 2 : 1;
    let srv_fault = is_serve && (bounces === 0 ? !own_side : bounces === 1 && own_side);
    const srv_let = is_serve && bounces === 1 && !own_side && net_touched;
    const lose_first = !is_serve && bounces === 0 && own_side;
    const done_ = bounces === need;                     // the receiver let it bounce again
    // touching the floor: a fault or out before the ball has reached the opponent's court, a
    // winner after it (2.10.1.3)
    const short = bounces < need;
    srv_fault = (table && srv_fault) || (floor && is_serve && short);
    const dbl = srv_fault && st.attempt + 1 >= sp.max_serves;
    const lose = (table && lose_first) || (floor && !is_serve && short);
    const win = (table && done_) || (floor && !short);
    if (contact_ && rally) {
      winner = lose ? 1 - h_ : dbl ? 1 - st.server : win ? h_ : -1;
      reason = lose ? (table ? R_NET : R_OUT) : dbl ? R_DOUBLE_FAULT : win ? R_WINNER : R_NONE;
      fault = srv_fault && !dbl;
      let_ = table && srv_let;
    }
    new_bounces = bounces + +table;
  } else {
    const first = bounces === 0;
    const own_side = s === h_;
    const legal = is_serve ? in_box : in_court;
    // first bounce
    const lose_first = first && (own_side || !legal) && !is_serve;
    const srv_fault = first && is_serve && (own_side || !in_box);
    const srv_let = first && is_serve && in_box && net_touched;
    const dbl = srv_fault && st.attempt + 1 >= sp.max_serves;
    const second = bounces === 1;
    if (floor && rally) {
      winner = Math.max(lose_first ? 1 - h_ : -1, dbl ? 1 - st.server : -1, second ? 1 - s : -1);
      reason = lose_first ? (own_side ? R_NET : R_OUT) : dbl ? R_DOUBLE_FAULT : second ? R_WINNER : R_NONE;
      fault = srv_fault && !dbl;
      let_ = srv_let;
    }
    new_bounces = bounces + +floor;
  }

  if (into_net && rally) {
    winner = 1 - h_;
    reason = R_NET;
  }
  if (sp.table_z > 0 && any_hit && st.bounces < (st.is_serve ? 2 : 1)) {
    // striking the ball before it has touched your court is obstruction (Law 2.5.8), unless it
    // had already passed beyond your end line without touching it (2.10.1.4)
    const past_end = Math.abs(st.ball_pos[0]) > sp.half;
    winner = past_end ? hitter : 1 - hitter;
    reason = past_end ? R_OUT : R_VOLLEY;
  }
  const t = st.t + DT;
  if (rally && t > sp.point_time_max && winner < 0) {
    winner = 2;
    reason = R_TIMEOUT;
  }
  const ended = winner >= 0;

  phase = ended ? OVER : fault || let_ ? PAUSE : phase;
  phase_t = (ended || fault || let_ ? 0.0 : phase_t) + DT;
  const attempt = fault ? st.attempt + 1 : st.attempt;

  let next: State = {
    ...st,
    ball_pos, ball_vel, ball_spin, p_pos, p_vel, p_z, p_vz, p_swing,
    last_hitter, bounces: new_bounces, is_serve, net_touched, grounded, phase, phase_t, t,
    attempt, winner: ended ? winner : st.winner, reason: ended ? reason : st.reason,
  };
  // after a fault/let pause, set up the next serve
  if (next.phase === PAUSE && next.phase_t >= FAULT_PAUSE)
    next = { ...place_for_serve(sp, next, st.server, st.side, attempt), t };

  ev.bounce = sp.table_z > 0 ? contact_ : floor;
  ev.net = into_net;
  ev.cord = cord;
  const hc = clip(h_, 0, 1);
  ev.clean_cross = [0, 1].map((i) => clean && rally && i === h_ && ball_pos[0] * M[hc] > 0);
  ev.fault = fault;
  ev.let = let_;
  ev.point_end = ended && st.winner < 0;
  return [next, ev];
}

// ---------------------------------------------------------------------------
// decision step

export function _update_pred(sp: Sport, st: State): State {
  const held = st.phase === SERVE || st.grounded;
  const pred = held ? [st.ball_pos[0], st.ball_pos[1], 0.0] : predict_landing(sp, st.ball_pos, st.ball_vel, st.ball_spin).slice(0, 3);
  st = { ...st, pred };
  // a freshly set-up point: everyone's memory of the world starts as the current scene
  if (st.phase === SERVE && st.phase_t === 0.0) {
    const snap = snapshot(st);
    st.hist = Array.from({ length: HIST }, () => [...snap]);
  }
  return st;
}

// ---------------------------------------------------------------------------
// perception: people track a flying ball well, but react late to a new shot. For `reaction` seconds
// after the opponent strikes the ball, a player still sees the old trajectory carried on; after that
// it sees the real ball. Its read of the landing spot is off by `misread` metres per second of flight
// still to go, so the read sharpens as the ball comes in.

export function snapshot(st: State) {
  return [...st.ball_pos, ...st.ball_vel, ...st.ball_spin, ...st.p_pos[0], ...st.p_pos[1], ...st.p_vel[0], ...st.p_vel[1], ...st.pred];
}

/** What player i sees now (world frame): ball pos/vel/spin, players' pos/vel, landing read. */
export function perceive(st: State, i: number) {
  const seen = snapshot(st);
  const since = st.p_swing[1 - i];                // time since the opponent last struck the ball
  if (since < st.body[i][3]) {
    const k = clip(Math.floor(since / DECISION_DT) + 1, 0, HIST - 1);
    const before = st.hist[k];                    // the scene just before that stroke
    const dt = since + DECISION_DT;
    for (let j = 0; j < 3; j++) {
      const g = j === 2 ? -G : 0;
      seen[j] = before[j] + before[3 + j] * dt + 0.5 * g * dt * dt;
      seen[3 + j] = before[3 + j] + g * dt;
      seen[17 + j] = before[17 + j];
    }
  }
  const left = clip(seen[19], 0.0, 2.0);
  const pred = [seen[17] + st.misread[i][0] * st.body[i][4] * left, seen[18] + st.misread[i][1] * st.body[i][4] * left, seen[19]];
  return {
    ball: seen.slice(0, 3), vel: seen.slice(3, 6), spin: seen.slice(6, 9),
    p_pos: [seen.slice(9, 11), seen.slice(11, 13)], p_vel: [seen.slice(13, 15), seen.slice(15, 17)], pred,
  };
}

/** Advance one decision step (SUBSTEPS physics steps): the state, the events any-ed over the
 * substeps and, with collect_frames, every substep's frame and events. */
export function step(sp: Sport, st: State, act: number[][], rng: Rng, collect_frames = false) {
  act = act.map((a) => a.map((x) => clip(x, -1.0, 1.0)));
  const agg = noEvents();
  const frames: Frame[] = [], evs: Events[] = [];
  for (let k = 0; k < SUBSTEPS; k++) {
    let ev: Events;
    [st, ev] = substep(sp, st, act, rng);
    for (const i of [0, 1]) {
      agg.hit[i] ||= ev.hit[i];
      agg.clean_cross[i] ||= ev.clean_cross[i];
    }
    agg.serve ||= ev.serve;
    agg.launch_speed = Math.max(agg.launch_speed, ev.launch_speed);
    agg.bounce ||= ev.bounce;
    agg.net ||= ev.net;
    agg.cord ||= ev.cord;
    agg.fault ||= ev.fault;
    agg.let ||= ev.let;
    agg.point_end ||= ev.point_end;
    if (collect_frames) {
      frames.push({ ball_pos: st.ball_pos, ball_vel: st.ball_vel, ball_spin: st.ball_spin, p_pos: st.p_pos,
        p_vel: st.p_vel, p_z: st.p_z, p_swing: [...st.p_swing], phase: st.phase });
      evs.push(ev);
    }
  }
  st = _update_pred(sp, st);
  // remember the scene; a new shot gets a fresh misjudgement from each player
  const shot_now = agg.hit[0] || agg.hit[1] || agg.serve;
  st = {
    ...st,
    hist: [snapshot(st), ...st.hist.slice(0, -1)],
    misread: shot_now ? [[rng.normal(), rng.normal()], [rng.normal(), rng.normal()]] : st.misread,
  };
  return { st, ev: agg, frames, evs };
}

/** Training schedule: alternate server every point, side every two points. */
export function next_point(sp: Sport, st: State): State {
  const i = st.point_idx + 1;
  return _update_pred(sp, start_point(sp, { ...st, point_idx: i }, i % 2, Math.floor(i / 2) % 2 === 0 ? 1 : -1));
}
