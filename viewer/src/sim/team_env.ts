// Team-sport environment: soccer, beach volleyball and 3x3 basketball; port of sim/team_env.py.
//
// N players per side. Players 0..N-1 are team 0 (defends x<0, attacks +x), N..2N-1 team 1.
// Physics at 240 Hz, decisions at 20 Hz, and team 1 sees the world rotated 180 degrees about z,
// so every team attacks +x in its own frame. In 3v3 soccer, player 0 of each team is the keeper.
//
// Action (8 numbers in [-1, 1] per player, in the team's own frame):
//   0,1  desired velocity (unit disk -> max speed)
//   2    soccer: tackle (lunge) if > 0.5      volleyball: jump if > 0.5
//   3    touch if > 0: kick / head / keeper catch and release; volleyball contact
//   4    launch speed      5 elevation (loft)      6,7 direction (any length; zero = +x)
// The serve (volleyball) is tossed: the ball leaves the server's hand TOSS_T after the restart,
// TOSS_BELOW under the contact height, and is struck with the server's 4..7 when it comes back
// down to the server's hand. The server's 3 at the toss picks it: <= 0 a float-serve toss (peaks
// FLOAT_APEX over the contact height), > 0 a jump-serve toss (higher, JUMP_APEX, drifting forward).
// Jumping before contact makes a jump serve: the hand meets the ball higher and it can be faster.
//
// Basketball has one basket (at +x) that both teams attack, so there is no mirroring: every
// team's frame is the world frame. Its action:
//   0,1  desired velocity      2  jump if > 0.5
//   3    with the ball: > 0.5 shoot, (0, 0.5] pass, [-0.5, 0] dribble, < -0.5 hold (pick it up);
//        without it: > 0 steal (an opponent's ball in reach) or block (a rising shot in reach)
//   4    launch speed      5 elevation (arc)
//   6,7  pass direction; a shot is aimed at the rim, 6 turns it by up to 0.1 rad
// A free ball in a player's hands reach is caught automatically (passes, rebounds, loose balls).
//
// Bodies (State.body, (2N, DIM): height, arm span, hand, reaction, misread, fatigue, agility).
// Height scales every reach and contact height, arm span adds ARM_FRAC x (span - H_REF) to every
// reach radius, the hand (+1 right, -1 left, 0 none) picks the strong side; a weak-side contact
// adds WEAK to the touch difficulty. Fatigue: each player has a tiredness (p_tired, 0..1) that
// builds while running faster than REST_U of top speed (full in TIRE_UP s flat out) and wears off
// while slower (TIRE_DOWN s standing); top speed drops by fatigue x tiredness.
//
// The JAX original is branch-free; this is the same arithmetic with plain branches (float64
// instead of float32). Every random draw comes from the Rng passed in.
import { type Rng } from './rng';
import { type TeamSport } from './team_sports';

export const G = 9.81;
export const DT = 1.0 / 240.0;
export const SUBSTEPS = 12;
export const DECISION_DT = DT * SUBSTEPS;
export const FRAME_EVERY = 4;
export const M = [1.0, -1.0];
// traits (sim/traits.py)
export const H_REF = 1.75;
export const ARM_FRAC = 0.39;
export const DIM = 7;
export const DEFAULT = [H_REF, H_REF, 0.0, 0.0, 0.0, 0.0, 1.0];

export const ACT_DIM = 8;
export const KICKOFF_DELAY = 0.6;
export const SERVE_DELAY = 1.0;   // volleyball: a standing float serve is struck about this long after the restart
export const TOSS_T = 0.04;       // the toss leaves the hand (not on a substep boundary)
export const TOSS_BELOW = 0.8;    // ... this far below the contact height, rising to
export const FLOAT_APEX = 0.9;    // ... this far over it (float toss) or
export const JUMP_APEX = 2.0;     // ... this far (jump toss), which also drifts forward at
export const JUMP_FWD = 0.4;      // ... this speed (m/s)
export const V_FLOAT = Math.sqrt(2 * G * (TOSS_BELOW + FLOAT_APEX));
export const V_JUMP = Math.sqrt(2 * G * (TOSS_BELOW + JUMP_APEX));
export const TACKLE_LUNGE = 0.2;  // a tackle reaches the ball only during the first part of it
export const HOLD_MIN = 0.6;      // a keeper holds the ball at least this long ...
export const HOLD_MAX = 4.0;      // ... and at most this long (futsal's 4 seconds), then drops it
export const ROLL_VZ = 0.6;       // a floor contact slower than this (after the bounce) rolls
export const TACKLE_VMAX = 10.0;
export const SHIELD_T = 0.6;      // a ball the last toucher played this recently and still has in reach ...
export const STEAL_KICK = 0.3;    // ... is won by an opponent's kick only with this chance per attempt,
export const STEAL_TACKLE = 0.6;  // ... or by a tackle with this one; a failed attempt waits touch_cool
export const JUMP_CARRY = 0.35;   // share of the run-up speed kept at take-off (the rest goes into height)
export const BLOCK_P = 0.5;       // basketball: a block attempt with the ball in reach gets a hand on it
export const PRED_DT = 0.05;
export const PRED_STEPS = 60;
export const TURN_DIFF = 0.8;     // soccer: extra kick difficulty for a ball sent straight back from a full sprint ...
export const TURN_SPEED = 0.25;   // ... and the share of the top kick speed it loses (both scale with the run speed and angle)
export const WEAK = 0.3;          // extra touch difficulty on the weak side (foot, hitting arm, hand)
export const TOSS_SIDE = 0.2;     // volleyball: the serve is held/tossed this far toward the hitting shoulder
export const REST_U = 0.5;        // fatigue: running above this share of top speed tires, below it recovers
export const TIRE_UP = 15.0;      // ... seconds of flat-out sprinting from fresh to fully tired
export const TIRE_DOWN = 20.0;    // ... seconds standing from fully tired to fresh

// phases: SET = kick-off or serve about to happen, PLAY, OVER = point/goal/half decided
export const SET = 0, PLAY = 1, OVER = 2;
export const R_NONE = 0, R_GOAL = 1, R_HALF = 2, R_FULL = 3, R_WINNER = 4, R_DROPPED = 5, R_OUT = 6, R_FOUR = 7,
  R_DOUBLE = 8, R_NET_TOUCH = 9, R_ANTENNA = 10, R_TIMEOUT = 11, R_ONE = 12, R_TWO = 13, R_SHOT_CLOCK = 14,
  R_NOT_CLEARED = 15;
export const REASONS = ['none', 'goal', 'half_time', 'full_time', 'winner', 'dropped', 'out', 'four_hits',
  'double_hit', 'net_touch', 'antenna', 'timeout', 'one_point', 'two_points', 'shot_clock', 'not_cleared'];
// basketball
export const CHECK_X = -3.6;      // check ball spot, just behind the top of the arc

export interface State {
  ball_pos: number[];
  ball_vel: number[];
  p_pos: number[][];        // (P, 2)
  p_vel: number[][];        // (P, 2)
  p_z: number[];            // (P,)
  p_vz: number[];
  p_touch: number[];        // (P,) seconds since this player's last touch
  p_recover: number[];      // (P,) tackle time left (soccer); basketball: steal/block attempt cool-down
  holder: number;           // keeper holding the ball (basketball: the ball handler), -1 = none
  hold_t: number;
  last_touch: number;       // player, -1 = none since the kick-off / serve
  touches: number;          // consecutive touches by last_touch's team (volleyball)
  block_last: boolean;      // the last touch was a block
  is_serve: boolean;        // the ball in play is the serve
  phase: number;
  phase_t: number;
  t: number;                // time since the kick-off / serve
  clock: number;            // match clock, runs only while the ball is in play
  half: number;
  kick_team: number;        // team kicking off / serving
  first_kick: number;       // team that kicked off the first half
  server: number;           // serving player (volleyball)
  srv_last: number[];       // (2,) index within the team of who served last, -1 = nobody yet
  goals: number[];          // (2,)
  winner: number;           // -1 undecided, 0/1, 2 = no result (half over, timeout)
  reason: number;
  point_idx: number;
  pred: number[];           // volleyball, basketball: next floor contact (x, y, s); soccer: ball in 1 s
  // basketball
  shot_clock: number;
  poss: number;             // team in control of the ball (it keeps it while a shot or pass flies)
  clear: boolean;           // poss must take the ball behind the arc before it can score
  shot_live: boolean;       // the free ball is a shot that hasn't touched anything yet
  shot_val: number;         // 1 or 2: the last shot's value (0 = no shot since the last control)
  rim_hit: boolean;         // the rim was touched since the last control: the shot clock is off
  bb_hold: boolean;         // the holder holds the ball (false: dribbling)
  ot_base: number[];        // (2,) score when overtime began
  body: number[][];         // (P, DIM)
  p_tired: number[];        // (P,) tiredness 0..1
}

export interface Events {
  touch: boolean[];         // (P,) any contact: kick, tackle, catch, release, volleyball contact, block
  tackle: boolean[];        // (P,) tackle started
  block: boolean[];         // (P,)
  catch: boolean[];         // (P,)
  serve: boolean;           // kick-off taken or serve struck
  launch_speed: number;
  bounce: boolean;          // floor contact that bounced (not rolling)
  wall: boolean;
  post: boolean;
  net: boolean;             // ball hit the net (volleyball)
  goal: boolean;
  point_end: boolean;
  shot: boolean[];          // (P,) basketball: released a shot
  steal: boolean[];         // (P,) basketball: took the ball off a dribbler / holder
}

/** what server/app.py's TeamSession reads of the state after each substep */
export interface Frame {
  ball_pos: number[];
  ball_vel: number[];
  p_pos: number[][];
  p_vel: number[][];
  p_z: number[];
  p_touch: number[];
  phase: number;
  holder: number;
}

export interface StepResult {
  st: State;
  ev: Events;
  frames?: Frame[];       // with collect_frames: one per substep
  evs?: Events[];         // ... and that substep's events
}

const clip = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
const rad = (d: number) => (d * Math.PI) / 180;
const zeros = (n: number) => new Array<number>(n).fill(0);
const falses = (n: number) => new Array<boolean>(n).fill(false);
const sign = (x: number) => (x > 0 ? 1 : x < 0 ? -1 : 0);

export function n_players(sp: TeamSport) {
  return 2 * sp.n;
}

export function keeper_mask(sp: TeamSport) {
  return Array.from({ length: 2 * sp.n }, (_, i) => sp.keeper && i % sp.n === 0);
}

/** Per-team mirror sign: every team attacks +x in its own frame (basketball: one basket). */
export function mirror(sp: TeamSport) {
  return sp.kind === 'basketball' ? [1, 1] : M;
}

/** Inside the 2-point line: the arc round the rim, and its straight parts near the end line. */
export function inside_arc(sp: TeamSport, x: number, y: number) {
  const dx0 = (sp.arc_r ** 2 - sp.arc_y ** 2) ** 0.5;      // where the arc meets the straight parts
  const d = Math.hypot(x - sp.basket_x, y);
  return Math.abs(y) < sp.arc_y && (x > sp.basket_x - dx0 || d < sp.arc_r);
}

/** Points the decided point/goal is worth (basketball: 2 from behind the arc). */
export function point_value(_sp: TeamSport, st: State) {
  return st.reason === R_TWO ? 2 : 1;
}

/** (P,) height relative to the reference body: every reach/contact height scales with it. */
export function scale(body: number[][]) {
  return body.map((b) => b[0] / H_REF);
}

/** (P,) extra reach radius from a longer arm span (0 for the default body). */
export function arm(body: number[][]) {
  return body.map((b) => ARM_FRAC * (b[1] - H_REF));
}

/** Give the players bodies ((2N, DIM), shorter rows padded with the default body's later traits),
 * at a restart: a ball waiting in a server's or handler's hands moves to where that body holds it. */
export function with_bodies(sp: TeamSport, st: State, bodies: number[][]): State {
  st.body = bodies.map((b) => [...b, ...DEFAULT.slice(b.length)]);
  if (sp.kind === 'volleyball') st.ball_pos = serve_spot(sp, st, st.server);
  if (sp.kind === 'basketball' && st.holder >= 0) {
    const h = st.holder;
    st.ball_pos = bb_hold_spot(st.p_pos[h], [sp.basket_x - st.p_pos[h][0], -st.p_pos[h][1]], st.p_z[h], st.body[h][0] / H_REF);
  }
  return update_pred(sp, st);
}

// ---------------------------------------------------------------------------
// ball

/** Launch velocity (world frame) and speed from a player's action, for a team with mirror sign m. */
export function launch(sp: TeamSport, a: number[], m: number, vmin: number, vmax: number, emin: number, emax: number,
  difficulty: number, rng: Rng, noise = true): [number[], number] {
  const f = (x: number) => (clip(x, -1, 1) + 1) * 0.5;
  const sf = f(a[4]);
  let speed = vmin + (vmax - vmin) * sf;
  let elev = rad(emin + (emax - emin) * f(a[5]));
  let az = Math.atan2(a[7], a[6]);
  if (noise) {
    const sig = rad(sp.sigma0 + sp.sigma1 * (difficulty + 0.5 * sf ** 2));
    elev += 0.6 * sig * rng.normal();
    az += sig * rng.normal();
    speed *= 1 + 0.03 * (1 + difficulty) * rng.normal();
  }
  const ce = Math.cos(elev);
  return [[speed * ce * Math.cos(az) * m, speed * ce * Math.sin(az) * m, speed * Math.sin(elev)], speed];
}

/** [vmin, vmax, elev_min, elev_max] for a field touch at this height. */
export function touch_range(sp: TeamSport, contact_z: number, airborne: boolean) {
  let hz = clip((contact_z - sp.touch_low_z) / (sp.touch_high_z - sp.touch_low_z), 0, 1);
  if (sp.kind === 'volleyball') hz *= airborne ? 1 : sp.standing_frac;     // a hard spike needs a jump
  const vmax = sp.touch_vmax_low + (sp.touch_vmax_high - sp.touch_vmax_low) * hz;
  return [sp.touch_vmin, vmax, sp.elev_min, sp.elev_max];
}

/** Impulsive bounce of a spinless ball on the floor with Coulomb friction (sim/env.py floor_bounce), in place. */
function floor_bounce(sp: TeamSport, v: number[] | Float64Array, o = 0) {
  const jn = (1 + sp.e_floor) * -v[o + 2];
  const vt = Math.sqrt(v[o] * v[o] + v[o + 1] * v[o + 1]) + 1e-9;
  const a = sp.alpha;
  const jf = Math.min(sp.mu_floor * jn, (vt * a) / (1 + a)) / vt;
  v[o] -= jf * v[o];
  v[o + 1] -= jf * v[o + 1];
  v[o + 2] += jn;
}

/** Floor contact: bounce, or roll (with rolling resistance) when the bounce would be tiny. In
 * place; returns [floor, bounced]. */
function floor_contact(sp: TeamSport, pos: number[], vel: number[], active: boolean): [boolean, boolean] {
  const floor = active && pos[2] <= sp.ball_r && vel[2] < 0;
  if (!floor) return [false, false];
  pos[2] = sp.ball_r;
  const roll = -vel[2] * sp.e_floor < ROLL_VZ;
  if (roll) {
    vel[2] = 0;
    if (sp.roll_k > 0) {
      const vh = Math.hypot(vel[0], vel[1]);
      const k = Math.max(vh - sp.roll_k * G * DT, 0) / (vh + 1e-9);
      vel[0] *= k;
      vel[1] *= k;
    }
  } else floor_bounce(sp, vel);
  return [true, !roll];
}

/** Bounce off the goal posts and crossbars (capsules around their axes), in place. */
function posts(sp: TeamSport, pos: number[], vel: number[]) {
  let hit = false;
  const yw = sp.goal_w / 2 + sp.post_r, h = sp.goal_h + sp.post_r, rr = sp.ball_r + sp.post_r;
  for (const gx of [-sp.half, sp.half]) {
    for (const [a, b] of [[[gx, -yw, 0], [gx, -yw, h]], [[gx, yw, 0], [gx, yw, h]], [[gx, -yw, h], [gx, yw, h]]]) {
      const ab0 = b[0] - a[0], ab1 = b[1] - a[1], ab2 = b[2] - a[2];
      const s = clip(((pos[0] - a[0]) * ab0 + (pos[1] - a[1]) * ab1 + (pos[2] - a[2]) * ab2) / (ab0 * ab0 + ab1 * ab1 + ab2 * ab2), 0, 1);
      const q0 = a[0] + s * ab0, q1 = a[1] + s * ab1, q2 = a[2] + s * ab2;
      const d0 = pos[0] - q0, d1 = pos[1] - q1, d2 = pos[2] - q2;
      const dist = Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2);
      const n0 = d0 / (dist + 1e-9), n1 = d1 / (dist + 1e-9), n2 = d2 / (dist + 1e-9);
      const vn = vel[0] * n0 + vel[1] * n1 + vel[2] * n2;
      if (dist < rr && vn < 0) {
        const k = (1 + sp.e_post) * vn;
        vel[0] -= k * n0;
        vel[1] -= k * n1;
        vel[2] -= k * n2;
        pos[0] = q0 + n0 * rr;
        pos[1] = q1 + n1 * rr;
        pos[2] = q2 + n2 * rr;
        hit = true;
      }
    }
  }
  return hit;
}

const NET_SLOP = 5e-7;

/** Boards along both sidelines and the goal lines (except the goal mouths); the goal net absorbs
 * a ball that went in. In place; returns whether the ball hit a board. */
function walls(sp: TeamSport, prev: number[], pos: number[], vel: number[], active: boolean) {
  const r = sp.ball_r;
  const side = active && Math.abs(pos[1]) > sp.hw - r && pos[1] * vel[1] > 0;
  if (side) {
    vel[0] *= sp.wall_t;
    vel[1] *= -sp.e_wall;
  }
  pos[1] = clip(pos[1], -(sp.hw - r), sp.hw - r);
  const mouth = Math.abs(pos[1]) < sp.goal_w / 2 && pos[2] < sp.goal_h;
  const end = active && Math.abs(pos[0]) > sp.half - r && pos[0] * vel[0] > 0 && !mouth && Math.abs(prev[0]) <= sp.half;
  if (end) {
    vel[0] *= -sp.e_wall;
    vel[1] *= sp.wall_t;
    pos[0] = sign(pos[0]) * (sp.half - r);
  }
  // inside the goal: the net stops the ball
  if (Math.abs(pos[0]) > sp.half) {
    const l0 = sp.half + sp.goal_d - r, l1 = sp.goal_w / 2 - r, l2 = sp.goal_h - r;
    const c0 = clip(pos[0], -l0, l0), c1 = clip(pos[1], -l1, l1), c2 = clip(pos[2], 0, l2);
    // a ball resting against the net creeps outward by far less than this; in the float32 original
    // that creep doesn't move it at all, so it isn't caught again and drops (here it would hang)
    if (Math.abs(c0 - pos[0]) + Math.abs(c1 - pos[1]) + Math.abs(c2 - pos[2]) > NET_SLOP) {
      vel[0] *= 0.1;
      vel[1] *= 0.1;
      vel[2] *= 0.1;
    }
    pos[0] = c0;
    pos[1] = c1;
    pos[2] = c2;
  }
  return side || end;
}

/** One step of the coarse forward sim of the free ball (drag, floor bounces, rolling, side boards;
 * no players, net or goals) on s = [px, py, pz, vx, vy, vz], in place. */
export function fly_step(sp: TeamSport, s: Float64Array, dt: number) {
  let v0 = s[3], v1 = s[4], v2 = s[5];
  const den = 1 + sp.drag_k * Math.sqrt(v0 * v0 + v1 * v1 + v2 * v2) * dt;   // implicit drag
  v0 /= den;
  v1 /= den;
  v2 = (v2 - G * dt) / den;
  s[0] += v0 * dt;
  s[1] += v1 * dt;
  s[2] += v2 * dt;
  s[3] = v0;
  s[4] = v1;
  s[5] = v2;
  if (s[2] <= sp.ball_r && v2 < 0) {
    if (-v2 * sp.e_floor < ROLL_VZ) {
      s[5] = 0;
      const vh = Math.sqrt(v0 * v0 + v1 * v1);
      const k = Math.max(vh - sp.roll_k * G * dt, 0) / (vh + 1e-9);
      s[3] *= k;
      s[4] *= k;
    } else floor_bounce(sp, s, 3);
  }
  if (s[2] < sp.ball_r) s[2] = sp.ball_r;
  if (sp.kind === 'soccer') {
    for (let ax = 0; ax < 2; ax++) {
      const lim = (ax === 0 ? sp.half : sp.hw) - sp.ball_r;
      if (Math.abs(s[ax]) > lim && s[ax] * s[ax + 3] > 0) s[ax + 3] *= -sp.e_wall;
      s[ax] = clip(s[ax], -lim, lim);
    }
  }
}

/** Positions of the free ball at dt, 2 dt, ... (steps of them), written into out (steps * 3). */
export function fly(sp: TeamSport, pos: ArrayLike<number>, vel: ArrayLike<number>, steps: number, dt: number,
  out: Float64Array = new Float64Array(steps * 3)) {
  const s = FLY;
  s[0] = pos[0]; s[1] = pos[1]; s[2] = pos[2]; s[3] = vel[0]; s[4] = vel[1]; s[5] = vel[2];
  for (let k = 0; k < steps; k++) {
    fly_step(sp, s, dt);
    out[3 * k] = s[0];
    out[3 * k + 1] = s[1];
    out[3 * k + 2] = s[2];
  }
  return out;
}
const FLY = new Float64Array(6);

export function update_pred(sp: TeamSport, st: State): State {
  if (st.phase === SET || st.holder >= 0) {
    st.pred = [st.ball_pos[0], st.ball_pos[1], 0];
    return st;
  }
  const s = FLY;
  s.set(st.ball_pos);
  s.set(st.ball_vel, 3);
  if (sp.kind === 'soccer') {
    // where the ball is in 1 s
    const k = Math.round(1.0 / PRED_DT) - 1;
    for (let i = 0; i <= k; i++) fly_step(sp, s, PRED_DT);
    st.pred = [s[0], s[1], 1.0];
    return st;
  }
  for (let k = 0; k < PRED_STEPS; k++) {
    fly_step(sp, s, PRED_DT);
    if (s[2] <= sp.ball_r + 1e-3) {
      st.pred = [s[0], s[1], (k + 1) * PRED_DT];
      return st;
    }
  }
  st.pred = [s[0], s[1], PRED_STEPS * PRED_DT];
  return st;
}

// ---------------------------------------------------------------------------
// kick-off / serve placement

/** Basketball restart: a check ball behind the top of the arc, or (after a made basket,
 * `inbound`) the ball under the basket, for `team`; the players take turns to start it.
 * Defenders stand between their player and the basket (sagging off after a make). */
function bb_place(sp: TeamSport, st: State, team: number, inbound: boolean): State {
  const N = sp.n, P = 2 * N;
  const bx = sp.basket_x;
  const off0 = inbound ? [[bx + 0.9, 0.0], [-1.2, 5.1], [-1.2, -5.1]] : [[CHECK_X, 0.0], [-1.2, 5.1], [2.6, -6.9]];
  const dfn0 = inbound ? [[2.0, 0.0], [0.0, 3.8], [0.0, -3.8]] : off0.map(([x, y]) => {
    const d = Math.hypot(bx - x, -y);
    return [x + (1.3 * (bx - x)) / d, y + (1.3 * -y) / d];
  });
  const j = st.point_idx % N;
  // player j takes the restart
  const off = Array.from({ length: N }, (_, i) => off0[(((i - j) % N) + N) % N].slice());
  const dfn = Array.from({ length: N }, (_, i) => dfn0[(((i - j) % N) + N) % N].slice());
  const pos = team === 0 ? [...off, ...dfn] : [...dfn, ...off];
  const h = team * N + j;
  Object.assign(st, {
    p_pos: pos, p_vel: pos.map(() => [0, 0]), p_z: zeros(P), p_vz: zeros(P), p_recover: zeros(P), holder: h,
    hold_t: 0, last_touch: h, phase: SET, phase_t: 0, t: 0, kick_team: team, server: h, winner: -1,
    reason: R_NONE, shot_clock: sp.shot_clock, poss: team, clear: inbound, shot_live: false, shot_val: 0,
    rim_hit: false, bb_hold: true, ball_vel: [0, 0, 0],
  });
  st.ball_pos = bb_hold_spot(pos[h], [bx - pos[h][0], -pos[h][1]], 0, st.body[h][0] / H_REF);
  return st;
}

/** Where a held ball sits: in front of the chest, or overhead in a jump (z > 0); s: height scale. */
function bb_hold_spot(pos: number[], fwd: number[], z: number, s = 1.0) {
  const n = Math.hypot(fwd[0], fwd[1]) + 1e-9;
  return [pos[0] + (0.3 * fwd[0]) / n, pos[1] + (0.3 * fwd[1]) / n, 1.2 * s + z + 0.9 * s * clip(z / 0.15, 0, 1)];
}

/** Volleyball: the ball in server srv's hand, in front of the hitting shoulder, ready to toss. */
function serve_spot(sp: TeamSport, st: State, srv: number) {
  const mt = M[Math.floor(srv / sp.n)];
  const ys = srv % sp.n === 0 ? 1.5 : -1.5;
  return [(-(sp.half + sp.serve_back) + 0.35) * mt, ys * mt - TOSS_SIDE * st.body[srv][2] * mt,
    sp.serve_z * (st.body[srv][0] / H_REF) - TOSS_BELOW];
}

/** Set up a kick-off by `team` (soccer) or a serve by `team`'s player `server`. */
export function place(sp: TeamSport, st: State, team: number, server = 0): State {
  const N = sp.n, P = 2 * N;
  if (sp.kind === 'basketball') return bb_place(sp, st, team, false);
  let own0: number[][], own1: number[][], ball: number[], srv: number;
  if (sp.kind === 'soccer') {
    own0 = (team === 0 ? sp.kick_form : sp.def_form).map((p) => p.slice());
    own1 = (team === 1 ? sp.kick_form : sp.def_form).map((p) => p.slice());
    ball = [0, 0, sp.ball_r];
    srv = team * N;
  } else {
    const ys = server === 0 ? 1.5 : -1.5;
    const serving = Array.from({ length: N }, (_, j) => (j === server ? [-(sp.half + sp.serve_back), ys] : [-1.0, -0.7 * ys]));
    const recv = Array.from({ length: N }, (_, k) => [-5.5, 2.0 - (4.0 * k) / Math.max(N - 1, 1)]);
    own0 = team === 0 ? serving : recv;
    own1 = team === 1 ? serving.map((p) => p.slice()) : recv.map((p) => p.slice());
    srv = team * N + server;
    ball = serve_spot(sp, st, srv);
  }
  Object.assign(st, {
    ball_pos: ball, ball_vel: [0, 0, 0], p_pos: [...own0, ...own1.map(([x, y]) => [-x, -y])],
    p_vel: Array.from({ length: P }, () => [0, 0]), p_z: zeros(P), p_vz: zeros(P), p_recover: zeros(P), holder: -1,
    hold_t: 0, last_touch: -1, touches: 0, block_last: false, is_serve: false, phase: SET, phase_t: 0, t: 0,
    kick_team: team, server: srv, winner: -1, reason: R_NONE,
  });
  return st;
}

export function init_state(sp: TeamSport, _rng: Rng, kick_team = 0): State {
  const P = 2 * sp.n;
  const srv_last = [-1, -1];
  srv_last[kick_team] = 0;
  const st: State = {
    ball_pos: [0, 0, 0], ball_vel: [0, 0, 0], p_pos: Array.from({ length: P }, () => [0, 0]),
    p_vel: Array.from({ length: P }, () => [0, 0]), p_z: zeros(P), p_vz: zeros(P), p_touch: new Array(P).fill(9.0),
    p_recover: zeros(P), holder: -1, hold_t: 0, last_touch: -1, touches: 0, block_last: false, is_serve: false,
    phase: SET, phase_t: 0, t: 0, clock: 0, half: 0, kick_team, first_kick: kick_team, server: 0, srv_last,
    goals: [0, 0], winner: -1, reason: R_NONE, point_idx: 0, pred: [0, 0, 0], shot_clock: sp.shot_clock, poss: -1,
    clear: false, shot_live: false, shot_val: 0, rim_hit: false, bb_hold: false, ot_base: [0, 0],
    body: Array.from({ length: P }, () => DEFAULT.slice()), p_tired: zeros(P),
  };
  return update_pred(sp, place(sp, st, kick_team, 0));
}

/** Kick-off by `team`, or a serve by `team`'s next server in its rotation (a new set);
 * basketball: a check ball for `team`. */
export function start_point(sp: TeamSport, st: State, team: number): State {
  const nxt = (st.srv_last[team] + 1) % sp.n;
  if (sp.kind === 'volleyball') {
    st.srv_last = st.srv_last.slice();
    st.srv_last[team] = nxt;
  }
  return update_pred(sp, place(sp, st, team, nxt));
}

/** After a point/goal/half: the next kick-off or serve.
 *
 * Soccer: the team that conceded kicks off; the other team kicks off the second half; after full
 * time a new match starts. Volleyball: the rally winner serves; when a team wins the serve back,
 * its other player serves (rotation). Basketball: after a made basket the other team gets the ball
 * under the basket, after a dead ball (violation, out) the team the point decided gets a check ball
 * (st.kick_team); a game ends at 21, or after 10 minutes unless tied: then overtime until a team
 * has scored 2 more points (FIBA 3x3 art. 6). */
export function next_point(sp: TeamSport, st: State): State {
  const i = st.point_idx + 1;
  if (sp.kind === 'basketball') {
    const made = st.reason === R_ONE || st.reason === R_TWO;
    const full = st.reason === R_FULL;
    const tied = st.goals[0] === st.goals[1];
    const ot_done = st.half === 1 && made && Math.max(st.goals[0] - st.ot_base[0], st.goals[1] - st.ot_base[1]) >= 2;
    const over = Math.max(st.goals[0], st.goals[1]) >= sp.game_to || (full && !tied) || ot_done;
    const to_ot = full && tied;
    const first = over ? 1 - st.first_kick : st.first_kick;
    const team = over ? first : to_ot ? 1 - st.first_kick : st.kick_team;
    if (to_ot) st.ot_base = st.goals.slice();
    st.point_idx = i;
    st.first_kick = first;
    if (over) {
      st.goals = [0, 0];
      st.clock = 0;
      st.half = 0;
    } else if (to_ot) st.half = 1;
    return update_pred(sp, bb_place(sp, st, team, made && !over));
  }
  if (sp.kind === 'soccer') {
    const full = st.reason === R_FULL;
    const half_t = st.reason === R_HALF;
    const first = full ? 1 - st.first_kick : st.first_kick;
    const k = full ? first : half_t ? 1 - st.first_kick : st.reason === R_GOAL ? 1 - st.winner : st.kick_team;
    st.point_idx = i;
    st.first_kick = first;
    if (full) {
      st.half = 0;
      st.clock = 0;
      st.goals = [0, 0];
    } else if (half_t) st.half = 1;
    return update_pred(sp, place(sp, st, k, 0));
  }
  const side_out = st.winner === 1 - st.kick_team;
  const team = side_out ? st.winner : st.kick_team;
  const nxt = (st.srv_last[team] + 1) % sp.n;
  const s = side_out ? nxt : st.server % sp.n;
  st.point_idx = i;
  if (side_out) {
    st.srv_last = st.srv_last.slice();
    st.srv_last[team] = nxt;
  }
  return update_pred(sp, place(sp, st, team, s));
}

// ---------------------------------------------------------------------------
// one physics substep

type Decision = { winner: number; reason: number };

/** Decide the point (w, reason r) where cond holds, unless it is already decided. */
function first(d: Decision, cond: boolean, w: number, r: number) {
  if (cond && d.winner < 0) {
    d.winner = w;
    d.reason = r;
  }
}

/** Top speeds after tiring, and the tiredness after this substep (from the current speed). */
function tire(sp: TeamSport, st: State, vcap: number[]): [number[], number[]] {
  const tired = st.p_vel.map((v, i) => {
    const u = Math.hypot(v[0], v[1]) / sp.p_vmax;
    const rate = u > REST_U ? (u - REST_U) / (1 - REST_U) / TIRE_UP : -(REST_U - u) / REST_U / TIRE_DOWN;
    return clip(st.p_tired[i] + rate * DT, 0, 1);
  });
  return [vcap.map((c, i) => c * st.body[i][6] * (1 - st.body[i][5] * st.p_tired[i])), tired];
}

/** Players run toward their desired velocity (no steering in the air) and push apart. */
function move(sp: TeamSport, st: State, act: number[][], vcap: number[], m: number[], grounded: boolean[], setp: boolean) {
  const P = 2 * sp.n;
  const p_vel: number[][] = [], p_pos: number[][] = [];
  for (let i = 0; i < P; i++) {
    const a = act[i], v = st.p_vel[i];
    const k = (vcap[i] * m[i]) / Math.max(Math.hypot(a[0], a[1]), 1);
    let dv0 = a[0] * k - v[0], dv1 = a[1] * k - v[1];
    const s = Math.min(1, (sp.p_amax * st.body[i][6] * DT) / (Math.hypot(dv0, dv1) + 1e-9));
    dv0 *= s;
    dv1 *= s;
    let v0 = grounded[i] ? v[0] + dv0 : v[0], v1 = grounded[i] ? v[1] + dv1 : v[1];   // no steering in the air
    if (setp) v0 = v1 = 0;
    p_vel.push([v0, v1]);
    p_pos.push([st.p_pos[i][0] + v0 * DT, st.p_pos[i][1] + v1 * DT]);
  }
  // player/player contact: push apart and cancel the closing speed
  const pos2 = p_pos.map((p) => p.slice()), vel2 = p_vel.map((v) => v.slice());
  for (let i = 0; i < P; i++) {
    for (let j = 0; j < P; j++) {
      if (i === j) continue;
      const d0 = p_pos[i][0] - p_pos[j][0], d1 = p_pos[i][1] - p_pos[j][1];
      const dist = Math.hypot(d0, d1);
      const over = 2 * sp.p_r - dist;
      if (over <= 0) continue;
      const n0 = d0 / dist, n1 = d1 / dist;
      pos2[i][0] += 0.5 * over * n0;
      pos2[i][1] += 0.5 * over * n1;
      const closing = (p_vel[i][0] - p_vel[j][0]) * n0 + (p_vel[i][1] - p_vel[j][1]) * n1;
      if (closing < 0) {
        vel2[i][0] -= 0.5 * closing * n0;
        vel2[i][1] -= 0.5 * closing * n1;
      }
    }
  }
  return [pos2, vel2];
}

/** Ball/body contact: the ball rebounds off players (and is pushed along by a runner); not off
 * the player who just let go of it. In place. */
function bodies(sp: TeamSport, p_n: number[], v_n: number[], p_pos: number[][], p_vel: number[][], p_z: number[],
  hs: number[], p_touch: number[], flying: boolean) {
  if (!flying) return;
  const rr = sp.p_r + sp.ball_r;
  for (let j = 0; j < p_pos.length; j++) {
    const d0 = p_n[0] - p_pos[j][0], d1 = p_n[1] - p_pos[j][1];
    const hj = Math.hypot(d0, d1);
    const n0 = d0 / (hj + 1e-9), n1 = d1 / (hj + 1e-9);
    const vn = (v_n[0] - p_vel[j][0]) * n0 + (v_n[1] - p_vel[j][1]) * n1;
    if (hj < rr && p_n[2] < sp.body_h * hs[j] + p_z[j] && vn < 0 && p_touch[j] > 0.15) {
      v_n[0] -= (1 + sp.e_body) * vn * n0;
      v_n[1] -= (1 + sp.e_body) * vn * n1;
      p_n[0] = p_pos[j][0] + n0 * rr;
      p_n[1] = p_pos[j][1] + n1 * rr;
    }
  }
}

function argmin_where(c: boolean[], d: number[]) {
  let b = 0, bv = Infinity;
  for (let i = 0; i < c.length; i++) {
    const v = c[i] ? d[i] : 1e9;
    if (v < bv) {
      bv = v;
      b = i;
    }
  }
  return b;
}

function ball_accel_step(sp: TeamSport, vel: number[]) {
  const k = sp.drag_k * Math.hypot(vel[0], vel[1], vel[2]);
  return [vel[0] - k * vel[0] * DT, vel[1] - k * vel[1] * DT, vel[2] + (-G - k * vel[2]) * DT];
}

export function substep(sp: TeamSport, st: State, act: number[][], rng: Rng): Events {
  if (sp.kind === 'basketball') return bb_substep(sp, st, act, rng);
  const soccer = sp.kind === 'soccer';
  const N = sp.n, P = 2 * N;
  const team = Array.from({ length: P }, (_, i) => Math.floor(i / N));
  const m = team.map((t) => M[t]);
  const keeper = keeper_mask(sp);
  const play = st.phase === PLAY;
  const setp = st.phase === SET;
  const held = st.holder >= 0;
  const hs = scale(st.body), ar = arm(st.body), hand = st.body.map((b) => b[2]);

  // --- players
  const p_touch = st.p_touch.map((x) => x + DT);
  let lunge0 = falses(P), p_recover = st.p_recover.slice(), lunging = falses(P);
  let vcap = new Array<number>(P).fill(sp.p_vmax);
  if (soccer) {
    lunge0 = act.map((a, i) => a[2] > 0.5 && play && st.p_recover[i] <= 0 && st.holder !== i);
    p_recover = st.p_recover.map((r, i) => (lunge0[i] ? sp.tackle_time : Math.max(r - DT, 0)));
    lunging = p_recover.map((r) => r > sp.tackle_time - TACKLE_LUNGE);
    vcap = p_recover.map((r) => sp.p_vmax * (r > 0 ? sp.tackle_speed : 1));
  }
  const [vcap2, p_tired] = tire(sp, st, vcap);
  const grounded = st.p_z.map((z) => z <= 0);
  const [p_pos, p_vel] = move(sp, st, act, vcap2, m, grounded, setp);

  for (let i = 0; i < P; i++) {
    let own: number, y: number;
    if (soccer) {
      const lx = sp.half - sp.p_r, ly = sp.hw - sp.p_r;
      own = clip(p_pos[i][0] * m[i], -lx, lx);
      y = clip(p_pos[i][1], -ly, ly);
      if (st.holder === i) {         // a keeper holding the ball stays in its area
        own = Math.min(own, -sp.half + sp.box_x);
        y = clip(y, -sp.box_y, sp.box_y);
      }
    } else {
      own = clip(p_pos[i][0] * m[i], -(sp.half + sp.x_back), -sp.p_x_min);
      y = clip(p_pos[i][1], -(sp.hw + sp.y_side), sp.hw + sp.y_side);
    }
    const x = own * m[i];
    if (x !== p_pos[i][0]) p_vel[i][0] = 0;
    if (y !== p_pos[i][1]) p_vel[i][1] = 0;
    p_pos[i] = [x, y];
  }

  const p_vz = st.p_vz.slice(), p_z = zeros(P);
  for (let i = 0; i < P; i++) {
    // the server may jump before a jump serve
    if (sp.jump_v > 0 && act[i][2] > 0.5 && grounded[i] && (!setp || i === st.server)) {
      p_vz[i] = sp.jump_v;
      p_vel[i][0] *= JUMP_CARRY;
      p_vel[i][1] *= JUMP_CARRY;
    }
    p_vz[i] -= G * DT;
    p_z[i] = st.p_z[i] + p_vz[i] * DT;
    if (p_z[i] <= 0) p_vz[i] = 0;
    p_z[i] = Math.max(p_z[i], 0);
  }

  // --- contacts
  const ball = st.ball_pos, bvel = st.ball_vel;
  const hd = p_pos.map((p) => Math.hypot(ball[0] - p[0], ball[1] - p[1]));
  const rel_speed = p_vel.map((v, i) => Math.hypot(bvel[0] - v[0], bvel[1] - v[1], bvel[2] - p_vz[i]));
  const trig = act.map((a) => a[3] > 0);
  const ready = p_touch.map((x) => x >= sp.touch_cool);
  let cand: boolean[], dist_c: number[], reach: number[], kick = falses(P), tackle = falses(P), catch_ = falses(P);
  let blk = falses(P);
  if (soccer) {
    const free = play && !held;
    const in_box = (x: number, y: number) => x <= -sp.half + sp.box_x && Math.abs(y) <= sp.box_y;
    const d_catch = p_pos.map((p, i) => Math.hypot(ball[0] - p[0], ball[1] - p[1], ball[2] - (hs[i] + p_z[i])));
    kick = hd.map((h, i) => free && ready[i] && trig[i] && p_recover[i] <= 0 && h < sp.reach_r + ar[i] && ball[2] < sp.reach_z * hs[i] + p_z[i]);
    tackle = hd.map((h, i) => free && ready[i] && lunging[i] && h < sp.tackle_r && ball[2] < 0.5);
    catch_ = p_pos.map((p, i) => free && ready[i] && trig[i] && keeper[i] && p_recover[i] <= 0
      && in_box(p[0] * m[i], p[1] * m[i]) && in_box(ball[0] * m[i], ball[1] * m[i])
      && d_catch[i] < sp.catch_r + ar[i] && ball[2] < 2.4 * hs[i]);
    // challenging a dribbler who has the ball under control only sometimes wins it
    const lt = Math.max(st.last_touch, 0);
    const failed = falses(P);
    for (let i = 0; i < P; i++) {
      const shielded = st.last_touch >= 0 && team[i] !== team[lt] && st.p_touch[lt] < SHIELD_T && hd[lt] < sp.reach_r + ar[lt] + 0.25;
      if ((kick[i] || tackle[i]) && !catch_[i] && shielded) {
        failed[i] = !(rng.uniform() < (tackle[i] && !kick[i] ? STEAL_TACKLE : STEAL_KICK));
        if (failed[i]) p_touch[i] = 0;
      }
    }
    cand = kick.map((k, i) => (k || tackle[i] || catch_[i]) && !failed[i]);
    dist_c = catch_.map((c, i) => (c ? d_catch[i] : hd[i]));
    reach = kick.map((k, i) => (tackle[i] && !k ? sp.tackle_r : catch_[i] ? sp.catch_r + ar[i] : sp.reach_r + ar[i]));
  } else {
    dist_c = p_pos.map((p, i) => Math.hypot(ball[0] - p[0], ball[1] - p[1], ball[2] - (sp.reach_z * hs[i] + p_z[i])));
    cand = dist_c.map((d, i) => play && ready[i] && trig[i] && d < sp.reach_r + ar[i] && ball[0] * m[i] <= sp.ball_r);
    reach = ar.map((a) => sp.reach_r + a);
    // block: airborne at the net with the hands where the opponents' ball is coming through
    const prev_team = st.last_touch >= 0 ? team[st.last_touch] : -1;
    blk = p_pos.map((p, i) => {
      const bx = ball[0] * m[i];
      return play && ready[i] && p_z[i] > 0.1 && p[0] * m[i] > -0.9 && bx > -0.35 && bx < 0.15
        && Math.abs(ball[1] - p[1]) < 0.55 + ar[i] && ball[2] > sp.net_h - 0.15
        && ball[2] < p_z[i] + sp.block_top * hs[i] && bvel[0] * m[i] < 0 && prev_team !== team[i];
    });
  }
  const any_t = cand.some((c) => c);
  const who = argmin_where(cand, dist_c);
  let t_vel = [0, 0, 0], t_speed = 0;
  if (any_t) {
    let [vmin, vmax, emin, emax] = touch_range(sp, ball[2], p_z[who] > 0.05);
    if (soccer && tackle[who] && !kick[who]) vmax = TACKLE_VMAX;
    // weak side: soccer, a low ball on the weak-foot side of the kick direction; volleyball, a
    // jumping (one-armed) hit with the ball on the far side from the hitting arm
    let weak: boolean, turn = 0;
    if (soccer) {
      const az = Math.atan2(act[who][7], act[who][6]);
      // a kick behind the way the player is running is harder and weaker (across the body is fine)
      const v = p_vel[who], run = Math.hypot(v[0], v[1]);
      const back = Math.max(-(m[who] * (v[0] * Math.cos(az) + v[1] * Math.sin(az))) / Math.max(run, 1e-6), 0);
      if (kick[who]) turn = clip(run / sp.p_vmax, 0, 1) * back;
      vmax *= 1.0 - TURN_SPEED * turn;
      const r0 = (ball[0] - p_pos[who][0]) * m[who], r1 = (ball[1] - p_pos[who][1]) * m[who];   // team frame
      const left = Math.cos(az) * r1 - Math.sin(az) * r0;      // > 0: the ball is left of the kick line
      weak = kick[who] && ball[2] < 1.0 && hand[who] * left > 0.1;
    } else {
      const strong = (ball[1] - p_pos[who][1]) * (-m[who] * hand[who]);
      weak = p_z[who] > 0.05 && strong < -0.1;
    }
    weak = weak && hand[who] !== 0;
    const diff = 0.5 * (dist_c[who] / reach[who]) ** 2 + clip(rel_speed[who] / 25.0, 0, 1) + (weak ? WEAK : 0) + TURN_DIFF * turn;
    [t_vel, t_speed] = launch(sp, act[who], m[who], vmin, vmax, emin, emax, diff, rng);
  }

  let holder = st.holder, hold_t = st.hold_t, last_touch = st.last_touch, touches = st.touches;
  let block_last = st.block_last, is_serve = st.is_serve, phase = st.phase, phase_t = st.phase_t;
  let ball_vel: number[], ball_pos: number[], toucher: number, contact: boolean, speed: number, do_serve: boolean;
  let double = false, four = false, block_hit = false, released = false;
  if (soccer) {
    const kp = Math.max(st.holder, 0);
    hold_t = held ? st.hold_t + DT : 0;
    const release = held && play && trig[kp] && st.hold_t >= HOLD_MIN;
    const drop = held && st.hold_t >= HOLD_MAX && !release;
    const caught = any_t && catch_[who];
    let r_speed = 0;
    if (release) {
      [ball_vel, r_speed] = launch(sp, act[kp], m[kp], 2.0, sp.throw_vmax, -10.0, 45.0, 0.2, rng);
    } else if (drop) ball_vel = [p_vel[kp][0], p_vel[kp][1], 0];
    else if (any_t && !caught) ball_vel = t_vel;
    else if (caught) ball_vel = [0, 0, 0];
    else ball_vel = bvel.slice();
    holder = caught ? who : release || drop ? -1 : st.holder;
    toucher = release ? kp : who;
    contact = any_t || release;
    speed = release ? r_speed : any_t && !caught ? t_speed : 0;
    const kickoff = setp && st.phase_t >= KICKOFF_DELAY;
    if (kickoff) {
      phase = PLAY;
      phase_t = 0;
    }
    do_serve = kickoff;
    ball_pos = ball.slice();
  } else {
    const s = st.server;
    const zc = sp.serve_z * hs[s] + p_z[s];                  // where the server's hand meets the ball
    released = setp && st.phase_t >= TOSS_T;
    const just = released && st.phase_t < TOSS_T + DT;
    const jump_toss = act[s][3] > 0;
    const bvel_t = just ? [(jump_toss ? JUMP_FWD : 0) * m[s], 0, jump_toss ? V_JUMP : V_FLOAT] : bvel.slice();
    do_serve = released && !just && bvel[2] <= 0 && ball[2] <= zc;
    block_hit = blk.some((b) => b);
    const blocker = blk.indexOf(true);
    const touched = any_t && !block_hit;
    toucher = do_serve ? s : block_hit ? blocker : who;
    contact = do_serve || block_hit || touched;
    if (do_serve) {
      const jumpf = clip(p_z[s] / 0.3, 0, 1);
      [ball_vel, speed] = launch(sp, act[s], m[s], sp.serve_vmin, sp.serve_vmax + (sp.serve_vmax_jump - sp.serve_vmax) * jumpf,
        sp.serve_elev_min, sp.serve_elev_max, 0.3 * jumpf, rng);
    } else if (block_hit) {
      const rb = -0.3 + 0.9 * rng.uniform();     // < 0: the ball deflects on through the block
      const u1 = rng.uniform();
      ball_vel = [-rb * bvel[0], 0.5 * bvel[1], rb > 0.25 ? 0.4 * bvel[2] : 1.0 + 4.0 * u1];
      speed = Math.hypot(ball_vel[0], ball_vel[1], ball_vel[2]);
    } else if (touched) {
      ball_vel = t_vel;
      speed = t_speed;
    } else {
      ball_vel = bvel_t;
      speed = 0;
    }
    const same = st.last_touch >= 0 && team[st.last_touch] === team[toucher];
    const count = same ? st.touches + 1 : 1;
    const rally_touch = block_hit || touched;
    double = rally_touch && st.last_touch === toucher && !st.block_last;
    four = rally_touch && count > 3;
    touches = do_serve ? 3 : rally_touch ? count : st.touches;     // the serve is the team's last hit
    if (contact) block_last = block_hit;
    is_serve = do_serve ? true : rally_touch ? false : st.is_serve;
    if (do_serve) {
      phase = PLAY;
      phase_t = 0;
    }
    // until the toss the ball is in the server's hand
    ball_pos = setp && !released ? [ball[0], ball[1], zc - TOSS_BELOW] : ball.slice();
  }
  if (contact) {
    last_touch = toucher;
    p_touch[toucher] = 0;
  }
  const touch_ev = falses(P);
  if (contact) touch_ev[toucher] = true;

  // --- ball flight (and the volleyball toss)
  const flying = (phase !== SET || (!soccer && released)) && holder < 0;
  let v_n = ball_vel, p_n = ball_pos;
  if (flying) {
    v_n = ball_accel_step(sp, ball_vel);
    p_n = [ball_pos[0] + v_n[0] * DT, ball_pos[1] + v_n[1] * DT, ball_pos[2] + v_n[2] * DT];
  } else {
    v_n = ball_vel.slice();
    p_n = ball_pos.slice();
  }
  const [floor, bounce] = floor_contact(sp, p_n, v_n, flying);
  let wall = false, post = false, net = false, goal = false;
  const dec: Decision = { winner: -1, reason: R_NONE };
  let t = st.t + DT;
  let clock = st.clock, goals = st.goals;

  if (soccer) {
    // body contact: not off the player who just kicked it, whose foot went through from behind the ball
    bodies(sp, p_n, v_n, p_pos, p_vel, p_z, hs, p_touch, flying);
    post = posts(sp, p_n, v_n) && flying;
    wall = walls(sp, ball_pos, p_n, v_n, flying);
    // a keeper's ball sits in front of the chest
    if (holder >= 0) {
      p_n = [p_pos[holder][0] + 0.45 * m[holder], p_pos[holder][1], 1.1];
      v_n = [p_vel[holder][0], p_vel[holder][1], 0];
    }
    const mouth = Math.abs(p_n[1]) < sp.goal_w / 2 && p_n[2] < sp.goal_h;
    goal = play && mouth && Math.abs(p_n[0]) > sp.half + sp.ball_r;
    const scorer = p_n[0] > 0 ? 0 : 1;
    first(dec, goal, scorer, R_GOAL);
    if (goal) {
      goals = goals.slice();
      goals[scorer] += 1;
    }
    if (play) clock += DT;
    const end = play && clock >= sp.half_len * (st.half + 1);
    first(dec, end, 2, st.half === 0 ? R_HALF : R_FULL);
  } else {
    // net: the ball must cross above the tape and inside the antennae (at the sidelines)
    const px = ball_pos[0];
    const crossing = flying && px * p_n[0] < 0;
    const fr = px / (px - p_n[0] + 1e-12);
    const yc = ball_pos[1] + fr * (p_n[1] - ball_pos[1]);
    const zc = ball_pos[2] + fr * (p_n[2] - ball_pos[2]);
    const span = Math.abs(yc) <= sp.hw + 0.25;     // the net is 8.5 m long
    const into = crossing && span && zc < sp.net_h - sp.ball_r;
    const tape = crossing && span && !into && zc <= sp.net_h + sp.ball_r;
    if (into) {
      p_n[0] = sign(px) * 0.08;
      v_n = [-0.15 * v_n[0], 0.5 * v_n[1], Math.min(v_n[2], 0)];
    }
    if (tape) v_n = [0.6 * v_n[0], v_n[1], 0.3 * Math.abs(v_n[2]) + 0.3];
    net = into || tape;
    const antenna = crossing && !into && Math.abs(yc) > sp.hw;
    const lt_team = last_touch >= 0 ? team[last_touch] : 0;
    const t_team = team[toucher];
    first(dec, double && play, 1 - t_team, R_DOUBLE);
    first(dec, four && play, 1 - t_team, R_FOUR);
    const nt = p_pos.findIndex((p, i) => play && p_z[i] > 0.05 && Math.abs(p[0]) < sp.net_touch_x && Math.abs(p[1]) <= sp.hw + 0.25);
    first(dec, nt >= 0, 1 - team[Math.max(nt, 0)], R_NET_TOUCH);
    first(dec, antenna && play, 1 - lt_team, R_ANTENNA);
    const side = p_n[0] > 0 ? 1 : 0;
    const inside = Math.abs(p_n[0]) <= sp.half && Math.abs(p_n[1]) <= sp.hw;
    const w_land = inside ? 1 - side : 1 - lt_team;
    const r_land = inside ? (lt_team === side ? R_DROPPED : R_WINNER) : R_OUT;
    first(dec, floor && play, w_land, r_land);
    first(dec, play && t > sp.point_time_max, 2, R_TIMEOUT);
  }

  const ended = dec.winner >= 0;
  if (ended) {
    phase = OVER;
    phase_t = 0;
  }
  phase_t += DT;
  if (do_serve) t = 0;

  Object.assign(st, {
    ball_pos: p_n, ball_vel: v_n, p_pos, p_vel, p_z, p_vz, p_touch, p_recover, p_tired, holder, hold_t, last_touch,
    touches, block_last, is_serve, phase, phase_t, t, clock, goals,
    winner: ended ? dec.winner : st.winner, reason: ended ? dec.reason : st.reason,
  });
  return {
    touch: touch_ev, tackle: lunge0, block: touch_ev.map((x) => x && block_hit), catch: touch_ev.map((x, i) => x && catch_[i]),
    serve: do_serve, launch_speed: speed, bounce, wall, post, net, goal, point_end: ended, shot: falses(P), steal: falses(P),
  };
}

// ---------------------------------------------------------------------------
// basketball

/** Bounce off the ring: a torus round the rim centre (tube radius rim_t). In place; returns the
 * contact and whether it was a knock (not the ball settling in the net). */
function rim(sp: TeamSport, pos: number[], vel: number[]): [boolean, boolean] {
  const h0 = pos[0] - sp.basket_x, h1 = pos[1];
  const hn = Math.hypot(h0, h1);
  const u0 = hn > 1e-6 ? h0 / (hn + 1e-12) : 1, u1 = hn > 1e-6 ? h1 / (hn + 1e-12) : 0;
  const R = sp.rim_r + sp.rim_t;
  const q0 = sp.basket_x + u0 * R, q1 = u1 * R, q2 = sp.rim_z;     // nearest point of the tube's axis
  const d0 = pos[0] - q0, d1 = pos[1] - q1, d2 = pos[2] - q2;
  const dist = Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  const n0 = d0 / (dist + 1e-9), n1 = d1 / (dist + 1e-9), n2 = d2 / (dist + 1e-9);
  const vn = vel[0] * n0 + vel[1] * n1 + vel[2] * n2;
  const rr = sp.ball_r + sp.rim_t;
  const hit = dist < rr && vn < 0;
  if (hit) {
    const k = 0.85 * vn + sp.e_rim * vn;      // 0.85 vt - e vn n, with vt = vel - vn n
    vel[0] = 0.85 * vel[0] - k * n0;
    vel[1] = 0.85 * vel[1] - k * n1;
    vel[2] = 0.85 * vel[2] - k * n2;
    pos[0] = q0 + n0 * rr;
    pos[1] = q1 + n1 * rr;
    pos[2] = q2 + n2 * rr;
  }
  return [hit, hit && vn < -0.3];
}

/** Bounce off the backboard: a 3 cm slab, edges included (in place, returns like rim). */
function board(sp: TeamSport, pos: number[], vel: number[]): [boolean, boolean] {
  const q0 = clip(pos[0], sp.board_x, sp.board_x + 0.03);
  const q1 = clip(pos[1], -sp.board_w / 2, sp.board_w / 2);
  const q2 = clip(pos[2], sp.board_z, sp.board_z + sp.board_h);
  const d0 = pos[0] - q0, d1 = pos[1] - q1, d2 = pos[2] - q2;
  const dist = Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  const n0 = d0 / (dist + 1e-9), n1 = d1 / (dist + 1e-9), n2 = d2 / (dist + 1e-9);
  const vn = vel[0] * n0 + vel[1] * n1 + vel[2] * n2;
  const hit = dist < sp.ball_r && dist > 1e-6 && vn < 0;
  if (hit) {
    const k = 0.9 * vn + sp.e_board * vn;
    vel[0] = 0.9 * vel[0] - k * n0;
    vel[1] = 0.9 * vel[1] - k * n1;
    vel[2] = 0.9 * vel[2] - k * n2;
    pos[0] = q0 + n0 * sp.ball_r;
    pos[1] = q1 + n1 * sp.ball_r;
    pos[2] = q2 + n2 * sp.ball_r;
  }
  return [hit, hit && vn < -0.3];
}

function unit2(x: number, y: number) {
  const n = Math.hypot(x, y) + 1e-9;
  return [x / n, y / n];
}

/** [aim sigma rad, relative speed sigma] of a shot from d metres. The execution error is set as a
 * miss at the rim (std, metres), split into aim (sideways) and speed (depth: the range goes with
 * speed squared). It grows with distance, defender pressure (0..1.5), running faster than a layup
 * or pull-up allows, and leaving the floor on the way up instead of near the top of the jump. */
export function shot_noise(sp: TeamSport, d: number, pressure: number, run: number, vz: number) {
  const allow = d < 1.8 ? 3.5 : 0.8;        // layups are taken on the move
  const sc = 1 + sp.shot_def * pressure + sp.shot_move * Math.max(run - allow, 0) + 0.15 * Math.abs(vz);
  const miss = (sp.shot_sig0 + sp.shot_sig1 * d) * sc;
  const r = Math.max(d, 1);
  return [miss / r, miss / (2 * r)];
}

/** How closely the nearest defender contests a shooter: 1 at arm's length in front (between the
 * shooter and the basket), fading by 1.6 m, more with a hand up (jumping). */
export function shot_pressure(sp: TeamSport, p_pos: number[][], p_z: number[], shooter: number, opp: boolean[]) {
  const me = p_pos[shooter];
  const [b0, b1] = unit2(sp.basket_x - me[0], -me[1]);
  let best = 0;
  for (let i = 0; i < p_pos.length; i++) {
    if (!opp[i]) continue;
    const t0 = p_pos[i][0] - me[0], t1 = p_pos[i][1] - me[1];
    const dd = Math.hypot(t0, t1);
    const [u0, u1] = unit2(t0, t1);
    const front = u0 * b0 + u1 * b1 > -0.2;
    const pr = front ? clip(1.6 - dd, 0, 1) * (p_z[i] > 0.1 ? 1.5 : 1) : 0;
    best = Math.max(best, pr);
  }
  return best;
}

function bb_substep(sp: TeamSport, st: State, act: number[][], rng: Rng): Events {
  const N = sp.n, P = 2 * N;
  const team = Array.from({ length: P }, (_, i) => Math.floor(i / N));
  const play = st.phase === PLAY;
  const setp = st.phase === SET;
  const bx = sp.basket_x;
  const hs = scale(st.body), ar = arm(st.body), hand = st.body.map((b) => b[2]);
  const f = (x: number) => (clip(x, -1, 1) + 1) * 0.5;

  // --- players
  const h = st.holder;
  const held = h >= 0;
  const hc = Math.max(h, 0);
  const p_touch = st.p_touch.map((x) => x + DT);
  const p_recover = st.p_recover.map((r) => Math.max(r - DT, 0));
  const vcap = Array.from({ length: P }, (_, i) => (i === h ? (st.bb_hold ? sp.hold_vmax : sp.dribble_vmax) : sp.p_vmax));
  const [vcap2, p_tired] = tire(sp, st, vcap);
  const grounded = st.p_z.map((z) => z <= 0);
  const [p_pos, p_vel] = move(sp, st, act, vcap2, new Array(P).fill(1), grounded, setp);
  const lx = sp.half - sp.p_r, ly = sp.hw - sp.p_r;
  for (let i = 0; i < P; i++) {
    const c0 = clip(p_pos[i][0], -lx, lx), c1 = clip(p_pos[i][1], -ly, ly);
    if (c0 !== p_pos[i][0]) p_vel[i][0] = 0;
    if (c1 !== p_pos[i][1]) p_vel[i][1] = 0;
    p_pos[i] = [c0, c1];
  }
  const take_off = act.map((a, i) => a[2] > 0.5 && grounded[i] && play);
  const p_vz = st.p_vz.slice(), p_z = zeros(P);
  for (let i = 0; i < P; i++) {
    if (take_off[i]) {
      p_vz[i] = sp.jump_v;
      p_vel[i][0] *= JUMP_CARRY;
      p_vel[i][1] *= JUMP_CARRY;
    }
    p_vz[i] -= G * DT;
    p_z[i] = st.p_z[i] + p_vz[i] * DT;
    if (p_z[i] <= 0) p_vz[i] = 0;
    p_z[i] = Math.max(p_z[i], 0);
  }

  // --- the ball handler: pick up / dribble, shoot or pass (from the hands only)
  const ball = st.ball_pos, bvel = st.ball_vel;
  const a = act[hc];
  const a3 = a[3];
  const in_hand = st.bb_hold || (ball[2] >= 0.6 && bvel[2] > 0);
  const ready = p_touch.map((x) => x >= sp.touch_cool);
  const rel = held && play && in_hand && a3 > 0 && ready[hc];
  const shoot = rel && a3 > 0.5;
  const start_drib = held && st.bb_hold && a3 >= -0.5 && a3 <= 0 && grounded[hc] && play;
  const pick = held && !st.bb_hold && in_hand && (a3 < -0.5 || !grounded[hc] || take_off[hc] || setp);
  let bb_hold = start_drib ? false : pick ? true : st.bb_hold;

  const opp_h = team.map((t) => t !== team[hc]);
  const contact = [p_pos[hc][0], p_pos[hc][1], p_z[hc] + (shoot ? sp.shot_z : 1.3) * hs[hc]];
  let r_vel = [0, 0, 0], r_speed = 0, val = 1;
  if (rel) {
    if (shoot) {
      // shot: speed and arc from the action, aimed at the rim, noise from the situation
      const d_rim = Math.hypot(bx - contact[0], -contact[1]);
      const press = shot_pressure(sp, p_pos, p_z, hc, opp_h);
      const [sig_az, sig_v] = shot_noise(sp, d_rim, press, Math.hypot(p_vel[hc][0], p_vel[hc][1]), p_vz[hc]);
      const s_speed = (sp.shot_vmin + (sp.shot_vmax - sp.shot_vmin) * f(a[4])) * (1 + sig_v * rng.normal());
      const s_el = rad(sp.shot_elev_min + (sp.shot_elev_max - sp.shot_elev_min) * f(a[5]));
      const s_az = Math.atan2(-contact[1], bx - contact[0]) + 0.1 * clip(a[6], -1, 1) + sig_az * rng.normal();
      r_vel = [s_speed * Math.cos(s_el) * Math.cos(s_az), s_speed * Math.cos(s_el) * Math.sin(s_az), s_speed * Math.sin(s_el)];
      r_speed = s_speed;
      val = inside_arc(sp, p_pos[hc][0], p_pos[hc][1]) ? 1 : 2;      // where the shooter stands at release
    } else {
      // a pass thrown across to the weak-hand side (from the handler's facing) is a little less accurate
      const press = shot_pressure(sp, p_pos, p_z, hc, opp_h);
      const fast = Math.hypot(p_vel[hc][0], p_vel[hc][1]) > 0.5;
      const face = fast ? unit2(p_vel[hc][0], p_vel[hc][1]) : unit2(bx - p_pos[hc][0], -p_pos[hc][1]);
      const az = Math.atan2(a[7], a[6]);
      const weak_pass = hand[hc] !== 0 && hand[hc] * (Math.cos(az) * face[1] - Math.sin(az) * face[0]) < -0.7;
      const [pv, ps] = launch(sp, a, 1.0, sp.touch_vmin, sp.touch_vmax_low, sp.elev_min, sp.elev_max,
        0.5 * press + (weak_pass ? WEAK : 0), rng);
      // a shooter allows for his own drift (it costs accuracy instead: shot_noise); a pass carries it
      r_vel = [pv[0] + p_vel[hc][0], pv[1] + p_vel[hc][1], pv[2] + p_vz[hc]];
      r_speed = ps;
    }
  }

  // --- defence: steal from the handler, block a rising shot
  const trig = act.map((x) => x[3] > 0);
  const d_ball = p_pos.map((p) => Math.hypot(ball[0] - p[0], ball[1] - p[1]));
  const try_steal = d_ball.map((d, i) => held && play && !rel && trig[i] && opp_h[i] && p_recover[i] <= 0
    && d < sp.steal_r + ar[i] && ball[2] < 1.7 * hs[i] + p_z[i]);
  const won = try_steal.map((t) => t && rng.uniform() < (st.bb_hold ? sp.steal_hold : sp.steal_dribble));
  const stole = won.some((w) => w);
  const stealer = argmin_where(won, d_ball);
  const free = !held && play;
  const d_hands = p_pos.map((p, i) => Math.hypot(ball[0] - p[0], ball[1] - p[1], ball[2] - (p_z[i] + sp.reach_z * hs[i])));
  const try_block = d_hands.map((d, i) => free && trig[i] && st.shot_live && team[i] !== st.poss && bvel[2] > 0
    && p_recover[i] <= 0 && d < sp.reach_r + ar[i]);
  const swat = try_block.map((t) => t && rng.uniform() < BLOCK_P);
  const blocked = swat.some((s) => s);
  const blocker = argmin_where(swat, d_hands);
  for (let i = 0; i < P; i++) if (try_steal[i] || try_block[i]) p_recover[i] = sp.attempt_cool;
  let b_vel = [0, 0, 0];
  if (blocked) {
    const [o0, o1] = unit2(ball[0] - bx + 1e-3, ball[1] + 1e-3);
    const u0 = rng.uniform(), u1 = rng.uniform(), u2 = rng.uniform();
    b_vel = [o0 * (2 + 3 * u0) - o1 * 3 * (u1 - 0.5), o1 * (2 + 3 * u0) + o0 * 3 * (u1 - 0.5), -2 + 4 * u2];
  }

  // --- catching a free ball (a pass, rebound or loose ball) in the hands' reach; a shot only
  // after it has touched something or comes down below the rim (no goaltending)
  const catchable = free && (!st.shot_live || (bvel[2] < 0 && ball[2] < sp.rim_z - 0.25));
  const can = d_ball.map((d, i) => catchable && ready[i] && d < sp.catch_r + ar[i] && ball[2] > 0.15
    && ball[2] < p_z[i] + sp.catch_top * hs[i]
    && Math.hypot(bvel[0] - p_vel[i][0], bvel[1] - p_vel[i][1], bvel[2] - p_vz[i]) < 15.0);
  const caught = can.some((c) => c) && !blocked;
  const catcher = argmin_where(can, d_ball);

  const gain = stole || caught;
  const g = stole ? stealer : catcher;
  const change = gain && team[g] !== st.poss;
  const toucher = rel ? hc : stole ? stealer : blocked ? blocker : catcher;
  const touched = rel || stole || blocked || caught;
  const poss = gain ? team[g] : st.poss;
  let clear = change ? true : st.clear;      // defensive rebound, steal, interception, recovered block
  let shot_clock = change || (gain && st.rim_hit) ? sp.shot_clock : st.shot_clock;
  let rim_hit = gain || rel ? false : st.rim_hit;
  let shot_live = rel ? shoot : gain || blocked ? false : st.shot_live;
  const shot_val = shoot ? val : gain ? 0 : st.shot_val;
  const holder = rel ? -1 : gain ? g : h;
  if (gain) bb_hold = true;
  const last_touch = touched ? toucher : st.last_touch;
  if (touched) p_touch[toucher] = 0;
  const speed = rel ? r_speed : blocked ? Math.hypot(b_vel[0], b_vel[1], b_vel[2]) : 0;

  const kickoff = setp && st.phase_t >= KICKOFF_DELAY;
  let phase = kickoff ? PLAY : st.phase;
  let phase_t = kickoff ? 0 : st.phase_t;

  // --- the ball: held at the chest, dribbled (real vertical flight and floor bounce, kept under
  // the hand horizontally), or free
  const flying = holder < 0;
  let d_bounce = false;
  let ctrl_pos: number[] = [], ctrl_vel: number[] = [];
  if (!flying) {
    const hn = holder;
    const fast = Math.hypot(p_vel[hn][0], p_vel[hn][1]) > 0.5;
    const [fu0, fu1] = fast ? unit2(p_vel[hn][0], p_vel[hn][1]) : unit2(bx - p_pos[hn][0], -p_pos[hn][1]);
    const dribbling = !bb_hold;
    if (dribbling) {
      const side = hand[hn] < 0 ? -1 : 1;           // the dribbling hand
      let dz = ball[2], dvz = bvel[2];
      if (start_drib) {
        dz = sp.hand_z;
        dvz = -sp.push_v;
      }
      dvz -= G * DT;
      dz += dvz * DT;
      d_bounce = dz <= sp.ball_r && dvz < 0;
      if (d_bounce) dvz = -sp.e_floor * dvz;
      dz = Math.max(dz, sp.ball_r);
      if (dz >= sp.hand_z && dvz > 0 && !pick) {
        dz = sp.hand_z;
        dvz = -sp.push_v;
      }
      ctrl_pos = [p_pos[hn][0] + 0.25 * fu0 + 0.3 * side * fu1, p_pos[hn][1] + 0.25 * fu1 - 0.3 * side * fu0, dz];
      ctrl_vel = [p_vel[hn][0], p_vel[hn][1], dvz];
    } else {
      ctrl_pos = bb_hold_spot(p_pos[hn], [fu0, fu1], p_z[hn], hs[hn]);
      ctrl_vel = [p_vel[hn][0], p_vel[hn][1], p_vz[hn]];
    }
  }

  let p_n: number[], v_n: number[];
  let floor = false, bounce = false, rim_c = false, rim_knock = false, board_c = false, board_knock = false, made = false;
  if (flying) {
    const ball0 = rel ? contact : ball;
    const vel0 = rel ? r_vel : blocked ? b_vel : bvel;
    v_n = ball_accel_step(sp, vel0);
    p_n = [ball0[0] + v_n[0] * DT, ball0[1] + v_n[1] * DT, ball0[2] + v_n[2] * DT];
    [floor, bounce] = floor_contact(sp, p_n, v_n, true);
    bodies(sp, p_n, v_n, p_pos, p_vel, p_z, hs, p_touch, true);    // not the player who just let go of it
    [rim_c, rim_knock] = rim(sp, p_n, v_n);
    [board_c, board_knock] = board(sp, p_n, v_n);
    // the net slows a ball that dropped through the ring
    const radial = Math.hypot(p_n[0] - bx, p_n[1]);
    if (radial < sp.rim_r && p_n[2] < sp.rim_z && p_n[2] > sp.rim_z - 0.45) {
      v_n = [v_n[0] * (1 - 20 * DT), v_n[1] * (1 - 20 * DT), v_n[2] * (1 - 4 * DT)];
    }
    made = play && ball0[2] > sp.rim_z && p_n[2] <= sp.rim_z && radial < sp.rim_r;
    if (rim_c || board_c || floor) shot_live = false;
    if (rim_c) shot_clock = sp.shot_clock;
    rim_hit = rim_hit || rim_c;
  } else {
    p_n = ctrl_pos;
    v_n = ctrl_vel;
  }

  // --- clearing: the team in control has the ball behind the arc
  if (holder >= 0 && team[holder] === poss && !inside_arc(sp, p_pos[holder][0], p_pos[holder][1])) clear = false;

  // --- decisions
  const dec: Decision = { winner: -1, reason: R_NONE };
  let nxt = 1 - Math.max(poss, 0);
  const counted = made && !clear;
  const pv = shot_val > 0 ? shot_val : 1;
  first(dec, counted, poss, pv === 2 ? R_TWO : R_ONE);
  first(dec, made && clear, 2, R_NOT_CLEARED);
  let goals = st.goals;
  if (counted) {
    goals = goals.slice();
    goals[Math.max(poss, 0)] += pv;
  }
  const outside = Math.abs(p_n[0]) >= sp.half || Math.abs(p_n[1]) >= sp.hw;
  const out = play && floor && flying && outside;
  const lt_team = team[Math.max(last_touch, 0)];
  if (dec.winner < 0 && out) nxt = 1 - lt_team;
  first(dec, out, 2, R_OUT);
  if (play && poss >= 0 && !rim_hit) shot_clock -= DT;
  const violation = play && shot_clock <= 0 && !shot_live && poss >= 0;
  first(dec, violation, 2, R_SHOT_CLOCK);
  const clock = st.clock + (play ? DT : 0);
  first(dec, play && st.half === 0 && clock >= sp.game_len, 2, R_FULL);

  const ended = dec.winner >= 0;
  if (ended) {
    phase = OVER;
    phase_t = 0;
  }
  phase_t += DT;
  const t = kickoff ? 0 : st.t + DT;
  Object.assign(st, {
    ball_pos: p_n, ball_vel: v_n, p_pos, p_vel, p_z, p_vz, p_touch, p_recover, p_tired, holder, last_touch, phase,
    phase_t, t, clock, goals, winner: ended ? dec.winner : st.winner, reason: ended ? dec.reason : st.reason,
    kick_team: ended ? nxt : st.kick_team, shot_clock: Math.max(shot_clock, 0), poss, clear, shot_live, shot_val,
    rim_hit, bb_hold,
  });
  const who = (i: number) => i === toucher;
  return {
    touch: team.map((_, i) => touched && who(i)), tackle: falses(P), block: team.map((_, i) => blocked && who(i)),
    catch: team.map((_, i) => (caught || stole) && who(i)), serve: kickoff, launch_speed: speed,
    bounce: bounce || d_bounce, wall: board_c && board_knock, post: rim_c && rim_knock, net: made, goal: counted,
    point_end: ended, shot: team.map((_, i) => shoot && who(i)), steal: team.map((_, i) => stole && who(i)),
  };
}

// ---------------------------------------------------------------------------
// decision step

/** Advance one decision step (SUBSTEPS physics steps); act is (2N, ACT_DIM). Mutates st.
 * Returns the state, the events any-ed (launch_speed: max-ed) over the substeps and, with
 * collect_frames, each substep's frame and events. */
export function step(sp: TeamSport, st: State, act: number[][], rng: Rng, collect_frames: true): Required<StepResult>;
export function step(sp: TeamSport, st: State, act: number[][], rng: Rng, collect_frames?: boolean): StepResult;
export function step(sp: TeamSport, st: State, act: number[][], rng: Rng, collect_frames = false): StepResult {
  const a = act.map((r) => r.map((x) => clip(x, -1, 1)));
  const P = 2 * sp.n;
  const ev: Events = {
    touch: falses(P), tackle: falses(P), block: falses(P), catch: falses(P), serve: false, launch_speed: 0,
    bounce: false, wall: false, post: false, net: false, goal: false, point_end: false, shot: falses(P), steal: falses(P),
  };
  const frames: Frame[] = [], evs: Events[] = [];
  for (let k = 0; k < SUBSTEPS; k++) {
    const e = substep(sp, st, a, rng);
    for (let i = 0; i < P; i++) {
      ev.touch[i] ||= e.touch[i];
      ev.tackle[i] ||= e.tackle[i];
      ev.block[i] ||= e.block[i];
      ev.catch[i] ||= e.catch[i];
      ev.shot[i] ||= e.shot[i];
      ev.steal[i] ||= e.steal[i];
    }
    ev.serve ||= e.serve;
    ev.launch_speed = Math.max(ev.launch_speed, e.launch_speed);
    ev.bounce ||= e.bounce;
    ev.wall ||= e.wall;
    ev.post ||= e.post;
    ev.net ||= e.net;
    ev.goal ||= e.goal;
    ev.point_end ||= e.point_end;
    if (collect_frames) {
      // substep() replaces these arrays every substep, so keeping the references is safe
      frames.push({ ball_pos: st.ball_pos, ball_vel: st.ball_vel, p_pos: st.p_pos, p_vel: st.p_vel, p_z: st.p_z,
        p_touch: st.p_touch, phase: st.phase, holder: st.holder });
      evs.push(e);
    }
  }
  update_pred(sp, st);
  return collect_frames ? { st, ev, frames, evs } : { st, ev };
}
