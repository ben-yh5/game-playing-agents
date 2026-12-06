// Hand-written team strategies for soccer, beach volleyball and 3x3 basketball; port of
// sim/team_scripted.py.
//
// Everything is worked out in the team's own frame (attacking +x), once per decision for the whole
// team, so roles are consistent: soccer picks who presses the ball, who supports or marks and what
// the keeper does; volleyball picks who receives, sets, attacks and blocks. Every player plays to
// its own body: its reach (height, arm span) and its strong side; the tallest player blocks
// (volleyball) and crashes the boards (basketball).
//
// A style (STYLES, one array in [0, 1] per team) changes how a team plays: 0.5 is about the
// default bot, 0 and 1 are the human extremes of each dimension, and each costs something at both
// ends. Styled teams also move more like people: off the ball they stand still within DEADBAND of
// their spot and jog (JOG of top speed) when the play is far away. No style is the original bot.
import { type Rng } from './rng';
import * as te from './team_env';
import { type State } from './team_env';
import { type TeamKind, type TeamSport } from './team_sports';

const G = te.G;
const PLAN_DT = 0.05;
const ATTACK_Z = 3.15;      // spike contact height: a downward hit over the net needs ~3 m
// styled teams: off the ball, stand still this close to the target spot (basketball: none, it made
// the offence clearly worse: spacers that stop short get the ball stolen more)
const DEADBAND: Record<TeamKind, number> = { soccer: 0.25, volleyball: 0.12, basketball: 0.0 };
const JOG = 0.6;            // ... and jog at this share of top speed when the ball is far away
const RUSH_DEG = 8.0;       // soccer: extra aim error (sd, degrees) of a touch with an opponent at 0.5 m
const TRAFFIC_DEG = 10.0;   // ... and of a shot through a lane with no room at all
const LONG_DEG = 4.0;       // ... and of a shot per 6 m beyond 8 m
const HEAVY_DEG = 8.0;      // ... and of the longest dribbling touch
const TURN_RUN = 2.5;         // ... running faster than this (m/s), a ball wanted behind the run is first turned
const TURN_DEG = 70.0;        // ... with a touch this far across the body from the run
const LAYOFF_P = 0.15;        // ... except for a first-time lay-off or backheel under pressure, this often
const BACK_PASS = 2.0;        // ... and a pass behind the run counts this much less (at 5 m/s, straight back)
const CARRY_V = 0.85;       // ... a dribbler's top speed, as a share of his top speed without the ball
const OFF_BALANCE = 0.35;   // basketball: a defender who just reached moves at this share of top speed meanwhile
const READ_ERR = 2.0;       // volleyball: an attacker reads the open court only to within this (m)
const SPIKE_W = [0.1, 0.35, 0.6];   // ... a spike favours speed over landing on its spot this much (style 0, 0.5, 1)
const SET_OFF = [-0.6, -1.2];  // ... the set comes down this far off the net (tight .. off), per point
const SET_WIDE = [0.8, 1.6];   // ... and this far along the net from the setter
const ON_TWO = 0.12;           // ... and this often the setter, close to the net, plays it over itself

// style dimensions by TeamSport.kind; each is a share in [0, 1] (see the *_action comments)
export const STYLES: Record<TeamKind, string[]> = {
  soccer: ['pressing', 'directness', 'shooting_range', 'width', 'line_height', 'dribbling'],
  volleyball: ['serve_power', 'risk', 'attack_power', 'defense_depth'],
  basketball: ['three_point', 'pace', 'passing', 'def_pressure', 'crash_boards'],
};

type V2 = number[];
const clip = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
const rad = (d: number) => (d * Math.PI) / 180;
const deg = (r: number) => (r * 180) / Math.PI;
const sign = (x: number) => (x > 0 ? 1 : x < 0 ? -1 : 0);
const norm = (v: V2) => Math.hypot(v[0], v[1]);
const sub = (a: V2, b: V2) => [a[0] - b[0], a[1] - b[1]];
const add = (a: V2, b: V2) => [a[0] + b[0], a[1] + b[1]];
const mul = (a: V2, k: number) => [a[0] * k, a[1] * k];
const dot = (a: V2, b: V2) => a[0] * b[0] + a[1] * b[1];
const dist2 = (a: V2, b: V2) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const linspace = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const argmin = (x: number[]) => x.reduce((b, v, i) => (v < x[b] ? i : b), 0);
const argmax = (x: number[]) => x.reduce((b, v, i) => (v > x[b] ? i : b), 0);
const min = (x: number[]) => Math.min(...x);
const max = (x: number[]) => Math.max(...x);

/** jnp.interp: piecewise-linear through (xp, fp), clamped at the ends */
function interp(x: number, xp: number[], fp: number[]) {
  if (x <= xp[0]) return fp[0];
  for (let i = 1; i < xp.length; i++) {
    if (x <= xp[i]) return fp[i - 1] + ((fp[i] - fp[i - 1]) * (x - xp[i - 1])) / (xp[i] - xp[i - 1]);
  }
  return fp[fp.length - 1];
}

export function idle_action(sp: TeamSport): number[][] {
  return range(sp.n).map(() => [0, 0, 0, -1, 0, 0, 0, 0]);
}

export function random_action(sp: TeamSport, rng: Rng): number[][] {
  return range(sp.n).map(() => range(te.ACT_DIM).map(() => rng.uniform(-1, 1)));
}

/** (N, ACT_DIM) actions for `team`'s players; style: (STYLES[sp.kind].length,) in [0, 1], or none. */
export function team_action(sp: TeamSport, st: State, team: number, rng: Rng, style?: number[] | null): number[][] {
  const s = style ?? null;
  if (sp.kind === 'soccer') return soccer_action(sp, st, team, rng, s);
  if (sp.kind === 'basketball') return basketball_action(sp, st, team, rng, s);
  return volleyball_action(sp, st, team, rng, s);
}

type Styler = (name: string, lo: number, mid: number, hi: number) => number;

/** S(name, lo, mid, hi): the style value mapped piecewise-linearly 0 -> lo, 0.5 -> mid, 1 -> hi;
 * just mid (the original constant) without a style. */
function styler(sp: TeamSport, style: number[] | null): Styler {
  const names = STYLES[sp.kind];
  return (name, lo, mid, hi) => (style === null ? mid : interp(style[names.indexOf(name)], [0, 0.5, 1], [lo, mid, hi]));
}

/** Desired velocity toward the targets. Styled teams: players not `active` (on the ball, or
 * racing for it) stand still within DEADBAND of their spot and jog when the ball is far. */
function steer(sp: TeamSport, targets: V2[], pos: V2[], style: number[] | null, active: boolean[], d_ball: number[]) {
  return targets.map((tg, j) => {
    const off = sub(tg, pos[j]);
    let des = mul(off, 3.0 / sp.p_vmax);
    if (style === null) return des;
    const d = norm(off);
    const slack = active[j] ? 0 : DEADBAND[sp.kind];
    des = mul(des, Math.max(d - slack, 0) / (d + 1e-9));
    const cap = active[j] ? 1 : interp(d_ball[j], [6, 12], [1, JOG]);
    return mul(des, Math.min(1, cap / (norm(des) + 1e-9)));
  });
}

/** Value in [lo, hi] -> action in [-1, 1]. */
function enc(x: number, lo: number, hi: number) {
  return clip((2 * (x - lo)) / (hi - lo) - 1, -1, 1);
}

function unit(v: V2) {
  const n = norm(v) + 1e-9;
  return [v[0] / n, v[1] / n];
}

/** Distance from p to the segment a -> b. */
function seg_dist(a: V2, b: V2, p: V2) {
  const ab0 = b[0] - a[0], ab1 = b[1] - a[1];
  const t = clip(((p[0] - a[0]) * ab0 + (p[1] - a[1]) * ab1) / (ab0 * ab0 + ab1 * ab1 + 1e-9), 0, 1);
  return Math.hypot(p[0] - (a[0] + t * ab0), p[1] - (a[1] + t * ab1));
}

/** Write launch speed, elevation and direction into an action vector (in place). */
function kick(a: number[], speed: number, elev_deg: number, d: V2, vmin: number, vmax: number, emin: number, emax: number) {
  const u = unit(d);
  a[4] = enc(speed, vmin, vmax);
  a[5] = enc(elev_deg, emin, emax);
  a[6] = u[0];
  a[7] = u[1];
  return a;
}

const idle_row = () => [0, 0, 0, -1, 0, 0, 0, 0];

/** The free ball's path from where it is now: (steps + 1) points at 0, dt, 2 dt, ... */
function trajectory(sp: TeamSport, ball: number[], bvel: number[], steps: number, dt: number) {
  const out = new Float64Array((steps + 1) * 3);
  out.set(ball);
  te.fly(sp, ball, bvel, steps, dt, out.subarray(3));
  return out;
}

// Choices made once per point (the volleyball serve and a soft attacker's tip): the Python sim
// keys them on (team, point index); here they are drawn from the rng when a point starts.
const POINT_DRAWS = new WeakMap<Rng, Map<number, { point: number; u: number[] }>>();

function point_draws(rng: Rng, team: number, point_idx: number) {
  let m = POINT_DRAWS.get(rng);
  if (!m) POINT_DRAWS.set(rng, (m = new Map()));
  let d = m.get(team);
  if (!d || d.point !== point_idx) {
    d = { point: point_idx, u: [rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()] };
    m.set(team, d);
  }
  return d.u;
}

/** Positions/velocities in the team's frame (x toward the goal it attacks). */
function frame(sp: TeamSport, st: State, team: number) {
  const m = te.M[team];
  const N = sp.n;
  return {
    pos: st.p_pos.map((p) => [p[0] * m, p[1] * m]),
    vel: st.p_vel.map((v) => [v[0] * m, v[1] * m]),
    ball: [st.ball_pos[0] * m, st.ball_pos[1] * m, st.ball_pos[2]],
    bvel: [st.ball_vel[0] * m, st.ball_vel[1] * m, st.ball_vel[2]],
    mine: range(N).map((j) => team * N + j),
    opp: range(N).map((j) => (1 - team) * N + j),
  };
}

// ---------------------------------------------------------------------------
// soccer

/** Roles each decision: the outfield player who reaches the ball first presses it; the other
 * outfield player supports (attacking: wide and ahead of the ball; defending: marks the most
 * dangerous opponent goal-side); the keeper guards the line between ball and goal. On the ball:
 * shoot if in range with an open lane, pass to the open teammate when pressed or when a teammate
 * is clearly better placed, else dribble with small touches away from pressure.
 *
 * Style (0 / 1):
 *   pressing        sit off: the presser jogs and only engages in its own half, rarely tackles /
 *                   chase everywhere, tackle often, the supporter doubles up on the ball
 *   directness      only safe passes, sideways is fine / forward passes into tight lanes, early
 *   shooting_range  shoot only from close in with a clear lane / from 18 m through traffic
 *   width           support narrow, near the ball / hug the touchline
 *   line_height     deep: mark loosely goal-side, keeper on the line / tight marking, sweeper keeper
 *   dribbling       pass as soon as anyone is near / carry it with longer touches until challenged */
function soccer_action(sp: TeamSport, st: State, team: number, rng: Rng, style: number[] | null): number[][] {
  const N = sp.n, P = 2 * N;
  const S = styler(sp, style);
  const { pos, vel, ball, bvel, mine, opp } = frame(sp, st, team);
  const ball2 = [ball[0], ball[1]];
  const keeper = te.keeper_mask(sp);
  const goal_them = [sp.half, 0], goal_us = [-sp.half, 0];
  const in_box = (q: V2) => q[0] <= -sp.half + sp.box_x && Math.abs(q[1]) <= sp.box_y;
  const hs = te.scale(st.body), ar = te.arm(st.body), hand = st.body.map((b) => b[2]);

  // who gets to the free ball first (keepers only inside their own area)
  const K = 40;
  const traj = trajectory(sp, ball, bvel, K, PLAN_DT);
  const t_int: number[] = [], p_int: V2[] = [];
  for (let i = 0; i < P; i++) {
    const vmax = sp.p_vmax * st.body[i][6] * (st.p_recover[i] > 0 ? sp.tackle_speed : 1);
    let k_int = -1, gap = 0;
    for (let k = 0; k <= K; k++) {
      gap = Math.hypot(traj[3 * k] - pos[i][0], traj[3 * k + 1] - pos[i][1]) - 0.5;
      if (gap <= vmax * k * PLAN_DT && traj[3 * k + 2] < 1.6) {
        k_int = k;
        break;
      }
    }
    t_int.push(k_int >= 0 ? k_int * PLAN_DT : K * PLAN_DT + gap / vmax);
    const k = Math.max(k_int, 0);
    p_int.push([traj[3 * k], traj[3 * k + 1]]);
    const own = Math.floor(i / N) === team ? p_int[i] : mul(p_int[i], -1);
    if (keeper[i] && !in_box(own)) t_int[i] += 5.0;
  }
  const held = st.holder >= 0;
  const hold_team = Math.floor(Math.max(st.holder, 0) / N);
  const t_opp = min(opp.map((i) => t_int[i]));
  const attack = held ? hold_team === team : min(mine.map((i) => t_int[i])) <= t_opp;
  const carrier = opp[argmin(opp.map((i) => t_int[i]))];

  const pj = argmin(mine.map((i) => (keeper[i] ? 1e3 : t_int[i])));     // presser (index within the team)
  const pm = mine[pj];
  const me = pos[pm];
  const hd = dist2(ball2, me);
  const d_opp = opp.map((i) => dist2(pos[i], ball2));
  const d_opp_min = min(d_opp);
  const near_opp = pos[opp[argmin(d_opp)]];
  const pressure = d_opp_min < S('dribbling', 4.5, 3.0, style === null ? 1.5 : 1.0);
  const opp_reach = opp.map((i) => (keeper[i] ? 1.0 : 0.45));

  // shot: the most open aim point across the goal mouth
  const ys = linspace(-1, 1, 5).map((y) => y * (sp.goal_w / 2 - 0.3));
  const aims = ys.map((y) => [sp.half + 0.3, y]);
  const lane = aims.map((t) => min(opp.map((i, k) => seg_dist(ball2, t, pos[i]) - opp_reach[k])));
  const bi = argmax(lane.map((l, k) => l - 0.05 * Math.abs(ys[k])));
  const d_goal = dist2(goal_them, ball2);
  const [r0, l0] = sp.keeper ? [12.0, 0.3] : [6.0, 0.45];
  const shoot_range = S('shooting_range', 0.6 * r0, r0, 1.5 * r0);
  const shoot = (d_goal < shoot_range && lane[bi] > S('shooting_range', l0 + 0.2, l0, l0 - 0.1)) || d_goal < 2.5;
  const v_shot = sp.keeper ? 24.0 : 18.0;
  const z_aim = 0.35 * sp.goal_h;
  const d_shot = dist2(aims[bi], ball2);
  const tf = d_shot / v_shot;
  const e_shot = deg(Math.atan2(z_aim - ball[2] + 0.5 * G * tf ** 2 * 1.1, d_shot));

  // pass: the open, well-placed teammate with a clear lane
  const recv = mine.map((i) => add(pos[i], mul(vel[i], 0.5)));
  const d_pass = recv.map((r) => dist2(r, ball2));
  const run_v = norm(vel[pm]);
  const run_u = mul(vel[pm], 1 / (run_v + 1e-9));
  const behind_run = recv.map((r) => Math.max(-dot(unit(sub(r, ball2)), run_u), 0) * clip(run_v / 5.0, 0, 1));
  const lane_p = recv.map((r) => min(opp.map((i) => seg_dist(ball2, r, pos[i]) - 0.5)));
  const lane_ok = lane_p.map((l, j) => l > S('directness', 0.7, 0.4, 0.2) + 0.05 * d_pass[j]);
  const open_r = recv.map((r) => min(opp.map((i) => dist2(r, pos[i]))));
  const value = recv.map((r, j) => S('directness', 0.0, 0.3, 0.7) * (r[0] - ball[0]) + Math.min(open_r[j], 5.0)
    - (lane_ok[j] ? 0 : 3) - (d_pass[j] < 3 ? 3 : 0) - (r[0] < -sp.half + 6 ? 4 : 0)
    - (j === pj || keeper[mine[j]] ? 100 : 0) - BACK_PASS * behind_run[j]);
  const bj = argmax(value);
  const advanced = recv[bj][0] > ball[0] + S('directness', 6.0, 3.0, 1.5) && open_r[bj] > 3.0;
  const kickoff = st.last_touch < 0;              // the kick-off goes to a teammate
  const do_pass = value[bj] > 0 && !shoot && (pressure || advanced || kickoff || rng.bernoulli(0.05));
  const chip = do_pass && !lane_ok[bj];
  const v_pass = clip(4.0 + 0.9 * d_pass[bj], 6.0, 16.0);
  const v_chip = clip(Math.sqrt((G * d_pass[bj]) / Math.sin(rad(2 * 35.0))) * 1.1, 6.0, 20.0);

  // dribble: toward goal, bending away from the nearest opponent and the boards
  const away = mul(unit(sub(ball2, near_opp)), clip((3.0 - d_opp_min) / 3.0, 0, 1) * 1.2);
  const board = [0, -sign(ball[1]) * clip((Math.abs(ball[1]) - (sp.hw - 1.5)) / 1.5, 0, 1)];
  const d_drib = unit(add(add(unit(sub(goal_them, ball2)), away), mul(board, 1.5)));
  const v_drib = clip(norm(vel[pm]) + S('dribbling', 1.2, 1.8, 2.6), 3.0, 7.0);

  let kdir = shoot ? sub(aims[bi], ball2) : do_pass ? sub(recv[bj], ball2) : d_drib;
  // near our own goal, only ever play it upfield
  if (dist2(ball2, goal_us) < 4.0 && unit(kdir)[0] < 0.5) kdir = [1.0, sign(ball[1] + 1e-3)];
  if (style !== null) {
    // a touch with an opponent closing in is rushed (a dribbler loses control), and a shot through a
    // narrow lane has to be bent round a body: both are struck less accurately; a shot from further
    // out than 8 m is struck less cleanly the further it is; a longer dribbling touch is less controlled
    const rush = clip((1.5 - d_opp_min) / 1.0, 0, 1);
    const tight = clip((l0 + 0.2 - lane[bi]) / 0.4, 0, 1);
    const heavy = Math.max(S('dribbling', 1.2, 1.8, 2.6) - 1.2, 0) / 1.4;
    const sig = rad(RUSH_DEG * rush * (do_pass ? 0 : 1) + (shoot ? TRAFFIC_DEG * tight + (LONG_DEG * Math.max(d_shot - 8, 0)) / 6
      : do_pass ? 0 : HEAVY_DEG * heavy));
    const ang = sig * rng.normal();
    kdir = [Math.cos(ang) * kdir[0] - Math.sin(ang) * kdir[1], Math.sin(ang) * kdir[0] + Math.cos(ang) * kdir[1]];
  }
  let kspeed = shoot ? v_shot : chip ? v_chip : do_pass ? v_pass : v_drib;
  let kelev = shoot ? clip(e_shot, 0, 30) : chip ? 35.0 : 0.0;
  // running one way with the ball wanted the other: first a touch across the body to turn with it
  // (a first-time lay-off or backheel only now and then, under pressure; a shot is snapped off anyway)
  const layoff = pressure && do_pass && rng.bernoulli(LAYOFF_P);
  if (run_v > TURN_RUN && dot(run_u, unit(kdir)) < 0 && !kickoff && !layoff && !shoot) {
    const ta = (run_u[0] * kdir[1] - run_u[1] * kdir[0] >= 0 ? 1 : -1) * rad(TURN_DEG);
    kdir = [Math.cos(ta) * run_u[0] - Math.sin(ta) * run_u[1], Math.sin(ta) * run_u[0] + Math.cos(ta) * run_u[1]];
    kspeed = clip(run_v + 0.5, 2.5, 6.0);
    kelev = 0.0;
  }
  const [vmin, vmax_t, emin, emax] = te.touch_range(sp, ball[2], st.p_z[pm] > 0.05);
  const a_press = kick(new Array(te.ACT_DIM).fill(0), Math.min(kspeed, vmax_t), kelev, kdir, vmin, vmax_t, emin, emax);
  // approach from behind the ball along the kick direction, with the ball on the kicking foot
  const ku = unit(kdir);
  const behind = [ball[0] - ku[0] * 0.35 + bvel[0] * 0.08 - 0.15 * hand[pm] * ku[1],
    ball[1] - ku[1] * 0.35 + bvel[1] * 0.08 + 0.15 * hand[pm] * ku[0]];
  let p_target = hd > 1.5 ? sub(p_int[pm], mul(unit(sub(goal_them, p_int[pm])), 0.4)) : behind;
  // defending: come at the ball from the goal side
  if (!attack) {
    p_target = hd > 1.5 ? add(p_int[pm], mul(unit(sub(goal_us, p_int[pm])), 0.3))
      : add(ball2, mul(unit(sub(goal_us, ball2)), 0.55));
  }
  let sit_off = false;
  if (style !== null) {
    // a low press only engages in its own half: further up it holds off, goal-side
    sit_off = !attack && ball[0] > S('pressing', -4.0, sp.half, sp.half) && hd > 1.5;
    if (sit_off) p_target = add(ball2, mul(unit(sub(goal_us, ball2)), 3.0));
  }
  const can_kick = hd < sp.reach_r * 0.95 + 0.95 * ar[pm] && ball[2] < 1.7 + sp.reach_z * (hs[pm] - 1.0) && !held;
  // styled defenders tackle a dribbler who has the ball close instead of poking at it (a lunge wins a
  // shielded ball twice as often, and a miss leaves the tackler on the floor)
  const tackle = !attack && (style === null ? !can_kick : true) && hd < sp.tackle_r * 0.9 && ball[2] < 0.4
    && st.p_recover[pm] <= 0 && dist2(pos[carrier], ball2) < 1.0 && !sit_off && rng.bernoulli(S('pressing', 0.1, 0.3, 0.6));
  a_press[3] = can_kick && !tackle ? 1 : -1;
  a_press[2] = tackle ? 1 : -1;
  if (tackle) a_press[4] = enc(8.0, vmin, te.TACKLE_VMAX);

  // supporting: wide and ahead of the ball, or at the far post near goal
  const sy = -(ball[1] >= 0 ? 1 : -1);
  let s_att = ball[0] > sp.half - 6.0 ? [sp.half - 2.5, 1.8 * sy]
    : [clip(ball[0] + 4.0, -sp.half + 2.0, sp.half - 2.5), sy * sp.hw * S('width', 0.15, 0.45, 0.8)];
  if (held && attack) s_att = [-sp.half + 6.0, sy * sp.hw * 0.5];
  // marking: goal-side of the most dangerous opponent who isn't on the ball
  const danger = opp.map((i) => dist2(pos[i], goal_us) + (i === carrier ? 100 : 0) + (keeper[i] ? 200 : 0));
  const mark = pos[opp[argmin(danger)]];
  let s_def = add(mark, mul(unit(sub(goal_us, mark)), S('line_height', 3.0, 1.5, 0.6)));
  if (!sp.keeper) {
    // no keeper: the second defender drops back to cover the goal instead of marking
    const d_us = dist2(ball2, goal_us);
    s_def = add(goal_us, mul(unit(sub(ball2, goal_us)), clip(0.35 * d_us, 1.2, 3.0)));
  }
  if (style !== null) {
    // a high press sends the supporter at the ball too, leaving its man
    const dbl = clip(2.0 * style[STYLES.soccer.indexOf('pressing')] - 1.0, 0, 1);
    s_def = add(s_def, mul(sub(add(ball2, unit(sub(goal_us, ball2))), s_def), dbl));
  }
  const s_target = attack ? s_att : s_def;

  // keeper: on the ball-goal line; to where a shot will cross the line; claims balls in the area
  let a_keep = new Array(te.ACT_DIM).fill(0);
  let k_target = [0, 0];
  if (sp.keeper) {
    const km = mine[0];
    const kme = pos[km];
    const kf = S('line_height', 0.5, 1.0, 1.8);
    const guard = add(goal_us, mul(unit(sub(ball2, goal_us)), clip(0.1 * kf * dist2(ball2, goal_us), 0.7 * kf, 2.0 * kf)));
    guard[1] = clip(guard[1], -(sp.goal_w / 2 + 0.2), sp.goal_w / 2 + 0.2);
    const t_line = (ball[0] + sp.half) / Math.max(-bvel[0], 1e-3);
    const y_line = ball[1] + bvel[1] * t_line;
    // styled keepers set themselves for a shot from anywhere in their half, so a long one is easier to save
    const threat = bvel[0] < -3.0 && Math.abs(y_line) < sp.goal_w / 2 + 1.0 && ball[0] < (style === null ? -sp.half + 12.0 : 0.0);
    k_target = threat ? [-sp.half + 0.7, clip(y_line, -(sp.goal_w / 2 + 0.3), sp.goal_w / 2 + 0.3)] : guard;
    if (in_box(p_int[km]) && t_int[km] < t_opp + 0.2 && !held) k_target = p_int[km];      // claim
    const holding = st.holder === km;
    if (holding) k_target = [-sp.half + 2.5, 0.0];
    const d_catch = Math.hypot(ball[0] - kme[0], ball[1] - kme[1], ball[2] - (1.0 * hs[km] + st.p_z[km]));
    const catchable = in_box(kme) && in_box(ball2) && d_catch < sp.catch_r * 0.95 + 0.95 * ar[km] && !held;
    const release = holding && st.hold_t > 0.9;
    if (holding) {
      // distribute: throw to the most open outfield teammate
      const vt = clip(3.0 + 0.9 * d_pass[bj], 6.0, sp.throw_vmax);
      a_keep = kick(a_keep, vt, 8.0, sub(recv[bj], ball2), 2.0, sp.throw_vmax, -10.0, 45.0);
    } else {
      // a ball at the keeper's feet outside the hands' rules: clear it wide
      a_keep = kick(a_keep, 16.0, 20.0, [1.0, -0.6 * sign(kme[1] + 1e-3)], vmin, vmax_t, emin, emax);
    }
    a_keep[3] = release || catchable ? 1 : -1;
  }

  // assemble: presser / supporter / keeper
  const lx = sp.half - sp.p_r, ly = sp.hw - sp.p_r;
  const targets = range(N).map((j) => {
    const t = sp.keeper && j === 0 ? k_target : j === pj ? p_target : s_target;
    return [clip(t[0], -lx, lx), clip(t[1], -ly, ly)];
  });
  const me_pos = mine.map((i) => pos[i]);
  let des = steer(sp, targets, me_pos, style, range(N).map((j) => j === pj || keeper[mine[j]]), me_pos.map((p) => dist2(p, ball2)));
  if (style !== null) {
    des = des.map((d, j) => {
      // a low press jogs at the ball when it doesn't have it; running with the ball at your feet is
      // slower than running without it
      let cap = j === pj && !attack ? S('pressing', JOG, 1.0, 1.0) : 1.0;
      if (j === pj && attack && hd < 1.5) cap = CARRY_V;
      return mul(d, Math.min(1, cap / (norm(d) + 1e-9)));
    });
  }
  const live = st.phase === te.PLAY;
  return range(N).map((j) => {
    const row = !live ? idle_row() : sp.keeper && j === 0 ? a_keep.slice() : j === pj ? a_press.slice() : idle_row();
    row[0] = des[j][0];
    row[1] = des[j][1];
    return row;
  });
}

// ---------------------------------------------------------------------------
// beach volleyball

const PLAN = new Float64Array(6);

/** Pick (speed, elevation) from the grid so the ball, sent from `contact` along d, comes down
 * through height h_t closest to target_dist away. cross: it must clear the net (+x); otherwise it
 * must stay on our side. w_speed favours faster shots, apex a peak height.
 * Returns [speed, elev_deg, feasible]. */
function plan(sp: TeamSport, contact: number[], d: V2, target_dist: number, h_t: number, speeds: number[], elevs: number[],
  cross: boolean, w_speed = 0.0, apex: number | null = null): [number, number, boolean] {
  const K = 70;
  const net_z = sp.net_h + sp.ball_r + 0.12;
  let best = Infinity, bS = 0, bE = 0, bOk = false;
  const s = PLAN;
  for (const S of speeds) {
    for (const E of elevs) {
      const er = rad(E);
      s[0] = contact[0]; s[1] = contact[1]; s[2] = contact[2];
      s[3] = S * Math.cos(er) * d[0]; s[4] = S * Math.cos(er) * d[1]; s[5] = S * Math.sin(er);
      let z_prev = contact[2];
      let k = -1, kx = -1, z_kx = 0, near_k = false, near0 = false, x0 = 0, y0 = 0, lx = 0, ly = 0, zmax = -Infinity;
      for (let i = 0; i < K; i++) {
        te.fly_step(sp, s, PLAN_DT);
        const x = s[0], z = s[2];
        if (i === 0) {
          x0 = x;
          y0 = s[1];
          near0 = x > -0.4;
        }
        if (z > zmax) zmax = z;
        if (k < 0) {
          if (kx < 0 && x > 0) {
            kx = i;
            z_kx = z;
          }
          near_k ||= x > -0.4;
          if (z <= h_t && z_prev > h_t) {
            k = i;
            lx = x;
            ly = s[1];
            // the rest of the path can't change anything but the peak, which it can't raise
            // (it is falling, and the sand takes all but a small bounce)
            if (apex === null) break;
          }
        }
        z_prev = z;
      }
      const ok = k >= 0;
      if (!ok) {
        lx = x0;
        ly = y0;
      }
      const kk = ok ? k : 0;
      const legal = cross ? kx >= 0 && kx <= kk && z_kx > net_z : !(ok ? near_k : near0);
      const dist = (lx - contact[0]) * d[0] + (ly - contact[1]) * d[1];
      let cost = Math.abs(dist - target_dist) + (ok && legal ? 0 : 100) - w_speed * S;
      if (apex !== null) cost += 0.5 * Math.abs(zmax - apex);
      if (cost < best) {
        best = cost;
        bS = S;
        bE = E;
        bOk = ok && legal && Math.abs(dist - target_dist) < 1.5;
      }
    }
  }
  return [bS, bE, bOk];
}

/** First time/place the path (traj: points at k * PLAN_DT) comes down through height h on our side
 * (x < x_max): [found, t, xy]. */
function descent(traj: Float64Array, h: number, x_max = 0.0): [boolean, number, V2] {
  const n = traj.length / 3;
  for (let k = 0; k < n; k++) {
    const z = traj[3 * k + 2], z_prev = k === 0 ? z + 1 : traj[3 * k - 1];
    if (z <= h && z_prev > h && traj[3 * k] < x_max) return [true, k * PLAN_DT, [traj[3 * k], traj[3 * k + 1]]];
  }
  return [false, 0, [traj[0], traj[1]]];
}

/** Pass -> set -> attack, with roles by who is free: whoever is closer to where the ball comes down
 * receives, the partner sets from ~1.5 m off the net, the passer approaches and jumps to attack the
 * open part of the court. Defending, the player nearer the net blocks (jumping when the opposing
 * attacker jumps) and the other defends deep. The server mixes float and jump serves (each with its
 * own toss) at random deep targets. Balls heading clearly out are left.
 *
 * Style (0 / 1):
 *   serve_power    mostly soft float serves / mostly jump serves, struck harder (more errors)
 *   risk           aim well inside the lines / at the lines (serves and attacks)
 *   attack_power   mostly placed shots and tips into the open court / spike as hard as possible
 *   defense_depth  the back defender plays up (short balls) / deep on the end line (hard hits) */
function volleyball_action(sp: TeamSport, st: State, team: number, rng: Rng, style: number[] | null): number[][] {
  const N = sp.n;
  const S = styler(sp, style);
  const { pos, vel, ball, bvel, mine, opp } = frame(sp, st, team);
  const ball2 = [ball[0], ball[1]];
  const hs = te.scale(st.body), ar = te.arm(st.body), hand = st.body.map((b) => b[2]);
  const team_of = (i: number) => Math.floor(Math.max(i, 0) / N);
  const lt = st.last_touch;
  const ours_last = lt >= 0 && team_of(lt) === team;
  const touches = ours_last ? st.touches : 0;
  const live = st.phase === te.PLAY;
  const traj = trajectory(sp, ball, bvel, 70, PLAN_DT);
  const m = te.M[team];
  const land = [st.pred[0] * m, st.pred[1] * m];
  const coming = live && (ball[0] < 0 || (bvel[0] < 0 && land[0] < 0)) && touches < 3;
  const out = Math.abs(land[0]) > sp.half + 0.3 || Math.abs(land[1]) > sp.hw + 0.3;
  const leave = touches === 0 && out && bvel[0] < 0;

  // where each kind of contact will happen
  let [has_r, , p_r] = descent(traj, 1.1, -0.3);           // pass at waist height
  if (!has_r) p_r = land;
  const [has_s, , p_s] = descent(traj, 2.4, -0.3);         // set at the forehead
  const set_spot = [-1.6, clip(p_r[1] * 0.3, -1.5, 1.5)];
  // the set varies from point to point: tight to the net or off it, close to the setter or wide
  const pv = point_draws(rng, team + 4, st.point_idx);
  const att_y = clip(set_spot[1] + (set_spot[1] >= 0 ? -1 : 1) * (SET_WIDE[0] + (SET_WIDE[1] - SET_WIDE[0]) * pv[1]), -2.8, 2.8);

  // roles
  const j_ = range(N);
  const me = mine.map((i) => pos[i]);
  const receiver = argmin(me.map((p) => dist2(p, p_r)));
  const other = (i: number) => (((i + 1) % N) + N) % N;
  const last_local = ours_last ? lt - team * N : -1;
  const after_block = st.block_last && ours_last;
  const toucher = clip(touches === 0 ? receiver : after_block ? argmin(me.map((p) => dist2(p, p_s))) : other(last_local), 0, N - 1);
  const tm = mine[toucher];
  // the attacker (the passer, who attacks the 3rd touch) at the top of its own reach in the jump
  const attacker = mine[touches === 1 ? other(toucher) : toucher];
  const attack_z = ATTACK_Z + sp.reach_z * (hs[attacker] - 1.0) + ar[attacker];
  const [has_a, t_a, p_a] = descent(traj, attack_z, 0.1);
  // the clearly taller player blocks, else the one nearer the net
  const h_mine = mine.map((i) => st.body[i][0]);
  const blocker = max(h_mine) - min(h_mine) > 0.03 ? argmax(h_mine) : argmax(me.map((p) => p[0]));
  const in_rally_mine = coming && !leave;

  // the toucher's shot, planned from the current ball position (it only fires in reach)
  const airborne = st.p_z[tm] > 0.05;
  const [vmin, vmax, emin, emax] = te.touch_range(sp, ball[2], airborne);
  const att_spot = [SET_OFF[0] + (SET_OFF[1] - SET_OFF[0]) * pv[0], att_y];
  let a_touch = idle_row();
  if (in_rally_mine) {
    let t_speed = 0, t_elev = 0, t_dir: V2 = [1, 0];
    // the open court: candidate spots, and how far each is from the defenders (as the attacker reads it)
    const open_court = () => {
      let cands = [[2.5, -2.8], [2.5, 2.8], [5.0, -3.0], [5.0, 3.0], [7.0, -2.5], [7.0, 2.5], [6.0, 0.0]];
      if (style !== null) {
        // risk: wider, and the deep spots deeper
        cands = cands.map(([x, y]) => [x + (x > 5.5 ? S('risk', -0.8, 0.0, 0.6) : 0), y * S('risk', 0.75, 1.0, 1.2)]);
      }
      const spread = cands.map((c) => min(opp.map((i) => dist2(c, pos[i]))) + READ_ERR * rng.uniform());
      return { cands, spread, at_a: cands[argmax(spread)] };
    };
    // a soft shot into the open spot (a tip, a placed shot, an attack on two)
    const soft = (at: V2) => plan(sp, ball, unit(sub(at, ball2)), dist2(at, ball2), sp.ball_r,
      linspace(vmin, Math.min(vmax, 12.0), 10), linspace(15.0, 60.0, 8), true);
    let on_two = false;
    if (touches === 1 && ball[0] > -2.5 && pv[2] < ON_TWO) {
      const { at_a } = open_court();
      const [s2, e2, ok2] = soft(at_a);
      if (ok2) {
        on_two = true;
        t_speed = s2;
        t_elev = e2;
        t_dir = unit(sub(at_a, ball2));
      }
    }
    if (on_two) {
      // (planned above)
    } else if (touches !== 2) {
      // 1st: high pass to the set spot; 2nd: set to the attack spot
      const d12 = sub(touches === 0 ? set_spot : att_spot, ball2);
      t_dir = unit(d12);
      [t_speed, t_elev] = plan(sp, ball, t_dir, norm(d12), touches === 0 ? 2.4 : attack_z,
        linspace(vmin, Math.min(vmax, 15.0), 14), linspace(50.0, 86.0, 10), false, 0.0, touches === 0 ? 4.5 : 4.8);
    } else {
      // 3rd: spike at the open area
      const { cands, spread } = open_court();
      // a spike goes hard at the most open deep spot, or failing that the most open spot (placed
      // shots and tips use the short ones)
      const spike_plan = (at: V2) => plan(sp, ball, unit(sub(at, ball2)), dist2(at, ball2), sp.ball_r,
        linspace(S('attack_power', 0.3, 0.45, 0.55), 0.97, 6).map((x) => x * vmax), linspace(-45.0, 25.0, 15), true,
        S('attack_power', SPIKE_W[0], SPIKE_W[1], SPIKE_W[2]));
      const at_a = cands[argmax(spread)];
      const at_d = cands[argmax(spread.map((s, c) => s - (cands[c][0] < 5.0 ? 100 : 0)))];
      const [sd, ed, okd] = spike_plan(at_d);
      let sp3 = sd, el3 = ed, ok3 = okd, at3 = at_d;
      if (!okd) {
        const [sa, ea, oka] = spike_plan(at_a);
        sp3 = sa;
        el3 = ea;
        ok3 = oka;
        at3 = at_a;
      }
      let spike = ok3 && airborne;
      let tip = false;
      if (style !== null) {
        // a soft attacker (chosen once per point) places a shot over the block into the open spot
        const tip_p = clip(0.8 * (1.0 - 2.0 * style[STYLES.volleyball.indexOf('attack_power')]), 0, 1);
        tip = point_draws(rng, team + 2, st.point_idx)[3] < tip_p;
      }
      let ok5 = false, sp5 = 0, el5 = 0;
      if (tip) [sp5, el5, ok5] = soft(at_a);
      tip = tip && ok5;
      spike = spike && !tip;
      if (spike) {
        t_speed = sp3;
        t_elev = el3;
        t_dir = unit(sub(at3, ball2));
      } else if (tip) {
        t_speed = sp5;
        t_elev = el5;
        t_dir = unit(sub(at_a, ball2));
      } else {
        // no spike on: a high, deep shot over the block
        const deep = sub([6.5, clip(-ball[1], -2.5, 2.5)], ball2);
        t_dir = unit(deep);
        [t_speed, t_elev] = plan(sp, ball, t_dir, norm(deep), sp.ball_r, linspace(vmin, Math.min(vmax, 16.0), 12),
          linspace(25.0, 65.0, 8), true);
      }
    }
    a_touch = kick([0, 0, 0, 0, 0, 0, 0, 0], t_speed, t_elev, t_dir, vmin, vmax, emin, emax);
    const c = [pos[tm][0], pos[tm][1], sp.reach_z * hs[tm] + st.p_z[tm]];
    const tb = [ball[0] - c[0], ball[1] - c[1], ball[2] - c[2]];
    const dist = Math.hypot(tb[0], tb[1], tb[2]);
    const leaving = tb[0] * (bvel[0] - vel[tm][0]) + tb[1] * (bvel[1] - vel[tm][1]) + tb[2] * (bvel[2] - st.p_vz[tm]) > 0;
    // attack at full stretch near the top of the jump (not as soon as the ball is anywhere in reach)
    const stretch = touches === 2 && airborne;
    let in_reach = !stretch && (dist < 0.8 * sp.reach_r + 0.8 * ar[tm] || (dist < sp.reach_r + ar[tm] && leaving));
    // (falling into reach before the next decision counts: the hand is ready for it)
    in_reach ||= stretch && dist < 0.97 * sp.reach_r + 0.97 * ar[tm] + Math.max(-bvel[2], 0) * te.DECISION_DT
      && ball[2] > attack_z - 0.45;
    // pass below the chest; set with the hands; attack from the jump unless the ball is dropping low
    const height_ok = touches === 0 ? ball[2] < 1.7 || bvel[0] < -12.0 : touches === 1 ? ball[2] < 2.7 : airborne || ball[2] < 2.2;
    a_touch[3] = in_reach && height_ok && ball[0] < sp.ball_r ? 1 : -1;
  }

  // movement targets
  const approach = [-3.2, att_y];
  // the attacker meets it on its hitting arm (right: -y)
  const att_contact = add(sub(has_a ? p_a : att_spot, [0.1, 0]), [0, 0.12 * hand[attacker]]);
  att_contact[0] = Math.min(att_contact[0], -0.6);
  // attacker: wait at the approach spot while the ball is passed and set, then run in and jump
  const set_flying = ours_last && touches === 2;
  const a_target = set_flying ? att_contact : approach;
  // (taking off where the run-up's carry drifts it under the ball by the top of the jump)
  const drift = add(me[toucher], mul(vel[tm], te.JUMP_CARRY * (sp.jump_v / G)));
  const jump_now = set_flying && has_a && t_a < sp.jump_v / G + 0.02 && dist2(drift, att_contact) < 0.3;
  const rcv_target = touches === 0 ? sub(p_r, [0.25, 0]) : touches === 1 ? sub(has_s ? p_s : set_spot, [0.2, 0]) : a_target;
  // defending
  const opp_side = ball[0] > 0 && !ours_last;
  const opp_touch = lt >= 0 && !ours_last ? st.touches : 0;
  const block_y = clip(opp_side ? ball[1] : 0.0, -3.2, 3.2);
  const b_target = [-0.5, block_y];
  const opp_jump = opp.some((i) => st.p_z[i] > 0.12 && pos[i][0] < 1.8 && pos[i][0] > -1.0);
  const block_jump = opp_side && opp_touch === 2 && opp_jump;
  const depth = S('defense_depth', -4.0, -5.5, -7.0);
  const d_target = [depth, clip(-0.5 * block_y, -2.5, 2.5)];

  // attack phase targets: toucher goes to the ball; partner of a passer sets up / of a setter approaches;
  // after the pass the passer (now the attacker) keeps approaching through the set
  const partner_target = touches === 0 ? set_spot : touches === 1 ? approach : att_contact;
  const serving = st.kick_team === team;
  const targets = j_.map((j) => {
    let t = j === blocker ? b_target : d_target;
    if (in_rally_mine) t = j === toucher ? (touches === 2 ? a_target : rcv_target) : partner_target;
    // serve receive: both back until the serve is struck
    if (st.phase === te.SET && !serving) t = [depth, 2.0 - (4.0 * j) / Math.max(N - 1, 1)];
    return [Math.min(t[0], -0.5), t[1]];      // stay off the net
  });
  const des = steer(sp, targets, me, style, j_.map((j) => j === toucher || mine[j] === attacker), new Array(N).fill(0));
  // the attacker's approach is a timed run-up: to the take-off spot (short of the contact by what the
  // jump carries) just as it's time to jump, rather than easing into the contact spot
  if (set_flying && has_a) {
    const t_up = sp.jump_v / G;
    const to = sub(targets[toucher], me[toucher]);
    const u = unit(to);
    const off = sub(to, mul(u, te.JUMP_CARRY * t_up * norm(vel[tm])));
    const v = Math.min(sp.p_vmax, norm(off) / Math.max(t_a - t_up - 0.15, te.DECISION_DT));
    des[toucher] = mul(unit(off), v / sp.p_vmax);
  }
  const acts = j_.map((j) => {
    const jump = (in_rally_mine ? j === toucher && jump_now && touches === 2 : j === blocker && block_jump) && me[j][0] < -0.42;
    const row = j === toucher && in_rally_mine ? a_touch.slice() : idle_row();
    // don't drift into the net on a block jump
    const still = jump && !in_rally_mine;
    row[0] = still ? 0 : des[j][0];
    row[1] = still ? 0 : des[j][1];
    row[2] = jump ? 1 : -1;
    return row;
  });

  // serve: float or jump at a random deep target, chosen once per point
  const s = st.server - team * N;
  if (serving && st.phase === te.SET && s >= 0 && s < N) {
    const u = point_draws(rng, team, st.point_idx);
    const jump_srv = u[0] < S('serve_power', 0.1, 0.5, 0.9);
    const sx = 4.0 + (S('risk', 6.2, 7.2, 7.8) - 4.0) * u[1];
    const y_max = S('risk', 2.4, 3.2, 3.75);
    const sy = -y_max + 2 * y_max * u[2];
    const srv = mine[s];
    const zs = sp.serve_z * hs[srv] + st.p_z[srv];
    const jf = clip(st.p_z[srv] / 0.3, 0, 1);
    const svmax = sp.serve_vmax + (sp.serve_vmax_jump - sp.serve_vmax) * jf;
    const contact = [ball[0], ball[1], zs];
    const sd = sub([sx, sy], contact);
    // without topspin a hard serve flies long: the fastest one that lands at the target
    const [v_srv, se] = plan(sp, contact, unit(sd), norm(sd), sp.ball_r,
      linspace(sp.serve_vmin + 1.0, svmax * (jump_srv ? S('serve_power', 0.85, 0.95, 1.0) : S('serve_power', 0.7, 0.8, 0.9)), 8),
      linspace(sp.serve_elev_min, sp.serve_elev_max, 28), true, S('serve_power', 0.0, 0.05, 0.2));
    const a_srv = kick(new Array(te.ACT_DIM).fill(0), v_srv, se, sd, sp.serve_vmin, svmax, sp.serve_elev_min, sp.serve_elev_max);
    // a jump serve: toss high, then take off ~0.3 s before the ball comes down to the jumping hand
    const zj = sp.serve_z * hs[srv] + 0.55;
    const t_down = (bvel[2] + Math.sqrt(Math.max(bvel[2] ** 2 + 2 * G * (ball[2] - zj), 0))) / G;
    const take_off = jump_srv && st.phase_t > te.TOSS_T + 0.1 && Math.abs(t_down - 0.3) < 0.03;
    a_srv[2] = take_off ? 1 : -1;
    a_srv[3] = jump_srv ? 1 : -1;
    acts[s] = a_srv;
  }
  return acts;
}

// ---------------------------------------------------------------------------
// basketball

const SHOT = new Float64Array(6);

/** Launch speed (the env's shooter allows for his own drift) that sends the ball down through the
 * middle of the ring at this arc: the miss along the line to the rim, over a grid of speeds,
 * interpolated where it turns from short to long. Returns [speed, feasible]. */
export function shot_speed(sp: TeamSport, contact: number[], elev_deg: number): [number, boolean] {
  const to0 = sp.basket_x - contact[0], to1 = -contact[1];
  const d = Math.hypot(to0, to1);
  const u0 = to0 / (d + 1e-9), u1 = to1 / (d + 1e-9);
  const el = rad(elev_deg);
  const n = 33;
  const speeds = linspace(sp.shot_vmin, sp.shot_vmax, n);
  const s = SHOT;
  const miss = (v: number) => {
    s[0] = contact[0]; s[1] = contact[1]; s[2] = contact[2];
    s[3] = v * Math.cos(el) * u0; s[4] = v * Math.cos(el) * u1; s[5] = v * Math.sin(el);
    let px = contact[0], py = contact[1], pz = contact[2];
    for (let k = 0; k < 110; k++) {
      te.fly_step(sp, s, 0.015);
      if (s[2] <= sp.rim_z && pz > sp.rim_z) {
        const fr = (pz - sp.rim_z) / (pz - s[2] + 1e-9);
        const x = px + fr * (s[0] - px), y = py + fr * (s[1] - py);
        return (x - contact[0]) * u0 + (y - contact[1]) * u1 - d;
      }
      px = s[0];
      py = s[1];
      pz = s[2];
    }
    return -d - 10.0;
  };
  // the first speed that flies long (and the one before it)
  const m: number[] = [];
  let i = 0;
  for (; i < n; i++) {
    m.push(miss(speeds[i]));
    if (m[i] > 0) break;
  }
  const found = i < n;
  const long0 = found && i === 0;
  i = clip(found ? i : 0, 1, n - 1);
  if (m.length <= i) m.push(miss(speeds[i]));
  const v = speeds[i - 1] + ((speeds[i] - speeds[i - 1]) * -m[i - 1]) / (m[i] - m[i - 1] + 1e-9);
  return [clip(v, sp.shot_vmin, sp.shot_vmax), found && !long0];
}

/** Release angle (degrees) for a shot from d metres: steep for layups, ~50 deg from range. */
export function shot_arc(_sp: TeamSport, d: number) {
  return clip(64.0 - 2.2 * d, 48.0, 62.0);
}

// open, standing make rate by distance (scripted aim; measured with the env's shot noise)
const MAKE_D = [0.6, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.0, 8.0, 10.0];
const MAKE_P = [0.1, 0.71, 0.61, 0.53, 0.44, 0.38, 0.31, 0.29, 0.28, 0.2];
// spacing spots behind the arc: top, wings, corners
const SPOTS = [[-3.6, 0.0], [-1.4, 5.0], [-1.4, -5.0], [2.6, 6.9], [2.6, -6.9]];

/** Expected make rate of a shot from d metres under this defender pressure. */
export function make_chance(sp: TeamSport, d: number, pressure: number) {
  return interp(d, MAKE_D, MAKE_P) / (1.0 + 1.2 * sp.shot_def * pressure);
}

/** Write a throw into action slots 4..7 so the ball leaves with vel_world after the thrower's own
 * velocity is added. */
function throw_(a: number[], vel_world: number[], own_v: number[], vmin: number, vmax: number, emin: number, emax: number) {
  const v = [vel_world[0] - own_v[0], vel_world[1] - own_v[1], vel_world[2] - own_v[2]];
  const s = Math.hypot(v[0], v[1], v[2]);
  const elev = deg(Math.asin(clip(v[2] / (s + 1e-9), -1, 1)));
  return kick(a, s, elev, v, vmin, vmax, emin, emax);
}

/** 3x3 half court, everything in the world frame (both teams attack the one basket).
 *
 * With the ball: clear it behind the arc first when the rules ask (pass to a teammate who is out
 * there and open, else dribble out); otherwise shoot a good look (expected points from distance,
 * the arc and the nearest defender), kick it out to an open teammate with a clearly better shot,
 * or drive at the rim away from the nearest defender. Shots are jump shots released near the top
 * of the jump, layups close in; the shot clock forces a shot. Off the ball, teammates space out to
 * the most spread spots behind the arc. On a shot two players crash the boards and one stays back;
 * the first to reach a free ball goes for it. Defence is man-to-man (player k of each team guards
 * the other team's player k): on the ball between the man and the basket, reaching for steals now
 * and then and jumping to contest shots; off the ball sagging toward the basket and the ball, and
 * the nearest helper steps in when a driver gets past his man.
 *
 * Style (0 / 1):
 *   three_point   passes up threes for drives and mid-range / hunts threes, even contested
 *   pace          early in the shot clock waits for a very good look / takes the first decent one
 *   passing       keeps it unless a pass is much better / swings it into tighter lanes
 *   def_pressure  sags off and rarely reaches / plays up tight and reaches for steals often
 *   crash_boards  everyone gets back on a shot / all three crash the offensive glass */
function basketball_action(sp: TeamSport, st: State, team: number, rng: Rng, style: number[] | null): number[][] {
  const N = sp.n, P = 2 * N;
  const S = styler(sp, style);
  const pos = st.p_pos, vel = st.p_vel, pz = st.p_z;
  const ball = st.ball_pos, bvel = st.ball_vel;
  const ball2 = [ball[0], ball[1]];
  const mine = range(N).map((j) => team * N + j);
  const opp = range(N).map((j) => (1 - team) * N + j);
  const is_opp = range(P).map((i) => Math.floor(i / N) !== team);
  const basket = [sp.basket_x, 0.0];
  const j_ = range(N);
  const live = st.phase === te.PLAY;
  if (!live) return idle_action(sp);
  const h = st.holder;
  const hc = Math.max(h, 0);
  const we_hold = h >= 0 && Math.floor(hc / N) === team;
  const they_hold = h >= 0 && Math.floor(hc / N) !== team;
  const free = h < 0;
  const attack = st.poss === team;
  const me_pos = mine.map((i) => pos[i]);
  const hs = te.scale(st.body), ar = te.arm(st.body);

  // --- the free ball: who gets to it first (not a shot still going up or about to drop in)
  const K = 40;
  const traj = trajectory(sp, ball, bvel, K, PLAN_DT);
  const t_int: number[] = [], p_int: V2[] = [];
  let any_mine = false;
  for (let i = 0; i < P; i++) {
    const vmax = sp.p_vmax * st.body[i][6];
    const top = 2.3 + sp.catch_top * (hs[i] - 1.0);
    let k_int = -1;
    for (let k = 0; k <= K; k++) {
      const z = traj[3 * k + 2];
      const gap = Math.hypot(traj[3 * k] - pos[i][0], traj[3 * k + 1] - pos[i][1]) - 0.45;
      if (gap <= vmax * k * PLAN_DT && z > 0.3 && z < top) {
        k_int = k;
        break;
      }
    }
    // not the passer
    t_int.push((k_int >= 0 ? k_int * PLAN_DT : 9.0) + (st.p_touch[i] < sp.touch_cool ? 9.0 : 0));
    const k = Math.max(k_int, 0);
    p_int.push([traj[3 * k], traj[3 * k + 1]]);
    if (k_int >= 0 && Math.floor(i / N) === team) any_mine = true;
  }
  const chaser = argmin(mine.map((i) => t_int[i]));
  const chase_on = free && live && !st.shot_live && any_mine;
  const rebounding = free && (st.shot_live || st.rim_hit);

  // --- offence: the handler's options
  const me = pos[hc];
  const d_rim = dist2(basket, me);
  // a 2-pointer only with room to spare: the jump carries the shooter on a little
  const two = (q: V2) => {
    const u = unit(sub(basket, q));
    return !te.inside_arc(sp, q[0] + 0.4 * u[0], q[1] + 0.4 * u[1]);
  };
  const tilt = (v: number, d: number) => (v === 2 ? S('three_point', -0.25, 0.0, 0.2) : d < 2.0 ? 0.0 : S('three_point', 0.1, 0.0, -0.15));
  const clearing = st.clear && attack;
  const recv = mine.map((i) => add(pos[i], mul(vel[i], 0.4)));
  const d_def = opp.map((i) => dist2(pos[i], me));
  const near = pos[opp[argmin(d_def)]];

  let a_hand: number[] | null = null;
  if (we_hold) {
    const press = te.shot_pressure(sp, pos, pz, hc, is_opp);
    const val = two(me) ? 2 : 1;
    let ev_shot = make_chance(sp, d_rim, press) * val;
    if (style !== null) ev_shot += tilt(val, d_rim);      // shot selection: threes look better (or worse)
    const p_score = recv.map((r, j) => {
      const d_pass = dist2(r, me);
      const lane = min(opp.map((i) => seg_dist(me, r, pos[i])));
      const open_r = min(opp.map((i) => dist2(r, pos[i])));
      const r_val = two(r) ? 2 : 1;
      const d_recv = dist2(basket, r);
      let r_ev = make_chance(sp, d_recv, clip((1.6 - open_r) / 1.0, 0, 1)) * r_val;
      if (style !== null) r_ev += tilt(r_val, d_recv);
      const can_pass = lane > S('passing', 1.1, 0.8, 0.6) && d_pass > 2.0 && d_pass < 9.0 && mine[j] !== hc;
      return can_pass ? (clearing ? (r_val === 2 ? open_r : -9.0) : r_ev) : -9.0;
    });
    const bj = argmax(p_score);
    const sc = st.shot_clock;
    const airborne = pz[hc] > 0.02;
    let bar = d_rim < 2.0 ? 0.4 : 0.56;
    // pace: the bar for a shot starts higher (patient) or lower (fast) and meets the default as the clock runs
    if (style !== null) bar += S('pace', 0.15, 0.0, -0.15) * clip(sc / sp.shot_clock, 0, 1);
    const shoot = (!clearing && (ev_shot > bar || sc < 1.8)) || airborne;     // a jump with the ball ends in a shot
    const do_pass = !shoot && (clearing ? p_score[bj] > 1.8
      : p_score[bj] > Math.max(ev_shot, 0.45) + S('passing', 0.35, 0.1, -0.1) && st.t > 0.5);
    if (shoot) {
      // shot: jump, release near the top of the jump at the solved speed
      const contact = [me[0], me[1], pz[hc] + sp.shot_z * hs[hc]];
      const el = shot_arc(sp, dist2(basket, contact));
      const [s_shot] = shot_speed(sp, contact, el);
      const release = airborne && st.p_vz[hc] < 0.6;
      a_hand = [0, 0, airborne ? -1 : 1, release ? 1 : -1, enc(s_shot, sp.shot_vmin, sp.shot_vmax),
        enc(el, sp.shot_elev_min, sp.shot_elev_max), 0, 0];
    } else if (do_pass) {
      // pass: flat to the receiver's chest
      const r = recv[bj];
      const dp = dist2(r, me);
      const v_p = clip(4.0 + 1.1 * dp, 6.0, 13.0);
      const e_p = 0.5 * Math.asin(clip((G * dp) / v_p ** 2, 0, 1));
      const dirp = [(r[0] - me[0]) / (dp + 1e-9), (r[1] - me[1]) / (dp + 1e-9)];
      const vw = [v_p * Math.cos(e_p) * dirp[0], v_p * Math.cos(e_p) * dirp[1], v_p * Math.sin(e_p)];
      a_hand = throw_([0, 0, 0, 0, 0, 0, 0, 0], vw, [vel[hc][0], vel[hc][1], 0], sp.touch_vmin, sp.touch_vmax_low,
        sp.elev_min, sp.elev_max);
      a_hand[3] = 0.25;
      a_hand[2] = -1;
    } else {
      // drive: at the rim (or out past the arc to clear), bending away from the nearest defender
      const away = mul(unit(sub(me, near)), clip((1.6 - min(d_def)) / 1.6, 0, 1));
      const out = SPOTS[argmin(SPOTS.map((q) => dist2(q, me) - dist2(q, near)))];
      // layups from in front of the rim: under it, the ball can't drop through the ring
      const front = me[0] < sp.basket_x - 0.3;
      const lay = front ? add(basket, mul(unit(sub(me, basket)), 1.2)) : [sp.basket_x - 1.2, sign(me[1] + 1e-3) * 0.8];
      const goal = clearing ? out : lay;
      let d_dir = unit(add(unit(sub(goal, me)), mul(away, 0.9)));
      if (style !== null) {
        // a defender square in the way: go round him (to the side he isn't on, else the strong hand),
        // rather than push him back in a straight line
        const g = unit(sub(goal, me));
        const rel = sub(near, me);
        const lat = g[0] * rel[1] - g[1] * rel[0];         // > 0: he is on the left of the line
        const side = Math.abs(lat) > 0.05 ? -sign(lat) : st.body[hc][2] < 0 ? 1.0 : -1.0;
        const in_way = (dot(rel, g) > 0 ? 1 : 0) * clip((1.6 - min(d_def)) / 1.0, 0, 1);
        d_dir = unit(add(d_dir, mul([-g[1], g[0]], 1.2 * in_way * side)));
      }
      const stay = clearing && !te.inside_arc(sp, me[0], me[1]);      // cleared on the next substep
      a_hand = [stay ? 0 : d_dir[0], stay ? 0 : d_dir[1], -1, -0.25, 0, 0, 0, 0];
    }
  }

  // --- offence off the ball: the two most spread spots, by the cheapest assignment
  const lead = we_hold ? hc - team * N : chaser;
  const o1 = (lead + 1) % N, o2 = (lead + 2) % N;
  const ref = we_hold ? me : ball2;
  let best = Infinity, ba = 0, bb = 0;
  for (let a = 0; a < SPOTS.length; a++) {
    for (let b = 0; b < SPOTS.length; b++) {
      const sa = SPOTS[a], sb = SPOTS[b];
      const cost = dist2(me_pos[o1], sa) + dist2(me_pos[o2], sb) - 2.0 * Math.min(dist2(sa, ref), 5.0)
        - 2.0 * Math.min(dist2(sb, ref), 5.0) - 1.0 * Math.min(dist2(sa, sb), 7.0) + (a === b ? 100.0 : 0.0);
      if (cost < best) {
        best = cost;
        ba = a;
        bb = b;
      }
    }
  }
  const off_t = j_.map((j) => (j === lead ? me_pos[j] : j === o1 ? SPOTS[ba] : SPOTS[bb]));
  if (style !== null) {
    // a teammate driving: the one further from him cuts along the baseline to the far side of the
    // basket (a dump-off target); the other keeps the spacing
    const driving = we_hold && !st.bb_hold && !clearing && d_rim < 6.0;
    const far_m = dist2(me_pos[o1], me) > dist2(me_pos[o2], me) ? o1 : o2;
    if (driving) off_t[far_m] = [sp.basket_x - 0.7, -(me[1] >= 0 ? 1 : -1) * 2.3];
  }

  // --- defence: man-to-man, help on a drive
  const man = opp.map((i) => pos[i]);
  const to_b = man.map((p) => sub(basket, p));
  const d_man = to_b.map(norm);
  const on_ball = opp.map((i) => i === h);
  const gm = S('def_pressure', 1.5, 1.0, 0.5);
  const sag = S('def_pressure', 0.45, 0.3, 0.15);
  const def_t = j_.map((k) => (on_ball[k] ? add(man[k], mul(unit(to_b[k]), d_man[k] > 8.0 ? 1.6 * gm : 0.9 * gm))
    : add(add(man[k], mul(to_b[k], sag)), mul(sub(ref, man[k]), 0.2))));
  const guard_of_h = clip(hc - (1 - team) * N, 0, N - 1);
  const beaten = they_hold && d_rim < 3.5 && dist2(me_pos[guard_of_h], basket) > d_rim + 0.3;
  const mid = [(me[0] + basket[0]) / 2, (me[1] + basket[1]) / 2];
  const helper = argmin(j_.map((j) => (on_ball[j] ? 1e3 : dist2(me_pos[j], mid))));
  if (beaten) def_t[helper] = add(basket, unit(sub(me, basket)));

  // --- rebounds: two crash, one stays back; defenders box out their man
  // the farthest stays back, unless he is clearly the tallest: then the next farthest
  const d_bk = me_pos.map((p) => dist2(p, basket));
  const h_mine = mine.map((i) => st.body[i][0]);
  const tall = j_.map((j) => j === argmax(h_mine) && max(h_mine) - min(h_mine) > 0.03);
  const key = j_.map((j) => (tall[j] ? -1.0 : d_bk[j]));
  const far_one = argmax(key);
  let crash = j_.map((j) => (j === far_one ? [-2.5, 0.0] : j === (far_one + 1) % N ? [sp.basket_x - 1.0, 1.3] : [sp.basket_x - 1.0, -1.3]));
  if (style !== null) {
    // 0-3 crash (the nearest first, a clearly tallest player always), the rest get back
    const n_crash = Math.floor(style[STYLES.basketball.indexOf('crash_boards')] * 2.999 + 0.5);
    const order = j_.slice().sort((a, b) => key[a] - key[b] || a - b);
    const rank: number[] = [];
    order.forEach((j, r) => (rank[j] = r));
    const c_spots = [[sp.basket_x - 1.0, 1.3], [sp.basket_x - 1.0, -1.3], [sp.basket_x - 1.8, 0.0]];
    const b_spots = [[-2.5, 0.0], [-1.0, 4.5], [-1.0, -4.5]];
    crash = j_.map((j) => (rank[j] < n_crash ? c_spots[rank[j]] : b_spots[Math.max(rank[j] - n_crash, 0)]));
  }
  let box = j_.map((k) => add(basket, mul(unit(sub(man[k], basket)), Math.min(d_man[k] * 0.6, 1.8))));
  if (style !== null) {
    // all three of theirs on the glass, nobody back: our furthest man leaks out to the top for the outlet
    const leak = d_man.every((d) => d < 3.5);
    const far = argmax(d_bk);
    if (leak) box = box.map((b, j) => (j === far ? [-3.2, 0.0] : b));
  }
  const lx = sp.half - sp.p_r, ly = sp.hw - sp.p_r;
  const targets = j_.map((j) => {
    let t = attack ? (rebounding ? crash[j] : off_t[j]) : rebounding ? box[j] : def_t[j];
    if (chase_on && j === chaser) t = p_int[mine[chaser]];
    return [clip(t[0], -lx, lx), clip(t[1], -ly, ly)];
  });
  const near_ball = me_pos.map((p) => dist2(ball2, p));
  const active = j_.map((j) => (chase_on && j === chaser) || rebounding || !attack);     // defenders keep with their man
  let des = steer(sp, targets, me_pos, style, active, near_ball);
  if (style !== null) {
    // a defender who just reached (steal or block) is off balance for the attempt's cool-down
    des = des.map((d, j) => (!attack && st.p_recover[mine[j]] > 0 && pz[mine[j]] <= 0.0
      ? mul(d, Math.min(1, OFF_BALANCE / (norm(d) + 1e-9))) : d));
  }

  // defenders reach for the ball now and then, and jump at a shooter's jump
  const p_steal = S('def_pressure', 0.03, 0.15, 0.35);
  return j_.map((j) => {
    if (we_hold && j === hc - team * N && a_hand) return a_hand;
    const steal = they_hold && near_ball[j] < sp.steal_r * 0.9 + 0.9 * ar[mine[j]] && rng.bernoulli(p_steal);
    const shooter_up = they_hold && pz[hc] > 0.05 && dist2(me_pos[j], me) < 1.5;
    const block = free && st.shot_live && !attack && near_ball[j] < 1.5;
    return [des[j][0], des[j][1], shooter_up && pz[mine[j]] <= 0.0 ? 1 : -1, steal || block ? 1 : -1, 0, 0, 0, 0];
  });
}
