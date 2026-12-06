// Live matches: a port of the match sessions in server/app.py. A session plays a short match and
// hands out 60 Hz frames and events as the viewer pulls them; at the end it starts the next match.
// Everything comes from the seed, so the same bots and seed play the same match again (tournament
// replays are replayed, not stored).
import * as env from '../sim/env';
import { seeded, type Rng } from '../sim/rng';
import { make_score, type Score } from '../sim/scoring';
import * as scripted from '../sim/scripted';
import { SPORTS, type Sport } from '../sim/sports';
import * as tr from '../sim/traits';
import type { Bot, Ev, Frame } from '../types';
import * as B from './bots';

export const POST_POINT = 1.6;      // seconds to keep simulating after a point before the next serve
export const POST_MATCH = 4.0;

// how a style reads in words: (low end, high end) per trait; others read "low/high <trait>"
const STYLE_WORDS: Record<string, [string, string]> = {
  aggression: ['patient', 'aggressive'], power: ['soft hands', 'big hitter'],
  margin: ['paints the lines', 'safe margins'], touch: ['deep game', 'touch player'],
  width: ['down the middle', 'wide angles'], position: ['baseliner', 'net rusher'],
  pressing: ['sits back', 'presses high'], directness: ['patient build-up', 'direct'],
  shooting_range: ['shoots close', 'shoots from range'], line_height: ['deep line', 'high line'],
  dribbling: ['passes', 'dribbles'], serve_power: ['soft serves', 'big serves'], risk: ['safe', 'risky'],
  attack_power: ['shots and tips', 'hard spikes'], defense_depth: ['defends up', 'defends deep'],
  three_point: ['attacks the rim', 'shoots threes'], pace: ['slow', 'fast'], passing: ['isolation', 'ball movement'],
  def_pressure: ['sags off', 'pressures'], crash_boards: ['gets back', 'crashes the boards'],
};

/** The k most distinctive traits of a style, in words ('aggressive, net rusher'). */
export function style_words(names: string[], style: number[], k = 3) {
  const order = names.map((_, j) => j).sort((a, b) => Math.abs(style[b] - 0.5) - Math.abs(style[a] - 0.5));
  const words = [];
  for (const j of order.slice(0, k))
    if (Math.abs(style[j] - 0.5) >= 0.15) {
      const t = names[j].replace(/_/g, ' ');
      const [lo, hi] = STYLE_WORDS[names[j]] ?? [`low ${t}`, `high ${t}`];
      words.push(style[j] > 0.5 ? hi : lo);
    }
  return words.join(', ') || 'all-rounder';
}

/** How a player is shown: 'Name · age', a team by its name (null is the baseline bot). */
export const player_label = (bot: Bot | null) => (bot === null ? 'Baseline bot' : B.label(bot));

const deg = (r: number) => (r * 180) / Math.PI;

/** A human-readable label for a shot (for display only). */
function classify(sp: Sport, i: number, contact: number[], vel: number[], spin: number[], landing: number[], serve: boolean, volley: boolean) {
  const m = i === 0 ? 1.0 : -1.0;
  const speed = Math.hypot(vel[0], vel[1], vel[2]);
  const vh = Math.hypot(vel[0], vel[1]);
  const elev = deg(Math.atan2(vel[2], vh));
  const depth = landing[0] * m;             // distance past the net
  const near_net = Math.abs(contact[0]) < 2.5;
  const w = (spin[0] * -vel[1] + spin[1] * vel[0]) / (vh + 1e-9);
  if (sp.name === 'badminton') {
    if (serve) return depth < 3.5 ? 'short serve' : 'long serve';
    if (elev < -5) return near_net ? 'net kill' : speed > 35 ? 'smash' : 'drive';
    if (depth < 2.8) return near_net ? 'net shot' : 'drop';
    if (elev > 25 && depth > 4.5) return contact[2] > 1.7 ? 'clear' : 'lift';
    return 'drive';
  }
  if (sp.name === 'table_tennis') {
    if (serve) return w < -100 ? 'backspin serve' : w > 100 ? 'topspin serve' : 'serve';
    if (volley) return 'volley';            // struck before the bounce: obstruction, a lost point
    const h = contact[2] - sp.table_z;
    const back = Math.abs(contact[0]) - sp.half;   // how far behind the end line it was met
    if (speed > 16 && h > 0.3 && elev < 10) return 'smash';
    if (elev > 30 && back > 1.0) return 'lob';
    if (w < -150 && back > 0.8) return 'chop';
    if (w < -100) return 'push';
    if (w > 100 && back < -0.3 && speed < 12) return 'flick';   // attacked over the table
    if (w > 450) return 'loop';
    if (w > 150) return 'topspin';
    return back < 0.5 && speed < 12 ? 'block' : 'drive';
  }
  if (serve) return 'serve';
  if (volley) return 'volley';
  if (elev > 22) return 'lob';
  if (depth < 4.5 && speed < 22) return 'drop shot';
  return w > 120 ? 'topspin' : w < -30 ? 'slice' : 'flat';
}

export interface MatchInfo {
  sport: string; agents: string[]; score: unknown; bodies: unknown; names: string[]; styles: (string | null)[];
  rosters: (string[] | null)[] | null; bots: (Bot | null)[];
}

export interface Advancing {
  match_info(): MatchInfo;
  advance(n: number): [Frame[], Ev[]];
}

/** A racket-sport match between two bots (null: the baseline bot, with a random human body). */
export class Session implements Advancing {
  sp: Sport;
  rng: Rng;
  agents: { style: number[] | null; body: number[] }[];
  styles: (string | null)[];
  names: string[];
  clock = 0.0;
  score!: Score;
  st!: env.State;
  wait = 0;
  bounced = false;
  pending: Ev[] = [];

  constructor(sport: string, public agent_ids: string[], public bots: (Bot | null)[], seed: number) {
    this.sp = SPORTS[sport];
    this.rng = seeded(seed);
    this.agents = bots.map((b) => (b === null ? { style: null, body: tr.sample(this.rng, 1)[0] }
      : { style: B.style(b, sport), body: B.bodies(b)[0] }));
    this.styles = this.agents.map((a) => (a.style ? style_words(scripted.STYLE, a.style) : null));
    this.names = bots.map(player_label);
    this.new_match();
  }

  match_info(): MatchInfo {
    return { sport: this.sp.name, agents: this.agent_ids, score: this.score.display(), bodies: this.agents.map((a) => a.body),
      names: this.names, styles: this.styles, rosters: null, bots: this.bots };
  }

  private start() {
    this.st = env._update_pred(this.sp, env.start_point(this.sp, this.st, this.score.server!, this.score.side!));
  }

  private new_match() {
    this.score = make_score(this.sp.name, true);
    this.st = env.with_bodies(env.init_state(this.sp, this.score.server!, this.score.side!), this.agents.map((a) => a.body));
    this.start();
    this.wait = 0.0;
    this.bounced = false;
    this.pending = [this.serve_event()];
  }

  private serve_event(): Ev {
    return { type: 'serve', t: this.clock, server: this.st.server, side: this.st.side, attempt: this.st.attempt };
  }

  private actions() {
    if (this.st.phase === env.OVER) return [0, 1].map(() => [0, 0, 0, -1, 0, 0, 0, 0]);
    return this.agents.map((a, i) => scripted.action(this.sp, this.st, i, this.rng, a.style ?? undefined));
  }

  advance(n: number): [Frame[], Ev[]] {
    const sp = this.sp;
    const frames: Frame[] = [], events = this.pending;
    this.pending = [];
    while (frames.length < n) {
      if (this.st.phase === env.OVER) {
        this.wait += env.DECISION_DT;
        if (this.wait >= (this.score.winner !== null ? POST_MATCH : POST_POINT)) {
          if (this.score.winner !== null) this.new_match();
          else {
            this.start();
            this.wait = 0.0;
            this.bounced = false;
          }
          events.push(this.pending.length ? this.pending.pop()! : this.serve_event());
        }
      }
      const prev_phase = this.st.phase;
      const { st, frames: fr, evs } = env.step(sp, this.st, this.actions(), this.rng, true);
      this.st = st;
      for (let k = 0; k < env.SUBSTEPS; k++) {
        this.clock += env.DT;
        const t = Math.round(this.clock * 1e5) / 1e5;
        const f = fr[k], ev = evs[k], bp = f.ball_pos;
        for (const i of [0, 1])
          if (ev.hit[i]) {
            const [x, y] = env.predict_landing(sp, bp, f.ball_vel, f.ball_spin);
            events.push({ type: 'hit', t, player: i, serve: ev.serve, speed: ev.launch_speed, pos: bp, landing: [x, y],
              kind: classify(sp, i, bp, f.ball_vel, f.ball_spin, [x, y], ev.serve, !ev.serve && !this.bounced && !sp.floor_stops) });
            this.bounced = false;
          }
        if (ev.bounce) {
          this.bounced = true;
          const inside = Math.abs(bp[0]) <= sp.half && Math.abs(bp[1]) <= sp.hw && bp[2] > sp.table_z;
          events.push({ type: 'bounce', t, pos: bp, in: inside });
        }
        for (const name of ['net', 'cord', 'fault', 'let'] as const) if (ev[name]) events.push({ type: name, t, pos: bp });
        if (ev.point_end) {
          const w = st.winner;
          this.score.point(w);
          events.push({ type: 'point', t, winner: w, reason: env.REASONS[st.reason], score: this.score.display() as any });
          if (this.score.winner !== null) events.push({ type: 'match_over', t, winner: this.score.winner });
          this.wait = 0.0;
        }
        if ((k + 1) % env.FRAME_EVERY === 0)
          frames.push({ t, b: bp, bv: f.ball_vel, bs: f.ball_spin, ph: f.phase, pred: st.pred,
            p: [0, 1].map((i) => [f.p_pos[i][0], f.p_pos[i][1], f.p_z[i], f.p_vel[i][0], f.p_vel[i][1], f.p_swing[i]]) });
      }
      if (prev_phase === env.PAUSE && st.phase === env.SERVE) events.push(this.serve_event());
    }
    return [frames, events];
  }
}
