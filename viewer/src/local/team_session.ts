// Live team-sport matches (soccer_3v3, volleyball, basketball): a port of TeamSession in server/app.py.
import { seeded, type Rng } from '../sim/rng';
import { make_score, type Score } from '../sim/scoring';
import * as te from '../sim/team_env';
import * as ts from '../sim/team_scripted';
import { TEAM_SPORTS, type TeamSport } from '../sim/team_sports';
import * as tr from '../sim/traits';
import type { Bot, Ev, Frame } from '../types';
import * as B from './bots';
import { player_label, POST_MATCH, POST_POINT, style_words, type Advancing, type MatchInfo } from './session';

const deg = (r: number) => (r * 180) / Math.PI;
const norm = (v: number[]) => Math.hypot(v[0], v[1], v[2]);

interface Flags {
  serve: boolean; block: boolean; catch: boolean; tackle: boolean; release: boolean; shot: boolean; steal: boolean; after?: string;
}

/** A label for a team-sport contact; the viewer also picks the animation from it. */
function classify_team(sp: TeamSport, team: number, contact: number[], vel: number[], pz: number, n_touch: number, incoming: number, ev: Flags) {
  const speed = norm(vel);
  const m = team === 0 ? 1.0 : -1.0;
  const elev = deg(Math.atan2(vel[2], Math.hypot(vel[0], vel[1])));
  if (sp.kind === 'basketball') {
    if (ev.steal) return 'steal';
    if (ev.block) return 'block';
    if (ev.shot) {
      if (Math.hypot(contact[0] - sp.basket_x, contact[1]) < 1.8) return 'layup';
      return pz > 0.1 ? 'jump shot' : 'set shot';
    }
    if (ev.catch) return ev.after!;
    return elev < -8 ? 'bounce pass' : elev > 25 ? 'lob pass' : 'pass';
  }
  if (sp.kind === 'soccer') {
    if (ev.catch) return incoming > 8 ? 'save' : 'catch';
    if (ev.release) return 'throw';
    if (ev.tackle) return 'tackle';
    if (contact[2] > 1.2) return 'header';
    if (speed < 4.5) return 'touch';
    const vx = vel[0] * m, vy = vel[1] * m, x = contact[0] * m, y = contact[1] * m;
    if (vx > 1 && speed > 12 && Math.abs(y + (vy * (sp.half - x)) / vx) < sp.goal_w / 2 + 0.5) return 'shot';
    return elev > 20 ? 'chip' : speed > 17 ? 'clearance' : 'pass';
  }
  if (ev.serve) return pz > 0.1 ? 'jump serve' : 'float serve';
  if (ev.block) return 'block';
  const air = pz > 0.05;
  if (n_touch === 3 || air) return air ? (speed > 13 ? 'spike' : 'shot') : 'free ball';
  if (n_touch === 2) return vel[0] * m > 3 ? 'shot' : contact[2] > 1.8 ? 'set' : 'bump set';   // over on two, or a set
  return incoming > 12 ? 'dig' : 'pass';
}

export class TeamSession implements Advancing {
  sp: TeamSport;
  rng: Rng;
  team_style: (number[] | null)[];
  body: number[][];
  styles: (string | null)[];
  names: string[];
  rosters: (string[] | null)[];
  clock = 0.0;
  score!: Score;
  st!: te.State;
  wait = 0;
  pending: Ev[] = [];
  // the rally so far
  seq: [number, number] = [-1, 0];        // (team of the last touch, its consecutive touches)
  bv_prev = [0, 0, 0];
  lunge = new Map<number, number>();       // player -> time its tackle started
  thrown: [string | null, number] = [null, -1];   // basketball: the last shot or pass in the air ("shot"/"pass", team)

  constructor(sport: string, public agent_ids: string[], public bots: (Bot | null)[], seed: number) {
    this.sp = TEAM_SPORTS[sport];
    this.rng = seeded(seed);
    this.team_style = bots.map((b) => (b ? B.style(b, sport) : null));
    // every player has a body: a bot's own, the baseline bot's sampled from the adult population
    this.body = bots.flatMap((b) => (b ? B.bodies(b) : tr.sample(this.rng, this.sp.n)));
    const names = ts.STYLES[this.sp.kind];
    this.styles = this.team_style.map((s) => (s ? style_words(names, s) : null));
    this.names = bots.map(player_label);
    // each team's players by name (the baseline bot's are just numbered)
    this.rosters = bots.map((b) => (b?.players ? b.players.map((p) => p.name) : null));
    this.new_match();
  }

  match_info(): MatchInfo {
    return { sport: this.sp.name, agents: this.agent_ids, score: this.score.display(), bodies: this.body,
      names: this.names, styles: this.styles, rosters: this.rosters, bots: this.bots };
  }

  private new_match() {
    this.score = make_score(this.sp.name, true);
    this.st = te.with_bodies(this.sp, te.init_state(this.sp, this.rng), this.body);
    this.wait = 0.0;
    this.rally_reset();
    this.pending = [this.serve_event()];
  }

  private rally_reset() {
    this.seq = [-1, 0];
    this.bv_prev = [0, 0, 0];
    this.lunge.clear();
    this.thrown = [null, -1];
  }

  private serve_event(): Ev {
    return { type: 'serve', t: this.clock, server: this.st.kick_team, player: this.st.server, side: 1, attempt: 0 };
  }

  private actions() {
    const over = this.st.phase === te.OVER;
    return [0, 1].flatMap((t) => (over ? ts.idle_action(this.sp)
      : ts.team_action(this.sp, this.st, t, this.rng, this.team_style[t] ?? undefined)));
  }

  advance(n: number): [Frame[], Ev[]] {
    const sp = this.sp;
    const N = sp.n, P = 2 * sp.n;
    const frames: Frame[] = [], events = this.pending;
    this.pending = [];
    while (frames.length < n) {
      if (this.st.phase === te.OVER) {
        this.wait += te.DECISION_DT;
        if (this.wait >= (this.score.winner !== null ? POST_MATCH : POST_POINT)) {
          if (this.score.winner !== null) {
            this.new_match();
            events.push(this.pending.pop()!);
          } else {
            this.st = this.score.new_set ? te.start_point(sp, this.st, this.score.set_first!) : te.next_point(sp, this.st);
            this.wait = 0.0;
            this.rally_reset();
            events.push(this.serve_event());
          }
        }
      }
      let holder_before = this.st.holder;
      const { st, frames: fr, evs } = te.step(sp, this.st, this.actions(), this.rng, true);
      this.st = st;
      for (let k = 0; k < te.SUBSTEPS; k++) {
        this.clock += te.DT;
        const t = Math.round(this.clock * 1e5) / 1e5;
        const f = fr[k], ev = evs[k], bp = f.ball_pos, bv = f.ball_vel, hold = f.holder;
        for (let i = 0; i < P; i++)
          if (ev.tackle[i]) {
            this.lunge.set(i, t);
            events.push({ type: 'tackle', t, player: i, pos: bp });
          }
        for (let i = 0; i < P; i++) {
          if (!ev.touch[i]) continue;
          const team = Math.floor(i / N);
          const [last_team, cnt] = this.seq;
          const serve = ev.serve;
          this.seq = [team, serve ? 3 : last_team === team ? cnt + 1 : 1];
          const flags: Flags = {
            serve, block: ev.block[i], catch: ev.catch[i], tackle: t - (this.lunge.get(i) ?? -9.0) < te.TACKLE_LUNGE + 0.01,
            release: holder_before === i && hold < 0, shot: ev.shot[i], steal: ev.steal[i],
          };
          if (sp.kind === 'basketball') {
            const [what, by] = this.thrown;
            flags.after = what === 'shot' ? 'rebound' : what === 'pass' && by !== team ? 'steal' : 'catch';
            if (flags.catch || flags.steal) this.thrown = [null, -1];
            else if (!flags.block) this.thrown = [flags.shot ? 'shot' : 'pass', team];
          }
          events.push({ type: 'hit', t, player: i, team, serve, speed: ev.launch_speed, pos: bp, vel: bv,
            kind: classify_team(sp, team, bp, bv, f.p_z[i], this.seq[1], norm(this.bv_prev), flags) });
          if (flags.release) holder_before = -1;
        }
        if (hold >= 0) holder_before = hold;
        this.bv_prev = bv;
        if (ev.bounce && (sp.kind === 'volleyball' || sp.kind === 'basketball'))
          events.push({ type: 'bounce', t, pos: bp, in: Math.abs(bp[0]) <= sp.half && Math.abs(bp[1]) <= sp.hw });
        for (const name of ['net', 'post', 'wall'] as const) if (ev[name]) events.push({ type: name, t, pos: bp });
        if (ev.point_end) {
          const w = st.winner;
          const reason = te.REASONS[st.reason];
          this.score.point(w, reason);
          events.push({ type: 'point', t, winner: w, reason, score: this.score.display() as any });
          if (this.score.winner !== null) events.push({ type: 'match_over', t, winner: this.score.winner });
          this.wait = 0.0;
        }
        if ((k + 1) % te.FRAME_EVERY === 0) {
          const fm: Frame = { t, b: bp, bv, bs: [0, 0, 0], ph: f.phase, pred: st.pred, hold,
            p: Array.from({ length: P }, (_, i) => [f.p_pos[i][0], f.p_pos[i][1], f.p_z[i], f.p_vel[i][0], f.p_vel[i][1], f.p_touch[i]]) };
          if (sp.kind === 'soccer' || sp.kind === 'basketball') fm.clk = Math.round(st.clock * 100) / 100;
          if (sp.kind === 'basketball') {
            fm.sc = Math.round(st.shot_clock * 100) / 100;
            fm.dr = hold >= 0 && !st.bb_hold;
          }
          frames.push(fm);
        }
      }
    }
    return [frames, events];
  }
}
