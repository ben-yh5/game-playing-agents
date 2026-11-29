// Frame/event buffer with a playhead: interpolation, scrubbing, windowed event queries.
import type { Ev, Frame } from './types';

const KEEP = 120; // seconds of history

export interface Sample {
  b: number[];
  bv: number[];
  ph: number;
  p: number[][];
  pred: number[];
  hold: number;       // team sports: keeper (or basketball handler) holding the ball (-1 none)
  clk?: number;       // soccer, basketball match clock
  sc?: number;        // basketball shot clock
  dr?: boolean;       // basketball: the handler dribbles
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const lerpArr = (a: number[], b: number[], t: number) => a.map((x, i) => lerp(x, b[i], t));

export class Playback {
  frames: Frame[] = [];
  events: Ev[] = [];
  T = 0;
  head = 0;           // the furthest the playhead has been: "latest" (frames past it aren't shown yet)
  playing = true;
  speed = 1;
  pending = false;
  started = false;

  reset() {
    this.frames = [];
    this.events = [];
    this.started = false;
    this.pending = false;
  }

  add(frames: Frame[], events: Ev[]) {
    if (!frames.length) return;
    this.frames.push(...frames);
    this.events.push(...events);
    this.events.sort((a, b) => a.t - b.t);
    if (!this.started) {
      this.T = this.head = this.frames[0].t;
      this.started = true;
    }
    const cut = this.newest - KEEP;
    if (this.frames[0].t < cut) {
      const i = this.index(cut);
      this.frames.splice(0, i);
      this.events = this.events.filter((e) => e.t >= cut - 10);
      this.T = Math.max(this.T, this.oldest);
    }
  }

  get oldest() {
    return this.frames.length ? this.frames[0].t : 0;
  }
  get newest() {
    return this.frames.length ? this.frames[this.frames.length - 1].t : 0;
  }

  advance(dt: number) {
    if (this.started && this.playing) this.T = Math.min(this.T + dt * this.speed, this.newest);
    this.head = Math.max(this.head, this.T);
  }

  needMore() {
    return !this.pending && (!this.started || this.newest - this.T < 1.5 + 1.5 * this.speed);
  }

  /** index of the last frame with t <= time */
  index(time: number) {
    let lo = 0;
    let hi = this.frames.length - 1;
    if (hi < 0 || time < this.frames[0].t) return 0;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.frames[mid].t <= time) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  sample(time: number): Sample | null {
    if (!this.frames.length) return null;
    const i = this.index(time);
    const a = this.frames[i];
    const b = this.frames[Math.min(i + 1, this.frames.length - 1)];
    const t = b.t > a.t ? Math.min(1, Math.max(0, (time - a.t) / (b.t - a.t))) : 0;
    // don't interpolate across a teleport (new serve placement)
    const jump = Math.hypot(b.b[0] - a.b[0], b.b[1] - a.b[1], b.b[2] - a.b[2]) > 3;
    const u = jump ? 0 : t;
    return {
      b: lerpArr(a.b, b.b, u),
      bv: lerpArr(a.bv, b.bv, u),
      ph: a.ph,
      p: a.p.map((pa, k) => (jump ? pa : lerpArr(pa, b.p[k], u))),
      pred: a.pred,
      hold: a.hold ?? -1,
      clk: a.clk,
      sc: a.sc,
      dr: a.dr,
    };
  }

  /** events with t0 < t <= t1 */
  between(t0: number, t1: number): Ev[] {
    return this.events.filter((e) => e.t > t0 && e.t <= t1);
  }

  lastBefore<T extends Ev['type']>(type: T, time: number): Extract<Ev, { type: T }> | null {
    for (let i = this.events.length - 1; i >= 0; i--) {
      const e = this.events[i];
      if (e.t <= time && e.type === type) return e as Extract<Ev, { type: T }>;
    }
    return null;
  }

  firstAfter<T extends Ev['type']>(type: T, time: number, pred: (e: Extract<Ev, { type: T }>) => boolean): Extract<Ev, { type: T }> | null {
    for (const e of this.events) {
      if (e.t > time && e.type === type && pred(e as Extract<Ev, { type: T }>)) return e as Extract<Ev, { type: T }>;
    }
    return null;
  }
}
