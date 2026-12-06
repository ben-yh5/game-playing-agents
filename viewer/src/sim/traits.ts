// Human body traits, a port of sim/traits.py (which has the sources): a body is [height m, arm span m,
// hand (+1 right, -1 left, 0 none), reaction s, misread, fatigue, agility].
import type { Rng } from './rng';

export const H_REF = 1.75;
export const DIM = 7;
export const DEFAULT = [H_REF, H_REF, 0.0, 0.0, 0.0, 0.0, 1.0];   // no hand side, perfect perception, tireless
export const REACTION = [0.20, 0.025, 0.13, 0.30];   // mean, sd, min, max (s)
export const MISREAD = [0.5, 0.08, 0.25, 0.8];       // mean, sd, min, max (m per s of flight left)
export const FATIGUE = [0.25, 0.08, 0.05, 0.5];      // mean, sd, min, max (share of top speed lost when tired)
export const AGILITY = [1.0, 0.06, 0.8, 1.2];        // mean, sd, min, max (times the sport's top speed and acceleration)
const MEN = [1.753, 0.075];
const WOMEN = [1.618, 0.071];
const APE = [1.00, 0.025];
const LEFT_SHARE = 0.106;
export const ARM_FRAC = 0.39;    // shoulder-to-fingertip ~ (span - shoulder width) / 2 ~ 0.39 x span

const clip = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
const draw = (rng: Rng, [m, s, lo, hi]: number[]) => clip(m + s * rng.normal(), lo, hi);

/** n bodies from the adult population (half men, half women). */
export function sample(rng: Rng, n: number): number[][] {
  const out = [];
  for (let i = 0; i < n; i++) {
    const [m, s] = rng.uniform() < 0.5 ? MEN : WOMEN;
    const h = m + s * rng.normal();
    const span = h * (APE[0] + APE[1] * rng.normal());
    const hand = rng.uniform() < LEFT_SHARE ? -1 : 1;
    out.push([h, span, hand, draw(rng, REACTION), draw(rng, MISREAD), draw(rng, FATIGUE), draw(rng, AGILITY)]);
  }
  return out;
}

/** A short body (height, span, hand, ...) completed with the default body's later traits. */
export const pad = (b: number[]) => [...b, ...DEFAULT.slice(b.length)];
