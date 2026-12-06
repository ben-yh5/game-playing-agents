// Seeded random numbers for the simulator (the JAX sim's keys become one stream per match).
// The parity checks swap in CONSTANT: uniform 0.5 and normal 0, the same values the Python dump
// patches into jax.random, so both sims make identical choices.

export interface Rng {
  uniform(lo?: number, hi?: number): number;
  normal(): number;
  bernoulli(p: number): boolean;
}

// sfc32: small, fast and good enough for games
export function seeded(seed: number): Rng {
  let a = 0x9e3779b9, b = 0x243f6a88, c = 0xb7e15162, d = seed >>> 0;
  const next = () => {
    a >>>= 0; b >>>= 0; c >>>= 0; d >>>= 0;
    const t = (a + b) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    d = (d + 1) | 0;
    const r = (t + d) | 0;
    c = (c + r) | 0;
    return (r >>> 0) / 4294967296;
  };
  for (let i = 0; i < 15; i++) next();
  let spare: number | null = null;
  return {
    uniform: (lo = 0, hi = 1) => lo + (hi - lo) * next(),
    normal: () => {
      if (spare !== null) {
        const s = spare;
        spare = null;
        return s;
      }
      let u = 0;
      while (u === 0) u = next();
      const r = Math.sqrt(-2 * Math.log(u)), th = 2 * Math.PI * next();
      spare = r * Math.sin(th);
      return r * Math.cos(th);
    },
    bernoulli(p) {
      return this.uniform() < p;
    },
  };
}

export const CONSTANT: Rng = {
  uniform: (lo = 0, hi = 1) => lo + (hi - lo) * 0.5,
  normal: () => 0,
  bernoulli: (p) => 0.5 < p,
};
