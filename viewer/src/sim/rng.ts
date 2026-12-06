// Seeded random numbers for the simulator (the JAX sim's keys become one stream per match).
// The parity checks swap in CONSTANT: uniform 0.5 and normal 0, the same values the Python dump
// patches into jax.random, so both sims make identical choices.

export interface Rng {
  uniform(lo?: number, hi?: number): number;
  normal(): number;
  bernoulli(p: number): boolean;
}

// splitmix32 spreads a seed over the generator's state, so neighbouring seeds give unrelated streams
function splitmix(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x9e3779b9) | 0;
    let z = s;
    z = Math.imul(z ^ (z >>> 16), 0x21f0aaad);
    z = Math.imul(z ^ (z >>> 15), 0x735a2d97);
    return (z ^ (z >>> 15)) >>> 0;
  };
}

/** A stream from a number (any integer, also beyond 32 bits) or a string. */
export function seeded(seed: number | string): Rng {
  let h = 0x811c9dc5;                     // FNV-1a over the seed's text: ids and big numbers alike
  for (const ch of String(seed)) h = Math.imul(h ^ ch.charCodeAt(0), 0x01000193);
  const mix = splitmix(h);
  // sfc32: small, fast and good enough for games
  let a = mix(), b = mix(), c = mix(), d = mix();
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
