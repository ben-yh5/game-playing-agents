// Procedural sound effects (Web Audio, no audio files): every sound is synthesised
// into a buffer at start-up, played through a 3D panner at the event's position, and
// heard from the camera. A generated room impulse gives the indoor-hall reverb.
// Ball contacts, bounces, net, shoe squeaks and soft applause; no voices.
import * as THREE from 'three';

type Synth = (t: number, rnd: () => number) => number;

let RATE = 48000;            // replaced by the audio device's rate at start-up

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
}

/** damped sine partial */
const ring = (f: number, decay: number, a = 1) => (t: number) => a * Math.sin(2 * Math.PI * f * t) * Math.exp(-t / decay);

/** one-pole filtered noise, fast attack, exponential decay */
function noiseBurst(decay: number, lowpass: number, highpass = 0) {
  let lp = 0;
  let hpPrev = 0;
  let hp = 0;
  const a = 1 - Math.exp((-2 * Math.PI * lowpass) / RATE);
  const b = highpass ? Math.exp((-2 * Math.PI * highpass) / RATE) : 0;
  return (t: number, rnd: () => number) => {
    lp += a * (rnd() - lp);
    if (highpass) {
      hp = b * (hp + lp - hpPrev);
      hpPrev = lp;
    }
    return (highpass ? hp : lp) * Math.exp(-t / decay);
  };
}

const mix = (...parts: Synth[]): Synth => (t, r) => parts.reduce((s, p) => s + p(t, r), 0);

// each sound: [duration seconds, synth factory]; factories are re-run per variant
const RECIPES: Record<string, [number, () => Synth]> = {
  // tennis: string-bed "thock" with a body ring
  tennisHit: [0.12, () => mix(noiseBurst(0.006, 4000, 300), ring(430, 0.02, 0.6), ring(980, 0.01, 0.25))],
  tennisBounce: [0.1, () => mix(noiseBurst(0.004, 2500, 120), ring(210, 0.018, 0.7), ring(520, 0.008, 0.2))],
  // badminton: crisp high "thwick"; the shuttle lands with a soft tap
  shuttleHit: [0.08, () => mix(noiseBurst(0.004, 9000, 2500), ring(1350, 0.008, 0.35), ring(2600, 0.005, 0.2))],
  shuttleLand: [0.06, () => mix(noiseBurst(0.004, 3000, 400), ring(700, 0.006, 0.15))],
  // pickleball: hollow plastic "pock"
  pickleHit: [0.1, () => mix(noiseBurst(0.003, 5000, 600), ring(1050, 0.02, 0.8), ring(1880, 0.012, 0.35))],
  pickleBounce: [0.08, () => mix(noiseBurst(0.003, 3500, 300), ring(760, 0.015, 0.6), ring(1400, 0.008, 0.2))],
  // table tennis: light celluloid "tock", a woody table tick, a duller floor tap
  ttHit: [0.07, () => mix(noiseBurst(0.002, 9000, 1500), ring(2300, 0.01, 0.6), ring(3600, 0.006, 0.3))],
  ttTable: [0.08, () => mix(noiseBurst(0.002, 7000, 1000), ring(1650, 0.012, 0.6), ring(420, 0.02, 0.35))],
  ttFloor: [0.06, () => mix(noiseBurst(0.002, 4000, 600), ring(950, 0.01, 0.4))],
  // team sports: a kick is a low thump, a volleyball contact a flat slap
  kick: [0.14, () => mix(noiseBurst(0.01, 1800, 60), ring(120, 0.035, 0.9), ring(310, 0.015, 0.3))],
  volleyHit: [0.12, () => mix(noiseBurst(0.012, 3500, 500), ring(280, 0.025, 0.5))],
  ballThud: [0.12, () => mix(noiseBurst(0.008, 1500, 50), ring(95, 0.04, 0.7))],
  // net: a short rustle; a cord touch adds a click
  net: [0.3, () => {
    const n = noiseBurst(0.09, 1400, 250);
    return (t, r) => n(t, r) * (0.6 + 0.4 * Math.sin(2 * Math.PI * 28 * t));
  }],
  cord: [0.2, () => {
    const rustle = noiseBurst(0.05, 1400, 300);
    return mix(noiseBurst(0.002, 8000, 2000), ring(1900, 0.01, 0.3), (t, r) => 0.5 * rustle(t, r));
  }],
  // sneaker squeak on a hard court: a chirp with fast vibrato
  squeak: [0.16, () => (t) => {
    const env = Math.sin(Math.PI * Math.min(t / 0.16, 1)) ** 2;
    const f = 1700 + 900 * (t / 0.16) + 120 * Math.sin(2 * Math.PI * 45 * t);
    return 0.25 * env * Math.sin(2 * Math.PI * f * t + 3 * Math.sin(2 * Math.PI * 90 * t));
  }],
  // one hand clap (applause is many of these)
  clap: [0.06, () => mix(noiseBurst(0.008, 3200, 700), noiseBurst(0.02, 1800, 400))],
};

const VARIANTS = 4;

export class Sound {
  enabled = true;
  private ctx: AudioContext | null = null;
  private out!: GainNode;
  private wet!: GainNode;
  private buffers = new Map<string, AudioBuffer[]>();
  private squeakCool = [0, 0];

  /** browsers only allow audio after a user gesture */
  start() {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') this.ctx.resume();
      return;
    }
    const ctx = new AudioContext();
    this.ctx = ctx;
    RATE = ctx.sampleRate;
    this.out = ctx.createGain();
    this.out.gain.value = this.enabled ? 0.8 : 0;
    const comp = ctx.createDynamicsCompressor();
    this.out.connect(comp).connect(ctx.destination);

    // indoor hall: generated impulse response (decaying stereo noise)
    const ir = ctx.createBuffer(2, Math.floor(RATE * 1.4), RATE);
    for (let ch = 0; ch < 2; ch++) {
      const d = ir.getChannelData(ch);
      const r = rng(17 + ch);
      for (let i = 0; i < d.length; i++) d[i] = r() * Math.exp(-(i / RATE) * 4.2) * 0.5;
    }
    const verb = ctx.createConvolver();
    verb.buffer = ir;
    this.wet = ctx.createGain();
    this.wet.gain.value = 0.22;
    this.wet.connect(verb).connect(this.out);

    for (const [name, [dur, make]] of Object.entries(RECIPES)) {
      const list: AudioBuffer[] = [];
      for (let v = 0; v < VARIANTS; v++) {
        const buf = ctx.createBuffer(1, Math.floor(RATE * dur), RATE);
        const d = buf.getChannelData(0);
        const synth = make();
        const r = rng(name.length * 977 + v * 131);
        let peak = 1e-6;
        for (let i = 0; i < d.length; i++) {
          const t = i / RATE;
          const fade = Math.min(1, (dur - t) / 0.01);           // avoid a click at the end
          d[i] = synth(t, r) * Math.min(1, t / 0.0005) * fade;
          peak = Math.max(peak, Math.abs(d[i]));
        }
        for (let i = 0; i < d.length; i++) d[i] /= peak;
        list.push(buf);
      }
      this.buffers.set(name, list);
    }
  }

  setEnabled(on: boolean) {
    this.enabled = on;
    if (this.ctx) this.out.gain.setTargetAtTime(on ? 0.8 : 0, this.ctx.currentTime, 0.05);
  }

  /** the camera is the listener */
  setListener(cam: THREE.Camera) {
    const ctx = this.ctx;
    if (!ctx) return;
    const l = ctx.listener;
    const p = cam.getWorldPosition(new THREE.Vector3());
    const f = cam.getWorldDirection(new THREE.Vector3());
    const u = new THREE.Vector3(0, 1, 0).applyQuaternion(cam.getWorldQuaternion(new THREE.Quaternion()));
    const t = ctx.currentTime;
    if (l.positionX) {
      l.positionX.setTargetAtTime(p.x, t, 0.02);
      l.positionY.setTargetAtTime(p.y, t, 0.02);
      l.positionZ.setTargetAtTime(p.z, t, 0.02);
      l.forwardX.setTargetAtTime(f.x, t, 0.02);
      l.forwardY.setTargetAtTime(f.y, t, 0.02);
      l.forwardZ.setTargetAtTime(f.z, t, 0.02);
      l.upX.setTargetAtTime(u.x, t, 0.02);
      l.upY.setTargetAtTime(u.y, t, 0.02);
      l.upZ.setTargetAtTime(u.z, t, 0.02);
    } else {
      l.setPosition(p.x, p.y, p.z);
      l.setOrientation(f.x, f.y, f.z, u.x, u.y, u.z);
    }
  }

  /** play a named sound at a point (three coords) */
  play(name: string, at: THREE.Vector3, gain = 1, rate = 1, delay = 0) {
    const ctx = this.ctx;
    const list = this.buffers.get(name);
    if (!ctx || !list || !this.enabled || ctx.state !== 'running') return;
    const src = ctx.createBufferSource();
    src.buffer = list[Math.floor(Math.random() * list.length)];
    src.playbackRate.value = rate * (0.96 + Math.random() * 0.08);
    const g = ctx.createGain();
    g.gain.value = gain;
    const pan = ctx.createPanner();
    pan.panningModel = 'HRTF';
    pan.distanceModel = 'inverse';
    pan.refDistance = 4;
    pan.rolloffFactor = 0.9;
    pan.positionX.value = at.x;
    pan.positionY.value = at.y;
    pan.positionZ.value = at.z;
    src.connect(g).connect(pan);
    pan.connect(this.out);
    pan.connect(this.wet);
    src.start(ctx.currentTime + delay);
  }

  /** soft applause from around the court after a point */
  applause(center: THREE.Vector3, strength: number) {
    const n = Math.round(18 + 40 * strength);
    for (let i = 0; i < n; i++) {
      const at = center.clone().add(new THREE.Vector3((Math.random() - 0.5) * 30, 2, (Math.random() - 0.5) * 24));
      const start = 0.25 + Math.random() * (0.6 + 1.6 * strength);
      this.play('clap', at, 0.12 + 0.1 * Math.random(), 0.8 + Math.random() * 0.5, start);
    }
  }

  /** occasional shoe squeak when a player brakes or cuts hard */
  maybeSqueak(i: number, at: THREE.Vector3, accel: number, dt: number) {
    this.squeakCool[i] = Math.max(0, this.squeakCool[i] - dt);
    if (accel > 7 && this.squeakCool[i] === 0 && Math.random() < 0.35) {
      this.play('squeak', at, 0.35, 0.9 + Math.random() * 0.3);
      this.squeakCool[i] = 0.7;
    }
  }
}

/** which sounds a sport uses */
export function soundsFor(sport: string) {
  if (sport === 'tennis') return { hit: 'tennisHit', bounce: 'tennisBounce', squeak: true };
  if (sport === 'badminton') return { hit: 'shuttleHit', bounce: 'shuttleLand', squeak: true };
  if (sport === 'pickleball') return { hit: 'pickleHit', bounce: 'pickleBounce', squeak: true };
  if (sport === 'table_tennis') return { hit: 'ttHit', bounce: 'ttTable', squeak: false };
  if (sport.startsWith('soccer')) return { hit: 'kick', bounce: 'ballThud', squeak: true };
  if (sport.startsWith('volleyball')) return { hit: 'volleyHit', bounce: 'ballThud', squeak: false };
  return { hit: 'tennisHit', bounce: 'tennisBounce', squeak: false };
}
