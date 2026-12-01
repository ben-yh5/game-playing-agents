// Racket strokes, checked without a browser: plays rallies of each sport's strokes through the real
// Figure and fails if the arm or racket goes into the torso (or the racket through the head), the
// racket misses the ball, the wrist bends further than a wrist can, the hand jumps, or (table tennis)
// the bat shows the wrong rubber at contact (red on forehands, black on backhands).
// Run: npm run check:strokes
import * as THREE from 'three';
import { Figure, type HitCue } from '../src/figure';

const dt = 1 / 60;
const fwd = new THREE.Vector3(0, 0, 1);
const UPV = new THREE.Vector3(0, 1, 0);
const axes = (q: THREE.Quaternion) => [1, 2, 3].map((k) => new THREE.Vector3(+(k === 1), +(k === 2), +(k === 3)).applyQuaternion(q));
let failed = false;
const fail = (m: string) => {
  failed = true;
  console.log('FAIL', m);
};

// per sport: shots (where the ball is met: across to the racket side, forward, height; serve; the
// server's label), rallies of them, the racket (handle below the hand, hand to the strings' middle,
// length) and the wrist's limit
type Shot = { at: [number, number, number]; serve?: boolean; kind?: string };
const SPORTS: Record<string, { shots: Record<string, Shot>; seqs: string[]; gaps: number[]; grip: number; reach: number; len: number; wrist: number }> = {
  // F forehand, B backhand, S serve (struck beside the table), L a low ball (below the table top),
  // (every spot is within reach from where the player stands: an arm too short misses whatever the pose)
  // P a forehand push and Q a backhand push over the table
  table_tennis: {
    shots: { F: { at: [0.5, 0.45, 0.95] }, B: { at: [-0.1, 0.4, 0.95] }, S: { at: [0.25, 0.3, 1.0], serve: true }, L: { at: [0.35, 0.35, 0.6] },
      P: { at: [0.15, 0.7, 0.85], kind: 'push' }, Q: { at: [-0.1, 0.6, 0.85], kind: 'push' } },
    seqs: ['FBFFBBFBFB', 'FFFF', 'BBBB', 'SFBS', 'LLFL', 'PQPFQB'], gaps: [1.0, 0.8], grip: 0.06, reach: 0.12, len: 0.26, wrist: 0.75,
  },
  // F/B topspin forehand and two-handed backhand, C backhand slice, V/W forehand and backhand volleys,
  // O serve, M smash, L lob, D drop shot
  tennis: {
    shots: { F: { at: [0.4, 0.7, 0.95], kind: 'topspin' }, B: { at: [-0.4, 0.7, 0.95], kind: 'topspin' }, C: { at: [-0.4, 0.7, 0.8], kind: 'slice' },
      V: { at: [0.3, 0.85, 1.0], kind: 'volley' }, W: { at: [-0.3, 0.85, 1.0], kind: 'volley' }, O: { at: [0.0, 0.45, 2.35], serve: true, kind: 'serve' },
      M: { at: [0.1, 0.45, 2.3], kind: 'smash' }, L: { at: [0.3, 0.7, 0.7], kind: 'lob' }, D: { at: [0.4, 0.7, 0.8], kind: 'drop shot' } },
    seqs: ['FBFBFB', 'FFFF', 'BBBB', 'OFBV', 'CBFC', 'VWVW', 'MLDF'], gaps: [1.6, 1.3], grip: 0.05, reach: 0.41, len: 0.66, wrist: 1.0,
  },
  // O clear, M smash, D drop, F/B drives, N net shot, L lift (backhand side), S short serve, G long serve
  badminton: {
    shots: { O: { at: [0.25, 0.3, 2.05], kind: 'clear' }, M: { at: [0.25, 0.3, 2.0], kind: 'smash' }, D: { at: [0.2, 0.25, 2.05], kind: 'drop' },
      F: { at: [0.5, 0.4, 1.65], kind: 'drive' }, B: { at: [-0.3, 0.4, 1.65], kind: 'drive' }, N: { at: [0.2, 0.85, 1.15], kind: 'net shot' },
      L: { at: [0.45, 0.6, 1.1], kind: 'lift' }, S: { at: [0.0, 0.38, 1.0], serve: true, kind: 'short serve' },
      G: { at: [0.2, 0.45, 0.85], serve: true, kind: 'long serve' } },
    seqs: ['OMDO', 'FBFB', 'SNLO', 'GOFB', 'NLNL', 'MBNF'], gaps: [1.2, 1.0], grip: 0.05, reach: 0.45, len: 0.64, wrist: 1.1,
  },
};

for (const [sport, cfg] of Object.entries(SPORTS))
  for (const hand of [1, -1])
    for (const seq of cfg.seqs)
      for (const gap of cfg.gaps) {
        const f: any = new Figure('#e4572e', sport, { height: 1.75, span: 1.75, hand });
        const right = new THREE.Vector3().crossVectors(fwd, UPV).multiplyScalar(hand);
        const at = ([side, forward, h]: number[]) => new THREE.Vector3().addScaledVector(right, side).addScaledVector(fwd, forward).setY(h);
        const hits = [...seq].map((c, i) => ({ t: 1 + i * gap, c, shot: cfg.shots[c], pos: at(cfg.shots[c].at) }));
        const cue = (T: number): HitCue | null => {
          const next = hits.find((h) => h.t > T && h.t - T < 1.0);
          const prev = [...hits].reverse().find((h) => h.t <= T && h.t > T - 0.8);
          const e = next && (!prev || next.t - T < T - prev.t) ? next : prev;
          return e ? { dt: e.t - T, pos: e.pos, serve: !!e.shot.serve, kind: e.shot.kind ?? '' } : null;
        };
        let worst = 0, lastH: THREE.Vector3 | null = null, lastV: THREE.Vector3 | null = null, maxDv = 0, maxWrist = 0, maxMiss = 0, where = '', missAt = '';
        for (let T = 0; T < hits[hits.length - 1].t + 0.6; T += dt) {
          f.update(dt, new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(0, 0, 4), cue(T), sport, null);
          const torso: THREE.Mesh = f.bones.torso.mesh;
          const [tx, ty, tz] = axes(torso.quaternion);
          const inside = (p: THREE.Vector3, rad: number) => {
            const d = p.clone().sub(torso.position);
            if (Math.abs(d.dot(ty)) > 0.34) return 0;
            return Math.max(0, 1 - Math.hypot(d.dot(tx) / (0.1875 + rad), d.dot(tz) / (0.1125 + rad)));
          };
          const seg = (m: THREE.Mesh, rad: number, len: number, from: number) => {
            const [, y] = axes(m.quaternion);
            let w = 0;
            for (let k = from; k <= 1; k += 0.25) w = Math.max(w, inside(m.position.clone().addScaledVector(y, k * len / 2), rad));
            return w;
          };
          const [, by, bz] = axes(f.racket.quaternion);
          const [, fy] = axes(f.bones.foreR.mesh.quaternion);
          maxWrist = Math.max(maxWrist, Math.acos(Math.min(1, fy.dot(by))));
          const parts: Record<string, number> = {
            // (an upper arm hanging at the side may touch the torso, as a real one does: its middle must stay out)
            'upper arm': seg(f.bones.upperR.mesh, 0, 0.29, 0.25), forearm: seg(f.bones.foreR.mesh, 0.04, 0.27, -1),
            'free upper arm': seg(f.bones.upperL.mesh, 0, 0.29, 0.25), 'free forearm': seg(f.bones.foreL.mesh, 0.04, 0.27, -1), racket: 0, 'racket in the head': 0 };
          for (let k = 0; k <= 1; k += 0.1) {
            const p = f.racket.position.clone().addScaledVector(by, cfg.grip + 0.04 + k * (cfg.len - cfg.grip - 0.04));
            parts.racket = Math.max(parts.racket, inside(p, 0.01));
            parts['racket in the head'] = Math.max(parts['racket in the head'], 1 - p.distanceTo(f.head.position) / 0.13);
          }
          for (const [part, w] of Object.entries(parts))
            if (w > worst) {
              worst = w;
              const near = hits.reduce((a, h) => (Math.abs(h.t - T) < Math.abs(a.t - T) ? h : a));
              where = `${part}, ${near.c} ${(T - near.t).toFixed(2)} s from contact`;
              if (process.env.VERBOSE) {
                const rel = (p: THREE.Vector3) => { const d = p.clone().sub(torso.position); return `across ${d.dot(tx).toFixed(2)} front ${d.dot(tz).toFixed(2)} up ${d.dot(ty).toFixed(2)}`; };
                where += ` [elbow ${rel(f.bones.foreR.mesh.position.clone().addScaledVector(fy, -0.135))}; hand ${rel(f.hands[1].position)}]`;
              }
            }
          const h = f.hands[1].position.clone();
          if (lastH) {
            const v = h.clone().sub(lastH).divideScalar(dt);
            if (lastV) maxDv = Math.max(maxDv, v.distanceTo(lastV));
            lastV = v;
          }
          lastH = h;
          for (const hit of hits)
            if (Math.abs(T - hit.t) < dt / 2) {
              const mid = f.racket.position.clone().addScaledVector(by, cfg.grip + cfg.reach);
              const miss = mid.distanceTo(hit.pos);
              if (miss > maxMiss) [maxMiss, missAt] = [miss, hit.c];
              if (sport !== 'table_tennis') continue;
              const toward = bz.dot(fwd);
              // (a push opens the face under the ball: its rubber only has to lean toward the net)
              const lean = 'PQ'.includes(hit.c) ? 0.1 : 0.3;
              if ('FP'.includes(hit.c) ? toward < lean : 'BQ'.includes(hit.c) ? toward > -lean : false) fail(`${hand > 0 ? 'righty' : 'lefty'} ${seq} @${gap}: ${hit.c} contact shows the wrong rubber (red . net = ${toward.toFixed(2)})`);
            }
        }
        const tag = `${sport} ${hand > 0 ? 'righty' : 'lefty'} ${seq} every ${gap} s`;
        if (worst > 0.02) fail(`${tag}: ${where}: ${worst.toFixed(2)} into the body`);
        // a shakehand grip holds the bat about in line with the forearm; a racket grip lets the wrist lay it back further
        if (maxWrist > cfg.wrist + 0.05) fail(`${tag}: the racket is ${Math.round(maxWrist * 57.3)} degrees off the forearm (no wrist bends that far)`);
        // a swing speeds the hand up over several frames; a snap changes its speed in one
        if (maxDv > 6) fail(`${tag}: the hand's speed jumped ${maxDv.toFixed(1)} m/s in one frame`);
        if (maxMiss > 0.1) fail(`${tag}: the racket's middle is ${maxMiss.toFixed(2)} m from the ball at ${missAt}'s contact`);
        console.log(`${tag}: into the body ${worst.toFixed(2)}, hand speed jump ${maxDv.toFixed(1)} m/s, wrist ${Math.round(maxWrist * 57.3)} deg, miss ${maxMiss.toFixed(2)} m`);
      }
// a new point places the players somewhere else at once: both feet are planted there, no striding across
{
  const f: any = new Figure('#e4572e', 'table_tennis', { height: 1.75, span: 1.75, hand: 1 });
  const opp = new THREE.Vector3(0, 0, 4);
  for (let i = 0; i < 60; i++) f.update(dt, new THREE.Vector3(1.5, 0, -0.5), new THREE.Vector3(), opp, null, 'table_tennis', null);
  let worstFoot = 0;
  for (let i = 0; i < 20; i++) {
    f.update(dt, new THREE.Vector3(-0.3, 0, 0.4), new THREE.Vector3(), opp, null, 'table_tennis', null);
    for (const foot of f.feet) worstFoot = Math.max(worstFoot, Math.hypot(foot.pos.x + 0.3, foot.pos.z - 0.4), foot.pos.y * 4);
  }
  if (worstFoot > 0.4) fail(`after being placed for a new point a foot is ${worstFoot.toFixed(2)} m away or lifted`);
  console.log(`new point: feet within ${worstFoot.toFixed(2)} m of the new spot`);
}
process.exit(failed ? 1 : 0);
