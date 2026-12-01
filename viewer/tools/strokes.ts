// Table tennis strokes, checked without a browser: plays rallies of forehands and backhands through
// the real Figure and fails if the arm or bat goes into the torso, the bat shows the wrong rubber at
// contact (red on forehands, black on backhands), or the hand jumps.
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

for (const hand of [1, -1])
  for (const seq of ['FBFFBBFBFB', 'FFFF', 'BBBB', 'SFBS', 'LLFL', 'PQPFQB'])
    for (const gap of [1.0, 0.8]) {
      const f: any = new Figure('#e4572e', 'table_tennis', { height: 1.75, span: 1.75, hand });
      const right = new THREE.Vector3().crossVectors(fwd, UPV).multiplyScalar(hand);
      const at = (side: number, forward: number, h: number) => new THREE.Vector3().addScaledVector(right, side).addScaledVector(fwd, forward).setY(h);
      // F forehand, B backhand, S serve (struck beside the table), L a low ball (below the table top),
      // P a forehand push and Q a backhand push over the table
      const spot = { F: at(0.5, 0.45, 0.95), B: at(-0.1, 0.4, 0.95), S: at(0.25, 0.3, 1.0), L: at(0.35, 0.35, 0.6),
        P: at(0.15, 0.7, 0.85), Q: at(-0.1, 0.7, 0.85) };
      const hits = [...seq].map((c, i) => ({ t: 1 + i * gap, kind: c, pos: spot[c as keyof typeof spot] }));
      const cue = (T: number): HitCue | null => {
        const next = hits.find((h) => h.t > T && h.t - T < 0.6);
        const prev = [...hits].reverse().find((h) => h.t <= T && h.t > T - 0.8);
        const e = next && (!prev || next.t - T < T - prev.t) ? next : prev;
        return e ? { dt: e.t - T, pos: e.pos, serve: e.kind === 'S', kind: 'PQ'.includes(e.kind) ? 'push' : '' } : null;
      };
      let worst = 0, lastH: THREE.Vector3 | null = null, lastV: THREE.Vector3 | null = null, maxDv = 0, maxWrist = 0, where = '';
      for (let T = 0; T < hits[hits.length - 1].t + 0.6; T += dt) {
        f.update(dt, new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(0, 0, 4), cue(T), 'table_tennis', null);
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
          'free upper arm': seg(f.bones.upperL.mesh, 0, 0.29, 0.25), 'free forearm': seg(f.bones.foreL.mesh, 0.04, 0.27, -1), bat: 0 };
        for (let k = 0; k <= 1; k += 0.2) parts.bat = Math.max(parts.bat, inside(f.racket.position.clone().addScaledVector(by, 0.1 + k * 0.15), 0.01));
        for (const [part, w] of Object.entries(parts))
          if (w > worst) {
            worst = w;
            const c = cue(T);
            const near = hits.reduce((a, h) => (Math.abs(h.t - T) < Math.abs(a.t - T) ? h : a));
            where = `${part}, ${near.kind} ${(T - near.t).toFixed(2)} s from contact`;
            if (process.env.VERBOSE) {
              const rel = (p: THREE.Vector3) => { const d = p.clone().sub(torso.position); return `across ${d.dot(tx).toFixed(2)} front ${d.dot(tz).toFixed(2)} up ${d.dot(ty).toFixed(2)}`; };
              const [, fy] = axes(f.bones.foreR.mesh.quaternion);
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
            const toward = bz.dot(fwd);
            // (a push opens the face under the ball: its rubber only has to lean toward the net)
            const lean = 'PQ'.includes(hit.kind) ? 0.1 : 0.3;
            if ('FP'.includes(hit.kind) ? toward < lean : 'BQ'.includes(hit.kind) ? toward > -lean : false) fail(`${hand > 0 ? 'righty' : 'lefty'} ${seq} @${gap}: ${hit.kind} contact shows the wrong rubber (red . net = ${toward.toFixed(2)})`);
          }
      }
      const tag = `${hand > 0 ? 'righty' : 'lefty'} ${seq} every ${gap} s`;
      if (worst > 0.02) fail(`${tag}: ${where}: ${worst.toFixed(2)} into the torso`);
      // a swing speeds the hand up over several frames; a snap changes its speed in one
      // a shakehand grip holds the bat about in line with the forearm; the wrist bends it ~45 degrees at most
      if (maxWrist > 0.8) fail(`${tag}: the bat is ${Math.round(maxWrist * 57.3)} degrees off the forearm (no wrist bends that far)`);
      if (maxDv > 6) fail(`${tag}: the hand's speed jumped ${maxDv.toFixed(1)} m/s in one frame`);
      console.log(`${tag}: deepest into the torso ${worst.toFixed(2)}, biggest one-frame change in hand speed ${maxDv.toFixed(1)} m/s, wrist at most ${Math.round(maxWrist * 57.3)} degrees`);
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
