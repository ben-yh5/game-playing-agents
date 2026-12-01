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
  for (const seq of ['FBFFBBFBFB', 'FFFF', 'BBBB'])
    for (const gap of [1.0, 0.8]) {
      const f: any = new Figure('#e4572e', 'table_tennis', { height: 1.75, span: 1.75, hand });
      const right = new THREE.Vector3().crossVectors(fwd, UPV).multiplyScalar(hand);
      const at = (side: number, forward: number, h: number) => new THREE.Vector3().addScaledVector(right, side).addScaledVector(fwd, forward).setY(h);
      const hits = [...seq].map((c, i) => ({ t: 1 + i * gap, kind: c, pos: c === 'F' ? at(0.5, 0.45, 0.95) : at(-0.1, 0.4, 0.95) }));
      const cue = (T: number): HitCue | null => {
        const next = hits.find((h) => h.t > T && h.t - T < 0.6);
        const prev = [...hits].reverse().find((h) => h.t <= T && h.t > T - 0.8);
        const e = next && (!prev || next.t - T < T - prev.t) ? next : prev;
        return e ? { dt: e.t - T, pos: e.pos, serve: false } : null;
      };
      let worst = 0, lastH: THREE.Vector3 | null = null, lastV: THREE.Vector3 | null = null, maxDv = 0;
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
        let w = Math.max(seg(f.bones.upperR.mesh, 0.045, 0.29, 0.25), seg(f.bones.foreR.mesh, 0.04, 0.27, -1),
          seg(f.bones.upperL.mesh, 0.045, 0.29, 0.25), seg(f.bones.foreL.mesh, 0.04, 0.27, -1));
        for (let k = 0; k <= 1; k += 0.2) w = Math.max(w, inside(f.racket.position.clone().addScaledVector(by, 0.1 + k * 0.15), 0.01));
        worst = Math.max(worst, w);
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
            if (hit.kind === 'F' ? toward < 0.5 : toward > -0.5) fail(`${hand > 0 ? 'righty' : 'lefty'} ${seq} @${gap}: ${hit.kind} contact shows the wrong rubber (red . net = ${toward.toFixed(2)})`);
          }
      }
      const tag = `${hand > 0 ? 'righty' : 'lefty'} ${seq} every ${gap} s`;
      if (worst > 0.02) fail(`${tag}: arm or bat ${worst.toFixed(2)} into the torso`);
      // a swing speeds the hand up over several frames; a snap changes its speed in one
      if (maxDv > 6) fail(`${tag}: the hand's speed jumped ${maxDv.toFixed(1)} m/s in one frame`);
      console.log(`${tag}: deepest into the torso ${worst.toFixed(2)}, biggest one-frame change in hand speed ${maxDv.toFixed(1)} m/s`);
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
