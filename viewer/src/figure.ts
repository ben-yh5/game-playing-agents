// Mannequin player driven by a small procedural rig:
// feet plant and step toward where the body is heading, legs and arms are solved
// with two-bone IK, the torso turns into the shot, and the racket meets the ball
// at the real contact point (known ahead of time from the buffered hit events).
import * as THREE from 'three';
import { C, matte, shadows } from './look';

const UP = new THREE.Vector3(0, 1, 0);
const THIGH = 0.44;
const SHIN = 0.44;
const ANKLE = 0.06;
const UPPER = 0.29;
const FORE = 0.27;
const TORSO = 0.5;          // pelvis to shoulder line
const SHOULDER = 0.19;      // half shoulder width
const HIP = 0.1;            // half hip width
const STAND = ANKLE + THIGH + SHIN - 0.02;

export interface HitCue {
  dt: number;               // contact time minus now (>0 upcoming, <0 just happened)
  pos: THREE.Vector3;       // contact point (three coords)
  serve: boolean;
}

type Swing = 'forehand' | 'backhand' | 'overhead' | 'under';
interface Key { hand: THREE.Vector3; dir: THREE.Vector3 }

const ease = (t: number) => t * t * (3 - 2 * t);
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

/** Two-bone IK: places the middle joint given root, target, lengths and a pole direction. */
function ik(root: THREE.Vector3, target: THREE.Vector3, l1: number, l2: number, pole: THREE.Vector3,
            joint: THREE.Vector3, end: THREE.Vector3) {
  const d = target.clone().sub(root);
  const dist = clamp(d.length(), Math.abs(l1 - l2) + 1e-3, l1 + l2 - 1e-4);
  const dir = d.lengthSq() > 1e-9 ? d.normalize() : new THREE.Vector3(0, -1, 0);
  end.copy(root).addScaledVector(dir, dist);
  const cosA = clamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1);
  const bend = pole.clone().addScaledVector(dir, -pole.dot(dir));
  if (bend.lengthSq() < 1e-8) bend.set(1, 0, 0).addScaledVector(dir, -dir.x);
  bend.normalize();
  joint.copy(root).addScaledVector(dir, cosA * l1).addScaledVector(bend, Math.sqrt(1 - cosA * cosA) * l1);
}

/** A capsule of fixed length that is placed between two points. */
class Bone {
  mesh: THREE.Mesh;
  constructor(r: number, len: number, color: string, sx = 1, sz = 1) {
    const geo = new THREE.CapsuleGeometry(r, Math.max(len - 2 * r, 0.01), 4, 12);
    geo.scale(sx, 1, sz);
    this.mesh = new THREE.Mesh(geo, matte(color));
  }
  place(a: THREE.Vector3, b: THREE.Vector3, facing?: THREE.Vector3) {
    this.mesh.position.copy(a).add(b).multiplyScalar(0.5);
    const y = b.clone().sub(a).normalize();
    if (facing) {
      const z = facing.clone().addScaledVector(y, -facing.dot(y)).normalize();
      const x = new THREE.Vector3().crossVectors(y, z);
      this.mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
    } else {
      this.mesh.quaternion.setFromUnitVectors(UP, y);
    }
  }
}

interface Foot {
  pos: THREE.Vector3;
  from: THREE.Vector3;
  to: THREE.Vector3;
  t: number;
  dur: number;
  stepping: boolean;
}

export class Figure {
  root = new THREE.Group();
  private bones: Record<string, Bone> = {};
  private head: THREE.Mesh;
  private hands: THREE.Mesh[];
  private shoes: THREE.Mesh[];
  private racket: THREE.Group;
  private racketLen: number;
  private feet: Foot[] = [];
  private yaw = 0;
  /** horizontal facing direction (three coords), updated every frame */
  facing = new THREE.Vector3(0, 0, 1);
  private ready = false;
  private phase = 0;

  constructor(shirt: string, sport: string) {
    const b = (name: string, bone: Bone) => {
      this.bones[name] = bone;
      this.root.add(bone.mesh);
    };
    b('torso', new Bone(0.15, TORSO + 0.08, shirt, 1.25, 0.75));
    b('hips', new Bone(0.13, 0.22, C.shorts, 1.45, 0.9));
    b('neck', new Bone(0.045, 0.14, C.skin));
    for (const s of ['L', 'R']) {
      b(`thigh${s}`, new Bone(0.075, THIGH, C.shorts));
      b(`shin${s}`, new Bone(0.058, SHIN, C.skin));
      b(`upper${s}`, new Bone(0.05, UPPER, shirt));
      b(`fore${s}`, new Bone(0.042, FORE, C.skin));
    }
    this.head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 20, 14), matte(C.skin));
    this.head.scale.set(1, 1.12, 1.05);
    this.hands = [0, 1].map(() => new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 8), matte(C.skin)));
    this.shoes = [0, 1].map(() => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), matte(C.shoe));
      m.scale.set(0.065, 0.045, 0.13);
      return m;
    });
    const tennis = sport === 'tennis';
    const pickle = sport === 'pickleball';
    const tt = sport === 'table_tennis';
    this.racketLen = tennis ? 0.66 : pickle ? 0.42 : tt ? 0.26 : 0.64;
    this.racket = pickle ? this.buildPaddle() : tt ? this.buildBat() : this.buildRacket(tennis);
    this.root.add(this.head, ...this.hands, ...this.shoes, this.racket);
    shadows(this.root);
  }

  /** where this player's eyes are (for the first-person camera) */
  eye(out = new THREE.Vector3()) {
    return out.copy(this.head.position).addScaledVector(this.facing, 0.08).setY(this.head.position.y + 0.03);
  }

  /** hide the head and neck so a first-person camera doesn't see the inside of them */
  setFirstPerson(on: boolean) {
    this.head.visible = !on;
    this.bones.neck.mesh.visible = !on;
  }

    private buildRacket(tennis: boolean) {
    // long axis along +Y from the grip, string face normal along +Z
    const g = new THREE.Group();
    const handle = tennis ? 0.3 : 0.38;
    const headR = tennis ? 0.13 : 0.1;
    const shaft = new THREE.Mesh(
      new THREE.CylinderGeometry(tennis ? 0.016 : 0.006, tennis ? 0.016 : 0.009, handle, 8), matte(C.racket));
    shaft.position.y = handle / 2;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(headR, tennis ? 0.012 : 0.007, 6, 24), matte(C.racket));
    ring.scale.set(1, 1.22, 1);
    ring.position.y = handle + headR * 1.22;
    const strings = new THREE.Mesh(new THREE.CircleGeometry(headR, 24), new THREE.MeshStandardMaterial({
      color: C.strings, roughness: 1, transparent: true, opacity: 0.55, side: THREE.DoubleSide,
    }));
    strings.scale.copy(ring.scale);
    strings.position.copy(ring.position);
    g.add(shaft, ring, strings);
    return g;
  }

  private buildPaddle() {
    // solid paddle, 16 x 8 in (length + width within the 24 in limit): handle + rounded face
    const g = new THREE.Group();
    const handle = 0.13;
    const W = 0.2;
    const L = 0.28;
    const r = 0.07;
    const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.017, handle, 10), matte(C.racket));
    grip.position.y = handle / 2;
    const shape = new THREE.Shape();
    shape.moveTo(-W / 2, 0);
    shape.lineTo(W / 2, 0);
    shape.lineTo(W / 2, L - r);
    shape.quadraticCurveTo(W / 2, L, W / 2 - r, L);
    shape.lineTo(-W / 2 + r, L);
    shape.quadraticCurveTo(-W / 2, L, -W / 2, L - r);
    shape.closePath();
    const geo = new THREE.ExtrudeGeometry(shape, { depth: 0.014, bevelEnabled: false, curveSegments: 6 });
    geo.translate(0, handle, -0.007);
    g.add(grip, new THREE.Mesh(geo, matte(C.paddle)));
    return g;
  }

  private buildBat() {
    // table tennis bat: ~10 cm handle, 15.8 x 15 cm wooden blade, red rubber on one side and
    // black on the other (ITTF Law 2.4.6)
    const g = new THREE.Group();
    const handle = 0.1;
    const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.012, handle, 10), matte(C.blade));
    grip.scale.set(1, 1, 0.75);
    grip.position.y = handle / 2;
    const shape = new THREE.Shape();
    shape.absellipse(0, 0, 0.075, 0.079, 0, Math.PI * 2, false, 0);
    const blade = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth: 0.006, bevelEnabled: false, curveSegments: 24 }),
      matte(C.blade));
    blade.position.set(0, handle + 0.072, -0.003);
    const face = new THREE.ShapeGeometry(shape, 24);
    const red = new THREE.Mesh(face, matte(C.rubberRed));
    red.position.set(0, handle + 0.072, 0.0035);
    const black = new THREE.Mesh(face, matte(C.rubberBlack));
    black.position.set(0, handle + 0.072, -0.0035);
    black.rotation.y = Math.PI;
    g.add(grip, blade, red, black);
    return g;
  }

  private swingType(cue: HitCue, ground: THREE.Vector3, pelvis: THREE.Vector3, right: THREE.Vector3, tennis: boolean): Swing {
    if (cue.serve) return tennis ? 'overhead' : 'under';
    const h = cue.pos.y - ground.y;
    if (h > 1.9) return 'overhead';
    if (!tennis && h < 0.75) return 'under';
    return cue.pos.clone().sub(pelvis).dot(right) >= 0 ? 'forehand' : 'backhand';
  }

  /**
   * pos: feet position in three coords (y = jump height); vel: horizontal velocity (three x/z);
   * face: point to face (usually the opponent); cue: the nearest swing for this player.
   */
  update(dt: number, pos: THREE.Vector3, vel: THREE.Vector3, face: THREE.Vector3, cue: HitCue | null, sport: string) {
    const tennis = sport === 'tennis';
    const ground = new THREE.Vector3(pos.x, 0, pos.z);
    const speed = Math.hypot(vel.x, vel.z);
    const k = Math.min(speed / 4, 1);
    const air = pos.y > 0.02;

    // ---- facing: toward the opponent, smoothed
    const target = Math.atan2(face.x - pos.x, face.z - pos.z);
    if (!this.ready) this.yaw = target;
    let d = target - this.yaw;
    d = Math.atan2(Math.sin(d), Math.cos(d));
    this.yaw += d * Math.min(1, dt * 6);
    const fwd = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
    this.facing.copy(fwd);
    const right = new THREE.Vector3().crossVectors(fwd, UP);

    // ---- which swing, and where we are in it
    let swing: Swing | null = null;
    let s = 0;                 // seconds relative to contact
    let w = 0;                 // weight around contact (lean / crouch)
    if (cue) {
      s = -cue.dt;
      swing = this.swingType(cue, ground, ground.clone().setY(pos.y + STAND), right, tennis);
      w = Math.exp(-((s / 0.22) ** 2));
    }

    // ---- pelvis and torso
    const toBall = cue ? cue.pos.clone().sub(ground).setY(0) : new THREE.Vector3();
    const far = cue ? clamp(toBall.length() - 0.75, 0, 0.9) : 0;
    const low = cue ? clamp(1.0 - cue.pos.y, 0, 0.6) : 0;
    const crouch = 0.07 + 0.05 * k + w * (0.12 * far + 0.25 * low);
    this.phase += dt * (4 + speed * 2.4);
    const bob = air ? 0 : Math.abs(Math.sin(this.phase)) * 0.025 * k;
    const pelvis = ground.clone().setY(pos.y + STAND - crouch + bob);

    const lean = new THREE.Vector3().addScaledVector(fwd, 0.18 + 0.1 * k).addScaledVector(vel, 0.03);
    if (cue && far > 0) lean.addScaledVector(toBall.clone().normalize(), w * far * 0.7);
    const spine = UP.clone().add(lean).normalize();
    const chest = pelvis.clone().addScaledVector(spine, TORSO);

    // shoulder turn (radians, + turns the chest left)
    let twist = 0;
    if (swing) {
      const TW: Record<Swing, [number, number, number]> = {
        forehand: [-0.9, 0.1, 0.7],
        backhand: [0.8, -0.1, -0.5],
        overhead: [-0.7, 0.0, 0.5],
        under: [-0.3, 0.0, 0.2],
      };
      const [tb, tc, tf] = TW[swing];
      twist = track(s, 0, tb, tc, tf);
    }
    const tq = new THREE.Quaternion().setFromAxisAngle(UP, twist);
    const rTw = right.clone().applyQuaternion(tq);
    const fTw = fwd.clone().applyQuaternion(tq);
    const shL = chest.clone().addScaledVector(rTw, -SHOULDER).addScaledVector(spine, -0.04);
    const shR = chest.clone().addScaledVector(rTw, SHOULDER).addScaledVector(spine, -0.04);
    const hipL = pelvis.clone().addScaledVector(right, -HIP);
    const hipR = pelvis.clone().addScaledVector(right, HIP);

    // ---- feet: plant, and step toward a home under the hips (lunge toward far balls)
    const homes = [-1, 1].map((sd, i) => {
      const h = ground.clone().addScaledVector(right, sd * 0.17).addScaledVector(fwd, i ? 0.06 : -0.06);
      h.addScaledVector(vel, 0.12);
      if (i === 1 && cue && far > 0.15 && s > -0.35 && s < 0.25) {
        h.copy(ground).addScaledVector(toBall.clone().normalize(), Math.min(0.35 + far, 1.0));
      }
      return h;
    });
    if (!this.ready) {
      this.feet = homes.map((h) => ({ pos: h.clone(), from: h.clone(), to: h.clone(), t: 0, dur: 0.2, stepping: false }));
      this.ready = true;
    }
    if (air) {
      this.feet.forEach((f, i) => {
        f.stepping = false;
        f.pos.copy(homes[i]).setY(pos.y + (i ? 0.17 : 0.24));
      });
    } else {
      for (const f of this.feet) if (!f.stepping && f.pos.y > 0) f.pos.y = 0;
      if (!this.feet.some((f) => f.stepping)) {
        const err = this.feet.map((f, i) => f.pos.distanceTo(homes[i]));
        const i = err[0] > err[1] ? 0 : 1;
        if (err[i] > 0.12 + 0.1 * (1 - k)) {
          const f = this.feet[i];
          f.dur = clamp(0.26 - 0.022 * speed, 0.12, 0.26);
          f.from.copy(f.pos);
          f.to.copy(homes[i]).addScaledVector(vel, f.dur * 0.5);
          f.t = 0;
          f.stepping = true;
        }
      }
      for (const f of this.feet) {
        if (!f.stepping) continue;
        f.t += dt;
        const p = Math.min(f.t / f.dur, 1);
        f.pos.lerpVectors(f.from, f.to, ease(p));
        f.pos.y = Math.sin(Math.PI * p) * (0.07 + 0.05 * k);
        if (p >= 1) f.stepping = false;
      }
    }

    // ---- legs
    const joint = new THREE.Vector3();
    const end = new THREE.Vector3();
    [hipL, hipR].forEach((hip, i) => {
      const side = i ? 'R' : 'L';
      const ankle = this.feet[i].pos.clone().setY(this.feet[i].pos.y + ANKLE);
      const pole = fwd.clone().addScaledVector(right, (i ? 1 : -1) * 0.15);
      ik(hip, ankle, THIGH, SHIN, pole, joint, end);
      this.bones[`thigh${side}`].place(hip, joint);
      this.bones[`shin${side}`].place(joint, end);
      const shoe = this.shoes[i];
      shoe.position.copy(end).setY(end.y - ANKLE + 0.045).addScaledVector(fwd, 0.04);
      shoe.rotation.set(0, this.yaw, 0);
    });

    // ---- racket arm: hand position and racket direction from the swing keyframes
    const ready: Key = {
      hand: chest.clone().addScaledVector(fTw, 0.3).addScaledVector(rTw, 0.12).addScaledVector(UP, -0.3),
      dir: UP.clone().multiplyScalar(0.75).addScaledVector(fTw, 0.55).normalize(),
    };
    let cur = ready;
    let elbowPole = rTw.clone().multiplyScalar(0.7).addScaledVector(UP, -0.5).addScaledVector(fTw, -0.2);
    let offHand = chest.clone().addScaledVector(fTw, 0.28).addScaledVector(rTw, -0.02).addScaledVector(UP, -0.25);

    if (swing && cue) {
      const toC = cue.pos.clone().sub(shR);
      const contact: Key = {
        hand: shR.clone().addScaledVector(toC.clone().normalize(),
          clamp(toC.length() - this.racketLen * 0.8, 0.25, UPPER + FORE - 0.01)),
        dir: toC.clone().normalize(),
      };
      const kf = keyframes(swing, chest, pelvis, shR, fwd, right);
      const mix = (a: Key, b: Key, t: number): Key => ({
        hand: a.hand.clone().lerp(b.hand, t),
        dir: a.dir.clone().lerp(b.dir, t).normalize(),
      });
      if (s < -0.55) cur = ready;
      else if (s < -0.2) cur = mix(ready, kf.back, ease((s + 0.55) / 0.35));
      else if (s < 0) cur = mix(kf.back, contact, ((s + 0.2) / 0.2) ** 2);     // accelerate into contact
      else if (s < 0.2) cur = mix(contact, kf.follow, ease(s / 0.2));
      else cur = mix(kf.follow, ready, ease(Math.min((s - 0.2) / 0.5, 1)));
      if (swing === 'overhead') {
        elbowPole = rTw.clone().multiplyScalar(0.6).addScaledVector(UP, 0.3).addScaledVector(fTw, -0.3);
        // off arm points at the ball (or the toss) before the hit
        if (s < 0.05) offHand = shL.clone().addScaledVector(cue.pos.clone().sub(shL).normalize(), 0.52);
      } else if (s < 0.1) {
        offHand = shL.clone()
          .addScaledVector(fTw.clone().multiplyScalar(0.8).addScaledVector(rTw, -0.4).normalize(), 0.45)
          .addScaledVector(UP, -0.12);
      }
    } else if (k > 0.3 && !air) {
      // running: off arm pumps with the legs
      offHand = shL.clone().addScaledVector(UP, -0.42).addScaledVector(fwd, 0.22 * Math.sin(this.phase))
        .addScaledVector(right, -0.05);
    }

    ik(shR, cur.hand, UPPER, FORE, elbowPole, joint, end);
    this.bones.upperR.place(shR, joint);
    this.bones.foreR.place(joint, end);
    this.hands[1].position.copy(end);

    const offPole = rTw.clone().multiplyScalar(-0.6).addScaledVector(UP, -0.6).addScaledVector(fTw, -0.2);
    ik(shL, offHand, UPPER, FORE, offPole, joint, end);
    this.bones.upperL.place(shL, joint);
    this.bones.foreL.place(joint, end);
    this.hands[0].position.copy(end);

    // racket: long axis along the swing direction, string face turned toward the net
    const y = cur.dir.clone();
    let z = fwd.clone().addScaledVector(y, -fwd.dot(y));
    if (z.lengthSq() < 1e-4) z = right.clone().addScaledVector(y, -right.dot(y));
    z.normalize();
    const x = new THREE.Vector3().crossVectors(y, z);
    this.racket.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
    this.racket.position.copy(this.hands[1].position).addScaledVector(y, -0.06);

    // ---- trunk and head
    this.bones.hips.place(pelvis.clone().addScaledVector(UP, -0.08), pelvis.clone().addScaledVector(spine, 0.1), fwd);
    this.bones.torso.place(pelvis.clone().addScaledVector(spine, 0.06), chest.clone().addScaledVector(spine, 0.02), fTw);
    const neckTop = chest.clone().addScaledVector(spine, 0.13);
    this.bones.neck.place(chest, neckTop);
    this.head.position.copy(neckTop).addScaledVector(spine, 0.1);
    this.head.rotation.set(0, this.yaw + twist * 0.4, 0);
  }
}

/** value along a rest -> back -> contact -> follow -> rest timeline (s = seconds from contact) */
function track(s: number, rest: number, back: number, contact: number, follow: number) {
  if (s < -0.55) return rest;
  if (s < -0.2) return rest + (back - rest) * ease((s + 0.55) / 0.35);
  if (s < 0) return back + (contact - back) * ((s + 0.2) / 0.2) ** 2;
  if (s < 0.2) return contact + (follow - contact) * ease(s / 0.2);
  return follow + (rest - follow) * ease(Math.min((s - 0.2) / 0.5, 1));
}

/** backswing and follow-through poses (hand position, racket direction) for each stroke */
function keyframes(sw: Swing, chest: THREE.Vector3, pelvis: THREE.Vector3, shR: THREE.Vector3,
                   f: THREE.Vector3, r: THREE.Vector3): { back: Key; follow: Key } {
  const v = (a: number, b: number, c: number) =>
    new THREE.Vector3().addScaledVector(f, a).addScaledVector(r, b).addScaledVector(UP, c);
  const at = (o: THREE.Vector3, a: number, b: number, c: number) => o.clone().add(v(a, b, c));
  switch (sw) {
    case 'forehand':
      return {
        back: { hand: at(shR, -0.35, 0.3, -0.2), dir: v(-0.8, 0.5, 0.35).normalize() },
        follow: { hand: at(chest, 0.25, -0.3, 0.12), dir: v(0.15, -0.6, 0.75).normalize() },
      };
    case 'backhand':
      return {
        back: { hand: at(chest, -0.15, -0.35, -0.12), dir: v(-0.6, -0.6, 0.35).normalize() },
        follow: { hand: at(shR, 0.15, 0.3, 0.2), dir: v(-0.1, 0.5, 0.8).normalize() },
      };
    case 'overhead':
      return {
        back: { hand: at(shR, -0.05, 0.08, 0.22), dir: v(-0.45, 0.1, -0.85).normalize() },
        follow: { hand: at(pelvis, 0.3, -0.25, 0.15), dir: v(0.35, -0.4, -0.7).normalize() },
      };
    case 'under':
      return {
        back: { hand: at(pelvis, -0.25, 0.35, 0.05), dir: v(-0.6, 0.2, -0.6).normalize() },
        follow: { hand: at(chest, 0.35, 0.1, 0.25), dir: v(0.45, 0.0, 0.85).normalize() },
      };
  }
}
