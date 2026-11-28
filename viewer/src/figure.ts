// Rounded mannequin player with a racket and procedural run / jump / swing animation.
import * as THREE from 'three';
import { C, shadows, toon } from './look';

export type SwingType = 'forehand' | 'backhand' | 'overhead' | 'under';

// racket-arm poses as Euler (x, z, y) in 'YZX' order; arm hangs along -Y, figure faces +Z
type Pose = [number, number, number];
const REST: Pose = [-0.55, -0.28, 0.35];
const POSES: Record<SwingType, { back: Pose; contact: Pose; follow: Pose }> = {
  forehand: { back: [0, -1.45, -1.3], contact: [0, -1.45, 0.9], follow: [-0.4, -1.2, 2.6] },
  backhand: { back: [0, -1.35, 3.9], contact: [0, -1.4, 1.0], follow: [0, -1.3, -0.2] },
  overhead: { back: [-3.5, -0.25, 0], contact: [-2.7, -0.1, 0.2], follow: [-0.4, -0.3, 0.6] },
  under: { back: [0.9, -0.25, 0.2], contact: [-1.0, -0.2, 0.2], follow: [-2.0, -0.2, 0.3] },
};

export interface SwingState {
  type: SwingType;
  stage: 'back' | 'follow';
  p: number;          // 0..1 progress through the stage
}

const ease = (t: number) => t * t * (3 - 2 * t);
const mix = (a: Pose, b: Pose, t: number): Pose => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** Capsule segment of total length len, pivoting at its top end. */
function limb(r: number, len: number, color: string) {
  const geo = new THREE.CapsuleGeometry(r, Math.max(len - 2 * r, 0.01), 4, 10);
  geo.translate(0, -len / 2, 0);
  return new THREE.Mesh(geo, toon(color));
}

function ellipsoid(rx: number, ry: number, rz: number, color: string) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), toon(color));
  m.scale.set(rx, ry, rz);
  return m;
}

export class Figure {
  root = new THREE.Group();
  private body = new THREE.Group();
  private legL: THREE.Mesh;
  private legR: THREE.Mesh;
  private shinL: THREE.Mesh;
  private shinR: THREE.Mesh;
  private armL: THREE.Mesh;
  private armR = new THREE.Group();
  private phase = 0;
  private yaw = 0;
  private yawInit = false;

  constructor(shirt: string, shorts: string, sport: string) {
    this.root.add(this.body);
    const hipY = 0.9;

    // legs: thigh + shin (knee bends while running), rounded shoe
    const legs: THREE.Mesh[] = [];
    const shins: THREE.Mesh[] = [];
    for (const x of [0.1, -0.1]) {
      const thigh = limb(0.08, 0.46, shorts);
      thigh.position.set(x, hipY, 0);
      const shin = limb(0.062, 0.46, C.skin);
      shin.position.y = -0.44;
      const shoe = ellipsoid(0.07, 0.045, 0.13, C.shoe);
      shoe.position.set(0, -0.44, 0.04);
      shin.add(shoe);
      thigh.add(shin);
      this.body.add(thigh);
      legs.push(thigh);
      shins.push(shin);
    }
    [this.legL, this.legR] = legs;
    [this.shinL, this.shinR] = shins;

    const hips = ellipsoid(0.19, 0.12, 0.13, shorts);
    hips.position.y = hipY + 0.02;
    const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.15, 0.28, 4, 12), toon(shirt));
    torso.scale.set(1.2, 1, 0.75);
    torso.position.y = hipY + 0.33;
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.055, 0.1, 10), toon(C.skin));
    neck.position.y = hipY + 0.66;
    const head = ellipsoid(0.11, 0.13, 0.12, C.skin);
    head.position.y = hipY + 0.8;
    const band = new THREE.Mesh(new THREE.TorusGeometry(0.112, 0.018, 6, 20), toon(shorts));
    band.rotation.x = Math.PI / 2;
    band.position.y = 0.05 / 0.13;
    band.scale.set(1 / 0.11, 1 / 0.12, 1 / 0.13);
    head.add(band);
    this.body.add(hips, torso, neck, head);

    this.armL = limb(0.05, 0.62, shirt);
    this.armL.position.set(0.22, hipY + 0.56, 0);
    this.armL.rotation.x = -0.2;
    const armR = limb(0.05, 0.62, shirt);
    this.armR.position.set(-0.22, hipY + 0.56, 0);
    this.armR.rotation.order = 'YZX';
    this.armR.add(armR);
    const hand = ellipsoid(0.05, 0.055, 0.05, C.skin);
    hand.position.y = -0.64;
    this.armR.add(hand);
    this.armR.add(this.racket(sport));
    this.body.add(this.armL, this.armR);
    shadows(this.root);
  }

  private racket(sport: string) {
    const g = new THREE.Group();
    const tennis = sport === 'tennis';
    const handle = tennis ? 0.2 : 0.28;
    const headR = tennis ? 0.13 : 0.1;
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(tennis ? 0.017 : 0.008, tennis ? 0.017 : 0.01, handle, 6), toon(C.racket));
    shaft.position.y = -handle / 2;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(headR, tennis ? 0.014 : 0.008, 6, 20), toon(C.racket));
    ring.scale.set(1, 1.25, 1);
    ring.position.y = -handle - headR * 1.25;
    ring.rotation.y = Math.PI / 2;
    const strings = new THREE.Mesh(new THREE.CircleGeometry(headR, 20), toon(C.strings));
    strings.scale.set(1, 1.25, 1);
    strings.position.copy(ring.position);
    strings.rotation.y = Math.PI / 2;
    (strings.material as THREE.Material).side = THREE.DoubleSide;
    g.add(shaft, ring, strings);
    g.position.y = -0.66;
    return g;
  }

  /**
   * pos/vel: three coords of the feet (y = jump height); look: point to face.
   */
  update(dt: number, pos: THREE.Vector3, vel: THREE.Vector2, look: THREE.Vector3, swing: SwingState | null) {
    this.root.position.copy(pos);
    const target = Math.atan2(look.x - pos.x, look.z - pos.z);
    if (!this.yawInit) {
      this.yaw = target;
      this.yawInit = true;
    }
    let d = target - this.yaw;
    d = Math.atan2(Math.sin(d), Math.cos(d));
    this.yaw += d * Math.min(1, dt * 9);
    this.root.rotation.y = this.yaw;

    const speed = vel.length();
    const k = Math.min(speed / 2.5, 1);
    this.phase += dt * (3 + speed * 2.2);
    const airborne = pos.y > 0.02;
    const legSwing = airborne ? 0 : Math.sin(this.phase) * 0.75 * k;
    this.legL.rotation.x = airborne ? -0.45 : legSwing;
    this.legR.rotation.x = airborne ? -0.2 : -legSwing;
    // knees bend on the back-swinging leg, and tuck in the air
    this.shinL.rotation.x = airborne ? 0.7 : 0.1 + Math.max(0, Math.sin(this.phase + 1.2)) * 1.1 * k;
    this.shinR.rotation.x = airborne ? 0.35 : 0.1 + Math.max(0, -Math.sin(this.phase + 1.2)) * 1.1 * k;
    this.body.position.y = airborne ? 0 : Math.abs(Math.sin(this.phase)) * 0.05 * k;
    this.body.rotation.x = 0.12 * k;
    this.armL.rotation.x = -0.2 - legSwing * 0.8;

    let pose = REST;
    if (swing) {
      const P = POSES[swing.type];
      if (swing.stage === 'back') {
        pose = swing.p < 0.7 ? mix(REST, P.back, ease(swing.p / 0.7)) : mix(P.back, P.contact, ease((swing.p - 0.7) / 0.3));
        this.armL.rotation.x = -1.0 * Math.min(1, swing.p * 1.5);
      } else {
        pose = swing.p < 0.4 ? mix(P.contact, P.follow, ease(swing.p / 0.4)) : mix(P.follow, REST, ease((swing.p - 0.4) / 0.6));
      }
    } else {
      pose = [REST[0] + legSwing * 0.3, REST[1], REST[2]];
    }
    this.armR.rotation.set(pose[0], pose[2], pose[1]);
  }
}
