// Blocky player with a racket and procedural run / jump / swing animation.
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

function limb(w: number, h: number, d: number, color: string) {
  const geo = new THREE.BoxGeometry(w, h, d);
  geo.translate(0, -h / 2, 0);     // pivot at the top
  return new THREE.Mesh(geo, toon(color));
}

export class Figure {
  root = new THREE.Group();
  private body = new THREE.Group();
  private legL: THREE.Mesh;
  private legR: THREE.Mesh;
  private armL: THREE.Mesh;
  private armR = new THREE.Group();
  private phase = 0;
  private yaw = 0;
  private yawInit = false;

  constructor(shirt: string, shorts: string, sport: string) {
    this.root.add(this.body);
    const hipY = 0.88;
    this.legL = limb(0.17, 0.86, 0.19, shorts);
    this.legR = limb(0.17, 0.86, 0.19, shorts);
    this.legL.position.set(0.12, hipY, 0);
    this.legR.position.set(-0.12, hipY, 0);
    for (const leg of [this.legL, this.legR]) {
      const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.19, 0.09, 0.3), toon(C.shoe));
      shoe.position.set(0, -0.82, 0.05);
      leg.add(shoe);
      this.body.add(leg);
    }
    const torso = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.62, 0.28), toon(shirt));
    torso.position.y = hipY + 0.31;
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.27, 0.27, 0.27), toon(C.skin));
    head.position.y = hipY + 0.62 + 0.17;
    const band = new THREE.Mesh(new THREE.BoxGeometry(0.29, 0.06, 0.29), toon(shorts));
    band.position.y = 0.06;
    head.add(band);
    this.body.add(torso, head);

    this.armL = limb(0.12, 0.62, 0.12, shirt);
    this.armL.position.set(0.31, hipY + 0.58, 0);
    this.armL.rotation.x = -0.2;
    const armR = limb(0.12, 0.62, 0.12, shirt);
    this.armR.position.set(-0.31, hipY + 0.58, 0);
    this.armR.rotation.order = 'YZX';
    this.armR.add(armR);
    const hand = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.1, 0.11), toon(C.skin));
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
