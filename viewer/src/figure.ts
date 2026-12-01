// Mannequin player driven by a small procedural rig:
// feet plant and step toward where the body is heading, legs and arms are solved
// with two-bone IK, the torso turns into the shot, and the racket meets the ball
// at the real contact point (known ahead of time from the buffered hit events).
// Team sports have no racket: the kicking foot, the forearms (bump), the hands (set,
// catch) or the hitting hand (spike, serve) go to the contact point instead; a basketball
// handler dribbles with one hand on top of the ball, or holds it in both.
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
  kind?: string;            // the contact's label from the server (pass, spike, push, loop, ...)
}

const KICKS = new Set(['pass', 'shot', 'touch', 'chip', 'clearance']);
const BUMPS = new Set(['pass', 'dig', 'bump set', 'free ball']);
const SWINGS = new Set(['spike', 'shot', 'jump serve', 'float serve']);

const SHOTS = new Set(['jump shot', 'set shot']);
const PASSES = new Set(['pass', 'bounce pass', 'lob pass']);

export interface TeamOpts {
  hold: THREE.Vector3 | null;   // the ball, when this keeper (or basketball handler) holds it
  keeper: boolean;
  volley: boolean;
  hoops?: boolean;              // basketball
  dribble?: THREE.Vector3 | null; // the ball, when this handler dribbles it
}

/** smooth 0 -> 1 -> 0 window: rises over [a, b], holds to c, falls by d */
function win(s: number, a: number, b: number, c: number, d: number) {
  if (s <= a || s >= d) return 0;
  if (s < b) return ease((s - a) / (b - a));
  if (s <= c) return 1;
  return 1 - ease((s - c) / (d - c));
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
  // body dimensions: the module constants scaled by this player's height (arms by arm span)
  private THIGH = THIGH;
  private SHIN = SHIN;
  private ANKLE = ANKLE;
  private UPPER = UPPER;
  private FORE = FORE;
  private TORSO = TORSO;
  private SHOULDER = SHOULDER;
  private HIP = HIP;
  private STAND = STAND;
  /** +1 right-handed, -1 left-handed: a lefty is the mirror image of a righty */
  private hand = 1;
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
  private team: boolean;
  // the stroke being played: chosen once per contact, and blended in from the last pose when the
  // contact changes (so the arm doesn't jump from one shot's follow-through to the next backswing)
  private cueKey = '';
  private cueSwing: Swing | null = null;
  private fade = 0;
  private lastHand = new THREE.Vector3();   // relative to the chest
  private lastDir = new THREE.Vector3(0, 1, 0);
  private lastTwist = 0;
  private lastGround = new THREE.Vector3();
  // table tennis: the stroke being played and the one before it, which keeps playing while it fades
  private stroke: TTStroke | null = null;
  private lastOff = new THREE.Vector3();     // the free hand, relative to the chest
  private prevStroke: TTStroke | null = null;

  /** table tennis: the bat's long axis and its red (forehand) face as one orientation */
  private static batQuat(dir: THREE.Vector3, face: THREE.Vector3) {
    const y = dir.clone().normalize();
    let z = face.clone().addScaledVector(y, -face.dot(y));
    if (z.lengthSq() < 1e-6) z = new THREE.Vector3(0, 0, 1).addScaledVector(y, -y.z);
    z.normalize();
    const x = new THREE.Vector3().crossVectors(y, z);
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
  }

  constructor(shirt: string, sport: string, bodyDims?: { height: number; span: number; hand: number }) {
    if (bodyDims) {
      const s = bodyDims.height / 1.75;
      const a = bodyDims.span / 1.75;
      [this.THIGH, this.SHIN, this.ANKLE, this.TORSO, this.SHOULDER, this.HIP] =
        [THIGH * s, SHIN * s, ANKLE * s, TORSO * s, SHOULDER * s, HIP * s];
      [this.UPPER, this.FORE] = [UPPER * a, FORE * a];
      this.STAND = this.ANKLE + this.THIGH + this.SHIN - 0.02 * s;
      this.hand = bodyDims.hand < 0 ? -1 : 1;
    }
    const b = (name: string, bone: Bone) => {
      this.bones[name] = bone;
      this.root.add(bone.mesh);
    };
    b('torso', new Bone(0.15, this.TORSO + 0.08, shirt, 1.25, 0.75));
    b('hips', new Bone(0.13, 0.22, C.shorts, 1.45, 0.9));
    b('neck', new Bone(0.045, 0.14, C.skin));
    for (const s of ['L', 'R']) {
      b(`thigh${s}`, new Bone(0.075, this.THIGH, C.shorts));
      b(`shin${s}`, new Bone(0.058, this.SHIN, C.skin));
      b(`upper${s}`, new Bone(0.05, this.UPPER, shirt));
      b(`fore${s}`, new Bone(0.042, this.FORE, C.skin));
    }
    this.head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 20, 14), matte(C.skin));
    this.head.scale.set(1, 1.12, 1.05).multiplyScalar(this.STAND / STAND);
    this.hands = [0, 1].map(() => new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 8), matte(C.skin)));
    this.shoes = [0, 1].map(() => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), matte(C.shoe));
      m.scale.set(0.065, 0.045, 0.13);
      return m;
    });
    const tennis = sport === 'tennis';
    const tt = sport === 'table_tennis';
    this.racketLen = tennis ? 0.66 : tt ? 0.26 : 0.64;
    this.racket = tt ? this.buildBat() : this.buildRacket(tennis);
    this.root.add(this.head, ...this.hands, ...this.shoes, this.racket);
    shadows(this.root);
    this.team = sport.startsWith('soccer') || sport === 'volleyball' || sport === 'basketball';
    this.racket.visible = !this.team;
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
    // shakehand grip: the thumb rests on the red (forehand) rubber by the handle, the index finger
    // along the bottom of the black (backhand) rubber
    const finger = (len: number) => new THREE.Mesh(new THREE.CapsuleGeometry(0.009, len, 3, 8), matte(C.skin));
    const thumb = finger(0.03);
    thumb.position.set(0.012, handle + 0.012, 0.011);
    thumb.rotation.z = -0.5;
    const index = finger(0.055);
    index.position.set(-0.004, handle + 0.012, -0.011);
    index.rotation.z = Math.PI / 2 - 0.25;
    g.add(grip, blade, red, black, thumb, index);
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
  update(dt: number, pos: THREE.Vector3, vel: THREE.Vector3, face: THREE.Vector3, cue: HitCue | null, sport: string,
         hold: THREE.Vector3 | null = null) {
    const tennis = sport === 'tennis';
    // table tennis strokes are short and quick: a smaller, faster swing on the same timeline
    const tempo = sport === 'table_tennis' ? 0.6 : 1;
    const amp = sport === 'table_tennis' ? 0.7 : 1;
    const ground = new THREE.Vector3(pos.x, 0, pos.z);
    const speed = Math.hypot(vel.x, vel.z);
    const k = Math.min(speed / 4, 1);
    const air = pos.y > 0.02;
    const tt = sport === 'table_tennis';
    // placed somewhere new (the next point, or a scrub): stand there with both feet planted
    if (this.ready && ground.distanceTo(this.lastGround) > 0.4) this.ready = false;
    this.lastGround.copy(ground);

    // ---- facing: toward the opponent, smoothed
    const target = Math.atan2(face.x - pos.x, face.z - pos.z);
    if (!this.ready) this.yaw = target;
    let d = target - this.yaw;
    d = Math.atan2(Math.sin(d), Math.cos(d));
    this.yaw += d * Math.min(1, dt * 6);
    const fwd = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
    this.facing.copy(fwd);
    const right = new THREE.Vector3().crossVectors(fwd, UP).multiplyScalar(this.hand);

    // ---- which swing, and where we are in it
    let swing: Swing | null = null;
    let s = 0;                 // seconds relative to contact
    let w = 0;                 // weight around contact (lean / crouch)
    const key = cue ? `${cue.pos.x.toFixed(2)},${cue.pos.y.toFixed(2)},${cue.pos.z.toFixed(2)}` : '';
    if (key !== this.cueKey) {
      this.cueKey = key;
      this.cueSwing = cue ? this.swingType(cue, ground, ground.clone().setY(pos.y + this.STAND), right, tennis) : null;
      if (this.ready) this.fade = 1;
      this.prevStroke = this.stroke;
      this.stroke = cue && this.cueSwing ? { swing: this.cueSwing, pos: cue.pos.clone(), serve: cue.serve, s: -cue.dt, kind: cue.kind ?? '' } : null;
    }
    if (this.stroke && cue) this.stroke.s = -cue.dt;
    if (this.prevStroke) this.prevStroke.s += dt;
    if (cue) {
      s = -cue.dt;
      swing = this.cueSwing;
      w = Math.exp(-((s / 0.22) ** 2));
    }
    this.fade = Math.max(0, this.fade - dt / 0.15);
    const blend = ease(this.fade);       // 1 -> 0: share of the last pose still showing

    // ---- pelvis and torso
    const toBall = cue ? cue.pos.clone().sub(ground).setY(0) : new THREE.Vector3();
    const far = cue ? clamp(toBall.length() - 0.75, 0, 0.9) : 0;
    const low = cue ? clamp(1.0 - cue.pos.y, 0, 0.6) : 0;
    const crouch = (tt ? 0.14 : 0.07) + 0.05 * k + w * (0.12 * far + 0.25 * low);
    this.phase += dt * (4 + speed * 2.4);
    const bob = air ? 0 : Math.abs(Math.sin(this.phase)) * 0.025 * k;
    const pelvis = ground.clone().setY(pos.y + this.STAND - crouch + bob);

    const lean = new THREE.Vector3().addScaledVector(fwd, 0.18 + 0.1 * k).addScaledVector(vel, 0.03);
    if (cue && far > 0) lean.addScaledVector(toBall.clone().normalize(), w * far * 0.7);
    const spine = UP.clone().add(lean).normalize();
    const chest = pelvis.clone().addScaledVector(spine, this.TORSO);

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
      twist = track(s / tempo, 0, tb, tc, tf) * this.hand;     // a lefty turns the other way
    }
    twist += (this.lastTwist - twist) * blend;
    this.lastTwist = twist;
    const tq = new THREE.Quaternion().setFromAxisAngle(UP, twist);
    const rTw = right.clone().applyQuaternion(tq);
    const fTw = fwd.clone().applyQuaternion(tq);
    const shL = chest.clone().addScaledVector(rTw, -this.SHOULDER).addScaledVector(spine, -0.04);
    const shR = chest.clone().addScaledVector(rTw, this.SHOULDER).addScaledVector(spine, -0.04);
    const hipL = pelvis.clone().addScaledVector(right, -this.HIP);
    const hipR = pelvis.clone().addScaledVector(right, this.HIP);

    // ---- feet: plant, and step toward a home under the hips (lunge toward far balls)
    const homes = [-1, 1].map((sd, i) => {
      const h = ground.clone().addScaledVector(right, sd * (tt ? 0.24 : 0.17)).addScaledVector(fwd, i ? 0.06 : -0.06);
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
      const ankle = this.feet[i].pos.clone().setY(this.feet[i].pos.y + this.ANKLE);
      const pole = fwd.clone().addScaledVector(right, (i ? 1 : -1) * 0.15);
      ik(hip, ankle, this.THIGH, this.SHIN, pole, joint, end);
      this.bones[`thigh${side}`].place(hip, joint);
      this.bones[`shin${side}`].place(joint, end);
      const shoe = this.shoes[i];
      shoe.position.copy(end).setY(end.y - this.ANKLE + 0.045).addScaledVector(fwd, 0.04);
      shoe.rotation.set(0, this.yaw, 0);
    });

    if (tt) this.ttArms(dt, chest, shL, shR, fTw, rTw, tempo, blend, hold, k > 0.3 && !air);
    else {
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
            clamp(toC.length() - this.racketLen * 0.8, 0.25, this.UPPER + this.FORE - 0.01)),
          dir: toC.clone().normalize(),
        };
        const kf = keyframes(swing, chest, pelvis, shR, fwd, right, amp);
        // one smooth curve through the poses: the racket swings through the ball instead of stopping on it
        const poses = [ready, kf.back, contact, kf.follow, ready];
        const h = spline(s / tempo, poses.map((q) => q.hand.toArray()));
        const dr = spline(s / tempo, poses.map((q) => q.dir.toArray()));
        cur = { hand: new THREE.Vector3(...h), dir: new THREE.Vector3(...dr).normalize() };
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

      if (blend > 0) {
        cur = {
          hand: cur.hand.clone().lerp(chest.clone().add(this.lastHand), blend),
          dir: cur.dir.clone().lerp(this.lastDir, blend).normalize(),
        };
      }
      if (swing && cue) {
        // through contact the arm stays long and the hand sweeps round the shoulder (a straight line from
        // contact to the follow-through would fold the elbow up against the chest)
        const st = s / tempo;
        const on = st < 0 ? clamp((st + 0.55) / 0.15, 0, 1) : clamp((0.7 - st) / 0.2, 0, 1);
        const toH = cur.hand.clone().sub(shR);
        // elbow at least ~95 degrees through the stroke, ~130 at contact
        const minL = (this.UPPER + this.FORE) * ease(on) * (0.75 + 0.15 * Math.exp(-((st / 0.1) ** 2)));
        if (toH.length() < minL) cur = { hand: shR.clone().addScaledVector(toH.normalize(), minL), dir: cur.dir };
      }
      this.lastHand.copy(cur.hand).sub(chest);
      this.lastDir.copy(cur.dir);
      ik(shR, cur.hand, this.UPPER, this.FORE, elbowPole, joint, end);
      this.bones.upperR.place(shR, joint);
      this.bones.foreR.place(joint, end);
      this.hands[1].position.copy(end);

      const offPole = rTw.clone().multiplyScalar(-0.6).addScaledVector(UP, -0.6).addScaledVector(fTw, -0.2);
      if (hold) offHand = hold.clone().addScaledVector(UP, -0.07);     // the serve: the ball sits in the free hand
      ik(shL, offHand, this.UPPER, this.FORE, offPole, joint, end);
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

    }

    // ---- trunk and head
    this.bones.hips.place(pelvis.clone().addScaledVector(UP, -0.08), pelvis.clone().addScaledVector(spine, 0.1), fwd);
    this.bones.torso.place(pelvis.clone().addScaledVector(spine, 0.06), chest.clone().addScaledVector(spine, 0.02), fTw);
    const neckTop = chest.clone().addScaledVector(spine, 0.13);
    this.bones.neck.place(chest, neckTop);
    this.head.position.copy(neckTop).addScaledVector(spine, 0.1);
    this.head.rotation.set(0, this.yaw + twist * 0.4, 0);
  }

  /**
   * Table tennis arms (shakehand grip): the hand holds the bat in the palm, the red rubber faces
   * the net on the forehand and the black rubber on the backhand (the wrist turns between them),
   * the elbow stays out from the body, and the hand never crosses through the chest. The stroke is
   * one smooth curve ready -> backswing -> contact -> follow-through -> ready, in the turned-chest
   * frame; s is seconds from contact at stroke tempo.
   */
  private ttArms(dt: number, chest: THREE.Vector3, shL: THREE.Vector3, shR: THREE.Vector3, f: THREE.Vector3, r: THREE.Vector3,
                 tempo: number, blend: number, hold: THREE.Vector3 | null, running: boolean) {
    const P = (o: THREE.Vector3, a: number, b: number, c: number) =>
      o.clone().addScaledVector(f, a).addScaledVector(r, b).addScaledVector(UP, c);
    const D = (a: number, b: number, c: number) =>
      new THREE.Vector3().addScaledVector(f, a).addScaledVector(r, b).addScaledVector(UP, c).normalize();
    // hand, bat long axis, red face's normal, elbow pole
    type K = { hand: THREE.Vector3; dir: THREE.Vector3; face: THREE.Vector3; pole: THREE.Vector3 };
    // ready: elbow bent at the side, forearm level and pointing forward, bat tip a little up, red rubber out
    const ready: K = { hand: P(chest, 0.36, 0.08, -0.3), dir: D(0.85, 0.15, 0.5), face: D(0.15, 0.95, 0), pole: D(0.15, 0.8, -0.6) };
    const pose = (k: TTStroke | null): K => {
      if (!k) return ready;
      const kf = ttKeys(k.swing, k.serve, chest, shR, P, D);
      if (k.kind === 'push') {
        // a push: forearm and bat reach forward over the table, the face opened under the ball (the red
        // face up on the forehand, the black on the backhand)
        const bh = k.swing === 'backhand' ? -1 : 1;
        const open = D(0.75 * bh, 0, 0.6 * bh);
        // (the blade angles across toward the free side, so the open face can look at the net)
        kf.back = { ...kf.back, dir: D(0.5, -0.45 * bh, 0.45), face: open };
        kf.contact = { ...kf.contact, dir: D(0.6, -0.6 * bh, 0.3), face: open };
        kf.follow = { ...kf.follow, dir: D(0.65, -0.55 * bh, 0.35), face: open };
      }
      const contact: K = { hand: k.pos.clone().addScaledVector(kf.contact.dir, -BLADE_REACH), ...kf.contact };
      if (COMPACT.has(k.kind)) {
        // over the table: the bat starts close behind the ball and goes a short way through it
        kf.back = { ...kf.back, hand: contact.hand.clone().lerp(kf.back.hand, 0.35), dir: contact.dir.clone().lerp(kf.back.dir, 0.4) };
        kf.follow = { ...kf.follow, hand: contact.hand.clone().lerp(kf.follow.hand, 0.4), dir: contact.dir.clone().lerp(kf.follow.dir, 0.4) };
      }
      const poses = [ready, kf.back, contact, kf.follow, ready];
      const curve = (get: (q: K) => THREE.Vector3) => new THREE.Vector3(...spline(k.s / tempo, poses.map((q) => get(q).toArray())));
      return { hand: curve((q) => q.hand), dir: curve((q) => q.dir), face: curve((q) => q.face), pole: curve((q) => q.pole) };
    };
    const cur = pose(this.stroke);
    let quat = Figure.batQuat(cur.dir, cur.face);
    let hand = cur.hand;
    let pole = cur.pole;
    if (blend > 0) {      // a new stroke: the last one fades out as it carries on (the wrist turns, it doesn't flip)
      const was = pose(this.prevStroke);
      hand = hand.clone().lerp(was.hand, blend);
      quat = Figure.batQuat(was.dir, was.face).slerp(quat, 1 - blend);
      pole = pole.clone().lerp(was.pole, blend);
    }
    // the hand stays in front of the chest (never through it); out beside the body it may go back,
    // with the rule fading out smoothly so the hand never snaps
    const rel = hand.clone().sub(chest);
    const across = rel.dot(r);
    const inFront = (1 - ease(clamp((across - this.SHOULDER + 0.04) / 0.18, 0, 1)))
      * (1 - ease(clamp((-across - this.SHOULDER - 0.1) / 0.18, 0, 1)));
    const lack = 0.22 * inFront - rel.dot(f);
    if (lack > 0) hand = hand.clone().addScaledVector(f, lack);
    this.lastHand.copy(hand).sub(chest);

    // the forearm leads the bat: the elbow goes where the forearm would point along the bat (a shakehand
    // grip holds the bat about in line with the forearm), and the wrist bends only so far toward the rest
    const want = new THREE.Vector3(0, 1, 0).applyQuaternion(quat);
    const elbowAt = hand.clone().addScaledVector(want, -this.FORE).sub(shR);
    const joint = new THREE.Vector3();
    const end = new THREE.Vector3();
    ik(shR, hand, this.UPPER, this.FORE, elbowAt.normalize().addScaledVector(pole, 0.3), joint, end);
    // an elbow that would sink into the body is moved out: beside the body on the racket side, else in front
    const ej = joint.clone().sub(chest);
    const side = ej.dot(r);
    if (ej.dot(f) < 0.2 && Math.abs(side) < this.SHOULDER + 0.08)
      ik(shR, hand, this.UPPER, this.FORE, side > 0.1 ? pole.clone().addScaledVector(r, 1.5) : pole.clone().addScaledVector(f, 1.5).addScaledVector(r, 1.0), joint, end);
    this.bones.upperR.place(shR, joint);
    this.bones.foreR.place(joint, end);
    this.hands[1].position.copy(end);
    const fore = end.clone().sub(joint).normalize();
    const bend = Math.acos(clamp(fore.dot(want), -1, 1));
    const y = fore.clone();
    if (bend > 1e-4) {
      const axis = new THREE.Vector3().crossVectors(fore, want);
      if (axis.lengthSq() > 1e-10) y.applyAxisAngle(axis.normalize(), Math.min(bend, WRIST));
    }
    const face = new THREE.Vector3(0, 0, 1).applyQuaternion(quat);
    this.racket.quaternion.copy(Figure.batQuat(y, face));
    this.racket.position.copy(end).addScaledVector(y, -0.06);

    // free arm: out in front for balance through the stroke, swinging when running; holds the ball to serve
    let off = P(shL, 0.32, -0.1, -0.28);
    if (running && !this.stroke) off = P(shL, 0.1, -0.05, -0.4);
    // (eased toward where it wants to be: it doesn't snap between standing and running)
    const first = this.lastOff.lengthSq() === 0;
    off = chest.clone().add(this.lastOff.lerp(off.clone().sub(chest), first ? 1 : Math.min(1, dt * 10)));
    if (hold) off = hold.clone().addScaledVector(UP, -0.07);
    const offPole = D(-0.2, -0.6, -0.6);
    ik(shL, off, this.UPPER, this.FORE, offPole, joint, end);
    this.bones.upperL.place(shL, joint);
    this.bones.foreL.place(joint, end);
    this.hands[0].position.copy(end);
  }

  /** Team sports: the same body, with kicks, tackles, keeper hands and volleyball contacts
   *  instead of racket strokes. */
  updateTeam(dt: number, pos: THREE.Vector3, vel: THREE.Vector3, face: THREE.Vector3, cue: HitCue | null, o: TeamOpts) {
    const ground = new THREE.Vector3(pos.x, 0, pos.z);
    const speed = Math.hypot(vel.x, vel.z);
    const k = Math.min(speed / 5, 1);
    const air = pos.y > 0.02;

    const target = Math.atan2(face.x - pos.x, face.z - pos.z);
    if (!this.ready) this.yaw = target;
    let d = target - this.yaw;
    d = Math.atan2(Math.sin(d), Math.cos(d));
    this.yaw += d * Math.min(1, dt * 7);
    const fwd = new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
    this.facing.copy(fwd);
    const right = new THREE.Vector3().crossVectors(fwd, UP).multiplyScalar(this.hand);

    const s = cue ? -cue.dt : 99;          // seconds since contact (negative before it)
    const kind = cue?.kind ?? '';
    const w = cue ? Math.exp(-((s / 0.22) ** 2)) : 0;
    const toBall = cue ? cue.pos.clone().sub(ground).setY(0) : fwd.clone();
    const dirB = toBall.lengthSq() > 1e-6 ? toBall.clone().normalize() : fwd.clone();
    const kick = !o.volley && !o.hoops && KICKS.has(kind) && s > -0.35 && s < 0.32;
    const slide = kind === 'tackle' || kind === 'lunge' ? win(s, -0.08, 0.05, 0.35, 0.7) : 0;
    const bump = o.volley && BUMPS.has(kind) ? win(s, -0.5, -0.2, 0.08, 0.3) : 0;
    const catching = (kind === 'catch' || kind === 'save' || kind === 'rebound') ? win(s, -0.4, -0.1, 0.05, 0.2) : 0;

    // ---- pelvis and torso
    const low = cue ? clamp(1.0 - cue.pos.y, 0, 0.6) : 0;
    const crouch = 0.07 + 0.05 * k + bump * (0.12 + 0.3 * low) + 0.4 * slide + catching * 0.5 * low
      + (o.keeper && !cue ? 0.08 : 0);
    this.phase += dt * (4 + speed * 2.2);
    const bob = air ? 0 : Math.abs(Math.sin(this.phase)) * 0.03 * k;
    const pelvis = ground.clone().setY(pos.y + this.STAND - crouch + bob);
    const lean = new THREE.Vector3().addScaledVector(fwd, 0.12 + 0.12 * k).addScaledVector(vel, 0.02);
    if (kind === 'header') lean.addScaledVector(dirB, 0.45 * w).addScaledVector(UP, -0.1 * w);
    lean.addScaledVector(fwd, -0.35 * slide + 0.15 * bump);
    const spine = UP.clone().add(lean).normalize();
    const chest = pelvis.clone().addScaledVector(spine, this.TORSO);
    const swing = o.volley && SWINGS.has(kind);
    const twist = swing ? track(s, 0, -0.6, 0.1, 0.4) : kick ? 0.25 * w : 0;
    const tq = new THREE.Quaternion().setFromAxisAngle(UP, twist);
    const rTw = right.clone().applyQuaternion(tq);
    const fTw = fwd.clone().applyQuaternion(tq);
    const shL = chest.clone().addScaledVector(rTw, -this.SHOULDER).addScaledVector(spine, -0.04);
    const shR = chest.clone().addScaledVector(rTw, this.SHOULDER).addScaledVector(spine, -0.04);
    const hipL = pelvis.clone().addScaledVector(right, -this.HIP);
    const hipR = pelvis.clone().addScaledVector(right, this.HIP);

    // ---- feet: step toward homes under the hips; a kick or slide takes over a foot
    const homes = [-1, 1].map((sd, i) => ground.clone().addScaledVector(right, sd * 0.17)
      .addScaledVector(fwd, i ? 0.06 : -0.06).addScaledVector(vel, 0.12));
    if (!this.ready) {
      this.feet = homes.map((h) => ({ pos: h.clone(), from: h.clone(), to: h.clone(), t: 0, dur: 0.2, stepping: false }));
      this.ready = true;
    }
    const busy = [false, kick || slide > 0];
    if (air) {
      this.feet.forEach((f, i) => {
        f.stepping = false;
        f.pos.copy(homes[i]).setY(pos.y + (i ? 0.12 : 0.18));
      });
    } else {
      for (const f of this.feet) if (!f.stepping && f.pos.y > 0) f.pos.y = 0;
      if (!this.feet.some((f, i) => f.stepping || busy[i])) {
        const err = this.feet.map((f, i) => f.pos.distanceTo(homes[i]));
        const i = err[0] > err[1] ? 0 : 1;
        if (err[i] > 0.12 + 0.1 * (1 - k)) {
          const f = this.feet[i];
          f.dur = clamp(0.26 - 0.02 * speed, 0.12, 0.26);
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
    if (kick && cue) {
      // plant beside the ball, swing the other foot back, through the ball and up
      const small = kind === 'touch';
      const ballG = cue.pos.clone().setY(0);
      const plant = ballG.clone().addScaledVector(dirB, -0.22).addScaledVector(right, -0.24);
      this.feet[0].stepping = false;
      this.feet[0].pos.lerp(plant, Math.min(1, dt * 12)).setY(0);
      const back = ballG.clone().addScaledVector(dirB, small ? -0.3 : -0.55).setY(small ? 0.12 : 0.32);
      const hit = cue.pos.clone().addScaledVector(dirB, -0.12).setY(Math.max(cue.pos.y - 0.06, 0.04));
      const follow = cue.pos.clone().addScaledVector(dirB, small ? 0.2 : 0.5).setY(small ? 0.12 : 0.45);
      const f = this.feet[1];
      f.stepping = false;
      if (s < -0.1) f.pos.lerpVectors(f.pos.clone(), back, ease(clamp((s + 0.35) / 0.25, 0, 1)));
      else if (s < 0) f.pos.lerpVectors(back, hit, ((s + 0.1) / 0.1) ** 2);
      else if (s < 0.18) f.pos.lerpVectors(hit, follow, ease(s / 0.18));
      else f.pos.lerpVectors(follow, homes[1], ease((s - 0.18) / 0.14));
    } else if (slide > 0 && cue) {
      const f = this.feet[1];
      f.stepping = false;
      f.pos.lerpVectors(homes[1], cue.pos.clone().setY(0.06), slide);
    }

    // ---- legs
    const joint = new THREE.Vector3();
    const end = new THREE.Vector3();
    [hipL, hipR].forEach((hip, i) => {
      const side = i ? 'R' : 'L';
      const ankle = this.feet[i].pos.clone().setY(this.feet[i].pos.y + this.ANKLE);
      const pole = fwd.clone().addScaledVector(right, (i ? 1 : -1) * 0.15);
      ik(hip, ankle, this.THIGH, this.SHIN, pole, joint, end);
      this.bones[`thigh${side}`].place(hip, joint);
      this.bones[`shin${side}`].place(joint, end);
      const shoe = this.shoes[i];
      shoe.position.copy(end).setY(end.y - this.ANKLE + 0.045).addScaledVector(fwd, 0.04);
      shoe.rotation.set(0, this.yaw, 0);
    });

    // ---- arms
    const reachTo = (sh: THREE.Vector3, p: THREE.Vector3) => {
      const dd = p.clone().sub(sh);
      return sh.clone().addScaledVector(dd.normalize(), Math.min(dd.length() || 0, this.UPPER + this.FORE - 0.01));
    };
    const at = (o_: THREE.Vector3, a: number, b: number, c: number) =>
      o_.clone().addScaledVector(fTw, a).addScaledVector(rTw, b).addScaledVector(UP, c);
    let hl: THREE.Vector3;
    let hr: THREE.Vector3;
    let poleL = rTw.clone().multiplyScalar(-0.6).addScaledVector(UP, -0.6).addScaledVector(fTw, -0.2);
    let poleR = rTw.clone().multiplyScalar(0.6).addScaledVector(UP, -0.6).addScaledVector(fTw, -0.2);
    const pump = 0.22 * Math.sin(this.phase) * k;
    if (o.hoops) {
      // running arms pump; a dribbling hand rides on top of the ball; both hands on a held ball
      hl = shL.clone().addScaledVector(UP, -0.42).addScaledVector(fwd, -pump).addScaledVector(right, -0.06);
      hr = shR.clone().addScaledVector(UP, -0.42).addScaledVector(fwd, pump).addScaledVector(right, 0.06);
      if (!o.hold && !o.dribble && !cue) {
        // defensive stance: hands out and up a little
        hl = at(chest, 0.25, -0.35, -0.15);
        hr = at(chest, 0.25, 0.35, -0.15);
      }
      if (air && !o.hold && !o.dribble) {
        // contesting or going up for a rebound: both arms up
        hl = at(shL, 0.12, 0.02, 0.56);
        hr = at(shR, 0.12, -0.02, 0.56);
      }
      if (o.dribble) {
        const top = o.dribble.clone().setY(Math.max(o.dribble.y + 0.11, 0.72));
        hr = reachTo(shR, top);
        poleR = rTw.clone().multiplyScalar(0.8).addScaledVector(UP, -0.4);
        hl = at(chest, 0.2, -0.32, -0.2);                 // off arm guards the ball
      }
      if (o.hold) {
        hl = reachTo(shL, o.hold.clone().addScaledVector(rTw, -0.12));
        hr = reachTo(shR, o.hold.clone().addScaledVector(rTw, 0.12));
      }
      if (cue && SHOTS.has(kind) && s > -0.05 && s < 0.45) {
        // release: shooting arm straight up and out toward the rim, wrist snapped; guide hand off
        const t = ease(clamp(s / 0.12, 0, 1)) * (1 - ease(clamp((s - 0.3) / 0.15, 0, 1)));
        hr.lerp(at(shR, 0.3, -0.05, 0.5), t);
        hl.lerp(at(shL, 0.15, 0.1, 0.45), t);
        poleR = rTw.clone().addScaledVector(UP, -0.3);
      } else if (cue && kind === 'layup' && s > -0.05 && s < 0.4) {
        const t = ease(clamp(s / 0.1, 0, 1)) * (1 - ease(clamp((s - 0.25) / 0.15, 0, 1)));
        hr.lerp(reachTo(shR, cue.pos.clone().addScaledVector(fTw, 0.35).addScaledVector(UP, 0.3)), t);
      } else if (cue && PASSES.has(kind) && s > -0.12 && s < 0.35) {
        // chest pass: both hands punch out from the chest and turn over
        const t = win(s, -0.12, 0.02, 0.1, 0.35);
        const out = kind === 'bounce pass' ? -0.25 : kind === 'lob pass' ? 0.25 : 0;
        hl.lerp(at(shL, 0.52, 0.08, out), t);
        hr.lerp(at(shR, 0.52, -0.08, out), t);
      } else if (cue && kind === 'block' && s > -0.35 && s < 0.4) {
        const t = win(s, -0.35, -0.1, 0.15, 0.4);
        hl.lerp(at(shL, 0.12, 0.05, 0.56), t);
        hr.lerp(reachTo(shR, cue.pos), t);
        poleL = rTw.clone().multiplyScalar(-1).addScaledVector(fTw, -0.3);
        poleR = rTw.clone().addScaledVector(fTw, -0.3);
      } else if (cue && kind === 'steal' && s > -0.3 && s < 0.3) {
        hr.lerp(reachTo(shR, cue.pos), win(s, -0.3, -0.05, 0.05, 0.3));
      }
      if (cue && catching > 0 && !o.hold) {
        hl.lerp(reachTo(shL, cue.pos.clone().addScaledVector(rTw, -0.1)), catching);
        hr.lerp(reachTo(shR, cue.pos.clone().addScaledVector(rTw, 0.1)), catching);
      }
    } else if (o.volley) {
      hl = at(chest, 0.32, -0.16, -0.38);
      hr = at(chest, 0.32, 0.16, -0.38);
      if (air && !swing) {
        // block (or any jump without an attack): both arms straight up, a little forward
        hl = at(shL, 0.12, 0.02, 0.56);
        hr = at(shR, 0.12, -0.02, 0.56);
        poleL = rTw.clone().multiplyScalar(-1).addScaledVector(fTw, -0.3);
        poleR = rTw.clone().addScaledVector(fTw, -0.3);
      }
      if (cue && bump > 0) {
        // forearms joined into a platform at the contact point
        const c = reachTo(chest.clone().addScaledVector(UP, -0.05), cue.pos);
        hl.lerp(c.clone().addScaledVector(rTw, -0.03), bump);
        hr.lerp(c.clone().addScaledVector(rTw, 0.03), bump);
      } else if (cue && kind === 'set') {
        const up = win(s, -0.6, -0.25, 0.05, 0.35);
        const brow = this.head.position.clone().addScaledVector(fTw, 0.16).addScaledVector(UP, 0.12);
        const c = s < 0 ? brow : cue.pos.clone().addScaledVector(UP, 0.15);
        hl.lerp(c.clone().addScaledVector(rTw, -0.09), up);
        hr.lerp(c.clone().addScaledVector(rTw, 0.09), up);
        poleL = rTw.clone().multiplyScalar(-1).addScaledVector(UP, -0.2);
        poleR = rTw.clone().addScaledVector(UP, -0.2);
      } else if (cue && swing) {
        // cock the hitting arm high behind, whip it to the ball, follow through low
        const cocked = at(shR, -0.25, 0.08, 0.28);
        const hit = reachTo(shR, cue.pos);
        const follow = at(pelvis, 0.35, 0.1, 0.1);
        if (s < -0.5) {
          // still in the ready pose
        } else if (s < -0.12) hr = hr.clone().lerp(cocked, ease((s + 0.5) / 0.38));
        else if (s < 0) hr = cocked.clone().lerp(hit, ((s + 0.12) / 0.12) ** 2);
        else if (s < 0.25) hr = hit.clone().lerp(follow, ease(s / 0.25));
        else hr = follow.clone().lerp(hr, ease(Math.min((s - 0.25) / 0.4, 1)));
        poleR = rTw.clone().multiplyScalar(0.6).addScaledVector(UP, 0.3).addScaledVector(fTw, -0.3);
        if (s < 0.05) hl = shL.clone().addScaledVector(cue.pos.clone().sub(shL).normalize(), 0.5);
      }
    } else {
      // running arms pump; arms out for balance on a kick; keeper hands ready in front
      hl = shL.clone().addScaledVector(UP, -0.42).addScaledVector(fwd, -pump).addScaledVector(right, -0.06);
      hr = shR.clone().addScaledVector(UP, -0.42).addScaledVector(fwd, pump).addScaledVector(right, 0.06);
      if (o.keeper && !o.hold) {
        hl = at(chest, 0.3, -0.28, -0.25);
        hr = at(chest, 0.3, 0.28, -0.25);
      }
      if (kick) {
        const b = w * (kind === 'touch' ? 0.4 : 1);
        hl.lerp(at(shL, 0.15, -0.38, -0.12), b);
        hr.lerp(at(shR, -0.15, 0.3, -0.22), b);
      }
      if (cue && catching > 0) {
        hl.lerp(reachTo(shL, cue.pos.clone().addScaledVector(rTw, -0.1)), catching);
        hr.lerp(reachTo(shR, cue.pos.clone().addScaledVector(rTw, 0.1)), catching);
      }
      if (o.hold) {
        hl = reachTo(shL, o.hold.clone().addScaledVector(rTw, -0.12));
        hr = reachTo(shR, o.hold.clone().addScaledVector(rTw, 0.12));
      }
      if (cue && kind === 'throw') {
        const t = win(s, -0.45, -0.15, 0.0, 0.35);
        const back = at(shR, -0.3, 0.1, 0.3);
        const out = at(shR, 0.5, -0.05, 0.15);
        hr.lerp(s < 0 ? back : out, t);
      }
    }
    ik(shR, hr, this.UPPER, this.FORE, poleR, joint, end);
    this.bones.upperR.place(shR, joint);
    this.bones.foreR.place(joint, end);
    this.hands[1].position.copy(end);
    ik(shL, hl, this.UPPER, this.FORE, poleL, joint, end);
    this.bones.upperL.place(shL, joint);
    this.bones.foreL.place(joint, end);
    this.hands[0].position.copy(end);

    // ---- trunk and head
    this.bones.hips.place(pelvis.clone().addScaledVector(UP, -0.08), pelvis.clone().addScaledVector(spine, 0.1), fwd);
    this.bones.torso.place(pelvis.clone().addScaledVector(spine, 0.06), chest.clone().addScaledVector(spine, 0.02), fTw);
    const neckTop = chest.clone().addScaledVector(spine, 0.13);
    this.bones.neck.place(chest, neckTop);
    this.head.position.copy(neckTop).addScaledVector(spine, 0.1);
    this.head.rotation.set(0, this.yaw + twist * 0.4, 0);
  }
}

/** times (seconds from contact) of the rest, back, contact, follow and rest poses of a stroke */
const STROKE_T = [-0.55, -0.2, 0, 0.2, 0.7];

/** a smooth (C1) curve through the stroke poses at STROKE_T: still at rest, moving through the rest */
function spline(s: number, vals: number[][]): number[] {
  const t = STROKE_T;
  if (s <= t[0]) return vals[0];
  if (s >= t[t.length - 1]) return vals[vals.length - 1];
  let i = 0;
  while (s > t[i + 1]) i++;
  const slope = (j: number, c: number) =>
    j === 0 || j === t.length - 1 ? 0 : (vals[j + 1][c] - vals[j - 1][c]) / (t[j + 1] - t[j - 1]);
  const h = t[i + 1] - t[i];
  const u = (s - t[i]) / h;
  const [h00, h10, h01, h11] = [2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2];
  return vals[i].map((p0, c) => h00 * p0 + h10 * h * slope(i, c) + h01 * vals[i + 1][c] + h11 * h * slope(i + 1, c));
}

/** value along a rest -> back -> contact -> follow -> rest timeline (s = seconds from contact) */
function track(s: number, rest: number, back: number, contact: number, follow: number) {
  return spline(s, [[rest], [back], [contact], [follow], [rest]])[0];
}

/** backswing and follow-through poses (hand position, racket direction) for each stroke */
function keyframes(sw: Swing, chest: THREE.Vector3, pelvis: THREE.Vector3, shR: THREE.Vector3,
                   f: THREE.Vector3, r: THREE.Vector3, amp = 1): { back: Key; follow: Key } {
  const v = (a: number, b: number, c: number) =>
    new THREE.Vector3().addScaledVector(f, a).addScaledVector(r, b).addScaledVector(UP, c);
  const at = (o: THREE.Vector3, a: number, b: number, c: number) => o.clone().add(v(a, b, c).multiplyScalar(amp));
  switch (sw) {
    case 'forehand':
      return {
        back: { hand: at(shR, -0.35, 0.3, -0.2), dir: v(-0.8, 0.5, 0.35).normalize() },
        follow: { hand: at(chest, 0.25, -0.3, 0.12), dir: v(0.15, -0.6, 0.75).normalize() },
      };
    case 'backhand':
      return {
        back: { hand: at(chest, 0.18, -0.32, -0.3), dir: v(-0.6, -0.6, 0.35).normalize() },   // by the off hip, in front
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

const BLADE_REACH = 0.12;         // hand to the middle of a table tennis blade
const WRIST = 0.75;               // how far (radians) the wrist bends the bat off the forearm's line
interface TTStroke { swing: Swing; pos: THREE.Vector3; serve: boolean; s: number; kind: string }   // s: seconds from contact
// short strokes played over or close to the table: a small backswing and follow-through
const COMPACT = new Set(['push', 'block', 'flick']);

/**
 * Table tennis strokes for a right-hander in the turned-chest frame (P: a point off an origin by
 * forward, right, up; D: a direction): backswing and follow-through poses, and the bat's direction,
 * red-face normal and elbow pole at contact (the contact hand is placed so the blade meets the ball).
 *   forehand: back beside the hip, blade down and back, face closed; through to in front of the forehead
 *   backhand: back in front of the belly, blade to the left, black face forward; out toward the target
 *   under (serve): bat high, open face, chopping down and forward under the ball; (other low balls) a lift
 */
function ttKeys(sw: Swing, serve: boolean, chest: THREE.Vector3, shR: THREE.Vector3,
                P: (o: THREE.Vector3, a: number, b: number, c: number) => THREE.Vector3,
                D: (a: number, b: number, c: number) => THREE.Vector3) {
  if (sw === 'backhand')
    return {
      back: { hand: P(chest, 0.26, -0.1, -0.3), dir: D(0.2, -0.9, -0.2), face: D(-0.85, 0, 0.4), pole: D(0.7, 0.7, -0.2) },
      contact: { dir: D(0.35, -0.75, 0.45), face: D(-0.9, 0, 0.3), pole: D(0.7, 0.7, -0.2) },
      follow: { hand: P(shR, 0.42, 0.02, -0.05), dir: D(0.85, 0.3, 0.4), face: D(-0.4, 0.1, 0.9), pole: D(0.5, 0.8, -0.3) },
    };
  if (sw === 'under' && serve)      // backspin serve: bat up by the shoulder, face open, chopped down under the ball
    return {
      back: { hand: P(shR, 0.16, 0.08, -0.02), dir: D(0.45, 0.15, 0.88), face: D(-0.35, 0.1, 0.93), pole: D(-0.1, 0.6, -0.8) },
      contact: { dir: D(0.85, -0.15, -0.35), face: D(0.3, 0, 0.95), pole: D(-0.1, 0.7, -0.7) },
      follow: { hand: P(chest, 0.45, -0.04, -0.32), dir: D(0.8, -0.45, -0.25), face: D(0.3, -0.15, 0.94), pole: D(0, 0.7, -0.7) },
    };
  if (sw === 'under')               // a ball below the table top: lifted from underneath, face open
    return {
      back: { hand: P(shR, -0.04, 0.2, -0.6), dir: D(0.2, 0.3, -0.92), face: D(0.85, 0, 0.4), pole: D(-0.1, 0.8, -0.6) },
      contact: { dir: D(0.6, 0.45, -0.35), face: D(0.7, 0, 0.7), pole: D(0, 0.8, -0.6) },
      follow: { hand: P(chest, 0.42, 0.05, 0.05), dir: D(0.7, 0.1, 0.7), face: D(0.75, -0.3, 0.3), pole: D(0.4, 0.7, -0.5) },
    };
  // forehand (and anything overhead: a smash is a forehand from higher up)
  return {
    back: { hand: P(shR, -0.08, 0.24, -0.38), dir: D(-0.5, 0.3, -0.8), face: D(0.75, 0, -0.55), pole: D(-0.1, 0.8, -0.6) },
    contact: { dir: D(0.45, 0.6, 0.45), face: D(0.9, 0, -0.3), pole: D(0, 0.8, -0.6) },
    follow: { hand: P(chest, 0.44, -0.05, 0.0), dir: D(0.5, -0.7, 0.45), face: D(0.6, -0.6, 0), pole: D(0.6, 0.6, -0.4) },
  };
}
