// Spectator camera, Google Earth style: drag to pan the ground, right-drag (or
// ctrl/shift-drag) to orbit and tilt, scroll to zoom toward the cursor, double-click
// to fly to a spot. Presets fly the camera somewhere and hand control back; the
// "behind" and "follow" presets keep tracking their subject while you orbit and zoom.
// Player POV puts the camera in a player's eyes, with a little drag-to-look; in team
// sports pressing 7 or 8 again moves to the next player of that team.
import * as THREE from 'three';
import { MapControls } from 'three/examples/jsm/controls/MapControls.js';
import type { Figure } from './figure';
import type { HallDims } from './hall';
import type { SportConsts } from './types';

export type Mode = 'free' | 'broadcast' | 'umpire' | 'behind0' | 'behind1' | 'follow' | 'orbit' | 'pov0' | 'pov1';
export const MODES: { mode: Mode; key: string; label: string }[] = [
  { mode: 'broadcast', key: '1', label: 'Broadcast' },
  { mode: 'umpire', key: '2', label: 'Umpire' },
  { mode: 'behind0', key: '3', label: 'Behind Red (tracks)' },
  { mode: 'behind1', key: '4', label: 'Behind Blue (tracks)' },
  { mode: 'follow', key: '5', label: 'Follow ball (tracks)' },
  { mode: 'orbit', key: '6', label: 'Slow orbit' },
  { mode: 'pov0', key: '7', label: "Red's eyes" },
  { mode: 'pov1', key: '8', label: "Blue's eyes" },
  { mode: 'free', key: '0', label: 'Free' },
];

export interface CamContext {
  sport: SportConsts;
  dims: HallDims;
  players: THREE.Vector3[];  // all players, team 0 first
  ball: THREE.Vector3;
  figures: Figure[];
  live: boolean;            // ball in play
}

const UP = new THREE.Vector3(0, 1, 0);
const FOV = 42;
const POV_FOV = 72;
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const isPov = (m: Mode) => m === 'pov0' || m === 'pov1';
const tracks = (m: Mode) => m === 'behind0' || m === 'behind1' || m === 'follow';

export class Rig {
  mode: Mode = 'broadcast';
  controls: MapControls;
  onModeChange: (m: Mode) => void = () => {};
  private keys = new Set<string>();
  private tween: { pos: THREE.Vector3; target: THREE.Vector3; t: number } | null = null;
  private subject = new THREE.Vector3();
  private hasSubject = false;
  private ground = new THREE.Plane(UP, 0);
  private pending: THREE.Vector3 | null = null;     // double-click destination
  // first person
  private povPos = new THREE.Vector3();
  private povDir = new THREE.Vector3(1, 0, 0);
  private povReady = false;
  private yawOff = 0;
  private pitchOff = 0;
  private lookIdle = 0;
  private povFov = POV_FOV;
  /** which player of each team the POV views use, and players per team */
  povIdx = [0, 0];
  perTeam = 1;
  onPovChange: (team: number, idx: number) => void = () => {};
  // on-screen nav buttons queue moves that are applied smoothly
  private nav = { zoom: 0, yaw: 0, pitch: 0 };

  constructor(public cam: THREE.PerspectiveCamera, dom: HTMLElement) {
    const c = new MapControls(cam, dom);
    c.enableDamping = true;
    c.dampingFactor = 0.09;
    c.screenSpacePanning = false;      // pan across the ground, like a map
    c.zoomToCursor = true;
    c.maxPolarAngle = Math.PI / 2 - 0.03;
    c.minDistance = 0.4;
    c.maxDistance = 160;
    c.rotateSpeed = 0.7;
    c.zoomSpeed = 1.3;
    c.autoRotateSpeed = 0.5;
    this.controls = c;

    const typing = () => {
      const el = document.activeElement;
      return el instanceof HTMLInputElement || el instanceof HTMLSelectElement || el instanceof HTMLTextAreaElement;
    };
    window.addEventListener('keydown', (e) => {
      if (typing() || e.metaKey || e.ctrlKey) return;
      const m = MODES.find((x) => x.key === e.key);
      if (m && isPov(m.mode) && m.mode === this.mode) return this.nextPov();
      if (m) return this.setMode(m.mode);
      const k = e.key.toLowerCase();
      if ('wasdqe'.includes(k) && k.length === 1) {
        if (isPov(this.mode)) return;
        if ('wasd'.includes(k) && tracks(this.mode)) this.setMode('free');
        this.keys.add(k);
      }
      if (k === 'shift') this.keys.add('shift');
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.key.toLowerCase()));
    window.addEventListener('blur', () => this.keys.clear());

    // any direct manipulation cancels a fly-to; panning also stops tracking
    dom.addEventListener('pointerdown', (e) => {
      if (isPov(this.mode)) return;
      this.tween = null;
      this.pending = null;
      const panning = e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey;
      if (panning && tracks(this.mode)) this.setMode('free');
      if (this.mode === 'orbit') this.setMode('free');
    });
    dom.addEventListener('wheel', () => {
      this.tween = null;
    }, { passive: true });
    dom.addEventListener('dblclick', (e) => {
      if (isPov(this.mode)) return;
      const r = dom.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      const ray = new THREE.Raycaster();
      ray.setFromCamera(ndc, cam);
      const hit = new THREE.Vector3();
      if (ray.ray.intersectPlane(this.ground, hit)) this.pending = hit;
    });

    // first-person look: drag nudges the view, scroll zooms the lens
    let dragging = false;
    let lx = 0;
    let ly = 0;
    dom.addEventListener('pointerdown', (e) => {
      if (!isPov(this.mode)) return;
      dragging = true;
      lx = e.clientX;
      ly = e.clientY;
      dom.setPointerCapture(e.pointerId);
    });
    dom.addEventListener('pointerup', () => (dragging = false));
    dom.addEventListener('pointermove', (e) => {
      if (!dragging || !isPov(this.mode)) return;
      this.yawOff = THREE.MathUtils.clamp(this.yawOff - (e.clientX - lx) * 0.004, -1.3, 1.3);
      this.pitchOff = THREE.MathUtils.clamp(this.pitchOff - (e.clientY - ly) * 0.004, -0.8, 0.8);
      lx = e.clientX;
      ly = e.clientY;
      this.lookIdle = 0;
    });
    dom.addEventListener('wheel', (e) => {
      if (!isPov(this.mode)) return;
      this.povFov = THREE.MathUtils.clamp(this.povFov * Math.pow(1.1, e.deltaY / 100), 30, 100);
    }, { passive: true });
  }

  /** look through the eyes of a specific player: team 0/1, player index within the team */
  setPov(team: number, idx: number) {
    this.povIdx[team] = Math.max(0, Math.min(idx, this.perTeam - 1));
    const m = team ? 'pov1' : 'pov0';
    if (this.mode === m) {
      this.povReady = false;
      this.onPovChange(team, this.povIdx[team]);
    } else {
      this.setMode(m);
    }
  }

  /** POV of the next player in the viewed team (team sports) */
  nextPov() {
    const t = this.mode === 'pov0' ? 0 : 1;
    this.povIdx[t] = (this.povIdx[t] + 1) % this.perTeam;
    this.povReady = false;
    this.onPovChange(t, this.povIdx[t]);
  }

  /** Queue a smooth zoom (log scale, + = out), turn (radians) or tilt (radians, + = lower). */
  nudge(kind: 'zoom' | 'yaw' | 'pitch', amount: number) {
    this.tween = null;
    if (this.mode === 'orbit') this.setMode('free');
    this.nav[kind] += amount;
  }

  private applyNav(dt: number) {
    const k = 1 - Math.exp(-dt * 10);
    const z = this.nav.zoom * k;
    const y = this.nav.yaw * k;
    const p = this.nav.pitch * k;
    this.nav.zoom -= z;
    this.nav.yaw -= y;
    this.nav.pitch -= p;
    if (isPov(this.mode)) {
      this.povFov = THREE.MathUtils.clamp(this.povFov * Math.exp(z), 30, 100);
      this.yawOff = THREE.MathUtils.clamp(this.yawOff + y, -1.3, 1.3);
      this.pitchOff = THREE.MathUtils.clamp(this.pitchOff - p, -0.8, 0.8);
      if (y || p) this.lookIdle = 0;
      return;
    }
    const c = this.controls;
    const sph = new THREE.Spherical().setFromVector3(this.cam.position.clone().sub(c.target));
    sph.radius = THREE.MathUtils.clamp(sph.radius * Math.exp(z), c.minDistance, c.maxDistance);
    sph.theta += y;
    sph.phi = THREE.MathUtils.clamp(sph.phi + p, 0.05, c.maxPolarAngle);
    this.cam.position.copy(c.target).add(new THREE.Vector3().setFromSpherical(sph));
  }

  setMode(m: Mode) {
    const wasPov = isPov(this.mode);
    this.mode = m;
    this.controls.enabled = !isPov(m);
    this.controls.autoRotate = m === 'orbit';
    this.hasSubject = false;
    this.pending = null;
    if (isPov(m)) {
      this.povReady = false;
      this.yawOff = 0;
      this.pitchOff = 0;
    } else {
      if (wasPov) {
        // come out of the player's eyes looking at the same spot
        const dir = new THREE.Vector3();
        this.cam.getWorldDirection(dir);
        this.controls.target.copy(this.cam.position).addScaledVector(dir, 6).setY(0);
        this.cam.fov = FOV;
        this.cam.near = 0.1;
        this.cam.updateProjectionMatrix();
      }
      this.tween = m === 'free' ? null : { pos: this.cam.position.clone(), target: this.controls.target.clone(), t: 0 };
    }
    this.onModeChange(m);
  }

  /** where a preset wants the camera, given the current subject */
  private goal(ctx: CamContext): { pos: THREE.Vector3; target: THREE.Vector3 } | null {
    const s = ctx.sport;
    const tennis = s.name === 'tennis';
    const tt = s.table_z > 0;
    const soccer = s.kind === 'soccer';
    const scale = tennis ? 1.7 : tt ? 0.45 : soccer ? s.half / 8 : 1;
    switch (this.mode) {
      case 'broadcast':
        // soccer from the side, high on the halfway line; volleyball from behind Red's end
        if (soccer) return { pos: new THREE.Vector3(0, s.half * 1.15, s.hw + s.half * 1.45), target: new THREE.Vector3(0, 0, 0) };
        if (s.kind === 'volleyball') return { pos: new THREE.Vector3(-(s.half + 9), 10, 0), target: new THREE.Vector3(0, 0.5, 0) };
        // half court: high behind the top of the key, a little to one side, looking at the basket
        if (s.kind === 'basketball') return { pos: new THREE.Vector3(-(s.half + 7), 8.5, 4), target: new THREE.Vector3(1.0, 1.2, 0) };
        if (tt) return { pos: new THREE.Vector3(-(s.half + 6.5), 4.6, 0), target: new THREE.Vector3(0.2, s.table_z, 0) };
        return {
          pos: new THREE.Vector3(-(s.half + (tennis ? 15 : 8.5)), tennis ? 14 : 8, 0),
          target: new THREE.Vector3(tennis ? -4.5 : -1.8, 0, 0),
        };
      case 'umpire':
        if (s.kind === 'basketball') return { pos: ctx.dims.umpire.clone(), target: new THREE.Vector3(s.basket_x! - 1.5, 1.5, 0) };
        return { pos: ctx.dims.umpire.clone(), target: new THREE.Vector3(0, tt ? s.table_z : s.kind === 'volleyball' ? 1.2 : 0.6, 0) };
      case 'behind0':
      case 'behind1': {
        // behind a team, facing the end it attacks (in basketball both attack the one basket)
        const sg = this.mode === 'behind0' || s.kind === 'basketball' ? 1 : -1;
        const p = this.subject;
        return {
          pos: new THREE.Vector3(p.x - sg * 3.4 * scale, (tt ? 2.0 : 2.5) * (tennis ? 1.1 : 1), p.z),
          target: new THREE.Vector3(p.x + sg * 2.5 * scale, tt ? s.table_z : 1.0, p.z * 0.5),
        };
      }
      case 'follow':
        return {
          pos: this.subject.clone().add(new THREE.Vector3(0, 1.6 * scale, 5.5 * scale)),
          target: this.subject.clone(),
        };
      case 'orbit':
        return {
          pos: new THREE.Vector3(-14 * scale, 7 * scale, 10 * scale),
          target: new THREE.Vector3(0, tt ? s.table_z : 0.3, 0),
        };
      default:
        return null;
    }
  }

  update(dt: number, ctx: CamContext) {
    this.perTeam = Math.max(1, ctx.figures.length / 2);
    this.povIdx = this.povIdx.map((k) => Math.min(k, this.perTeam - 1));
    const pov = this.povPlayer();
    ctx.figures.forEach((f, i) => f.setFirstPerson(isPov(this.mode) && i === pov));
    this.applyNav(dt);
    if (isPov(this.mode)) return this.updatePov(dt, ctx);

    const c = this.controls;
    // tracked subject (smoothed so the camera doesn't jerk on every hit)
    if (tracks(this.mode)) {
      // a team is tracked by its centroid
      const t = this.mode === 'behind0' ? 0 : 1;
      const team = ctx.players.slice(t * this.perTeam, (t + 1) * this.perTeam);
      const raw = this.mode === 'follow' ? ctx.ball
        : team.reduce((a, p) => a.add(p), new THREE.Vector3()).multiplyScalar(1 / team.length);
      const want = raw.clone();
      if (this.mode !== 'follow') want.setY(0);
      if (!this.hasSubject) {
        this.subject.copy(want);
        this.hasSubject = true;
      }
      const prev = this.subject.clone();
      this.subject.lerp(want, 1 - Math.exp(-dt * (this.mode === 'follow' ? 4 : 6)));
      const d = this.subject.clone().sub(prev);
      this.cam.position.add(d);
      c.target.add(d);
    }

    if (this.tween) {
      const g = this.goal(ctx)!;
      this.tween.t += dt / 1.1;
      const k = ease(Math.min(this.tween.t, 1));
      this.cam.position.lerpVectors(this.tween.pos, g.pos, k);
      c.target.lerpVectors(this.tween.target, g.target, k);
      if (this.tween.t >= 1) this.tween = null;
    }

    if (this.pending) {
      // double-click: glide the target there and close in a little
      const k = 1 - Math.exp(-dt * 5);
      const shift = this.pending.clone().sub(c.target).multiplyScalar(k);
      c.target.add(shift);
      this.cam.position.add(shift);
      const off = this.cam.position.clone().sub(c.target);
      this.cam.position.copy(c.target).addScaledVector(off, 1 - k * 0.35);
      if (c.target.distanceTo(this.pending) < 0.02) this.pending = null;
    }

    // keyboard: WASD pan along the ground, Q/E turn around the target
    if (this.keys.size) {
      const dist = this.cam.position.distanceTo(c.target);
      const fwd = new THREE.Vector3();
      this.cam.getWorldDirection(fwd);
      fwd.setY(0).normalize();
      const right = new THREE.Vector3().crossVectors(fwd, UP);
      const v = new THREE.Vector3();
      if (this.keys.has('w')) v.add(fwd);
      if (this.keys.has('s')) v.sub(fwd);
      if (this.keys.has('d')) v.add(right);
      if (this.keys.has('a')) v.sub(right);
      if (v.lengthSq()) {
        v.normalize().multiplyScalar(dist * 0.9 * dt * (this.keys.has('shift') ? 3 : 1));
        this.cam.position.add(v);
        c.target.add(v);
      }
      const turn = (this.keys.has('q') ? 1 : 0) - (this.keys.has('e') ? 1 : 0);
      if (turn) {
        const off = this.cam.position.clone().sub(c.target).applyAxisAngle(UP, turn * dt * 1.2);
        this.cam.position.copy(c.target).add(off);
      }
    }

    c.update(dt);
    if (this.cam.position.y < 0.15) this.cam.position.y = 0.15;
  }

  /** index of the player whose eyes the POV view uses */
  povPlayer() {
    const t = this.mode === 'pov0' ? 0 : 1;
    return t * this.perTeam + this.povIdx[t];
  }

  private updatePov(dt: number, ctx: CamContext) {
    const fig = ctx.figures[this.povPlayer()];
    if (!fig) return;
    const eye = fig.eye();
    // look where a player would: at the ball while it's live and in front, else ahead
    const want = new THREE.Vector3();
    const toBall = ctx.ball.clone().sub(eye);
    if (ctx.live && toBall.dot(fig.facing) > 0.3) want.copy(toBall).normalize();
    else want.copy(fig.facing).setY(-0.12).normalize();
    // keep the court in view: follow the ball sideways freely, but only partly up/down
    const h = Math.hypot(want.x, want.z) || 1;
    const elev = THREE.MathUtils.clamp(Math.atan2(want.y, h), -0.45, 0.4);
    want.set((want.x / h) * Math.cos(elev), Math.sin(elev), (want.z / h) * Math.cos(elev));
    if (!this.povReady) {
      this.povPos.copy(eye);
      this.povDir.copy(want);
      this.povReady = true;
    }
    this.povPos.lerp(eye, 1 - Math.exp(-dt / 0.05));
    this.povDir.lerp(want, 1 - Math.exp(-dt / 0.18)).normalize();

    // drag offset relaxes back toward the natural view after a moment
    this.lookIdle += dt;
    if (this.lookIdle > 1.5) {
      const k = Math.exp(-dt * 1.5);
      this.yawOff *= k;
      this.pitchOff *= k;
    }
    const dir = this.povDir.clone().applyAxisAngle(UP, this.yawOff);
    const right = new THREE.Vector3().crossVectors(dir, UP).normalize();
    dir.applyAxisAngle(right, this.pitchOff);

    this.cam.position.copy(this.povPos);
    this.cam.lookAt(this.povPos.clone().add(dir));
    if (this.cam.fov !== this.povFov || this.cam.near !== 0.03) {
      this.cam.fov = this.povFov;
      this.cam.near = 0.03;
      this.cam.updateProjectionMatrix();
    }
  }
}
