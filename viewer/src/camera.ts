// Spectator camera: presets with smooth transitions + free fly (WASD, drag to look).
import * as THREE from 'three';
import type { HallDims } from './hall';
import type { SportConsts } from './types';

export type Mode = 'broadcast' | 'umpire' | 'behind0' | 'behind1' | 'follow' | 'orbit' | 'free';
export const MODES: { mode: Mode; key: string; label: string }[] = [
  { mode: 'broadcast', key: '1', label: 'Broadcast' },
  { mode: 'umpire', key: '2', label: 'Umpire' },
  { mode: 'behind0', key: '3', label: 'Behind Red' },
  { mode: 'behind1', key: '4', label: 'Behind Blue' },
  { mode: 'follow', key: '5', label: 'Follow ball' },
  { mode: 'orbit', key: '6', label: 'Orbit' },
  { mode: 'free', key: '0', label: 'Free fly' },
];

export interface CamContext {
  sport: SportConsts;
  dims: HallDims;
  players: THREE.Vector3[];
  ball: THREE.Vector3;
}

export class Rig {
  mode: Mode = 'broadcast';
  private pos = new THREE.Vector3(-20, 9, 6);
  private look = new THREE.Vector3();
  private yaw = 0;
  private pitch = 0;
  private keys = new Set<string>();
  private orbitA = -2.2;
  flySpeed = 6;
  onModeChange: (m: Mode) => void = () => {};

  constructor(public cam: THREE.PerspectiveCamera, dom: HTMLElement) {
    const typing = () => {
      const el = document.activeElement;
      return el instanceof HTMLInputElement || el instanceof HTMLSelectElement || el instanceof HTMLTextAreaElement;
    };
    window.addEventListener('keydown', (e) => {
      if (typing()) return;
      const k = e.key.toLowerCase();
      if ('wasdqe'.includes(k) && k.length === 1) {
        if (this.mode !== 'free') this.setMode('free');
        this.keys.add(k);
      }
      if (k === 'shift') this.keys.add('shift');
      const m = MODES.find((x) => x.key === e.key);
      if (m) this.setMode(m.mode);
    });
    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.key.toLowerCase());
    });
    window.addEventListener('blur', () => this.keys.clear());

    let drag = false;
    let lx = 0;
    let ly = 0;
    dom.addEventListener('pointerdown', (e) => {
      drag = true;
      lx = e.clientX;
      ly = e.clientY;
      dom.setPointerCapture(e.pointerId);
    });
    dom.addEventListener('pointerup', () => (drag = false));
    dom.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const dx = e.clientX - lx;
      const dy = e.clientY - ly;
      lx = e.clientX;
      ly = e.clientY;
      if (Math.abs(dx) + Math.abs(dy) < 1) return;
      if (this.mode !== 'free') this.setMode('free');
      this.yaw -= dx * 0.004;
      this.pitch = THREE.MathUtils.clamp(this.pitch - dy * 0.004, -1.5, 1.5);
    });
    dom.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        this.flySpeed = THREE.MathUtils.clamp(this.flySpeed * Math.pow(1.15, -e.deltaY / 100), 1, 40);
      },
      { passive: false },
    );
  }

  setMode(m: Mode) {
    if (m === 'free') {
      // keep looking where we were looking
      const d = this.look.clone().sub(this.pos).normalize();
      this.yaw = Math.atan2(-d.x, -d.z);
      this.pitch = Math.asin(THREE.MathUtils.clamp(d.y, -1, 1));
    }
    this.mode = m;
    this.onModeChange(m);
  }

  private forward() {
    return new THREE.Vector3(-Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch), -Math.cos(this.yaw) * Math.cos(this.pitch));
  }

  update(dt: number, ctx: CamContext) {
    const { sport: s, players, ball } = ctx;
    const tennis = s.name === 'tennis';
    const tt = s.table_z > 0;
    if (this.mode === 'free') {
      const f = this.forward();
      const right = new THREE.Vector3().crossVectors(f, new THREE.Vector3(0, 1, 0)).normalize();
      const v = new THREE.Vector3();
      if (this.keys.has('w')) v.add(f);
      if (this.keys.has('s')) v.sub(f);
      if (this.keys.has('d')) v.add(right);
      if (this.keys.has('a')) v.sub(right);
      if (this.keys.has('e')) v.y += 1;
      if (this.keys.has('q')) v.y -= 1;
      if (v.lengthSq() > 0) v.normalize().multiplyScalar(this.flySpeed * dt * (this.keys.has('shift') ? 3 : 1));
      this.pos.add(v);
      this.pos.y = Math.max(0.15, this.pos.y);
      this.look.copy(this.pos).add(f);
      this.cam.position.copy(this.pos);
      this.cam.lookAt(this.look);
      return;
    }

    const tp = new THREE.Vector3();
    const tl = new THREE.Vector3();
    let rate = 3;
    switch (this.mode) {
      case 'broadcast':
        if (tt) {
          // high behind one end, the usual television angle for table tennis
          tp.set(-(s.half + 6.5), 4.6, 0);
          tl.set(0.2, s.table_z, 0);
          break;
        }
        tp.set(-(s.half + (tennis ? 15 : 8.5)), tennis ? 14 : 8, 0);
        tl.set(tennis ? -4.5 : -1.8, 0, 0);
        break;
      case 'umpire':
        tp.copy(ctx.dims.umpire);
        tl.set(THREE.MathUtils.clamp(ball.x, -s.half, s.half), tt ? s.table_z : 0.6, 0);
        rate = 4;
        break;
      case 'behind0':
      case 'behind1': {
        const i = this.mode === 'behind0' ? 0 : 1;
        const sg = i === 0 ? 1 : -1;
        const p = players[i];
        tp.set(p.x - sg * (tennis ? 4.5 : tt ? 2.6 : 3.2), tennis ? 2.6 : tt ? 2.1 : 2.4, p.z * 0.7);
        tl.set(p.x + sg * (tennis ? 10 : tt ? 3.5 : 6), tt ? 0.8 : 1.0, p.z * 0.4);
        rate = 4;
        break;
      }
      case 'follow':
        tp.set(ball.x * 0.9, Math.max(1.6, ball.y + (tt ? 0.9 : 1.8)), ball.z + (tennis ? 7 : tt ? 2.8 : 5));
        tl.copy(ball);
        rate = 4;
        break;
      case 'orbit': {
        this.orbitA += dt * 0.12;
        const R = tennis ? 30 : tt ? 7 : 17;
        tp.set(Math.cos(this.orbitA) * R, tennis ? 12 : tt ? 3.2 : 7.5, Math.sin(this.orbitA) * R);
        tl.set(0, tt ? s.table_z : 0.5, 0);
        break;
      }
    }
    const k = 1 - Math.exp(-dt * rate);
    this.pos.lerp(tp, k);
    this.look.lerp(tl, k);
    this.cam.position.copy(this.pos);
    this.cam.lookAt(this.look);
  }
}
