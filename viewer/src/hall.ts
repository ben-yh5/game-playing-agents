// Court only: a plain floor, court surface + lines, and the net. No hall decorations.
import * as THREE from 'three';
import { C, matte, shadows, v3 } from './look';
import type { SportConsts } from './types';

export interface HallDims {
  hx: number;           // half length of the floor (sim x)
  hy: number;           // half width of the floor (sim y)
  umpire: THREE.Vector3; // umpire eye position (three coords)
}

function netTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 32;
  const g = c.getContext('2d')!;
  g.clearRect(0, 0, 32, 32);
  g.strokeStyle = 'rgba(31, 35, 40, 0.85)';
  g.lineWidth = 3;
  g.strokeRect(0, 0, 32, 32);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

function flat(color: string, offset: number) {
  const m = matte(color).clone();
  m.roughness = 1;
  m.polygonOffset = true;
  m.polygonOffsetFactor = -offset;
  m.polygonOffsetUnits = -offset * 4;
  return m;
}

function rect(g: THREE.Group, x0: number, x1: number, y0: number, y1: number, z: number, mat: THREE.Material) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, y1 - y0), mat);
  m.rotation.x = -Math.PI / 2;
  v3((x0 + x1) / 2, (y0 + y1) / 2, z, m.position);
  m.receiveShadow = true;
  g.add(m);
  return m;
}

function box(w: number, h: number, d: number, color: string, at: THREE.Vector3) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), matte(color));
  m.position.copy(at);
  shadows(m);
  return m;
}

function courtLines(g: THREE.Group, s: SportConsts) {
  const tennis = s.name === 'tennis';
  const pickle = s.name === 'pickleball';
  const w = tennis ? 0.05 : pickle ? 0.0508 : 0.04;   // pickleball lines are 2 in wide
  const mat = flat(C.line, 2);
  const z = 0.004;
  const seg = (x0: number, y0: number, x1: number, y1: number, width = w) => {
    if (x0 === x1) rect(g, x0 - width / 2, x0 + width / 2, Math.min(y0, y1), Math.max(y0, y1), z, mat);
    else rect(g, Math.min(x0, x1), Math.max(x0, x1), y0 - width / 2, y0 + width / 2, z, mat);
  };
  const H = s.half;
  const dw = tennis ? 5.485 : pickle ? s.hw : 3.05;   // doubles half width
  for (const sgn of [-1, 1]) {
    seg(sgn * H, -dw, sgn * H, dw, tennis ? 0.1 : w);                // baseline
    seg(-H, sgn * s.hw, H, sgn * s.hw);                                // singles sideline
    if (!pickle) seg(-H, sgn * dw, H, sgn * dw);                       // doubles sideline
    if (pickle) {
      seg(sgn * s.kitchen, -dw, sgn * s.kitchen, dw);                  // non-volley line
      seg(sgn * s.kitchen, 0, sgn * H, 0);                             // centre line
    } else if (tennis) {
      seg(sgn * s.serve_far, -s.hw, sgn * s.serve_far, s.hw);          // service line
      seg(0, 0, sgn * s.serve_far, 0);                                 // centre service line
      seg(sgn * H, 0, sgn * (H - 0.1), 0);                             // centre mark
    } else {
      seg(sgn * s.serve_near, -dw, sgn * s.serve_near, dw);            // short service line
      seg(sgn * (H - 0.76), -dw, sgn * (H - 0.76), dw);                // doubles long service line
      seg(sgn * s.serve_near, 0, sgn * H, 0);                          // centre line
    }
  }
}

function net(g: THREE.Group, s: SportConsts) {
  const tennis = s.name === 'tennis';
  const full = tennis || s.name === 'pickleball';   // the net hangs down to the court
  const span = tennis ? 6.4 : s.post_y;
  const postH = tennis ? 1.07 : s.net_post;
  const top = (y: number) => Math.min(s.net_center + (s.net_post - s.net_center) * (y / s.post_y) ** 2, postH);
  const bottom = (y: number) => (full ? 0.02 : top(y) - 0.76);
  const cell = full ? 0.05 : 0.025;
  const N = 48;
  const pos: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  for (let i = 0; i <= N; i++) {
    const y = -span + (2 * span * i) / N;
    const a = v3(0, y, top(y));
    const b = v3(0, y, bottom(y));
    pos.push(a.x, a.y, a.z, b.x, b.y, b.z);
    uv.push(y / cell, top(y) / cell, y / cell, bottom(y) / cell);
    if (i < N) {
      const k = i * 2;
      idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  const mesh = new THREE.Mesh(
    geo,
    new THREE.MeshBasicMaterial({ map: netTexture(), transparent: true, side: THREE.DoubleSide, depthWrite: false }),
  );
  g.add(mesh);

  const curve = (f: (y: number) => number) =>
    new THREE.CatmullRomCurve3(Array.from({ length: 25 }, (_, i) => v3(0, -span + (2 * span * i) / 24, f(-span + (2 * span * i) / 24))));
  const tape = new THREE.Mesh(new THREE.TubeGeometry(curve((y) => top(y) - 0.02), 64, tennis ? 0.03 : 0.022, 6), matte(C.tape));
  shadows(tape);
  g.add(tape);
  if (!full) {
    const cord = new THREE.Mesh(new THREE.TubeGeometry(curve(bottom), 64, 0.008, 4), matte(C.ink));
    g.add(cord);
  } else {
    g.add(box(0.05, s.net_center, 0.02, C.tape, v3(0, 0, s.net_center / 2)));   // centre strap
  }
  for (const sgn of [-1, 1]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.05, postH + 0.03, 10), matte(C.post));
    v3(0, sgn * (span + 0.05), (postH + 0.03) / 2, post.position);
    shadows(post);
    g.add(post);
    if (tennis) {
      const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.07, 8), matte(C.tape));
      v3(0, sgn * s.post_y, 0.535, stick.position);
      g.add(stick);
    }
  }
}

export function buildHall(s: SportConsts): { group: THREE.Group; dims: HallDims } {
  const tennis = s.name === 'tennis';
  const pickle = s.name === 'pickleball';
  const g = new THREE.Group();
  const hx = tennis ? 19 : 10;     // area the shadow camera covers
  const hy = tennis ? 13.5 : 8;

  // a wide plain floor that fades into the fog
  rect(g, -150, 150, -150, 150, 0, flat(C.floor, 0));

  // court surface
  if (tennis) {
    rect(g, -(s.half + 6.4), s.half + 6.4, -(5.485 + 3.66), 5.485 + 3.66, 0.001, flat(C.tennisOut, 1));
    rect(g, -s.half, s.half, -5.485, 5.485, 0.002, flat(C.tennisIn, 1.5));
  } else if (pickle) {
    rect(g, -(s.half + s.x_back), s.half + s.x_back, -(s.hw + s.y_side), s.hw + s.y_side, 0.001, flat(C.pickleOut, 1));
    rect(g, -s.half, s.half, -s.hw, s.hw, 0.002, flat(C.pickleIn, 1.5));
    rect(g, -s.kitchen, s.kitchen, -s.hw, s.hw, 0.003, flat(C.kitchen, 1.75));
  } else {
    rect(g, -(s.half + 0.7), s.half + 0.7, -3.6, 3.6, 0.002, flat(C.badminton, 1));
  }
  courtLines(g, s);
  net(g, s);

  // umpire camera position (no chair drawn)
  const umpY = -((tennis ? 5.485 : pickle ? s.hw : 3.05) + 1.1);
  const seatH = tennis ? 2.0 : 1.5;

  return { group: g, dims: { hx, hy, umpire: v3(0, umpY, seatH + 0.95) } };
}
