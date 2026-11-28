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

/** table tennis: table top, legs, 2 cm edge lines and the 3 mm centre line (ITTF Law 2.1) */
function table(g: THREE.Group, s: SportConsts) {
  const z = s.table_z;
  g.add(box(2 * s.half, 0.025, 2 * s.hw, C.ttTable, v3(0, 0, z - 0.0125)));
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) g.add(box(0.05, z - 0.025, 0.05, C.post, v3(sx * (s.half - 0.3), sy * (s.hw - 0.15), (z - 0.025) / 2)));
    g.add(box(0.05, 0.05, 2 * s.hw - 0.3, C.post, v3(sx * (s.half - 0.3), 0, 0.12)));     // foot bar
  }
  g.add(box(2 * s.half - 0.6, 0.05, 0.05, C.post, v3(0, 0, z - 0.06)));                    // frame under the top
  const mat = flat(C.line, 2);
  const w = 0.02;
  const zl = z + 0.001;
  for (const sg of [-1, 1]) {
    rect(g, sg * s.half - w / 2 - sg * w / 2, sg * s.half + w / 2 - sg * w / 2, -s.hw, s.hw, zl, mat);   // end line
    rect(g, -s.half, s.half, sg * s.hw - w / 2 - sg * w / 2, sg * s.hw + w / 2 - sg * w / 2, zl, mat);   // side line
  }
  rect(g, -s.half, s.half, -0.0015, 0.0015, zl, mat);                                     // centre line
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
  const tt = s.table_z > 0;
  const full = tennis || s.name === 'pickleball' || tt;   // the net hangs down to the court (or table)
  const span = tennis ? 6.4 : s.post_y;
  const postH = tennis ? 1.07 : s.net_post;
  const top = (y: number) => Math.min(s.net_center + (s.net_post - s.net_center) * (y / s.post_y) ** 2, postH);
  const bottom = (y: number) => (tt ? s.table_z + 0.004 : full ? 0.02 : top(y) - 0.76);
  const cell = tt ? 0.012 : full ? 0.05 : 0.025;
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
  const tapeR = tennis ? 0.03 : tt ? 0.006 : 0.022;
  const tape = new THREE.Mesh(new THREE.TubeGeometry(curve((y) => top(y) - tapeR), 64, tapeR, 6), matte(C.tape));
  shadows(tape);
  g.add(tape);
  if (!full) {
    const cord = new THREE.Mesh(new THREE.TubeGeometry(curve(bottom), 64, 0.008, 4), matte(C.ink));
    g.add(cord);
  } else if (!tt) {
    g.add(box(0.05, s.net_center, 0.02, C.tape, v3(0, 0, s.net_center / 2)));   // centre strap
  }
  if (tt) {
    // posts 15.25 cm outside the side lines, clamped to the table edge
    const h = s.net_post - s.table_z;
    for (const sgn of [-1, 1]) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, h, 10), matte(C.post));
      v3(0, sgn * span, s.table_z + h / 2, post.position);
      g.add(post);
      g.add(box(0.03, 0.012, span - s.hw + 0.02, C.post, v3(0, sgn * (s.hw + span) / 2, s.table_z + 0.006)));
      g.add(box(0.03, 0.06, 0.012, C.post, v3(0, sgn * (s.hw + 0.006), s.table_z - 0.025)));
    }
    return;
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
  const tt = s.table_z > 0;
  const g = new THREE.Group();
  const hx = tennis ? 19 : tt ? 7.5 : 10;     // area the shadow camera covers
  const hy = tennis ? 13.5 : tt ? 4.5 : 8;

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
  } else if (tt) {
    rect(g, -(s.half + s.x_back), s.half + s.x_back, -(s.hw + s.y_side), s.hw + s.y_side, 0.001, flat(C.ttFloor, 1));
  } else {
    rect(g, -(s.half + 0.7), s.half + 0.7, -3.6, 3.6, 0.002, flat(C.badminton, 1));
  }
  if (tt) table(g, s);
  else courtLines(g, s);
  net(g, s);

  // umpire camera position (no chair drawn); the table tennis umpire sits level with the net
  const umpY = -((tennis ? 5.485 : pickle ? s.hw : tt ? s.hw : 3.05) + (tt ? 2.2 : 1.1));
  const seatH = tennis ? 2.0 : tt ? 0.4 : 1.5;

  return { group: g, dims: { hx, hy, umpire: v3(0, umpY, seatH + 0.95) } };
}
