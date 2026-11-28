// Indoor hall diorama: wooden floor slab, court surface + lines, net, walls, bleachers.
import * as THREE from 'three';
import { C, noOutline, shadows, toon, v3 } from './look';
import type { SportConsts } from './types';

export interface HallDims {
  hx: number;           // half length of the floor (sim x)
  hy: number;           // half width of the floor (sim y)
  umpire: THREE.Vector3; // umpire eye position (three coords)
}

function plankTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d')!;
  const rows = 16;
  const h = 512 / rows;
  for (let r = 0; r < rows; r++) {
    const shade = 228 + Math.round(Math.sin(r * 12.9898) * 6);
    g.fillStyle = `rgb(${shade}, ${shade - 27}, ${shade - 72})`;
    g.fillRect(0, r * h, 512, h);
    g.fillStyle = 'rgba(120, 80, 40, 0.28)';
    g.fillRect(0, r * h, 512, 1.5);
    const off = ((r * 137) % 4) * 128 + 40;
    g.fillRect(off % 512, r * h, 1.5, h);
    g.fillRect((off + 256) % 512, r * h, 1.5, h);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

function netTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 32;
  const g = c.getContext('2d')!;
  g.clearRect(0, 0, 32, 32);
  g.strokeStyle = 'rgba(58, 49, 40, 0.9)';
  g.lineWidth = 3;
  g.strokeRect(0, 0, 32, 32);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

function flat(color: string, offset: number) {
  const m = toon(color).clone();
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
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), toon(color));
  m.position.copy(at);
  shadows(m);
  return m;
}

function courtLines(g: THREE.Group, s: SportConsts) {
  const tennis = s.name === 'tennis';
  const w = tennis ? 0.05 : 0.04;
  const mat = flat(C.line, 2);
  const z = 0.004;
  const seg = (x0: number, y0: number, x1: number, y1: number, width = w) => {
    if (x0 === x1) rect(g, x0 - width / 2, x0 + width / 2, Math.min(y0, y1), Math.max(y0, y1), z, mat);
    else rect(g, Math.min(x0, x1), Math.max(x0, x1), y0 - width / 2, y0 + width / 2, z, mat);
  };
  const H = s.half;
  const dw = tennis ? 5.485 : 3.05;   // doubles half width
  for (const sgn of [-1, 1]) {
    seg(sgn * H, -dw, sgn * H, dw, tennis ? 0.1 : w);                // baseline
    seg(-H, sgn * s.hw, H, sgn * s.hw);                                // singles sideline
    seg(-H, sgn * dw, H, sgn * dw);                                    // doubles sideline
    if (tennis) {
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
  const span = tennis ? 6.4 : s.post_y;
  const postH = tennis ? 1.07 : s.net_post;
  const top = (y: number) => Math.min(s.net_center + (s.net_post - s.net_center) * (y / s.post_y) ** 2, postH);
  const bottom = (y: number) => (tennis ? 0.02 : top(y) - 0.76);
  const cell = tennis ? 0.05 : 0.025;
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
  noOutline(mesh);
  g.add(mesh);

  const curve = (f: (y: number) => number) =>
    new THREE.CatmullRomCurve3(Array.from({ length: 25 }, (_, i) => v3(0, -span + (2 * span * i) / 24, f(-span + (2 * span * i) / 24))));
  const tape = new THREE.Mesh(new THREE.TubeGeometry(curve((y) => top(y) - 0.02), 64, tennis ? 0.03 : 0.022, 6), toon(C.tape));
  shadows(tape);
  g.add(tape);
  if (!tennis) {
    const cord = new THREE.Mesh(new THREE.TubeGeometry(curve(bottom), 64, 0.008, 4), toon(C.ink));
    g.add(cord);
  } else {
    g.add(box(0.05, s.net_center, 0.02, C.tape, v3(0, 0, s.net_center / 2)));   // centre strap
  }
  for (const sgn of [-1, 1]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.05, postH + 0.03, 10), toon(C.post));
    v3(0, sgn * (span + 0.05), (postH + 0.03) / 2, post.position);
    shadows(post);
    g.add(post);
    if (tennis) {
      const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.07, 8), toon(C.tape));
      v3(0, sgn * s.post_y, 0.535, stick.position);
      g.add(stick);
    }
  }
}

function wallWithWindows(len: number, height: number, along: 'x' | 'y', at: THREE.Vector3, inward: number) {
  const g = new THREE.Group();
  const thick = 0.35;
  const w = along === 'x' ? len : thick;
  const d = along === 'x' ? thick : len;
  g.add(box(w, height, d, C.wall, at.clone().setY(height / 2)));
  g.add(box(along === 'x' ? len : thick + 0.1, 0.25, along === 'x' ? thick + 0.1 : len, C.trim, at.clone().setY(0.6)));
  const nWin = Math.max(2, Math.floor(len / 4.5));
  for (let i = 0; i < nWin; i++) {
    const u = -len / 2 + (len / nWin) * (i + 0.5);
    const ww = (len / nWin) * 0.62;
    const wh = height * 0.38;
    const c = at.clone().setY(height * 0.62);
    if (along === 'x') c.x += u;
    else c.z += u;
    const offset = (thick / 2 + 0.02) * inward;
    if (along === 'x') c.z += offset;
    else c.x += offset;
    const fw = along === 'x' ? ww + 0.16 : 0.06;
    const fd = along === 'x' ? 0.06 : ww + 0.16;
    g.add(box(fw, wh + 0.16, fd, C.frame, c));
    const pane = box(along === 'x' ? ww : 0.07, wh, along === 'x' ? 0.07 : ww, C.window, c);
    g.add(pane);
    // mullion
    g.add(box(along === 'x' ? 0.06 : 0.08, wh, along === 'x' ? 0.08 : 0.06, C.frame, c));
  }
  return g;
}

function bleachers(g: THREE.Group, hx: number, yStart: number, depth: number) {
  const rows = 4;
  const rowD = depth / rows;
  const len = hx * 1.3;
  const seats: THREE.Vector3[] = [];
  for (let r = 0; r < rows; r++) {
    const h = 0.45 * (r + 1);
    const y = yStart + rowD * (r + 0.5);
    g.add(box(len, h, rowD, r % 2 ? C.bleacher : C.bleacherTop, v3(0, y, h / 2)));
    for (let x = -len / 2 + 0.5; x < len / 2 - 0.3; x += 0.62) {
      if (Math.sin(x * 7.13 + r * 3.7) > -0.25) seats.push(v3(x + Math.sin(x * 3.1 + r) * 0.08, y + 0.05, h));
    }
  }
  const palette = ['#ef8f6a', '#6ba8cd', '#f2c46d', '#9cc98f', '#c7a2d6', '#f0a7b5', '#8fb5a6'];
  const body = new THREE.InstancedMesh(new THREE.BoxGeometry(0.36, 0.5, 0.28), toon('#ffffff'), seats.length);
  const head = new THREE.InstancedMesh(new THREE.BoxGeometry(0.22, 0.22, 0.22), toon(C.skin), seats.length);
  const m = new THREE.Matrix4();
  seats.forEach((p, i) => {
    m.makeTranslation(p.x, p.y + 0.25, p.z);
    body.setMatrixAt(i, m);
    body.setColorAt(i, new THREE.Color(palette[(i * 5) % palette.length]));
    m.makeTranslation(p.x, p.y + 0.63, p.z);
    head.setMatrixAt(i, m);
  });
  shadows(body);
  shadows(head);
  g.add(body, head);
}

function umpireChair(g: THREE.Group, y: number, seatH: number) {
  const c = new THREE.Group();
  for (const dx of [-0.3, 0.3])
    for (const dy of [-0.3, 0.3]) c.add(box(0.07, seatH, 0.07, C.chair, v3(dx, y + dy, seatH / 2)));
  c.add(box(0.75, 0.08, 0.75, C.chair, v3(0, y, seatH)));
  c.add(box(0.75, 0.6, 0.08, C.chair, v3(0, y - 0.35, seatH + 0.3)));
  for (let k = 1; k < 4; k++) c.add(box(0.6, 0.05, 0.08, C.chair, v3(0, y + 0.34, (seatH * k) / 4)));
  g.add(c);
}

export function buildHall(s: SportConsts): { group: THREE.Group; dims: HallDims } {
  const tennis = s.name === 'tennis';
  const g = new THREE.Group();
  const hx = tennis ? 19 : 10;
  const hy = tennis ? 13.5 : 8;
  const slab = 0.6;

  // floor slab (a diorama block)
  const side = new THREE.Mesh(new THREE.BoxGeometry(2 * hx, slab, 2 * hy), toon(C.woodSide));
  side.position.y = -slab / 2 - 0.001;
  side.receiveShadow = true;
  g.add(side);
  const floorMat = new THREE.MeshToonMaterial({ map: plankTexture(), color: '#ffffff' });
  floorMat.map!.repeat.set((2 * hx) / 3, (2 * hy) / 3);
  rect(g, -hx, hx, -hy, hy, 0, floorMat);

  // court surface
  if (tennis) {
    rect(g, -(s.half + 6.4), s.half + 6.4, -(5.485 + 3.66), 5.485 + 3.66, 0.001, flat(C.tennisOut, 1));
    rect(g, -s.half, s.half, -5.485, 5.485, 0.002, flat(C.tennisIn, 1.5));
  } else {
    rect(g, -(s.half + 0.7), s.half + 0.7, -3.6, 3.6, 0.002, flat(C.mat, 1));
  }
  courtLines(g, s);
  net(g, s);

  // far end wall and back side wall with windows; the near end and the umpire side stay open
  const height = tennis ? 7 : 5.5;
  g.add(wallWithWindows(2 * hy, height, 'y', v3(hx + 0.17, 0, 0), -1));
  g.add(wallWithWindows(2 * hx + 0.35, height, 'x', v3(0.17, hy + 0.17, 0), 1));
  const bleachStart = tennis ? 5.485 + 3.66 + 0.4 : 3.6 + 0.9;
  bleachers(g, hx, bleachStart, hy - bleachStart - 0.2);

  const umpY = -((tennis ? 5.485 : 3.05) + 1.1);
  const seatH = tennis ? 2.0 : 1.5;
  umpireChair(g, umpY, seatH);

  return { group: g, dims: { hx, hy, umpire: v3(0, umpY, seatH + 0.95) } };
}
