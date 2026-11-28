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

/** soccer: pitch, lines, boards round the edge and the two goals with nets */
function soccerPitch(g: THREE.Group, s: SportConsts) {
  const H = s.half;
  const W = s.hw;
  const gw = s.goal_w!;
  const gh = s.goal_h!;
  const gd = s.goal_d!;
  const pr = s.post_r!;
  rect(g, -(H + 2.5), H + 2.5, -(W + 2.5), W + 2.5, 0.001, flat(C.pitchOut, 1));
  rect(g, -H, H, -W, W, 0.002, flat(C.pitch, 1.5));
  const mat = flat(C.line, 2);
  const w = 0.08;
  const z = 0.004;
  rect(g, -w / 2, w / 2, -W, W, z, mat);                                   // halfway line
  for (const sg of [-1, 1]) {
    rect(g, sg * H - w / 2 - (sg * w) / 2, sg * H + w / 2 - (sg * w) / 2, -W, W, z, mat);   // goal lines
    rect(g, -H, H, sg * W - w / 2 - (sg * w) / 2, sg * W + w / 2 - (sg * w) / 2, z, mat);   // touchlines
    if (s.keeper) {
      // keeper area (a rectangle here, not futsal's quarter circles)
      const bx = sg * (H - s.box_x!);
      rect(g, bx - w / 2, bx + w / 2, -s.box_y!, s.box_y!, z, mat);
      for (const sy of [-1, 1]) rect(g, Math.min(bx, sg * H), Math.max(bx, sg * H), sy * s.box_y! - w / 2, sy * s.box_y! + w / 2, z, mat);
    }
  }
  const r = Math.min(3, W * 0.35);                                         // centre circle
  const ring = new THREE.Mesh(new THREE.RingGeometry(r - w / 2, r + w / 2, 64), mat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = z;
  g.add(ring);
  const spot = new THREE.Mesh(new THREE.CircleGeometry(0.12, 20), mat);
  spot.rotation.x = -Math.PI / 2;
  spot.position.y = z;
  g.add(spot);

  // boards (1 m, with a rail), leaving the goal mouths open
  const bh = 1.0;
  const t = 0.08;
  const board = (x0: number, x1: number, y0: number, y1: number) => {
    g.add(box(x1 - x0, bh, y1 - y0, C.board, v3((x0 + x1) / 2, (y0 + y1) / 2, bh / 2)));
    g.add(box(x1 - x0 + 0.01, 0.04, y1 - y0 + 0.01, C.boardRail, v3((x0 + x1) / 2, (y0 + y1) / 2, bh)));
  };
  for (const sg of [-1, 1]) {
    board(-H - t, H + t, sg * W + (sg > 0 ? 0 : -t), sg * W + (sg > 0 ? t : 0));
    const x0 = sg > 0 ? H : -H - t;
    board(x0, x0 + t, -W, -gw / 2 - 2 * pr);
    board(x0, x0 + t, gw / 2 + 2 * pr, W);
    if (gh < bh) board(x0, x0 + t, -gw / 2 - 2 * pr, gw / 2 + 2 * pr);     // above a low goal
  }

  // goals: posts and crossbar on the line, a frame and a net behind
  const post = matte(C.tape);
  const netMat = new THREE.MeshBasicMaterial({ map: netTexture(), transparent: true, side: THREE.DoubleSide, depthWrite: false });
  const panel = (wd: number, ht: number, at: THREE.Vector3, rotY: number, rotX = 0) => {
    const geo = new THREE.PlaneGeometry(wd, ht);
    const uv = geo.attributes.uv;
    for (let i = 0; i < uv.count; i++) uv.setXY(i, (uv.getX(i) * wd) / 0.1, (uv.getY(i) * ht) / 0.1);
    const m = new THREE.Mesh(geo, netMat);
    m.position.copy(at);
    m.rotation.set(rotX, rotY, 0, 'YXZ');
    g.add(m);
  };
  for (const sg of [-1, 1]) {
    const x = sg * H;
    for (const sy of [-1, 1]) {
      const p = new THREE.Mesh(new THREE.CylinderGeometry(pr, pr, gh, 12), post);
      v3(x, sy * (gw / 2 + pr), gh / 2, p.position);
      shadows(p);
      g.add(p);
      const back = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, gh, 6), matte(C.post));
      v3(x + sg * gd, sy * (gw / 2 + pr), gh / 2, back.position);
      g.add(back);
      panel(gd, gh, v3(x + (sg * gd) / 2, sy * (gw / 2 + pr), gh / 2), 0);         // side nets
    }
    const bar = new THREE.Mesh(new THREE.CylinderGeometry(pr, pr, gw + 4 * pr, 12), post);
    bar.rotation.x = Math.PI / 2;
    v3(x, 0, gh + pr, bar.position);
    shadows(bar);
    g.add(bar);
    panel(gw + 2 * pr, gh, v3(x + sg * gd, 0, gh / 2), Math.PI / 2);                 // back net
    panel(gw + 2 * pr, gd, v3(x + (sg * gd) / 2, 0, gh), Math.PI / 2, -Math.PI / 2);  // roof
  }
}

/** beach volleyball: sand, 5 cm court lines, net with its top band, antennae and posts */
function beachCourt(g: THREE.Group, s: SportConsts) {
  const H = s.half;
  const W = s.hw;
  const nh = s.net_h!;
  rect(g, -(H + s.x_back + 2), H + s.x_back + 2, -(W + s.y_side + 2), W + s.y_side + 2, 0.001, flat(C.sandOut, 1));
  rect(g, -(H + s.x_back), H + s.x_back, -(W + s.y_side), W + s.y_side, 0.002, flat(C.sand, 1.5));
  const mat = flat(C.vbLine, 2);
  const w = 0.05;
  for (const sg of [-1, 1]) {
    rect(g, sg * H - w / 2 - (sg * w) / 2, sg * H + w / 2 - (sg * w) / 2, -W, W, 0.004, mat);   // end lines
    rect(g, -H, H, sg * W - w / 2 - (sg * w) / 2, sg * W + w / 2 - (sg * w) / 2, 0.004, mat);   // sidelines
  }
  // net: 1 m deep mesh under a 7 cm band, 8.5 m long; posts ~0.8 m outside the sidelines
  const span = W + 0.25;
  const geo = new THREE.PlaneGeometry(2 * span, 1.0);
  const uv = geo.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, (uv.getX(i) * 2 * span) / 0.1, uv.getY(i) / 0.1);
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: netTexture(), transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  mesh.rotation.y = Math.PI / 2;
  v3(0, 0, nh - 0.5, mesh.position);
  g.add(mesh);
  g.add(box(0.02, 0.07, 2 * span, C.tape, v3(0, 0, nh - 0.035)));
  g.add(box(0.02, 0.05, 2 * span, C.tape, v3(0, 0, nh - 1.0)));
  for (const sg of [-1, 1]) {
    // antenna: 1.8 m rod, 0.8 m of it above the net, in red and white bands
    for (let k = 0; k < 9; k++) {
      const seg = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.2, 6), matte(k % 2 ? C.tape : C.antenna));
      v3(0, sg * W, nh - 1.0 + 0.1 + k * 0.2, seg.position);
      g.add(seg);
    }
    const p = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, nh + 0.1, 12), matte(C.post));
    v3(0, sg * (W + 0.8), (nh + 0.1) / 2, p.position);
    shadows(p);
    g.add(p);
    g.add(box(0.02, 0.02, 0.55, C.post, v3(0, sg * (span + 0.27), nh - 0.035)));           // cable to the post
  }
}

/** flat arc of a line (sim angles from +x, counter-clockwise) centred at (cx, cy) */
function arc(g: THREE.Group, cx: number, cy: number, r: number, w: number, a0: number, len: number, z: number, mat: THREE.Material) {
  const m = new THREE.Mesh(new THREE.RingGeometry(r - w / 2, r + w / 2, 64, 1, a0, len), mat);
  m.rotation.x = -Math.PI / 2;
  v3(cx, cy, z, m.position);
  g.add(m);
}

/** 3x3 basketball: hardwood half court, 5 cm lines (boundary, 2-point arc, key, free-throw
 *  line and circle, no-charge semicircle), the backboard with its target box, rim, net and
 *  the stanchion behind the end line */
function basketballCourt(g: THREE.Group, s: SportConsts) {
  const H = s.half;
  const W = s.hw;
  const bx = s.basket_x!;
  rect(g, -(H + s.x_back), H + s.x_back, -(W + s.y_side), W + s.y_side, 0.001, flat(C.hardwoodOut, 1));
  rect(g, -H, H, -W, W, 0.002, flat(C.hardwood, 1.5));
  const kw = s.key_w! / 2;
  const ft = s.ft_x!;
  rect(g, ft, H, -kw, kw, 0.003, flat(C.paint, 1.75));
  const mat = flat(C.hoopLine, 2);
  const w = 0.05;
  const z = 0.004;
  for (const sg of [-1, 1]) {
    rect(g, sg * H - w / 2 - (sg * w) / 2, sg * H + w / 2 - (sg * w) / 2, -W, W, z, mat);   // end line, top line
    rect(g, -H, H, sg * W - w / 2 - (sg * w) / 2, sg * W + w / 2 - (sg * w) / 2, z, mat);   // sidelines
    rect(g, ft, H, sg * kw - w / 2, sg * kw + w / 2, z, mat);                                 // key sides
  }
  rect(g, ft - w / 2, ft + w / 2, -kw, kw, z, mat);                                         // free-throw line
  arc(g, ft, 0, 1.8, w, Math.PI / 2, Math.PI, z, mat);                                       // free-throw circle (court side)
  // 2-point line: an arc round the rim centre that meets straight parts near the sidelines
  const th = Math.asin(s.arc_y! / s.arc_r!);
  arc(g, bx, 0, s.arc_r!, w, Math.PI - th, 2 * th, z, mat);
  const x0 = bx - s.arc_r! * Math.cos(th);
  for (const sg of [-1, 1]) rect(g, x0, H, sg * s.arc_y! - w / 2, sg * s.arc_y! + w / 2, z, mat);
  // no-charge semicircle with its short straight lines toward the end line
  arc(g, bx, 0, s.nocharge_r!, w, Math.PI / 2, Math.PI, z + 0.0005, mat);
  for (const sg of [-1, 1]) rect(g, bx, bx + 0.375, sg * s.nocharge_r! - w / 2, sg * s.nocharge_r! + w / 2, z + 0.0005, mat);

  // backboard: tinted glass with a white edge band and target box above the rim
  const bz = s.board_z!;
  const bh = s.board_h!;
  const bw = s.board_w!;
  const glass = new THREE.MeshStandardMaterial({ color: C.glass, roughness: 0.2, transparent: true, opacity: 0.45 });
  const board = new THREE.Mesh(new THREE.BoxGeometry(0.03, bh, bw), glass);
  v3(s.board_x! + 0.015, 0, bz + bh / 2, board.position);
  g.add(board);
  const band = (y0: number, y1: number, z0: number, z1: number, x = s.board_x! - 0.001) =>
    g.add(box(0.012, z1 - z0, y1 - y0, C.hoopLine, v3(x, (y0 + y1) / 2, (z0 + z1) / 2)));
  band(-bw / 2, bw / 2, bz, bz + 0.05);
  band(-bw / 2, bw / 2, bz + bh - 0.05, bz + bh);
  for (const sg of [-1, 1]) band(sg > 0 ? bw / 2 - 0.05 : -bw / 2, sg > 0 ? bw / 2 : -bw / 2 + 0.05, bz, bz + bh);
  const rz = s.rim_z!;
  for (const sg of [-1, 1]) band(sg * 0.295 - 0.025, sg * 0.295 + 0.025, rz, rz + 0.45);   // target box 0.59 x 0.45
  band(-0.295, 0.295, rz + 0.4, rz + 0.45);
  band(-0.295, 0.295, rz, rz + 0.05);
  // rim and its bracket
  const R = s.rim_r! + s.rim_t!;
  const rim = new THREE.Mesh(new THREE.TorusGeometry(R, s.rim_t! * 1.4, 8, 40), matte(C.rim));
  rim.rotation.x = Math.PI / 2;
  v3(bx, 0, rz, rim.position);
  shadows(rim);
  g.add(rim);
  g.add(box(s.board_x! - (bx + R), 0.03, 0.12, C.rim, v3((s.board_x! + bx + R) / 2, 0, rz - 0.02)));
  // net: a tapered open mesh tube hanging 0.42 m under the ring
  const tex = netTexture();
  tex.repeat.set(12, 4);
  const net = new THREE.Mesh(new THREE.CylinderGeometry(s.rim_r!, 0.14, 0.42, 24, 1, true),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide, depthWrite: false, color: '#ffffff' }));
  v3(bx, 0, rz - 0.21, net.position);
  g.add(net);
  // stanchion: padded base and post behind the end line, an arm to the back of the board
  const px = H + 1.2;
  g.add(box(0.9, 0.5, 1.2, C.pad, v3(px + 0.2, 0, 0.25)));
  g.add(box(0.18, 3.3, 0.18, C.hoopPost, v3(px, 0, 0.5 + 1.65)));
  g.add(box(px - s.board_x! - 0.03, 0.14, 0.14, C.hoopPost, v3((px + s.board_x! + 0.03) / 2, 0, bz + bh / 2)));
}

export function buildHall(s: SportConsts): { group: THREE.Group; dims: HallDims } {
  const tennis = s.name === 'tennis';
  const pickle = s.name === 'pickleball';
  const tt = s.table_z > 0;
  const g = new THREE.Group();

  // a wide plain floor that fades into the fog
  rect(g, -150, 150, -150, 150, 0, flat(C.floor, 0));
  if (s.kind === 'soccer') {
    soccerPitch(g, s);
    // camera position of a fourth official at the halfway line, a few rows up
    return { group: g, dims: { hx: s.half + 3, hy: s.hw + 3, umpire: v3(0, -(s.hw + 3.5), 3.2) } };
  }
  if (s.kind === 'volleyball') {
    beachCourt(g, s);
    // the first referee stands on a platform at the net post (a step back, so the antenna isn't in the way)
    return { group: g, dims: { hx: s.half + 4, hy: s.hw + 4, umpire: v3(-0.6, -(s.hw + 2.2), s.net_h! + 1.2) } };
  }
  if (s.kind === 'basketball') {
    basketballCourt(g, s);
    // a referee's view from a few rows up the stand at the sideline, near the free-throw line
    return { group: g, dims: { hx: s.half + 3, hy: s.hw + 2, umpire: v3(s.ft_x! - 1.5, -(s.hw + 3.0), 2.8) } };
  }
  const hx = tennis ? 19 : tt ? 7.5 : 10;     // area the shadow camera covers
  const hy = tennis ? 13.5 : tt ? 4.5 : 8;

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
