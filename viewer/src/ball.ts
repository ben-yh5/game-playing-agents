// Ball / shuttlecock, flight trail, predicted-landing marker and fading bounce marks.
import * as THREE from 'three';
import { Line2 } from 'three/examples/jsm/lines/Line2.js';
import { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { C, matte, shadows } from './look';

const UP = new THREE.Vector3(0, 1, 0);
const TRAIL_N = 36;

/** perforated plastic ball: rings of dark holes on an equirectangular map */
function holeTexture() {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 64;
  const g = c.getContext('2d')!;
  g.fillStyle = '#ffffff';
  g.fillRect(0, 0, 128, 64);
  g.fillStyle = '#4a4620';
  for (const [lat, n] of [[0, 10], [32, 12], [-32, 12], [62, 5], [-62, 5]]) {
    const y = 32 - (lat / 90) * 32;
    for (let k = 0; k < n; k++) {
      const x = ((k + (lat > 0 ? 0.5 : 0)) / n) * 128;
      g.beginPath();
      g.ellipse(x, y, 3.2 / Math.cos((lat * Math.PI) / 180), 3.2, 0, 0, Math.PI * 2);
      g.fill();
    }
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** soccer ball: dark patches on white (12 pentagon centres of an icosahedron) */
function soccerTexture() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 128;
  const g = c.getContext('2d')!;
  g.fillStyle = C.soccer;
  g.fillRect(0, 0, 256, 128);
  g.fillStyle = C.soccerPatch;
  const lat = (Math.atan(0.5) * 180) / Math.PI;     // 26.57 degrees
  const centres: [number, number][] = [[90, 0], [-90, 0]];
  for (let k = 0; k < 5; k++) centres.push([lat, k * 72], [-lat, k * 72 + 36]);
  for (const [la, lo] of centres) {
    const y = 64 - (la / 90) * 64;
    const rx = 13 / Math.max(Math.cos((la * Math.PI) / 180), 0.2);
    for (const off of [-256, 0, 256]) {
      g.beginPath();
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2;
        const px = (lo / 360) * 256 + off + Math.cos(a) * Math.min(rx, 128);
        const py = y + Math.sin(a) * 13;
        i ? g.lineTo(px, py) : g.moveTo(px, py);
      }
      g.fill();
    }
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** beach volleyball: yellow and blue curved panels */
function volleyTexture() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 128;
  const g = c.getContext('2d')!;
  g.fillStyle = C.volley;
  g.fillRect(0, 0, 256, 128);
  g.fillStyle = C.volleyPanel;
  for (let k = 0; k < 3; k++) {
    g.beginPath();
    for (let x = 0; x <= 256; x += 4) g.lineTo(x, 20 + k * 40 + 10 * Math.sin((x / 256) * Math.PI * 4 + k));
    for (let x = 256; x >= 0; x -= 4) g.lineTo(x, 34 + k * 40 + 10 * Math.sin((x / 256) * Math.PI * 4 + k));
    g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** basketball: orange with black seams (equator, a meridian ring and two curved panels) */
function basketballTexture() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 128;
  const g = c.getContext('2d')!;
  g.fillStyle = C.basketball;
  g.fillRect(0, 0, 256, 128);
  g.strokeStyle = C.seam;
  g.lineWidth = 2.5;
  g.beginPath();
  g.moveTo(0, 64);
  g.lineTo(256, 64);
  for (const x of [0, 128, 256]) {
    g.moveTo(x, 0);
    g.lineTo(x, 128);
  }
  g.stroke();
  for (const x0 of [64, 192]) {
    g.beginPath();
    for (let y = 0; y <= 128; y += 4) {
      const lat = ((y - 64) / 64) * (Math.PI / 2);
      const x = x0 + 40 * Math.cos(lat) * (x0 === 64 ? 1 : -1);
      y ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class BallView {
  group = new THREE.Group();
  private tennis: THREE.Mesh;
  private pickle: THREE.Mesh;
  private tt: THREE.Mesh;
  private soccer: THREE.Mesh;
  private volley: THREE.Mesh;
  private hoops: THREE.Mesh;
  private spin = new THREE.Quaternion();
  private lastPos = new THREE.Vector3();
  private shuttle = new THREE.Group();
  private trail: Line2;
  private trailGeo = new LineGeometry();
  trailMat: LineMaterial;
  private marker = new THREE.Group();
  private marks: THREE.Mesh[] = [];
  private sport = 'badminton';
  private markScale = 1;
  big = true;
  showTrail = true;

  constructor() {
    this.tennis = new THREE.Mesh(new THREE.SphereGeometry(0.0335, 16, 12), matte(C.ball));
    shadows(this.tennis, true, false);
    this.pickle = new THREE.Mesh(new THREE.SphereGeometry(0.037, 20, 14),
      new THREE.MeshStandardMaterial({ color: C.pickleball, map: holeTexture(), roughness: 0.6 }));
    shadows(this.pickle, true, false);
    this.tt = new THREE.Mesh(new THREE.SphereGeometry(0.02, 16, 12), new THREE.MeshStandardMaterial({ color: C.ttBall, roughness: 0.7 }));
    shadows(this.tt, true, false);
    this.soccer = new THREE.Mesh(new THREE.SphereGeometry(0.11, 28, 18), new THREE.MeshStandardMaterial({ map: soccerTexture(), roughness: 0.55 }));
    shadows(this.soccer, true, false);
    this.volley = new THREE.Mesh(new THREE.SphereGeometry(0.1066, 28, 18), new THREE.MeshStandardMaterial({ map: volleyTexture(), roughness: 0.6 }));
    shadows(this.volley, true, false);
    this.hoops = new THREE.Mesh(new THREE.SphereGeometry(0.12, 28, 18), new THREE.MeshStandardMaterial({ map: basketballTexture(), roughness: 0.75 }));
    shadows(this.hoops, true, false);

    const cork = new THREE.Mesh(new THREE.SphereGeometry(0.0135, 12, 8, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2), matte(C.cork));
    const skirt = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.013, 0.07, 14, 1, true), matte(C.shuttle));
    skirt.position.y = 0.035;
    (skirt.material as THREE.Material).side = THREE.DoubleSide;
    const rim = new THREE.Mesh(new THREE.TorusGeometry(0.034, 0.003, 4, 16), matte(C.ink));
    rim.rotation.x = Math.PI / 2;
    rim.position.y = 0.07;
    this.shuttle.add(cork, skirt, rim);
    shadows(this.shuttle, true, false);

    this.trailMat = new LineMaterial({ color: C.ink, linewidth: 1.6, transparent: true, opacity: 0.35, depthWrite: false });
    this.trailGeo.setPositions(new Array(TRAIL_N * 3).fill(0));
    this.trail = new Line2(this.trailGeo, this.trailMat);
    this.trail.frustumCulled = false;

    const ringMat = new THREE.MeshBasicMaterial({ color: C.ink, transparent: true, opacity: 0.4, depthWrite: false });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.2, 0.25, 32), ringMat);
    ring.rotation.x = -Math.PI / 2;
    const cross1 = new THREE.Mesh(new THREE.PlaneGeometry(0.34, 0.03), ringMat);
    cross1.rotation.x = -Math.PI / 2;
    const cross2 = cross1.clone();
    cross2.rotation.z = Math.PI / 2;
    this.marker.add(ring, cross1, cross2);

    for (let i = 0; i < 14; i++) {
      const m = new THREE.Mesh(
        new THREE.CircleGeometry(0.12, 20),
        new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0, depthWrite: false }),
      );
      m.rotation.x = -Math.PI / 2;
      m.scale.set(1.6, 1, 1);
      m.visible = false;
      this.marks.push(m);
      this.group.add(m);
    }
    this.group.add(this.tennis, this.pickle, this.tt, this.soccer, this.volley, this.hoops, this.shuttle, this.trail, this.marker);
  }

  setSport(name: string) {
    this.sport = name;
    this.tennis.visible = name === 'tennis';
    this.pickle.visible = name === 'pickleball';
    this.tt.visible = name === 'table_tennis';
    this.soccer.visible = name.startsWith('soccer');
    this.volley.visible = name === 'volleyball';
    this.hoops.visible = name === 'basketball';
    // markers sized for a 2.7 m table instead of a court
    this.markScale = name === 'table_tennis' ? 0.3 : 1;
    this.shuttle.visible = name === 'badminton';
  }

  setResolution(w: number, h: number) {
    this.trailMat.resolution.set(w, h);
  }

  /** pos/vel in three coords; trail newest-first; pred = landing (three) or null. */
  update(pos: THREE.Vector3, vel: THREE.Vector3, trail: THREE.Vector3[], pred: THREE.Vector3 | null, time: number) {
    const team = this.sport.startsWith('soccer') || this.sport === 'volleyball' || this.sport === 'basketball';
    const s = this.big ? (team ? 1.4 : 2) : 1;        // team balls are big enough already
    const obj = this.sport === 'tennis' ? this.tennis : this.sport === 'pickleball' ? this.pickle
      : this.sport === 'table_tennis' ? this.tt : this.sport === 'volleyball' ? this.volley
      : this.sport === 'basketball' ? this.hoops
      : this.sport.startsWith('soccer') ? this.soccer : this.shuttle;
    if (team) {
      // roll the ball with its motion so the panels turn
      const d = pos.clone().sub(this.lastPos);
      const r = 0.11;
      if (d.lengthSq() > 1e-8 && d.length() < 2) {
        const axis = new THREE.Vector3(d.z, 0, -d.x);
        if (axis.lengthSq() > 1e-10) this.spin.premultiply(new THREE.Quaternion().setFromAxisAngle(axis.normalize(), Math.hypot(d.x, d.z) / r));
      }
      this.lastPos.copy(pos);
      obj.quaternion.copy(this.spin);
    }
    obj.position.copy(pos);
    obj.scale.setScalar(s);
    if (this.sport === 'badminton') {
      // cork leads: skirt (+Y) points opposite the velocity
      if (vel.lengthSq() > 0.05) this.shuttle.quaternion.setFromUnitVectors(UP, vel.clone().normalize().negate());
      else this.shuttle.quaternion.identity();
    }

    this.trail.visible = this.showTrail && trail.length > 2;
    if (this.trail.visible) {
      const arr: number[] = [];
      for (let i = 0; i < TRAIL_N; i++) {
        const p = trail[Math.min(i, trail.length - 1)];
        arr.push(p.x, p.y, p.z);
      }
      this.trailGeo.setPositions(arr);
    }

    this.marker.visible = !!pred;
    if (pred) {
      this.marker.position.set(pred.x, pred.y + 0.012, pred.z);
      this.marker.scale.setScalar(this.markScale * (1 + 0.12 * Math.sin(time * 8)));
    }
  }

  /** marks: [three pos, age seconds, in] */
  setMarks(marks: { pos: THREE.Vector3; age: number; inside: boolean }[]) {
    this.marks.forEach((m, i) => {
      const k = marks[i];
      m.visible = !!k;
      if (!k) return;
      m.position.set(k.pos.x, k.pos.y + 0.008 + i * 0.0004, k.pos.z);
      m.scale.set(1.6 * this.markScale, this.markScale, 1);
      const mat = m.material as THREE.MeshBasicMaterial;
      mat.color.set(k.inside ? '#ffffff' : '#e4572e');
      mat.opacity = 0.85 * Math.max(0, 1 - k.age / 3);
    });
  }
}
