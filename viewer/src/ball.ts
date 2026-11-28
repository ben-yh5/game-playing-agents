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

export class BallView {
  group = new THREE.Group();
  private tennis: THREE.Mesh;
  private pickle: THREE.Mesh;
  private tt: THREE.Mesh;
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
    this.group.add(this.tennis, this.pickle, this.tt, this.shuttle, this.trail, this.marker);
  }

  setSport(name: string) {
    this.sport = name;
    this.tennis.visible = name === 'tennis';
    this.pickle.visible = name === 'pickleball';
    this.tt.visible = name === 'table_tennis';
    // markers sized for a 2.7 m table instead of a court
    this.markScale = name === 'table_tennis' ? 0.3 : 1;
    this.shuttle.visible = name === 'badminton';
  }

  setResolution(w: number, h: number) {
    this.trailMat.resolution.set(w, h);
  }

  /** pos/vel in three coords; trail newest-first; pred = landing (three) or null. */
  update(pos: THREE.Vector3, vel: THREE.Vector3, trail: THREE.Vector3[], pred: THREE.Vector3 | null, time: number) {
    const s = this.big ? 2 : 1;
    const obj = this.sport === 'tennis' ? this.tennis : this.sport === 'pickleball' ? this.pickle
      : this.sport === 'table_tennis' ? this.tt : this.shuttle;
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
