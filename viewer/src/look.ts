// Palette and materials for the hand-drawn diorama look.
import * as THREE from 'three';

export const C = {
  paper: '#f4ecd8',
  ink: '#3a3128',
  wood: '#e8c99c',
  woodSide: '#c99f6e',
  mat: '#a9d4a1',
  tennisIn: '#9fc3e2',
  tennisOut: '#aed4a6',
  line: '#fffaf0',
  wall: '#f0e4c8',
  trim: '#d9c49f',
  window: '#c7e2ee',
  frame: '#fffaf0',
  bleacher: '#d8a97b',
  bleacherTop: '#e9c194',
  post: '#5a836d',
  tape: '#fffdf5',
  netMesh: '#3a3128',
  chair: '#7f9c8a',
  p0: '#ef8f6a',
  p0b: '#7c5b7e',
  p1: '#6ba8cd',
  p1b: '#43607a',
  skin: '#f6dcbc',
  shoe: '#4a4038',
  racket: '#4a4038',
  strings: '#fffaf0',
  ball: '#dcea67',
  shuttle: '#fffdf7',
  cork: '#f0cf9c',
};

export const PLAYER_COLORS = [C.p0, C.p1];
export const PLAYER_NAMES = ['Coral', 'Blue'];

let grad: THREE.DataTexture | null = null;
function gradientMap() {
  if (!grad) {
    const d = new Uint8Array([150, 150, 150, 255, 212, 212, 212, 255, 255, 255, 255, 255]);
    grad = new THREE.DataTexture(d, 3, 1, THREE.RGBAFormat);
    grad.minFilter = grad.magFilter = THREE.NearestFilter;
    grad.needsUpdate = true;
  }
  return grad;
}

const cache = new Map<string, THREE.MeshToonMaterial>();
export function toon(color: string): THREE.MeshToonMaterial {
  let m = cache.get(color);
  if (!m) {
    m = new THREE.MeshToonMaterial({ color, gradientMap: gradientMap() });
    cache.set(color, m);
  }
  return m;
}

/** Objects on layer 1 are drawn but get no ink outline. */
export function noOutline(o: THREE.Object3D) {
  o.traverse((c) => c.layers.set(1));
}

/** sim (x, y, z) z-up -> three (x, z, -y) y-up */
export function v3(x: number, y: number, z: number, out = new THREE.Vector3()) {
  return out.set(x, z, -y);
}

export function shadows(o: THREE.Object3D, cast = true, receive = true) {
  o.traverse((c) => {
    if ((c as THREE.Mesh).isMesh) {
      c.castShadow = cast;
      c.receiveShadow = receive;
    }
  });
}
