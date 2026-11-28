// Palette and materials: a quiet matte "studio" look.
import * as THREE from 'three';

export const C = {
  bg: '#eceef0',
  floor: '#e6e8eb',
  ink: '#1f2328',
  badminton: '#3f7d64',
  tennisIn: '#3e6e95',
  tennisOut: '#4f7f6a',
  pickleIn: '#3a6a8c',
  pickleOut: '#56806e',
  kitchen: '#5a86a6',
  ttFloor: '#9a4a40',
  ttTable: '#1f4a78',
  line: '#f7f7f5',
  post: '#2b2f33',
  tape: '#f7f7f5',
  p0: '#e4572e',
  p1: '#2a7fb8',
  skin: '#e3ddd5',
  shorts: '#3a3f45',
  shoe: '#2b2f33',
  racket: '#2b2f33',
  strings: '#f2f2ef',
  ball: '#d7e84a',
  pickleball: '#e8e23a',
  paddle: '#5d6670',
  ttBall: '#f08a24',
  rubberRed: '#c8312b',
  rubberBlack: '#1c1c1e',
  blade: '#c9a37a',
  shuttle: '#fafaf8',
  cork: '#d9b98c',
  pitch: '#4a8a5c',
  pitchOut: '#3f7350',
  board: '#f2f3f4',
  boardRail: '#2b2f33',
  sand: '#e6d3a6',
  sandOut: '#dcc797',
  vbLine: '#2f5f9e',
  antenna: '#d8403a',
  k0: '#9c2f14',
  k1: '#164e75',
  soccer: '#f7f7f5',
  soccerPatch: '#1f2328',
  volley: '#f2d24a',
  volleyPanel: '#2f6fb0',
  hardwood: '#d4a56a',
  hardwoodOut: '#b98c55',
  paint: '#b5683a',
  hoopLine: '#f7f7f5',
  rim: '#e0592a',
  glass: '#e8f0f4',
  hoopPost: '#2b2f33',
  pad: '#2a5c99',
  basketball: '#d9692c',
  seam: '#1f2328',
};

export const PLAYER_COLORS = [C.p0, C.p1];
export const PLAYER_NAMES = ['Red', 'Blue'];
export const KEEPER_COLORS = [C.k0, C.k1];

const cache = new Map<string, THREE.MeshStandardMaterial>();
export function matte(color: string): THREE.MeshStandardMaterial {
  let m = cache.get(color);
  if (!m) {
    m = new THREE.MeshStandardMaterial({ color, roughness: 0.9, metalness: 0 });
    cache.set(color, m);
  }
  return m;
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
