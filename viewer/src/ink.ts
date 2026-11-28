// Post pass: ink outlines from depth/normal discontinuities + paper grain.
import * as THREE from 'three';
import { C } from './look';

const frag = /* glsl */ `
uniform sampler2D tColor;
uniform sampler2D tNormal;
uniform sampler2D tDepth;
uniform vec2 texel;
uniform float near;
uniform float far;
uniform vec3 ink;
varying vec2 vUv;

float lin(vec2 uv) {
  float z = texture2D(tDepth, uv).x * 2.0 - 1.0;
  return 2.0 * near * far / (far + near - z * (far - near));
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

void main() {
  // a little wobble so lines feel drawn rather than rasterised
  vec2 wob = vec2(sin(vUv.y * 95.0), cos(vUv.x * 85.0)) * texel * 0.7;
  vec2 uv = vUv + wob;
  float d = lin(uv);
  vec3 n = texture2D(tNormal, uv).rgb * 2.0 - 1.0;
  float de = 0.0;
  float ne = 0.0;
  for (int i = 0; i < 4; i++) {
    vec2 o = (i == 0 ? vec2(texel.x, 0.0) : i == 1 ? vec2(-texel.x, 0.0) : i == 2 ? vec2(0.0, texel.y) : vec2(0.0, -texel.y)) * 1.3;
    float dn = lin(uv + o);
    de = max(de, (dn - d) / d);
    vec3 nn = texture2D(tNormal, uv + o).rgb * 2.0 - 1.0;
    ne = max(ne, 1.0 - dot(n, nn));
  }
  float edge = max(smoothstep(0.035, 0.1, de), smoothstep(0.25, 0.5, ne));
  edge *= smoothstep(140.0, 60.0, d);           // fade outlines far away
  vec3 col = texture2D(tColor, vUv).rgb;
  float g = mix(hash(floor(gl_FragCoord.xy)), hash(floor(gl_FragCoord.xy / 3.0) + 7.0), 0.5);
  col *= 0.965 + 0.045 * g;
  col = mix(col, ink, edge * 0.85);
  gl_FragColor = vec4(col, 1.0);
  #include <colorspace_fragment>
}`;

const vert = /* glsl */ `
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

export class InkPass {
  private colorRT: THREE.WebGLRenderTarget;
  private normalRT: THREE.WebGLRenderTarget;
  private normalMat = new THREE.MeshNormalMaterial();
  private quad: THREE.Mesh;
  private quadScene = new THREE.Scene();
  private quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private mat: THREE.ShaderMaterial;
  private paper = new THREE.Color(C.paper);

  constructor(private renderer: THREE.WebGLRenderer) {
    this.colorRT = new THREE.WebGLRenderTarget(1, 1, { samples: 4, type: THREE.HalfFloatType });
    this.normalRT = new THREE.WebGLRenderTarget(1, 1, { depthTexture: new THREE.DepthTexture(1, 1) });
    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        tColor: { value: this.colorRT.texture },
        tNormal: { value: this.normalRT.texture },
        tDepth: { value: this.normalRT.depthTexture },
        texel: { value: new THREE.Vector2() },
        near: { value: 0.1 },
        far: { value: 400 },
        ink: { value: new THREE.Color(C.ink) },
      },
      vertexShader: vert,
      fragmentShader: frag,
      depthTest: false,
      depthWrite: false,
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.mat);
    this.quadScene.add(this.quad);
  }

  setSize(w: number, h: number) {
    const pr = this.renderer.getPixelRatio();
    this.colorRT.setSize(w * pr, h * pr);
    this.normalRT.setSize(w * pr, h * pr);
    this.mat.uniforms.texel.value.set(1 / (w * pr), 1 / (h * pr));
  }

  render(scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
    const r = this.renderer;
    this.mat.uniforms.near.value = camera.near;
    this.mat.uniforms.far.value = camera.far;

    // normals + depth of outline-able objects (layer 0 only)
    const bg = scene.background;
    const mask = camera.layers.mask;
    scene.background = null;
    scene.overrideMaterial = this.normalMat;
    camera.layers.set(0);
    r.shadowMap.autoUpdate = false;
    r.setRenderTarget(this.normalRT);
    r.setClearColor(0x8080ff, 1);
    r.clear();
    r.render(scene, camera);
    camera.layers.mask = mask;
    scene.overrideMaterial = null;
    scene.background = bg;

    // colour
    r.shadowMap.needsUpdate = true;
    r.setRenderTarget(this.colorRT);
    r.setClearColor(this.paper, 1);
    r.clear();
    r.render(scene, camera);

    r.setRenderTarget(null);
    r.render(this.quadScene, this.quadCam);
  }
}
