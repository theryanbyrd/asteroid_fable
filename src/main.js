import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ---------------------------------------------------------------------------
// Every asteroid's position is computed on the GPU each frame: the vertex
// shader solves Kepler's equation from the packed orbital elements, so the
// whole catalog (~1.5M objects) animates in a single draw call.
// Units: 1 scene unit = 1 AU. Ecliptic plane mapped to scene XZ (y up).
// ---------------------------------------------------------------------------

const JD_BASE = 2440000; // epoch days in the data file are JD - 2440000
const nowDay = () => Date.now() / 86400000 + 2440587.5 - JD_BASE;

const VERT = /* glsl */ `
precision highp float;
attribute float position; // semi-major axis a (AU)
attribute float ecc;      // eccentricity      (normalized 0..1)
attribute float ainc;     // inclination       (normalized, *2pi)
attribute float anode;    // ascending node    (normalized, *2pi)
attribute float aperi;    // arg of perihelion (normalized, *2pi)
attribute float am0;      // mean anomaly @ epoch (normalized, *2pi)
attribute float aepoch;   // epoch, days since JD 2440000 (raw uint16)
attribute float amag;     // absolute magnitude H * 6 (raw uint8, 255 = unknown)

uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform float uDay;   // current sim time, days since JD 2440000
uniform float uSize;  // point size multiplier (slider * pixelRatio)

varying vec3 vColor;
varying float vAlpha;

const float TWO_PI = 6.28318530718;
const float K_GAUSS = 0.01720209895; // rad/day at 1 AU (Gaussian grav. constant)

void main() {
  float a = position;
  float e = ecc;

  // mean anomaly now
  float n = K_GAUSS / (a * sqrt(a));
  float M = am0 * TWO_PI + n * (uDay - aepoch);
  M = mod(M, TWO_PI);

  // Kepler's equation, Newton iterations
  float E = M + e * sin(M);
  for (int k = 0; k < 7; k++) {
    E -= (E - e * sin(E) - M) / (1.0 - e * cos(E));
  }

  // position in orbital plane
  float xo = a * (cos(E) - e);
  float yo = a * sqrt(1.0 - e * e) * sin(E);

  // rotate to ecliptic frame
  float i = ainc * TWO_PI, om = anode * TWO_PI, w = aperi * TWO_PI;
  float cO = cos(om), sO = sin(om), ci = cos(i), si = sin(i), cw = cos(w), sw = sin(w);
  float xe = (cO * cw - sO * sw * ci) * xo + (-cO * sw - sO * cw * ci) * yo;
  float ye = (sO * cw + cO * sw * ci) * xo + (-sO * sw + cO * cw * ci) * yo;
  float ze = (sw * si) * xo + (cw * si) * yo;

  vec4 mv = modelViewMatrix * vec4(xe, ze, -ye, 1.0);
  gl_Position = projectionMatrix * mv;

  // dynamical-class color from a and perihelion distance q
  float q = a * (1.0 - e);
  vec3 col;
  if (q < 1.3)        col = vec3(1.00, 0.36, 0.30); // near-Earth
  else if (a < 2.0)   col = vec3(1.00, 0.70, 0.30); // Mars-crossers / Hungarias
  else if (a < 3.2)   col = vec3(0.50, 0.83, 1.00); // main belt
  else if (a < 5.5)   col = vec3(1.00, 0.88, 0.40); // Hildas + trojans
  else if (a < 30.1)  col = vec3(0.76, 0.61, 1.00); // centaurs
  else                col = vec3(1.00, 0.54, 0.85); // TNOs
  vColor = col;

  // bigger & brighter for intrinsically large bodies (low H)
  float H = amag / 6.0;
  float px = 0.9 + max(0.0, 16.0 - H) * 0.24;
  gl_PointSize = clamp(px, 0.85, 9.0) * uSize;
  vAlpha = clamp(0.85 - H * 0.022, 0.18, 0.8);
}
`;

const FRAG = /* glsl */ `
precision highp float;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  float r2 = dot(d, d);
  if (r2 > 0.25) discard;
  float fall = 1.0 - smoothstep(0.05, 0.25, r2);
  gl_FragColor = vec4(vColor, vAlpha * fall);
}
`;

// --- renderer / scene -------------------------------------------------------
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, 1, 0.005, 6000);
camera.position.set(0, 6.0, 8.5);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.05;
controls.maxDistance = 2500;

function resize() {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

// --- background stars -------------------------------------------------------
{
  const N = 3500, pos = new Float32Array(N * 3);
  let s = 12345;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let k = 0; k < N; k++) {
    const u = rnd() * 2 - 1, t = rnd() * Math.PI * 2, r = Math.sqrt(1 - u * u);
    pos.set([2800 * r * Math.cos(t), 2800 * u, 2800 * r * Math.sin(t)], k * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({
    color: 0x556077, size: 1.4, sizeAttenuation: false, depthWrite: false,
  })));
}

// --- sun ---------------------------------------------------------------------
function discTexture(stops) {
  const cv = document.createElement('canvas');
  cv.width = cv.height = 64;
  const ctx = cv.getContext('2d');
  const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  for (const [o, c] of stops) grad.addColorStop(o, c);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(cv);
}
{
  const sun = new THREE.Sprite(new THREE.SpriteMaterial({
    map: discTexture([[0, 'rgba(255,255,240,1)'], [0.25, 'rgba(255,230,150,0.9)'], [1, 'rgba(255,180,60,0)']]),
    blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: false,
  }));
  sun.scale.set(0.09, 0.09, 1);
  scene.add(sun);
}

// --- planets (JPL approximate elements, J2000 + per-century rates) ----------
// [a, e, I, L, varpi, node] + rates; angles in degrees, a in AU.
const PLANETS = [
  ['Mercury', 0x9c9ca4, [0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593],
    [0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081]],
  ['Venus', 0xe6c87a, [0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255],
    [0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418]],
  ['Earth', 0x6ea8ff, [1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0],
    [0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0]],
  ['Mars', 0xff7a5c, [1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891],
    [0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343]],
  ['Jupiter', 0xe8b27a, [5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909],
    [-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106]],
  ['Saturn', 0xf0d9a0, [9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448],
    [-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794]],
  ['Uranus', 0x9fe6e0, [19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503],
    [-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589]],
  ['Neptune', 0x6f8cff, [30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574],
    [0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.06127656]],
];
const D2R = Math.PI / 180;

function keplerXYZ(a, e, iDeg, omDeg, wDeg, Mdeg, out) {
  let M = (Mdeg % 360) * D2R;
  let E = M + e * Math.sin(M);
  for (let k = 0; k < 8; k++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
  const xo = a * (Math.cos(E) - e);
  const yo = a * Math.sqrt(1 - e * e) * Math.sin(E);
  const i = iDeg * D2R, om = omDeg * D2R, w = wDeg * D2R;
  const cO = Math.cos(om), sO = Math.sin(om), ci = Math.cos(i), si = Math.sin(i),
        cw = Math.cos(w), sw = Math.sin(w);
  const xe = (cO * cw - sO * sw * ci) * xo + (-cO * sw - sO * cw * ci) * yo;
  const ye = (sO * cw + cO * sw * ci) * xo + (-sO * sw + cO * cw * ci) * yo;
  const ze = (sw * si) * xo + (cw * si) * yo;
  out.set(xe, ze, -ye);
  return out;
}

function planetElements(p, day) {
  const T = (day + JD_BASE - 2451545.0) / 36525;
  const [a0, e0, I0, L0, vp0, n0] = p[2];
  const [da, de, dI, dL, dvp, dn] = p[3];
  const a = a0 + da * T, e = e0 + de * T, I = I0 + dI * T;
  const L = L0 + dL * T, vp = vp0 + dvp * T, node = n0 + dn * T;
  return { a, e, I, node, w: vp - node, M: L - vp };
}

const planetDots = [];
{
  const dotTex = discTexture([[0, 'rgba(255,255,255,1)'], [0.55, 'rgba(255,255,255,0.95)'], [0.62, 'rgba(255,255,255,0)'], [1, 'rgba(255,255,255,0)']]);
  const day0 = nowDay();
  for (const p of PLANETS) {
    // orbit path
    const el = planetElements(p, day0);
    const pts = [];
    for (let k = 0; k <= 256; k++) {
      pts.push(keplerXYZ(el.a, el.e, el.I, el.node, el.w, (k / 256) * 360, new THREE.Vector3()));
    }
    const g = new THREE.BufferGeometry().setFromPoints(pts);
    scene.add(new THREE.Line(g, new THREE.LineBasicMaterial({
      color: 0x39455c, transparent: true, opacity: 0.85, depthWrite: false,
    })));
    // planet marker
    const dot = new THREE.Sprite(new THREE.SpriteMaterial({
      map: dotTex, color: p[1], sizeAttenuation: false, depthWrite: false,
    }));
    dot.scale.set(0.016, 0.016, 1);
    scene.add(dot);
    // label
    const cv = document.createElement('canvas');
    const ctx = cv.getContext('2d');
    cv.width = 256; cv.height = 64;
    ctx.font = '500 30px ui-monospace, Menlo, monospace';
    ctx.fillStyle = '#aebcd2';
    ctx.textAlign = 'center';
    ctx.fillText(p[0].toUpperCase(), 128, 42);
    const label = new THREE.Sprite(new THREE.SpriteMaterial({
      map: new THREE.CanvasTexture(cv), sizeAttenuation: false, depthWrite: false, transparent: true, opacity: 0.9,
    }));
    label.scale.set(0.12, 0.03, 1);
    label.center.set(0.5, -0.9);
    scene.add(label);
    planetDots.push({ p, dot, label, v: new THREE.Vector3() });
  }
}

// --- asteroid cloud ----------------------------------------------------------
const uniforms = {
  uDay: { value: nowDay() },
  uSize: { value: renderer.getPixelRatio() },
};

async function loadAsteroids() {
  const res = await fetch('/asteroids.bin');
  const total = +res.headers.get('Content-Length') || 27e6;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  const fill = document.getElementById('loadfill');
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    fill.style.width = Math.min(100, (got / total) * 100) + '%';
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  const dv = new DataView(buf.buffer);
  if (dv.getUint32(0, false) !== 0x41535446) throw new Error('bad data file');
  const n = dv.getUint32(4, true);

  let off = 16;
  const slice = (Type, comps) => {
    const arr = new Type(buf.buffer.slice(off, off + n * comps * Type.BYTES_PER_ELEMENT));
    off += n * comps * Type.BYTES_PER_ELEMENT;
    return arr;
  };
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(slice(Float32Array, 1), 1)); // a (AU)
  g.setAttribute('ecc',    new THREE.BufferAttribute(slice(Uint16Array, 1), 1, true));
  g.setAttribute('ainc',   new THREE.BufferAttribute(slice(Uint16Array, 1), 1, true));
  g.setAttribute('anode',  new THREE.BufferAttribute(slice(Uint16Array, 1), 1, true));
  g.setAttribute('aperi',  new THREE.BufferAttribute(slice(Uint16Array, 1), 1, true));
  g.setAttribute('am0',    new THREE.BufferAttribute(slice(Uint16Array, 1), 1, true));
  g.setAttribute('aepoch', new THREE.BufferAttribute(slice(Uint16Array, 1), 1, false));
  g.setAttribute('amag',   new THREE.BufferAttribute(slice(Uint8Array, 1), 1, false));
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1500); // skip CPU bounds of 1.5M pts

  const mat = new THREE.RawShaderMaterial({
    vertexShader: VERT, fragmentShader: FRAG, uniforms,
    transparent: true, depthWrite: false, depthTest: true,
    blending: THREE.AdditiveBlending,
  });
  scene.add(new THREE.Points(g, mat));

  document.getElementById('count').textContent = n.toLocaleString();
  document.getElementById('loading').hidden = true;
  document.getElementById('controls').hidden = false;
}
loadAsteroids().catch((err) => {
  document.getElementById('loading').textContent = 'failed to load asteroid data: ' + err.message;
});

// --- time + UI ---------------------------------------------------------------
let simDay = nowDay();
let paused = false;
const speedEl = document.getElementById('speed');
const speedVal = document.getElementById('speedval');
const sizeEl = document.getElementById('size');
const dateEl = document.getElementById('date');
const pauseBtn = document.getElementById('pause');

function speedDaysPerSec() {
  const v = +speedEl.value;
  return Math.sign(v) * (Math.pow(10, Math.abs(v)) - 1);
}
function fmtSpeed() {
  const s = speedDaysPerSec();
  const abs = Math.abs(s);
  let txt;
  if (abs < 0.05) txt = 'real time';
  else if (abs < 1) txt = (abs * 24).toFixed(1) + ' hrs/sec';
  else if (abs < 365) txt = abs.toFixed(abs < 10 ? 1 : 0) + ' days/sec';
  else txt = (abs / 365.25).toFixed(1) + ' yrs/sec';
  speedVal.textContent = (s < 0 ? '◀ ' : '') + txt;
}
speedEl.addEventListener('input', fmtSpeed);
fmtSpeed();

pauseBtn.addEventListener('click', () => {
  paused = !paused;
  pauseBtn.textContent = paused ? '▶' : '⏸';
  pauseBtn.classList.toggle('active', paused);
});
document.getElementById('now').addEventListener('click', () => { simDay = nowDay(); });

// --- frame loop ----------------------------------------------------------------
let last = performance.now();
renderer.setAnimationLoop((t) => {
  const dt = Math.min(0.1, (t - last) / 1000);
  last = t;
  if (!paused) {
    const s = speedDaysPerSec();
    simDay += (Math.abs(s) < 0.05 ? dt / 86400 : s * dt);
  }
  uniforms.uDay.value = simDay;
  uniforms.uSize.value = +sizeEl.value * renderer.getPixelRatio();

  const jd = simDay + JD_BASE;
  dateEl.textContent = new Date((jd - 2440587.5) * 86400000).toISOString().slice(0, 10);

  for (const { p, dot, label, v } of planetDots) {
    const el = planetElements(p, simDay);
    keplerXYZ(el.a, el.e, el.I, el.node, el.w, el.M, v);
    dot.position.copy(v);
    label.position.copy(v);
  }

  controls.update();
  renderer.render(scene, camera);
});
