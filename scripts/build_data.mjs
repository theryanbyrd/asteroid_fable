// Convert the raw JPL SBDB JSON catalog into a compact binary file for the GPU.
//
// Layout (little-endian, struct-of-arrays):
//   bytes 0..3   magic "ASTF"
//   bytes 4..7   uint32 count
//   bytes 8..15  reserved
//   float32[count]  a      semi-major axis (AU)
//   uint16[count]   e      eccentricity * 65535            (0 .. 0.9999)
//   uint16[count]   i      inclination  * 65536/360 deg
//   uint16[count]   om     long. asc. node * 65536/360 deg
//   uint16[count]   w      arg. perihelion * 65536/360 deg
//   uint16[count]   ma     mean anomaly * 65536/360 deg (at epoch)
//   uint16[count]   epoch  JD - 2440000, rounded to whole days
//   uint8[count]    H      absolute magnitude * 6 (255 = unknown)

import { readFileSync, writeFileSync } from 'node:fs';

const raw = JSON.parse(readFileSync(new URL('../data/sbdb_raw.json', import.meta.url), 'utf8'));
const rows = raw.data;
console.log(`catalog rows: ${rows.length}`);

const ANG = 65536 / 360;
const norm360 = (d) => ((d % 360) + 360) % 360;

const a = new Float32Array(rows.length);
const e = new Uint16Array(rows.length);
const inc = new Uint16Array(rows.length);
const om = new Uint16Array(rows.length);
const w = new Uint16Array(rows.length);
const ma = new Uint16Array(rows.length);
const epoch = new Uint16Array(rows.length);
const H = new Uint8Array(rows.length);

let n = 0, dropped = 0;
for (const r of rows) {
  const va = parseFloat(r[0]), ve = parseFloat(r[1]), vi = parseFloat(r[2]);
  const vom = parseFloat(r[3]), vw = parseFloat(r[4]), vma = parseFloat(r[5]);
  const vep = parseFloat(r[6]);
  // drop hyperbolic / unbound / incomplete orbits — they have no closed ellipse to draw
  if (!(va > 0) || !(ve >= 0) || ve >= 0.999 || !isFinite(vi) || !isFinite(vom) ||
      !isFinite(vw) || !isFinite(vma) || !isFinite(vep)) { dropped++; continue; }
  const ep = Math.round(vep - 2440000);
  if (ep < 0 || ep > 65535) { dropped++; continue; }
  a[n] = va;
  e[n] = Math.min(65535, Math.round(ve * 65535));
  inc[n] = Math.round(norm360(vi) * ANG) & 0xffff;
  om[n] = Math.round(norm360(vom) * ANG) & 0xffff;
  w[n] = Math.round(norm360(vw) * ANG) & 0xffff;
  ma[n] = Math.round(norm360(vma) * ANG) & 0xffff;
  epoch[n] = ep;
  const vh = parseFloat(r[7]);
  H[n] = isFinite(vh) ? Math.max(0, Math.min(254, Math.round(vh * 6))) : 255;
  n++;
}
console.log(`kept ${n}, dropped ${dropped}`);

const header = new ArrayBuffer(16);
const dv = new DataView(header);
dv.setUint8(0, 0x41); dv.setUint8(1, 0x53); dv.setUint8(2, 0x54); dv.setUint8(3, 0x46); // ASTF
dv.setUint32(4, n, true);

const out = Buffer.concat([
  Buffer.from(header),
  Buffer.from(a.buffer, 0, n * 4),
  Buffer.from(e.buffer, 0, n * 2),
  Buffer.from(inc.buffer, 0, n * 2),
  Buffer.from(om.buffer, 0, n * 2),
  Buffer.from(w.buffer, 0, n * 2),
  Buffer.from(ma.buffer, 0, n * 2),
  Buffer.from(epoch.buffer, 0, n * 2),
  Buffer.from(H.buffer, 0, n),
]);
writeFileSync(new URL('../public/asteroids.bin', import.meta.url), out);
console.log(`wrote public/asteroids.bin (${(out.length / 1e6).toFixed(1)} MB)`);
