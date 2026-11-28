import { BufferGeometry, Float32BufferAttribute, Points } from 'three';
import type { Kit } from './kit';
import { particleMat, type ParticleMatOptions } from './materials';
import { seeded } from './rng';

export interface StreamOptions extends ParticleMatOptions {
  count: number;
  radiusMin?: number;
  radiusMax?: number;
  seed?: string;
}

/**
 * Stream of small matte clay balls (single Points draw, each sprite shaded as a sphere). Rises on
 * forward, sinks on backward, swirls during loss/sync; colour leans toward the phase. Opaque and
 * depth-writing so the balls sit in the diorama like the other clay. Zero per-frame CPU work.
 */
export function particleStream(kit: Kit, o: StreamOptions): Points {
  const n = Math.max(1, kit.low ? Math.ceil(o.count * 0.5) : o.count);
  const rand = seeded(o.seed ?? 'stream');
  const pos = new Float32Array(n * 3);
  const seed = new Float32Array(n * 4);
  const r0 = o.radiusMin ?? 0;
  const r1 = o.radiusMax ?? 1;
  for (let i = 0; i < n; i++) {
    seed[i * 4] = rand() * Math.PI * 2;
    seed[i * 4 + 1] = r0 + (r1 - r0) * Math.sqrt(rand());
    seed[i * 4 + 2] = rand();
    seed[i * 4 + 3] = rand();
  }
  const geo = kit.bag.add(new BufferGeometry());
  geo.setAttribute('position', new Float32BufferAttribute(pos, 3));
  geo.setAttribute('aSeed', new Float32BufferAttribute(seed, 4));
  const mat = particleMat(kit, o);
  mat.transparent = false;
  mat.depthWrite = true;
  const pts = new Points(geo, mat);
  pts.frustumCulled = false;
  pts.renderOrder = 3;
  return pts;
}
