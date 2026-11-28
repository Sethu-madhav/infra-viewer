import { Color, SphereGeometry, type Mesh, type ColorRepresentation } from 'three';
import { CLAY } from '../theme';
import type { Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { mesh } from '../lib/meshes';

/**
 * Satin clay ball (`shell`) with a small cream bead perched on top (`inner`), the Soft 3D stand-in
 * for the old luminous core orb. The bead is a child of the shell, so callers that scale or spin
 * the shell carry it along. `detail` sets the sphere resolution.
 */
export function coreOrb(kit: Kit, color: ColorRepresentation, radius: number, detail = 3): { shell: Mesh; inner: Mesh } {
  const seg = kit.low ? 16 : 16 + detail * 6;
  const shell = mesh(kit, new SphereGeometry(radius, seg, Math.round(seg * 0.7)), clayMat(kit, color, { roughness: 0.6, clearcoat: 0.3 }));
  const inner = mesh(kit, new SphereGeometry(radius * 0.3, 16, 12), clayMat(kit, CLAY.cream, { roughness: 0.55 }));
  inner.position.y = radius * 1.12;
  shell.add(inner);
  return { shell, inner };
}

/** Golden-angle constant. */
export const GOLDEN = Math.PI * (3 - Math.sqrt(5));

/** Hue-shifted copy of a colour (HSL offset), build-time only. */
export function shiftHue(c: ColorRepresentation, dh: number, ds = 0, dl = 0): Color {
  return new Color(c).offsetHSL(dh, ds, dl);
}
