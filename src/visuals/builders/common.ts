import { Color, IcosahedronGeometry, type Mesh, type ColorRepresentation } from 'three';
import type { Kit } from '../lib/kit';
import { glowMat, iridescentMat } from '../lib/materials';
import { mesh, rimShell } from '../lib/meshes';

/** Pulsing luminous core orb (iridescent shell + inner glow + fresnel rim). */
export function coreOrb(kit: Kit, color: ColorRepresentation, radius: number, detail = 3): { shell: Mesh; inner: Mesh } {
  const shell = mesh(kit, new IcosahedronGeometry(radius, kit.low ? Math.min(detail, 2) : detail), iridescentMat(kit, color, { emissiveIntensity: 0.6, metalness: 0.3 }));
  const inner = mesh(kit, new IcosahedronGeometry(radius * 0.55, 1), glowMat(kit, color, 3.2));
  shell.add(inner);
  rimShell(kit, shell, new Color(color).getStyle(), 2.4, 2.2, 1.04);
  return { shell, inner };
}

/** Golden-angle constant. */
export const GOLDEN = Math.PI * (3 - Math.sqrt(5));

/** Hue-shifted copy of a colour (HSL offset), build-time only. */
export function shiftHue(c: ColorRepresentation, dh: number, ds = 0, dl = 0): Color {
  return new Color(c).offsetHSL(dh, ds, dl);
}
