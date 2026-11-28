import {
  Color,
  DoubleSide,
  FrontSide,
  LineBasicMaterial,
  MeshPhysicalMaterial,
  NormalBlending,
  ShaderMaterial,
  type ColorRepresentation,
  type Side,
} from 'three';
import type { Kit } from './kit';
import { beamFragment, beamVertex, particleFragment, particleVertex } from '../shaders';

/**
 * One dial for how bright the unlit shader materials (clay pipes with travelling bands, flow
 * particles) render. The scene is a lit clay diorama on a pale stage (Soft 3D look), so
 * these stay under 1: they blend normally over the clay instead of adding light, and nothing blooms.
 */
export const GLOW_GAIN = 0.5;
const glow = (intensity: number) => intensity * GLOW_GAIN;

/* ───────────────────────── Clay (registered for heat FX) ───────────────────────── */

export interface ClayOptions {
  /** 0.55 = satin, 0.8 = matte clay (default), 0.95 = chalk. */
  roughness?: number;
  /** Self-light so a part reads as "on" (LEDs, active tokens); 0 for plain clay. */
  emissiveIntensity?: number;
  emissive?: ColorRepresentation;
  opacity?: number;
  side?: Side;
  /** Satin clearcoat sheen on hero parts (0–1). */
  clearcoat?: number;
}

/**
 * Matte clay without a kit (scene-built scaffolding: layer plinth, stack tower, cluster traffic).
 * Exactly the material `clayMat` makes, but not bag-tracked or registered for heat FX: the caller
 * owns and disposes it.
 */
export function makeClayMaterial(color: ColorRepresentation, opts: ClayOptions = {}): MeshPhysicalMaterial {
  const transparent = opts.opacity !== undefined && opts.opacity < 1;
  return new MeshPhysicalMaterial({
    color,
    metalness: 0,
    roughness: opts.roughness ?? 0.8,
    clearcoat: opts.clearcoat ?? 0,
    clearcoatRoughness: 0.5,
    sheen: 0.25,
    sheenRoughness: 0.8,
    sheenColor: new Color('#ffffff'),
    emissive: new Color(opts.emissive ?? color),
    emissiveIntensity: opts.emissiveIntensity ?? 0,
    transparent,
    opacity: opts.opacity ?? 1,
    depthWrite: !transparent,
    side: opts.side ?? FrontSide,
  });
}

/**
 * Matte clay: the default material of the Soft 3D look. Lit by the stage's key + hemisphere
 * lights, casts and receives soft shadows, darkens in creases through the AO pass.
 */
export function clayMat(kit: Kit, color: ColorRepresentation, opts: ClayOptions = {}): MeshPhysicalMaterial {
  return kit.fx.registerEmissive(kit.bag.add(makeClayMaterial(color, opts)));
}

/** Frosted candy (was: fake glass). Translucent, soft, no iridescence. */
export function glassMat(
  kit: Kit,
  color: ColorRepresentation,
  opts: { opacity?: number; emissive?: ColorRepresentation; emissiveIntensity?: number; iridescence?: number; roughness?: number; side?: Side } = {},
): MeshPhysicalMaterial {
  const m = kit.bag.add(
    new MeshPhysicalMaterial({
      color,
      metalness: 0,
      roughness: Math.max(0.35, opts.roughness ?? 0.45),
      transparent: true,
      opacity: Math.min(0.8, Math.max(0.35, (opts.opacity ?? 0.28) * 2)),
      clearcoat: 0.4,
      clearcoatRoughness: 0.4,
      emissive: new Color(opts.emissive ?? color),
      emissiveIntensity: Math.min(0.2, (opts.emissiveIntensity ?? 0.25) * 0.3),
      depthWrite: false,
      side: opts.side ?? DoubleSide,
    }),
  );
  return kit.fx.registerEmissive(m);
}

/** Thin line (LineSegments / Line), normal blending so it reads as ink or colour on a pale stage. */
export function lineMat(kit: Kit, color: ColorRepresentation, intensity = 1.8, opacity = 0.9): LineBasicMaterial {
  const m = kit.bag.add(
    new LineBasicMaterial({ color: new Color(color).multiplyScalar(Math.min(1, 0.6 + intensity * 0.15)), transparent: true, opacity, depthWrite: false }),
  );
  return kit.fx.registerColor(m);
}

/* ───────────────────────── Custom shader materials (read Kit uniforms) ───────────────────────── */

function shared(kit: Kit) {
  const u = kit.u;
  return {
    uTime: u.uTime,
    uFlow: u.uFlow,
    uDir: u.uDir,
    uActivity: u.uActivity,
    uPhaseColor: u.uPhaseColor,
    uHeat: u.uHeat,
    uHeatColor: u.uHeatColor,
    uBoost: u.uBoost,
    uGhost: u.uGhost,
    uNight: u.uNight,
  };
}

export interface BeamOptions {
  color: ColorRepresentation;
  intensity?: number;
  base?: number;
  dash?: number;
  speed?: number;
  phaseMix?: number;
  useFlow?: boolean;
  active?: boolean;
  jitter?: boolean;
}

/** Luminous dashed beam for TubeGeometry (see shaders/beam.ts). */
export function beamMat(kit: Kit, o: BeamOptions): ShaderMaterial {
  const defines: Record<string, string> = {};
  if (o.useFlow) defines.USE_FLOW = '';
  if (o.active) defines.USE_ACTIVE = '';
  if (o.jitter) defines.JITTER = '';
  const uniforms: Record<string, { value: unknown }> = {
    ...shared(kit),
    uColor: { value: new Color(o.color) },
    uIntensity: { value: glow(o.intensity ?? 2.4) },
    uBase: { value: o.base ?? 0.25 },
    uDash: { value: o.dash ?? 3 },
    uSpeed: { value: o.speed ?? 0.8 },
    uPhaseMix: { value: o.phaseMix ?? 0.35 },
  };
  if (o.active) uniforms.uActive = { value: new Array<number>(64).fill(1) };
  return kit.bag.add(
    new ShaderMaterial({
      uniforms,
      defines,
      vertexShader: beamVertex,
      fragmentShader: beamFragment,
      transparent: true,
      blending: NormalBlending,
      depthWrite: false,
      side: DoubleSide,
      forceSinglePass: true,
      toneMapped: false,
    }),
  );
}

export interface ParticleMatOptions {
  color?: ColorRepresentation;
  phaseMix?: number;
  intensity?: number;
  bottom: number;
  height: number;
  swirl?: number;
  size?: number;
  speed?: number;
  pinch?: number;
}

/** GPU flow-particle material (see shaders/particles.ts). */
export function particleMat(kit: Kit, o: ParticleMatOptions): ShaderMaterial {
  return kit.bag.add(
    new ShaderMaterial({
      uniforms: {
        ...shared(kit),
        uColor: { value: new Color(o.color ?? '#ffffff') },
        uPhaseMix: { value: o.phaseMix ?? 0.85 },
        uIntensity: { value: glow(o.intensity ?? 2.2) },
        uBottom: { value: o.bottom },
        uHeight: { value: o.height },
        uSwirl: { value: o.swirl ?? 0.4 },
        uSize: { value: o.size ?? 0.06 },
        uSpeed: { value: o.speed ?? 0.5 },
        uPinch: { value: o.pinch ?? 1 },
      },
      vertexShader: particleVertex,
      fragmentShader: particleFragment,
      transparent: true,
      blending: NormalBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  );
}
