import {
  AdditiveBlending,
  Color,
  DoubleSide,
  FrontSide,
  LineBasicMaterial,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  NormalBlending,
  ShaderMaterial,
  type ColorRepresentation,
  type Side,
  Vector2,
} from 'three';
import type { Kit } from './kit';
import {
  beamFragment,
  beamVertex,
  crystalFragment,
  crystalVertex,
  particleFragment,
  particleVertex,
  rimFragment,
  rimVertex,
  ropeFragment,
  ropeVertex,
  tileGridFragment,
  tileGridVertex,
  vortexFragment,
  vortexVertex,
} from '../shaders';

/** HDR colour: hex × intensity (intensity > 1 → caught by the selective bloom). */
export function hdr(c: ColorRepresentation, intensity = 1): Color {
  return new Color(c).multiplyScalar(intensity);
}

/**
 * One dial for how much of the scene crosses the bloom threshold (SceneCanvas: luminanceThreshold).
 * Every unlit luminous material (glows, lines, crystals, rims, beams, phase rings, vortices,
 * particles, tile grids) scales its HDR intensity by this, so builders keep their relative values.
 */
export const GLOW_GAIN = 0.72;
const glow = (intensity: number) => intensity * GLOW_GAIN;

/**
 * Additive blending is order-independent, so a transparent DoubleSide material gains nothing from
 * three's back-then-front two-pass draw; render it in one pass (half the draw calls).
 */
const singlePass = (additive: boolean | undefined, side: Side) => !!additive && side === DoubleSide;

/* ───────────────────────── Built-in materials (registered for heat FX) ───────────────────────── */

/** Unlit emissive (toneMapped:false). Use for cores, filaments, LEDs. */
export function glowMat(kit: Kit, color: ColorRepresentation, intensity = 2.2, opts: { opacity?: number; additive?: boolean; side?: Side } = {}): MeshBasicMaterial {
  const transparent = opts.opacity !== undefined || !!opts.additive;
  const m = kit.bag.add(
    new MeshBasicMaterial({
      color: hdr(color, glow(intensity)),
      toneMapped: false,
      transparent,
      opacity: opts.opacity ?? 1,
      blending: opts.additive ? AdditiveBlending : NormalBlending,
      depthWrite: !transparent,
      side: opts.side ?? FrontSide,
      forceSinglePass: singlePass(opts.additive, opts.side ?? FrontSide),
    }),
  );
  return kit.fx.registerColor(m);
}

/** Cheap fake glass: translucent physical material w/ clearcoat + iridescence. Pair with rimShell(). */
export function glassMat(
  kit: Kit,
  color: ColorRepresentation,
  opts: { opacity?: number; emissive?: ColorRepresentation; emissiveIntensity?: number; iridescence?: number; roughness?: number; side?: Side } = {},
): MeshPhysicalMaterial {
  const m = kit.bag.add(
    new MeshPhysicalMaterial({
      color,
      metalness: 0.05,
      roughness: opts.roughness ?? 0.08,
      transparent: true,
      opacity: opts.opacity ?? 0.28,
      clearcoat: 1,
      clearcoatRoughness: 0.05,
      iridescence: opts.iridescence ?? 0.7,
      iridescenceIOR: 1.6,
      iridescenceThicknessRange: [120, 480],
      emissive: new Color(opts.emissive ?? color),
      emissiveIntensity: opts.emissiveIntensity ?? 0.25,
      depthWrite: false,
      side: opts.side ?? DoubleSide,
    }),
  );
  return kit.fx.registerEmissive(m);
}

/** Real transmission glass — reserve for 1–2 hero meshes (extra render pass). */
export function heroGlassMat(kit: Kit, color: ColorRepresentation, opts: { thickness?: number; emissiveIntensity?: number } = {}): MeshPhysicalMaterial {
  const m = kit.bag.add(
    new MeshPhysicalMaterial({
      color,
      metalness: 0,
      roughness: 0.04,
      transmission: 1,
      thickness: opts.thickness ?? 0.8,
      ior: 1.5,
      dispersion: 2.5,
      clearcoat: 1,
      iridescence: 0.5,
      emissive: new Color(color),
      emissiveIntensity: opts.emissiveIntensity ?? 0.15,
      attenuationColor: new Color(color),
      attenuationDistance: 2.5,
    }),
  );
  return kit.fx.registerEmissive(m);
}

/** Opaque iridescent lacquer (tactile hero solids: monoliths, router orb shells, chassis trims). */
export function iridescentMat(
  kit: Kit,
  color: ColorRepresentation,
  opts: { emissive?: ColorRepresentation; emissiveIntensity?: number; metalness?: number; roughness?: number; toneMapped?: boolean } = {},
): MeshPhysicalMaterial {
  const m = kit.bag.add(
    new MeshPhysicalMaterial({
      color,
      metalness: opts.metalness ?? 0.55,
      roughness: opts.roughness ?? 0.22,
      clearcoat: 1,
      clearcoatRoughness: 0.08,
      iridescence: 1,
      iridescenceIOR: 1.8,
      iridescenceThicknessRange: [150, 650],
      sheen: 0.6,
      sheenColor: new Color(color),
      emissive: new Color(opts.emissive ?? color),
      emissiveIntensity: opts.emissiveIntensity ?? 0.35,
      toneMapped: opts.toneMapped ?? true,
    }),
  );
  return kit.fx.registerEmissive(m);
}

/** Dark anodised metal (chassis, racks) with an emissive accent. */
export function metalMat(kit: Kit, color: ColorRepresentation, opts: { emissive?: ColorRepresentation; emissiveIntensity?: number; roughness?: number } = {}): MeshStandardMaterial {
  const m = kit.bag.add(
    new MeshStandardMaterial({
      color,
      metalness: 0.85,
      roughness: opts.roughness ?? 0.32,
      emissive: new Color(opts.emissive ?? '#000000'),
      emissiveIntensity: opts.emissiveIntensity ?? 0,
    }),
  );
  return kit.fx.registerEmissive(m);
}

/** Emissive line material (LineSegments / Line). */
export function lineMat(kit: Kit, color: ColorRepresentation, intensity = 1.8, opacity = 0.9): LineBasicMaterial {
  const m = kit.bag.add(
    new LineBasicMaterial({ color: hdr(color, glow(intensity)), transparent: true, opacity, toneMapped: false, depthWrite: false, blending: AdditiveBlending }),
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
  };
}

export interface CrystalOptions {
  /** Base tint (multiplied by instanceColor if present). */
  color?: ColorRepresentation;
  intensity?: number;
  body?: number;
  rim?: number;
  rimPower?: number;
  opacity?: number;
  pulse?: number;
  bands?: number;
  glowGain?: number;
  /** Local-space Y range of the geometry (for the pulse band). */
  base?: number;
  height?: number;
  /** Enable per-instance `aGlow` attribute. */
  glowAttr?: boolean;
  additive?: boolean;
  depthWrite?: boolean;
  side?: Side;
}

/** Faceted luminous crystal (see shaders/crystal.ts). Works on Mesh and InstancedMesh. */
export function crystalMat(kit: Kit, o: CrystalOptions = {}): ShaderMaterial {
  const defines: Record<string, string> = {};
  if (o.glowAttr) defines.USE_GLOW = '';
  return kit.bag.add(
    new ShaderMaterial({
      uniforms: {
        ...shared(kit),
        uColor: { value: hdr(o.color ?? '#ffffff', glow(o.intensity ?? 1)) },
        uBody: { value: o.body ?? 0.55 },
        uRim: { value: o.rim ?? 1.6 },
        uRimPower: { value: o.rimPower ?? 2.2 },
        uOpacity: { value: o.opacity ?? 0.55 },
        uPulse: { value: o.pulse ?? 1 },
        uBands: { value: o.bands ?? 1 },
        uGlowGain: { value: o.glowGain ?? 2.5 },
        uBase: { value: o.base ?? -0.5 },
        uHeight: { value: o.height ?? 1 },
      },
      defines,
      vertexShader: crystalVertex,
      fragmentShader: crystalFragment,
      transparent: true,
      depthWrite: o.depthWrite ?? false,
      blending: o.additive ? AdditiveBlending : NormalBlending,
      side: o.side ?? DoubleSide,
      forceSinglePass: singlePass(o.additive, o.side ?? DoubleSide),
      toneMapped: false,
    }),
  );
}

/** Additive fresnel rim (glass edge glow). */
export function rimMat(kit: Kit, color: ColorRepresentation, intensity = 2, power = 2.5, phaseMix = 0.25): ShaderMaterial {
  return kit.bag.add(
    new ShaderMaterial({
      uniforms: {
        ...shared(kit),
        uColor: { value: new Color(color) },
        uIntensity: { value: glow(intensity) },
        uPower: { value: power },
        uPhaseMix: { value: phaseMix },
      },
      vertexShader: rimVertex,
      fragmentShader: rimFragment,
      transparent: true,
      blending: AdditiveBlending,
      depthWrite: false,
      side: FrontSide,
      toneMapped: false,
    }),
  );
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
      blending: AdditiveBlending,
      depthWrite: false,
      side: DoubleSide,
      forceSinglePass: true,
      toneMapped: false,
    }),
  );
}

export interface PhaseRingOptions {
  cycles?: number;
  speed?: number;
  intensity?: number;
  freq?: number;
  freqAttr?: boolean;
  wobble?: number;
  saturation?: number;
  hueShift?: number;
}

/** RoPE / YaRN rainbow phase-angle material (see shaders/ropePhase.ts). */
export function phaseRingMat(kit: Kit, o: PhaseRingOptions = {}): ShaderMaterial {
  const defines: Record<string, string> = {};
  if (o.freqAttr) defines.USE_FREQ_ATTR = '';
  return kit.bag.add(
    new ShaderMaterial({
      uniforms: {
        ...shared(kit),
        uCycles: { value: o.cycles ?? 1 },
        uSpeed: { value: o.speed ?? 1 },
        uIntensity: { value: glow(o.intensity ?? 2.2) },
        uFreq: { value: o.freq ?? 1 },
        uWobble: { value: o.wobble ?? 0.12 },
        uSat: { value: o.saturation ?? 0.55 },
        uHueShift: { value: o.hueShift ?? 0 },
      },
      defines,
      vertexShader: ropeVertex,
      fragmentShader: ropeFragment,
      transparent: true,
      depthWrite: true,
      side: DoubleSide,
      toneMapped: false,
    }),
  );
}

/** MLA vortex funnel (see shaders/vortex.ts). */
export function vortexMat(kit: Kit, a: ColorRepresentation, b: ColorRepresentation, c: ColorRepresentation, o: { arms?: number; twist?: number; intensity?: number } = {}): ShaderMaterial {
  return kit.bag.add(
    new ShaderMaterial({
      uniforms: {
        ...shared(kit),
        uColorA: { value: new Color(a) },
        uColorB: { value: new Color(b) },
        uColorC: { value: new Color(c) },
        uArms: { value: o.arms ?? 5 },
        uTwist: { value: o.twist ?? 0.6 },
        uIntensity: { value: glow(o.intensity ?? 1.8) },
      },
      vertexShader: vortexVertex,
      fragmentShader: vortexFragment,
      transparent: true,
      blending: AdditiveBlending,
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
      blending: AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  );
}

export interface TileGridOptions {
  tilesX: number;
  tilesY: number;
  color: ColorRepresentation;
  hot: ColorRepresentation;
  fill?: number;
  causal?: boolean;
  opacity?: number;
}

/** Attention-matrix tile grid with SRAM shimmer cursor (see shaders/tileGrid.ts). */
export function tileGridMat(kit: Kit, o: TileGridOptions): ShaderMaterial {
  return kit.bag.add(
    new ShaderMaterial({
      uniforms: {
        ...shared(kit),
        uTiles: { value: new Vector2(o.tilesX, o.tilesY) },
        uCursor: { value: new Vector2(0, 0) },
        uFill: { value: o.fill ?? 0 },
        uCausal: { value: o.causal === false ? 0 : 1 },
        uOpacity: { value: o.opacity ?? 0.12 },
        uColor: { value: hdr(o.color, glow(1.4)) },
        uHot: { value: hdr(o.hot, glow(1.6)) },
      },
      vertexShader: tileGridVertex,
      fragmentShader: tileGridFragment,
      transparent: true,
      depthWrite: false,
      side: DoubleSide,
      toneMapped: false,
    }),
  );
}
