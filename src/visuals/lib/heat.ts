import { Color, type Material } from 'three';
import type { FrameState } from '@/core/types';
import { CLAY } from '../theme';
import { clamp01 } from './params';

/** Ghost-mode tint (side B clay; matches the GLSL constant in shaders/common.ts). */
export const GHOST_COLOR = '#ef8860';
const GHOST = new Color(GHOST_COLOR);
/** How far ghost mode pulls a material's base colour toward GHOST_COLOR. */
const GHOST_MIX = 0.55;
/** Opacity of ghost (B overlay) visuals; matches `fxAlpha` in shaders/common.ts. */
export const GHOST_OPACITY = 0.24;
/** Hover / selection self-light when the heatmap is off (subtle, so instance colours stay readable). */
const HOVER_LIFT = 0.12;
const SELECT_LIFT = 0.22;
/** Selection halo colours: dark ink on the pale stages, light bone on the night stage. */
const HALO_DAY = new Color(CLAY.ink);
const HALO_NIGHT = new Color(CLAY.bone);
const WHITE = new Color('#ffffff');

interface EmissiveLike extends Material {
  emissive: Color;
  emissiveIntensity: number;
  color?: Color;
}
interface ColorLike extends Material {
  color: Color;
}

interface EmissiveEntry {
  mat: EmissiveLike;
  base: Color;
  baseIntensity: number;
  /** Base emissive is not black (plain clayMat glows in its own colour; instanceClay is black). */
  hasBaseEmissive: boolean;
  /** Base diffuse colour (for the ghost tint), when the material has one. */
  baseColor: Color | null;
}
interface ColorEntry {
  mat: ColorLike;
  base: Color;
  /** Brightness of the base colour (max component) so the heat tint keeps bloom level. */
  level: number;
}
interface HaloEntry {
  mat: Material & { color?: Color };
  peak: number;
  night: Color;
}

/** Shared uniforms every custom shader of a visual reads (see shaders/common.ts `fxApply`). */
export interface FxUniforms {
  uHeat: { value: number };
  uHeatColor: { value: Color };
  uBoost: { value: number };
  uGhost: { value: number };
  /** 1 on the dark night stage (dims shader lighting to match the scene lights). */
  uNight: { value: number };
}

const isBlack = (c: Color) => c.r + c.g + c.b <= 0.01;

/**
 * Heatmap tint + hover/selection highlighter + ghost tint. Register materials once at build time
 * (after their final colours are set); `apply(frame)` is allocation-free and only touches
 * materials when the relevant frame state changed.
 */
export class HeatFx {
  readonly uniforms: FxUniforms = {
    uHeat: { value: 0 },
    uHeatColor: { value: new Color(1, 0.5, 0) },
    uBoost: { value: 1 },
    uGhost: { value: 0 },
    uNight: { value: 0 },
  };
  private emissive: EmissiveEntry[] = [];
  private colors: ColorEntry[] = [];
  private halos: HaloEntry[] = [];
  private heatColor = new Color(1, 0.5, 0);
  private tmp = new Color();
  private lastHeatHex = '';
  private lastKey = NaN;
  private lastNight: boolean | null = null;
  private ghost = false;

  /** MeshStandard / MeshPhysical: tint `emissive` (works even when base emissive is black). */
  registerEmissive<T extends EmissiveLike>(mat: T): T {
    this.emissive.push({
      mat,
      base: mat.emissive.clone(),
      baseIntensity: mat.emissiveIntensity,
      hasBaseEmissive: !isBlack(mat.emissive),
      baseColor: mat.color instanceof Color ? mat.color.clone() : null,
    });
    this.lastKey = NaN;
    return mat;
  }

  /** MeshBasic / LineBasic / Points materials: tint `color`. */
  registerColor<T extends ColorLike>(mat: T): T {
    const c = mat.color;
    this.colors.push({ mat, base: c.clone(), level: Math.max(c.r, c.g, c.b, 0.6) });
    this.lastKey = NaN;
    return mat;
  }

  /**
   * Selection/hover outline material: opacity animates 0 → peak. Its colour is dark ink on the
   * pale stages and `nightColor` (default bone) on the night stage.
   */
  registerHalo<T extends Material>(mat: T, peak = 0.9, nightColor?: string): T {
    mat.opacity = 0;
    mat.visible = false;
    this.halos.push({ mat, peak, night: nightColor ? new Color(nightColor) : HALO_NIGHT.clone() });
    this.lastNight = null;
    return mat;
  }

  /** Ghost (A/B overlay) mode: side-B clay tint on built-in materials and the `uGhost` shader uniform. */
  setGhost(on: boolean): void {
    this.ghost = on;
    this.uniforms.uGhost.value = on ? 1 : 0;
    this.lastKey = NaN;
  }

  /** Re-capture base colours (call after changing a registered material's colour on purpose). */
  rebase(mat: Material): void {
    for (const e of this.emissive)
      if (e.mat === mat) {
        e.base.copy(e.mat.emissive);
        e.baseIntensity = e.mat.emissiveIntensity;
        e.hasBaseEmissive = !isBlack(e.mat.emissive);
        if (e.mat.color instanceof Color) e.baseColor = (e.baseColor ?? new Color()).copy(e.mat.color);
      }
    for (const e of this.colors) if (e.mat === mat) e.base.copy(e.mat.color);
    this.lastKey = NaN;
  }

  apply(frame: FrameState, time: number): void {
    const heat = frame.heatmap ? 0.12 + 0.88 * clamp01(frame.severity ? frame.severity.score : 0) : 0;
    const boost = 1 + (frame.hovered ? 0.35 : 0) + (frame.selected ? 0.5 : 0);
    if (frame.heatmap && frame.heatColor && frame.heatColor !== this.lastHeatHex) {
      this.lastHeatHex = frame.heatColor;
      this.heatColor.set(frame.heatColor);
      this.uniforms.uHeatColor.value.copy(this.heatColor);
      this.lastKey = NaN;
    }
    const night = !!frame.night;
    this.uniforms.uNight.value = night ? 1 : 0;
    if (night !== this.lastNight) {
      this.lastNight = night;
      for (const h of this.halos) h.mat.color?.copy(night ? h.night : HALO_DAY);
    }
    // Halos animate every frame while visible.
    const haloLevel = frame.selected ? 0.7 + 0.3 * Math.sin(time * 4) : frame.hovered ? 0.45 : 0;
    for (let i = 0; i < this.halos.length; i++) {
      const h = this.halos[i];
      h.mat.opacity = haloLevel * h.peak;
      h.mat.visible = haloLevel > 0.001;
    }

    const key = heat * 1000 + boost + (this.ghost ? 1e6 : 0);
    if (key === this.lastKey) return;
    this.lastKey = key;
    this.uniforms.uHeat.value = heat;
    this.uniforms.uBoost.value = boost;
    const mix = heat * 0.85;
    const lift = frame.selected ? SELECT_LIFT : frame.hovered ? HOVER_LIFT : 0;
    for (let i = 0; i < this.emissive.length; i++) {
      const e = this.emissive[i];
      if (e.baseColor && e.mat.color) {
        e.mat.color.copy(e.baseColor);
        if (this.ghost) e.mat.color.lerp(GHOST, GHOST_MIX);
      }
      if (heat > 0) {
        // Heatmap: tint toward the bottleneck colour, bright enough to read but under the bloom
        // threshold for idle (score 0) slots.
        e.mat.emissive.copy(e.hasBaseEmissive ? e.base : this.heatColor).lerp(this.heatColor, mix);
        e.mat.emissiveIntensity = Math.max(e.baseIntensity, 0.35 + heat * 1.15) * boost;
      } else if (lift > 0) {
        // Hover / selection: a little self-light in the part's own colour (white for instanced clay).
        e.mat.emissive.copy(e.hasBaseEmissive ? e.base : WHITE);
        e.mat.emissiveIntensity = Math.max(e.baseIntensity * boost, lift);
      } else {
        e.mat.emissive.copy(e.base);
        e.mat.emissiveIntensity = e.baseIntensity;
      }
      if (this.ghost) e.mat.emissive.lerp(GHOST, 0.6);
    }
    for (let i = 0; i < this.colors.length; i++) {
      const e = this.colors[i];
      this.tmp.copy(this.heatColor).multiplyScalar(Math.max(1, e.level));
      e.mat.color.copy(e.base).lerp(this.tmp, mix);
      if (this.ghost) e.mat.color.lerp(this.tmp.copy(GHOST).multiplyScalar(e.level), 0.6);
      e.mat.color.multiplyScalar(boost);
    }
  }
}
