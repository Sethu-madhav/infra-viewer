import { Color, type Material } from 'three';
import type { FrameState } from '@/core/types';
import { clamp01 } from './params';

/** Ghost-mode tint (matches the GLSL constant in shaders/common.ts). */
const GHOST = new Color('#ef8860') /* side B (clay) */;

interface EmissiveLike extends Material {
  emissive: Color;
  emissiveIntensity: number;
}
interface ColorLike extends Material {
  color: Color;
}

interface EmissiveEntry {
  mat: EmissiveLike;
  base: Color;
  baseIntensity: number;
}
interface ColorEntry {
  mat: ColorLike;
  base: Color;
  /** Brightness of the base colour (max component) so the heat tint keeps bloom level. */
  level: number;
}
interface HaloEntry {
  mat: Material;
  peak: number;
}

/** Shared uniforms every custom shader of a visual reads (see shaders/common.ts `fxApply`). */
export interface FxUniforms {
  uHeat: { value: number };
  uHeatColor: { value: Color };
  uBoost: { value: number };
  uGhost: { value: number };
}

/**
 * Heatmap tint + hover/selection highlighter. Register materials once at build time
 * (after their final colours are set); `apply(frame)` is allocation-free and only
 * touches materials when the relevant frame state changed.
 */
export class HeatFx {
  readonly uniforms: FxUniforms = {
    uHeat: { value: 0 },
    uHeatColor: { value: new Color(1, 0.5, 0) },
    uBoost: { value: 1 },
    uGhost: { value: 0 },
  };
  private emissive: EmissiveEntry[] = [];
  private colors: ColorEntry[] = [];
  private halos: HaloEntry[] = [];
  private heatColor = new Color();
  private tmp = new Color();
  private lastHeatHex = '';
  private lastKey = NaN;
  private ghost = false;

  /** MeshStandard / MeshPhysical: tint `emissive` (works even when base emissive is black). */
  registerEmissive<T extends EmissiveLike>(mat: T): T {
    this.emissive.push({ mat, base: mat.emissive.clone(), baseIntensity: mat.emissiveIntensity });
    return mat;
  }

  /** MeshBasic / LineBasic / Points materials: tint `color`. */
  registerColor<T extends ColorLike>(mat: T): T {
    const c = mat.color;
    this.colors.push({ mat, base: c.clone(), level: Math.max(c.r, c.g, c.b, 0.6) });
    return mat;
  }

  /** Selection/hover outline material: opacity animates 0 → peak. */
  registerHalo<T extends Material>(mat: T, peak = 0.9): T {
    mat.opacity = 0;
    mat.visible = false;
    this.halos.push({ mat, peak });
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
    for (const e of this.emissive) if (e.mat === mat) { e.base.copy(e.mat.emissive); e.baseIntensity = e.mat.emissiveIntensity; }
    for (const e of this.colors) if (e.mat === mat) { e.base.copy(e.mat.color); }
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
    for (let i = 0; i < this.emissive.length; i++) {
      const e = this.emissive[i];
      e.mat.emissive.copy(e.base).lerp(this.heatColor, mix);
      if (this.ghost) e.mat.emissive.lerp(GHOST, 0.6);
      const baseI = e.base.r + e.base.g + e.base.b > 0.01 ? e.baseIntensity : 1;
      e.mat.emissiveIntensity = (heat > 0 ? Math.max(baseI, 0.6 + heat * 1.6) : e.baseIntensity) * boost;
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
