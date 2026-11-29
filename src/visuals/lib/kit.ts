import { Color, DoubleSide, Group, Mesh, MeshBasicMaterial, RingGeometry } from 'three';
import { CLAY } from '../theme';
import type { FrameState, SlotId, Theme, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { Bag } from './bag';
import { HeatFx } from './heat';
import { reducedMotion } from '@/ui/motion';

/** Smoothed per-visual animation state, updated once per frame by the handle. */
export interface Anim {
  /** Visual clock: speed × stepRate while playing, a gentle 18% idle breath while paused. */
  t: number;
  dt: number;
  /** Integrated phase flow (+ forward / − backward / ~0 during loss & sync); held while paused. */
  flow: number;
  /** Smoothed direction −1..1. */
  dir: number;
  /** Smoothed activity: 1 while playing, ~0.25 paused. */
  activity: number;
  phase: TrainingPhase;
  phaseT: number;
  stepT: number;
  stepIndex: number;
  playing: boolean;
  /** Smoothed phase colour, plain paint range (0..1). */
  phaseColor: Color;
  /** True on the first frame of a new step / new phase. */
  stepChanged: boolean;
  phaseChanged: boolean;
}

/** Uniform objects shared by every custom shader of a visual (one write per frame). */
export interface KitUniforms {
  uTime: { value: number };
  uFlow: { value: number };
  uDir: { value: number };
  uActivity: { value: number };
  uPhaseColor: { value: Color };
  uHeat: { value: number };
  uHeatColor: { value: Color };
  uBoost: { value: number };
  uNight: { value: number };
}

export interface Kit {
  root: Group;
  bag: Bag;
  fx: HeatFx;
  theme: Theme;
  ctx: VisualBuildContext;
  low: boolean;
  u: KitUniforms;
  anim: Anim;
  /** Segment count scaled for quality. */
  seg(high: number, low?: number): number;
}

const PHASE_DIR: Record<TrainingPhase, number> = { forward: 1, loss: 0.08, backward: -1, sync: 0 };
/** anim.phaseColor / uPhaseColor = theme phase colour × this gain. 1: they stay in paint range. */
export const PHASE_GAIN = 1.0;
/** Share of real time the visual clock keeps running while paused (idle breathing). */
const PAUSED_RATE = 0.18;

/**
 * The shared animation clock rules, for visuals and scene-built extras alike:
 * - playing: `t` and `flow` advance at `speed × stepRate` (the playback speed and how fast this
 *   side's training steps run relative to the slower config), `dir` eases toward the phase's
 *   direction (faster at high rates so fast playback doesn't lag a phase behind);
 * - paused / scrubbing: `t` breathes at 18% of real time, `dir` turns to the scrubbed phase's
 *   direction, and `flow` holds still, so scrubbing never drifts the backward pass forward;
 * - reduced motion (`prefers-reduced-motion`): `t` and `flow` hold where they are (0 from a cold
 *   start), so every clock-driven bob, spin, bead and cursor stands still in a fixed pose. `dt` and
 *   `dir` keep running so phase colours and eased values still settle. Builders that want a
 *   specific pose (a cursor caught mid-board, say) check `reducedMotion()` themselves.
 */
/**
 * Progress through the current phase for fronts that sweep with it (the stack's activation ball,
 * the layer spine's wave). Under reduced motion it advances in `jumps` even steps instead of
 * sliding, ending on 1, so the front still says how far the pass has got.
 */
export function phaseProgress(phaseT: number, jumps = 4): number {
  if (!reducedMotion()) return phaseT;
  return Math.min(1, (Math.floor(Math.min(Math.max(phaseT, 0), 0.9999) * jumps) + 1) / jumps);
}

export class ClockIntegrator {
  t = 0;
  flow = 0;
  dir = 1;
  /** Clamped frame delta of the last step. */
  dt = 0;

  step(f: FrameState): this {
    const dt = Math.min(Math.max(f.dt || 0, 0), 0.1);
    this.dt = dt;
    const target = PHASE_DIR[f.phase] ?? 0;
    if (reducedMotion()) {
      this.dir += (target - this.dir) * Math.min(1, dt * 4);
    } else if (f.playing) {
      const rate = Math.max(0, (f.speed ?? 1) * (f.stepRate ?? 1));
      this.t += dt * rate;
      this.dir += (target - this.dir) * Math.min(1, dt * 4 * Math.max(1, Math.sqrt(rate)));
      this.flow += dt * rate * this.dir;
    } else {
      this.t += dt * PAUSED_RATE;
      this.dir += (target - this.dir) * Math.min(1, dt * 4);
    }
    return this;
  }
}

export function createKit(theme: Theme, ctx: VisualBuildContext, name: string): Kit {
  const root = new Group();
  root.name = name;
  const fx = new HeatFx();
  const low = ctx.quality === 'low';
  const u: KitUniforms = {
    uTime: { value: 0 },
    uFlow: { value: 0 },
    uDir: { value: 1 },
    uActivity: { value: 0.3 },
    uPhaseColor: { value: new Color(theme.phase.forward).multiplyScalar(PHASE_GAIN) },
    uHeat: fx.uniforms.uHeat,
    uHeatColor: fx.uniforms.uHeatColor,
    uBoost: fx.uniforms.uBoost,
    uNight: fx.uniforms.uNight,
  };
  const anim: Anim = {
    t: 0,
    dt: 0,
    flow: 0,
    dir: 1,
    activity: 0.3,
    phase: 'forward',
    phaseT: 0,
    stepT: 0,
    stepIndex: -1,
    playing: false,
    phaseColor: u.uPhaseColor.value,
    stepChanged: false,
    phaseChanged: false,
  };
  return {
    root,
    bag: new Bag(),
    fx,
    theme,
    ctx,
    low,
    u,
    anim,
    seg: (high: number, lowN?: number) => (low ? (lowN ?? Math.max(3, Math.round(high * 0.5))) : high),
  };
}

export interface FinishOptions {
  radius: number;
  /** Selection halo ring under the visual (false for cluster-scale visuals). */
  halo?: { radius: number; y: number; color?: string } | false;
  update?: (a: Anim, f: FrameState) => void;
}

/** Wraps a kit into a VisualHandle: shared animation clock, heat/highlight FX, disposal. */
export function finishKit(kit: Kit, opts: FinishOptions): VisualHandle {
  const { root, bag, fx, u, anim, theme } = kit;
  const phaseTargets: Record<TrainingPhase, Color> = {
    forward: new Color(theme.phase.forward).multiplyScalar(PHASE_GAIN),
    loss: new Color(theme.phase.loss).multiplyScalar(PHASE_GAIN),
    backward: new Color(theme.phase.backward).multiplyScalar(PHASE_GAIN),
    sync: new Color(theme.phase.sync).multiplyScalar(PHASE_GAIN),
  };
  if (opts.halo) {
    const h = opts.halo;
    const geo = bag.add(new RingGeometry(h.radius * 0.92, h.radius, kit.seg(96, 48), 1));
    const mat = bag.add(
      new MeshBasicMaterial({
        // Selection reads as a dark ink ring on the pale stages (the canvas's dark "selected" chip);
        // HeatFx swaps it to a light ring (h.color ?? bone) on the night stage.
        color: new Color(CLAY.ink),
        transparent: true,
        depthWrite: false,
        side: DoubleSide,
      }),
    );
    fx.registerHalo(mat, 0.9, h.color);
    const ring = new Mesh(geo, mat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = h.y;
    ring.name = 'selection-halo';
    ring.renderOrder = 10;
    root.add(ring);
  }
  let lastPhase: TrainingPhase | null = null;
  let lastStep = -1;
  let disposed = false;
  const clk = new ClockIntegrator();
  clk.dir = anim.dir;
  return {
    object: root,
    radius: opts.radius,
    update(f: FrameState) {
      if (disposed) return;
      clk.step(f);
      const dt = clk.dt;
      const k = Math.min(1, dt * 4);
      anim.dt = dt;
      anim.t = clk.t;
      anim.dir = clk.dir;
      anim.flow = clk.flow;
      anim.activity += ((f.playing ? 1 : 0.25) - anim.activity) * k;
      anim.phaseColor.lerp(phaseTargets[f.phase] ?? phaseTargets.forward, Math.min(1, dt * 5));
      anim.phaseChanged = f.phase !== lastPhase;
      anim.stepChanged = f.stepIndex !== lastStep;
      lastPhase = f.phase;
      lastStep = f.stepIndex;
      anim.phase = f.phase;
      anim.phaseT = f.phaseT;
      anim.stepT = f.stepT;
      anim.stepIndex = f.stepIndex;
      anim.playing = f.playing;
      u.uTime.value = anim.t;
      u.uFlow.value = anim.flow;
      u.uDir.value = anim.dir;
      u.uActivity.value = anim.activity;
      fx.apply(f, anim.t);
      opts.update?.(anim, f);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      bag.dispose();
      root.removeFromParent();
      root.clear();
    },
  };
}

/** Slot colour helper. */
export function slotColor(theme: Theme, slot: SlotId): string {
  return theme.slot[slot];
}
