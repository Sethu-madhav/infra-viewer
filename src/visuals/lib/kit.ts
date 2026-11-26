import { AdditiveBlending, Color, DoubleSide, Group, Mesh, MeshBasicMaterial, RingGeometry } from 'three';
import type { FrameState, SlotId, Theme, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { Bag } from './bag';
import { HeatFx } from './heat';

/** Smoothed per-visual animation state, updated once per frame by the handle. */
export interface Anim {
  /** Visual clock (runs at ~18% speed while paused for idle motion). */
  t: number;
  dt: number;
  /** Integrated phase flow (+ forward / − backward / ~0 during loss & sync). */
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
  /** Smoothed phase colour (HDR). */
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
  uGhost: { value: number };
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
const PHASE_GAIN = 1.8;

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
    uGhost: fx.uniforms.uGhost,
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
        color: new Color(h.color ?? theme.accent.ice).multiplyScalar(2.2),
        transparent: true,
        blending: AdditiveBlending,
        depthWrite: false,
        side: DoubleSide,
        forceSinglePass: true, // additive: draw order is irrelevant, skip the back-face pass
        toneMapped: false,
      }),
    );
    fx.registerHalo(mat);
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
  return {
    object: root,
    radius: opts.radius,
    update(f: FrameState) {
      if (disposed) return;
      const dt = Math.min(Math.max(f.dt || 0, 0), 0.1);
      const speed = f.playing ? 1 : 0.18;
      const k = Math.min(1, dt * 4);
      anim.dt = dt;
      anim.t += dt * speed;
      anim.dir += ((f.playing ? PHASE_DIR[f.phase] ?? 0 : 0.15) - anim.dir) * k;
      anim.flow += dt * speed * anim.dir;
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
    setGhost(on: boolean) {
      fx.setGhost(on);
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
