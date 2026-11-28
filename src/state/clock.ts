import type { SimulationResult, TrainingPhase } from '@/core/types';
import type { Side } from './store';
import { SPEED_SCALE, useStore } from './store';

export const PHASES: readonly TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];

/** Visual seconds for one training step of the SLOWER config at 1× speed. */
export const BASE_STEP_VISUAL_S = 4;
/** Minimum share of a step a phase occupies on screen so tiny phases (loss) stay visible. */
const MIN_PHASE_FRACTION = 0.03;

/** Normalised phase fractions (sum = 1) from sim.timing.phases, with a small visibility floor. */
export function phaseFractions(sim: SimulationResult | null): [number, number, number, number] {
  const raw = sim
    ? PHASES.map((p) => Math.max(0, sim.timing.phases[p] || 0))
    : [0.32, 0.04, 0.5, 0.14];
  const sum = raw.reduce((a, b) => a + b, 0) || 1;
  const floored = raw.map((v) => Math.max(MIN_PHASE_FRACTION, v / sum));
  const s2 = floored.reduce((a, b) => a + b, 0);
  return floored.map((v) => v / s2) as [number, number, number, number];
}

export interface SideClock {
  stepIndex: number;
  /** 0..1 progress in the current step. */
  stepT: number;
  /** Visual seconds per step at 1× speed. */
  visualStepS: number;
  /** Real seconds per step (from the simulator) — displayed in the HUD. */
  realStepS: number;
  fractions: [number, number, number, number];
  /** Cumulative fraction boundaries [0, f0, f0+f1, f0+f1+f2, 1]. */
  bounds: [number, number, number, number, number];
}

function makeSide(): SideClock {
  const fractions = phaseFractions(null);
  return { stepIndex: 0, stepT: 0, visualStepS: BASE_STEP_VISUAL_S, realStepS: 0, fractions, bounds: boundsOf(fractions) };
}

function boundsOf(f: [number, number, number, number]): [number, number, number, number, number] {
  return [0, f[0], f[0] + f[1], f[0] + f[1] + f[2], 1];
}

/**
 * Shared training clock (module singleton, never React state). Every canvas calls `tick()` from
 * its useFrame; time advances by wall-clock delta since the previous tick, so multiple canvases
 * calling it in the same frame don't double-advance. Both A and B are normalised against ONE
 * reference step time (the max of the two), so the faster config visibly completes more steps.
 */
class TrainingClock {
  readonly sides: Record<Side, SideClock> = { a: makeSide(), b: makeSide() };
  private last = -1;

  /** Called from React when the sims (or A/B mode) change. */
  configure(simA: SimulationResult | null, simB: SimulationResult | null, abActive: boolean): void {
    const ta = simA?.timing.stepTimeS ?? 0;
    const tb = simB?.timing.stepTimeS ?? 0;
    const ref = abActive ? Math.max(ta, tb) : ta;
    const apply = (c: SideClock, sim: SimulationResult | null, t: number) => {
      const r = Math.max(ref, t);
      c.realStepS = t;
      c.visualStepS = r > 0 && t > 0 ? Math.max(0.12, (BASE_STEP_VISUAL_S * t) / r) : BASE_STEP_VISUAL_S;
      c.fractions = phaseFractions(sim);
      c.bounds = boundsOf(c.fractions);
    };
    apply(this.sides.a, simA, ta);
    apply(this.sides.b, simB, tb);
  }

  /** Advance by wall-clock time since the last tick (idempotent within a frame). */
  tick(nowMs: number): void {
    if (this.last < 0) {
      this.last = nowMs;
      return;
    }
    const dt = Math.min(0.1, Math.max(0, (nowMs - this.last) / 1000));
    this.last = nowMs;
    const { playing, speed } = useStore.getState();
    if (!playing || dt === 0) return;
    for (const side of ['a', 'b'] as const) {
      const c = this.sides[side];
      c.stepT += (dt * speed * SPEED_SCALE) / c.visualStepS;
      if (c.stepT >= 1) {
        const whole = Math.floor(c.stepT);
        c.stepIndex += whole;
        c.stepT -= whole;
      }
    }
  }

  /** Scrub both sides to the same step fraction (pauses playback). */
  scrubTo(t: number): void {
    const v = Math.min(0.9999, Math.max(0, t));
    this.sides.a.stepT = v;
    this.sides.b.stepT = v;
  }

  reset(): void {
    for (const side of ['a', 'b'] as const) {
      this.sides[side].stepIndex = 0;
      this.sides[side].stepT = 0;
    }
  }

  /**
   * Training-step rate of a side relative to the reference (slower) config: BASE_STEP_VISUAL_S /
   * visualStepS, e.g. 1 for the slower config and 2 for a config whose steps are twice as fast.
   */
  stepRate(side: Side): number {
    const s = this.sides[side].visualStepS;
    return s > 0 ? BASE_STEP_VISUAL_S / s : 1;
  }

  /** Write phase + 0..1 progress inside it for a side into `out` (allocation-free). */
  phaseInto(side: Side, out: { phase: TrainingPhase; phaseT: number; stepT: number; stepIndex: number }): number {
    const c = this.sides[side];
    const t = c.stepT;
    const b = c.bounds;
    let i = 0;
    while (i < 3 && t >= b[i + 1]!) i++;
    const span = b[i + 1]! - b[i]! || 1;
    out.phase = PHASES[i]!;
    out.phaseT = Math.min(1, Math.max(0, (t - b[i]!) / span));
    out.stepT = t;
    out.stepIndex = c.stepIndex;
    return i;
  }
}

export const clock = new TrainingClock();
