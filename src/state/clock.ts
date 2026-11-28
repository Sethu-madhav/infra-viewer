import type { SimulationResult, TrainingPhase } from '@/core/types';
import { SPEED_SCALE, useStore } from './store';

export const PHASES: readonly TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];

/** Visual seconds for one training step at 1× speed. */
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

function boundsOf(f: [number, number, number, number]): [number, number, number, number, number] {
  return [0, f[0], f[0] + f[1], f[0] + f[1] + f[2], 1];
}

/**
 * Shared training clock (module singleton, never React state). The canvas calls `tick()` from
 * its useFrame; time advances by wall-clock delta since the previous tick.
 */
class TrainingClock {
  stepIndex = 0;
  /** 0..1 progress in the current step. */
  stepT = 0;
  /** Visual seconds per step at 1× speed. */
  visualStepS = BASE_STEP_VISUAL_S;
  /** Real seconds per step (from the simulator) — displayed in the HUD. */
  realStepS = 0;
  fractions: [number, number, number, number] = phaseFractions(null);
  /** Cumulative fraction boundaries [0, f0, f0+f1, f0+f1+f2, 1]. */
  bounds: [number, number, number, number, number] = boundsOf(this.fractions);
  private last = -1;

  /** Called from React when the sim changes. */
  configure(sim: SimulationResult | null): void {
    this.realStepS = sim?.timing.stepTimeS ?? 0;
    this.visualStepS = BASE_STEP_VISUAL_S;
    this.fractions = phaseFractions(sim);
    this.bounds = boundsOf(this.fractions);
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
    this.stepT += (dt * speed * SPEED_SCALE) / this.visualStepS;
    if (this.stepT >= 1) {
      const whole = Math.floor(this.stepT);
      this.stepIndex += whole;
      this.stepT -= whole;
    }
  }

  /** Scrub to a step fraction (pauses playback). */
  scrubTo(t: number): void {
    this.stepT = Math.min(0.9999, Math.max(0, t));
  }

  reset(): void {
    this.stepIndex = 0;
    this.stepT = 0;
  }

  /** Write phase + 0..1 progress inside it into `out` (allocation-free). */
  phaseInto(out: { phase: TrainingPhase; phaseT: number; stepT: number; stepIndex: number }): number {
    const t = this.stepT;
    const b = this.bounds;
    let i = 0;
    while (i < 3 && t >= b[i + 1]!) i++;
    const span = b[i + 1]! - b[i]! || 1;
    out.phase = PHASES[i]!;
    out.phaseT = Math.min(1, Math.max(0, (t - b[i]!) / span));
    out.stepT = t;
    out.stepIndex = this.stepIndex;
    return i;
  }
}

export const clock = new TrainingClock();
