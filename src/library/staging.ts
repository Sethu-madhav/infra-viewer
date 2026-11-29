/**
 * Pure staging maths for the module library stage (src/scene/LibraryScene.tsx): the enter settle,
 * the turntable, the floor marks and the caption's legend chips. Kept free of three.js / React so
 * it is unit-tested directly.
 */

/** Enter settle: how long a new piece takes to grow and rise into place. */
export const ENTER_MS = 320;
/** Scale a new piece starts from. */
export const ENTER_SCALE = 0.94;
/** How far below its resting height a new piece starts, as a fraction of its height. */
export const ENTER_RISE = 0.03;

/** Turntable speed at full spin (rad/s). */
export const SPIN_RATE = 0.1;
/** The turntable waits this long after a piece mounts (its settle plus the camera's) before spinning up. */
export const SPIN_DELAY_MS = 700;
/** …and this long after the user last orbited / zoomed. */
export const SPIN_RESUME_MS = 3000;

/** Group view: hover lift, as a fraction of the grid cell. */
export const HOVER_LIFT = 0.04;

export const easeOutCubic = (t: number): number => {
  const u = 1 - Math.min(1, Math.max(0, t));
  return 1 - u * u * u;
};

export interface EnterPose {
  scale: number;
  /** Vertical offset, in units of the piece's height (≤ 0: it rises to 0). */
  drop: number;
}

/**
 * Enter pose at `elapsedMs` after mount (rest pose before 0 is never reached: negative elapsed
 * holds the start pose, for staggered entries). Writes into `out` so the frame loop can reuse one.
 */
export function enterPose(elapsedMs: number, out: EnterPose = { scale: 1, drop: 0 }): EnterPose {
  const e = easeOutCubic(elapsedMs / ENTER_MS);
  out.scale = ENTER_SCALE + (1 - ENTER_SCALE) * e;
  out.drop = -(1 - e) * ENTER_RISE;
  return out;
}

/**
 * Exponential approach of `current` toward `target` over `dt` seconds at `rate` (1/s): frame-rate
 * independent easing for the spin-up, spin-down and hover lift.
 */
export function approach(current: number, target: number, rate: number, dt: number): number {
  return current + (target - current) * (1 - Math.exp(-rate * Math.max(0, dt)));
}

/** Radius of a footprint's circumscribed circle (what a turning piece sweeps). */
export const sweepRadius = (halfW: number, halfD: number): number => Math.hypot(halfW, halfD);

/**
 * Radius of the turntable ring under a solo piece: 1.25× its larger half-extent, but always a
 * little outside the swept circle so a square piece's corners never cross it.
 */
export function turntableRadius(halfW: number, halfD: number): number {
  return Math.max(1.25 * Math.max(halfW, halfD), 1.06 * sweepRadius(halfW, halfD), 0.5);
}

/** Tick marks round the turntable: every 15°, the four at 90° a little longer. */
export function turntableTicks(): { angle: number; major: boolean }[] {
  return Array.from({ length: 24 }, (_, i) => ({ angle: (i * Math.PI) / 12, major: i % 6 === 0 }));
}

/** Legend chips shown in the caption dock before the "+n" overflow chip. */
export const DOCK_KEY_CAP = 6;

/** Split a legend into the chips shown and the number held behind "+n" (none when expanded). */
export function splitKeys<T>(keys: readonly T[], expanded: boolean, cap = DOCK_KEY_CAP): { shown: readonly T[]; hidden: number } {
  // Never hide a single chip behind "+1": showing it takes no more room than the overflow chip.
  if (expanded || keys.length <= cap + 1) return { shown: keys, hidden: 0 };
  return { shown: keys.slice(0, cap), hidden: keys.length - cap };
}
