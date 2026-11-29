import { describe, expect, it } from 'vitest';
import {
  DOCK_KEY_CAP,
  ENTER_MS,
  ENTER_RISE,
  ENTER_SCALE,
  approach,
  easeOutCubic,
  enterPose,
  splitKeys,
  sweepRadius,
  turntableRadius,
  turntableTicks,
} from './staging';

describe('library staging', () => {
  it('settles a new piece from slightly small and low to rest, easing out', () => {
    const start = enterPose(0);
    expect(start.scale).toBeCloseTo(ENTER_SCALE);
    expect(start.drop).toBeCloseTo(-ENTER_RISE);
    const end = enterPose(ENTER_MS);
    expect(end.scale).toBe(1);
    expect(end.drop).toBeCloseTo(0);
    // Ease-out: more than half-way at the half-way time; held at the start pose before it begins.
    expect(easeOutCubic(0.5)).toBeGreaterThan(0.5);
    expect(enterPose(-100).scale).toBeCloseTo(ENTER_SCALE);
    expect(enterPose(10 * ENTER_MS).scale).toBe(1);
  });

  it('reuses the pose object it is given', () => {
    const out = { scale: 0, drop: 0 };
    expect(enterPose(ENTER_MS / 2, out)).toBe(out);
    expect(out.scale).toBeGreaterThan(ENTER_SCALE);
  });

  it('approaches a target frame-rate independently', () => {
    const one = approach(0, 1, 3, 1);
    let many = 0;
    for (let i = 0; i < 60; i++) many = approach(many, 1, 3, 1 / 60);
    expect(many).toBeCloseTo(one, 6);
    expect(one).toBeGreaterThan(0.9);
    expect(approach(0.4, 1, 3, 0)).toBe(0.4);
  });

  it('puts the turntable ring outside the swept footprint, at about 1.25x its half-extent', () => {
    // Long and thin: 1.25x the long half-extent.
    expect(turntableRadius(10, 1)).toBeCloseTo(12.5);
    // Square: never inside the corners.
    expect(turntableRadius(4, 4)).toBeGreaterThan(sweepRadius(4, 4));
    expect(turntableRadius(0, 0)).toBeGreaterThan(0);
  });

  it('ticks every 15 degrees, the quarters marked', () => {
    const t = turntableTicks();
    expect(t).toHaveLength(24);
    expect(t.filter((x) => x.major)).toHaveLength(4);
    expect(t[1]!.angle - t[0]!.angle).toBeCloseTo(Math.PI / 12);
  });

  it('shows up to the cap of legend chips, the rest behind +n', () => {
    const keys = Array.from({ length: 10 }, (_, i) => i);
    expect(splitKeys(keys, false)).toEqual({ shown: keys.slice(0, DOCK_KEY_CAP), hidden: 10 - DOCK_KEY_CAP });
    expect(splitKeys(keys, true)).toEqual({ shown: keys, hidden: 0 });
    // One over the cap is shown rather than hidden behind "+1".
    expect(splitKeys(keys.slice(0, DOCK_KEY_CAP + 1), false).hidden).toBe(0);
    expect(splitKeys([], false)).toEqual({ shown: [], hidden: 0 });
  });
});
