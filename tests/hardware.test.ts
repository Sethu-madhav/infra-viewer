import { describe, expect, it } from 'vitest';
import { registry } from '@/core/registry';
import { carryOverParams } from '@/core/defineModule';
import { ACCELERATORS, acceleratorById } from '@/data/registries/accelerators';
import { FABRICS } from '@/data/registries/fabrics';
import { peakTflopsFor } from '@/engine/hardware';

describe('accelerator registry', () => {
  const h200 = acceleratorById('h200')!;
  const b300 = acceleratorById('b300')!;

  it('H200 → B300 dense BF16 ≈ 2.27×', () => {
    expect(peakTflopsFor(b300, 'bf16') / peakTflopsFor(h200, 'bf16')).toBeCloseTo(2.27, 1);
  });

  it('H200 → B300 HBM bandwidth ≈ 1.67×', () => {
    expect(b300.hbmBandwidthTBs / h200.hbmBandwidthTBs).toBeCloseTo(1.67, 1);
  });

  it('every accelerator and fabric cites at least one source', () => {
    for (const a of ACCELERATORS) expect(a.sources.length, a.id).toBeGreaterThan(0);
    for (const f of FABRICS) expect(f.sources.length, f.id).toBeGreaterThan(0);
  });

  it('only Blackwell parts expose FP4 tensor cores; Hopper has FP8', () => {
    expect(acceleratorById('h100')!.peakTflops.fp4).toBeUndefined();
    expect(acceleratorById('h100')!.peakTflops.fp8).toBeGreaterThan(0);
    expect(b300.peakTflops.fp4).toBeGreaterThan(0);
  });

  it('carryOverParams keeps gpuCount and price when swapping H200 → B300', () => {
    const from = { gpuCount: 4096, pricePerHour: 3.5 };
    const to = carryOverParams(registry.require('b300').schema, from);
    expect(to.gpuCount).toBe(4096);
    expect(to.pricePerHour).toBe(3.5);
  });

  it('every default fabric id exists', () => {
    for (const a of ACCELERATORS) expect(registry.get(a.defaultFabricId), a.id).toBeDefined();
  });
});
