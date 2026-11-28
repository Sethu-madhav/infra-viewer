import { describe, expect, it } from 'vitest';
import { registry } from '@/core/registry';
import { carryOverParams } from '@/core/defineModule';
import { ACCELERATORS, acceleratorById } from '@/data/registries/accelerators';
import { FABRICS, fabricById } from '@/data/registries/fabrics';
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

describe('audited accelerator & fabric specs', () => {
  it('Rubin NVL72 (Oct 2026 production spec): 4 PF BF16, 8.75 PF FP8 dense, 19.2 TB/s HBM4, 3.0 TB/s NVLink 6, 2,300 W', () => {
    const r = acceleratorById('rubin-nvl72')!;
    expect(r.peakTflops).toMatchObject({ bf16: 4000, fp16: 4000, fp8: 8750, fp4: 35000 });
    expect(peakTflopsFor(r, 'bf16')).toBe(4000);
    expect(peakTflopsFor(r, 'fp8')).toBe(8750);
    expect(r.hbmBandwidthTBs).toBe(19.2);
    expect(r.scaleUpBandwidthGBs).toBe(3000);
    expect(r.scaleUpDomain).toBe(72);
    expect(r.tdpWatts).toBe(2300);
    expect(r.defaultFabricId).toBe('ib-xdr');
  });

  it('MI355X (CDNA 4): exact datasheet dense peaks, no native TF32 → TF32 falls back to FP32 157.3 TF', () => {
    const m = acceleratorById('mi355x')!;
    expect(m.peakTflops).toEqual({ fp32: 157.3, bf16: 2516.6, fp16: 2516.6, fp8: 5033.2, fp4: 10066 });
    expect(m.peakTflops.tf32).toBeUndefined();
    expect(peakTflopsFor(m, 'tf32')).toBe(157.3);
    expect(peakTflopsFor(m, 'fp32')).toBe(157.3);
    expect(m.scaleUpBandwidthGBs).toBeCloseTo(7 * 153.6, 6);
  });

  it('TPU ICI fabric models DCN between pods at 12.5 GB/s per chip (v6e / v7 100 Gbps egress)', () => {
    expect(fabricById('tpu-ici')!.perDeviceBandwidthGBs).toBe(12.5);
    for (const id of ['tpu-v5p', 'tpu-v6e', 'tpu-v7']) expect(acceleratorById(id)!.defaultFabricId, id).toBe('tpu-ici');
  });

  it('every accelerator lists positive peaks for the dtypes it exposes, and BF16 is always native', () => {
    for (const a of ACCELERATORS) {
      expect(a.peakTflops.bf16, a.id).toBeGreaterThan(0);
      for (const [dt, v] of Object.entries(a.peakTflops)) expect(v, `${a.id}.${dt}`).toBeGreaterThan(0);
      expect(a.hbmBandwidthTBs, a.id).toBeGreaterThan(0);
      expect(a.scaleUpBandwidthGBs, a.id).toBeGreaterThan(0);
      expect(a.defaultPricePerHour, a.id).toBeGreaterThan(0);
    }
  });
});
