/**
 * Calibration & regression suite for the physics audit: every preset, the hardware swap flow in the
 * store, per-slot module physics, and generic looped / recurrent-depth transformer accounting.
 * Hardware registry and Hugging Face importer coverage live in hardware.test.ts / huggingface.test.ts.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import type { ArchConfig, ModelDims, SimulationResult } from '@/core/types';
import { PRESETS } from '@/data/presets';
import { simulate } from '@/engine/simulate';
import { sanitizeConfig } from '@/state/sanitize';
import { decodeShared, encodeSharedCompact } from '@/state/url';
import { useStore } from '@/state/store';
import { nonFinitePaths, presetConfig, run, swap, within } from './helpers';

const errors = (r: SimulationResult) => r.issues.filter((i) => i.severity === 'error');

/* ────────────────────────────────────────────────────────────────────────── */
/* Presets                                                                    */
/* ────────────────────────────────────────────────────────────────────────── */

describe('preset calibration & invariants', () => {
  it('all 7 presets fit in memory with zero errors', () => {
    expect(PRESETS).toHaveLength(7);
    for (const p of PRESETS) {
      const r = simulate(p.config);
      expect(r.memory.oom, p.id).toBe(false);
      expect(r.memory.total, p.id).toBeLessThanOrEqual(r.memory.capacity);
      expect(errors(r), p.id).toEqual([]);
    }
  });

  describe('DeepSeek-V3 (arXiv:2412.19437)', () => {
    const r = run('deepseek-v3');

    it('≈ 671B total / ≈ 36.6B active params', () => {
      expect(within(r.params.total, 671e9, 0.01)).toBe(true);
      expect(r.params.active / 1e9).toBeCloseTo(36.6, 1);
    });

    it('BF16 MLA latent KV cache = 61 · (512 + 64) · 2 B = 70,272 B/token', () => {
      expect(r.kvCache.bytesPerToken).toBe(70_272);
      expect(r.kvCache.bytesPerTokenPerLayer).toBe((512 + 64) * 2);
    });

    it('GPU-hours within 0.7–1.2× of the reported 2.664M (pretraining, MTP excluded)', () => {
      const ratio = r.run.gpuHours / 2.664e6;
      expect(ratio).toBeGreaterThanOrEqual(0.7);
      expect(ratio).toBeLessThanOrEqual(1.2);
    });

    it('fits 80 GB with FP32 gradients, and DualPipe doubles every model state vs 1F1B', () => {
      expect(r.context.config.slots.precision.params.fp32Grads).toBe(true);
      expect(r.context.numerics.gradBytes).toBe(4);
      expect(r.memory.capacity).toBe(80e9);
      expect(r.memory.oom).toBe(false);
      const oneF1B = simulate(swap(presetConfig('deepseek-v3'), 'parallelism', 'zero1', { schedule: '1f1b' }));
      for (const k of ['weights', 'gradients', 'optimizer', 'masterWeights'] as const) {
        expect(r.memory[k] / oneF1B.memory[k], k).toBeCloseTo(2, 9);
      }
    });
  });

  describe('Llama-3.1 405B (arXiv:2407.21783 §3.3)', () => {
    const r = run('llama3-405b');
    it('MFU lands in Meta’s reported 38–43% band', () => {
      expect(r.throughput.mfu).toBeGreaterThanOrEqual(0.38);
      expect(r.throughput.mfu).toBeLessThanOrEqual(0.43);
    });
    it('fits 80 GB per H100', () => {
      expect(r.memory.capacity).toBe(80e9);
      expect(r.memory.oom).toBe(false);
    });
  });
});

/* ────────────────────────────────────────────────────────────────────────── */
/* Store: hardware swap                                                       */
/* ────────────────────────────────────────────────────────────────────────── */

describe('store hardware swap', () => {
  const initial = useStore.getState();
  beforeEach(() => useStore.setState(initial, true));
  const a = () => useStore.getState().configs.a;

  it('swapping DeepSeek-V3 (H800 @ $2/hr, IB NDR) to B300 resets the price override and follows to IB XDR', () => {
    useStore.getState().loadPreset('a', 'deepseek-v3');
    expect(a().slots.hardware.params).toMatchObject({ pricePerHour: 2 });
    expect(a().slots.fabric.moduleId).toBe('ib-ndr');

    useStore.getState().setModule('a', 'hardware', 'b300');
    expect(a().slots.hardware).toEqual({ moduleId: 'b300', params: { gpuCount: 2048, pricePerHour: 0 } });
    expect(a().slots.fabric.moduleId).toBe('ib-xdr');
    // pricePerHour 0 = registry price: B300 at $9.50/hr, not the H800 preset's $2/hr.
    const r = simulate(a());
    expect(r.run.costPerHourUsd).toBeCloseTo(2048 * 9.5, 6);
    expect(useStore.getState().toasts.some((t) => /Switched fabric/.test(t.message))).toBe(true);
  });

  it('swapping to TPU v7 switches the fabric to TPU ICI and keeps NIC / oversubscription params', () => {
    useStore.getState().loadPreset('a', 'deepseek-v3');
    const fabricParams = a().slots.fabric.params;
    useStore.getState().setModule('a', 'hardware', 'tpu-v7');
    expect(a().slots.hardware.moduleId).toBe('tpu-v7');
    expect(a().slots.hardware.params.pricePerHour).toBe(0);
    expect(a().slots.fabric).toEqual({ moduleId: 'tpu-ici', params: fabricParams });
  });

  it('a swap to an accelerator already on its native fabric leaves the fabric untouched', () => {
    useStore.getState().loadPreset('a', 'llama3-70b'); // H100 on IB NDR
    useStore.getState().setModule('a', 'hardware', 'h200');
    expect(a().slots.fabric.moduleId).toBe('ib-ndr');
    expect(useStore.getState().toasts.some((t) => /Switched fabric/.test(t.message))).toBe(false);
  });
});

/* ────────────────────────────────────────────────────────────────────────── */
/* Module-slot physics                                                        */
/* ────────────────────────────────────────────────────────────────────────── */

describe('precision', () => {
  it('NVFP4 falling back to FP8 on Hopper caches activations at FP8 1.5 B, not FP4 1.25 B', () => {
    const hopper = simulate(swap(presetConfig('minimal-1b'), 'precision', 'nvfp4'));
    expect(hopper.context.cluster.accelerator.family).toBe('hopper');
    expect(hopper.context.numerics.computeDtype).toBe('fp8');
    expect(hopper.context.numerics.activationBytes).toBe(1.5);
    const blackwell = simulate(swap(swap(presetConfig('minimal-1b'), 'hardware', 'b200'), 'precision', 'nvfp4'));
    expect(blackwell.context.numerics.computeDtype).toBe('fp4');
    expect(blackwell.context.numerics.activationBytes).toBe(1.25);
  });

  it('blockwise FP8 is more efficient with hardware microscaling (Blackwell 0.88) than Hopper CUDA-core promotion (0.68)', () => {
    const fp8 = (hw: string) => simulate(swap(swap(presetConfig('minimal-1b'), 'hardware', hw), 'precision', 'fp8', { recipe: 'blockwise' }));
    const hopper = fp8('h100').context.numerics.efficiency;
    const blackwell = fp8('b200').context.numerics.efficiency;
    expect(hopper).toBeCloseTo(0.68, 9);
    expect(blackwell).toBeCloseTo(0.88, 9);
    expect(blackwell).toBeGreaterThan(hopper);
  });

  it('fp8KvCache halves the inference KV cache vs the BF16 default', () => {
    const base = presetConfig('minimal-1b');
    const bf16Kv = simulate(swap(base, 'precision', 'fp8'));
    const fp8Kv = simulate(swap(base, 'precision', 'fp8', { fp8KvCache: true }));
    expect(bf16Kv.kvCache.bytesPerToken).toBe(simulate(base).kvCache.bytesPerToken);
    expect(fp8Kv.kvCache.bytesPerToken * 2).toBe(bf16Kv.kvCache.bytesPerToken);
    const nvfp4Kv = simulate(swap(swap(base, 'hardware', 'b200'), 'precision', 'nvfp4', { fp8KvCache: true }));
    expect(nvfp4Kv.kvCache.bytesPerToken).toBe(fp8Kv.kvCache.bytesPerToken);
  });
});

describe('MoE', () => {
  const moe = (ep: number, nodeLimit: number) => {
    let c = presetConfig('deepseek-v3');
    c = swap(c, 'hardware', 'h100', { gpuCount: 2048 });
    c = swap(c, 'parallelism', 'zero1', { tp: 1, pp: 16, ep, schedule: '1f1b' });
    return simulate(swap(c, 'ffn', 'moe', { nodeLimit }));
  };

  it('node-limited routing does not shrink all-to-all when EP fits inside one 8-GPU node', () => {
    const off = moe(8, 0);
    const on = moe(8, 4);
    expect(on.comm.ep.bytesPerStep).toBe(off.comm.ep.bytesPerStep);
    expect(on.contributions.ffn.a2aElemsPerTokenPerLayer).toBe(off.contributions.ffn.a2aElemsPerTokenPerLayer);
  });

  it('node-limited routing (M = 4 of top-8) halves all-to-all when EP = 64 spans nodes', () => {
    const off = moe(64, 0);
    const on = moe(64, 4);
    expect(on.comm.ep.bytesPerStep / off.comm.ep.bytesPerStep).toBeCloseTo(0.5, 9);
    expect(on.comm.ep.timeS).toBeLessThan(off.comm.ep.timeS);
  });

  it('fine-grained grouped-GEMM efficiency is < 1, rises smoothly with expert width, and dense FFNs are unaffected', () => {
    const eff = [256, 512, 1024, 2048, 4096].map(
      (expertDim) => simulate(swap(presetConfig('deepseek-v3'), 'ffn', 'moe', { expertDim })).contributions.ffn.groupedGemmEfficiency!,
    );
    for (const e of eff) {
      expect(e).toBeGreaterThan(0.3);
      expect(e).toBeLessThan(1);
    }
    for (let i = 1; i < eff.length; i++) expect(eff[i]!).toBeGreaterThan(eff[i - 1]!);
    expect(run('llama3-70b').contributions.ffn.groupedGemmEfficiency ?? 1).toBe(1);
  });
});

describe('optimizer', () => {
  it('Muon under ZeRO-1 adds a BF16 DP gather of the momentum before Newton–Schulz', () => {
    const base = presetConfig('classic-baseline');
    expect(base.slots.parallelism.moduleId).toBe('zero1');
    const adamw = simulate(base);
    const muon = simulate(swap(base, 'optimizer', 'muon'));
    expect(muon.context.optimizer.dpGatherBytesPerParam).toBeGreaterThan(0);
    expect(adamw.context.optimizer.dpGatherBytesPerParam ?? 0).toBe(0);
    expect(muon.comm.dp.bytesPerStep).toBeGreaterThan(adamw.comm.dp.bytesPerStep);
  });

  it('optimizer HBM bytes/param follow the precision policy (grads, master, weights)', () => {
    const base = presetConfig('classic-baseline');
    for (const precision of ['bf16', 'fp32', 'fp8'] as const) {
      const r = simulate(swap(base, 'precision', precision));
      const { gradBytes: gb, weightBytes: wb, masterWeightBytes: mb } = r.context.numerics;
      const sb = r.context.optimizer.stateBytesPerParam;
      expect(r.context.optimizer.bytesPerParam, precision).toBeCloseTo(gb + 2 * sb + (mb > 0 ? 2 * mb + wb : 2 * wb), 9);
    }
    const fp32 = simulate(swap(base, 'precision', 'fp32'));
    expect(fp32.context.numerics.masterWeightBytes).toBe(0);
    expect(fp32.context.numerics.gradBytes).toBe(4);
    // FP32 gradient accumulation adds 2 B/param of gradient read to every optimizer family.
    for (const opt of ['adamw', 'muon', 'adam8bit', 'adafactor']) {
      const fp8 = swap(swap(base, 'optimizer', opt), 'precision', 'fp8');
      const lo = simulate(fp8).context.optimizer.bytesPerParam;
      const hi = simulate(swap(fp8, 'precision', 'fp8', { fp32Grads: true })).context.optimizer.bytesPerParam;
      expect(hi - lo, opt).toBeCloseTo(2, 9);
    }
  });
});

describe('sliding-window attention: interleaved local/global', () => {
  // Llama-3 70B at 8K context with CP = 4 so ring-attention steps are visible.
  const base = swap(presetConfig('llama3-70b'), 'parallelism', 'zero1', { cp: 4 });
  const full = simulate(swap(base, 'attention', 'gqa'));
  const swa = (localLayerFraction: number) => simulate(swap(base, 'attention', 'swa', { window: 1024, localLayerFraction }));
  const allLocal = swa(1);
  const lerp = (f: number, local: number, global: number) => f * local + (1 - f) * global;

  it('100% SWA keeps min(seqLen, W) tokens per sequence; full attention keeps the whole context', () => {
    expect(allLocal.kvCache.bytesPerToken).toBe(full.kvCache.bytesPerToken);
    expect(allLocal.kvCache.bytesPerSequence).toBe(1024 * allLocal.kvCache.bytesPerToken);
    expect(full.kvCache.bytesPerSequence).toBe(8192 * full.kvCache.bytesPerToken);
  });

  for (const f of [0.25, 0.5, 0.75]) {
    it(`localLayerFraction ${f} interpolates KV cache, causal attention FLOPs and CP ring traffic linearly`, () => {
      const r = swa(f);
      expect(errors(r)).toEqual([]);
      expect(r.kvCache.bytesPerSequence).toBeCloseTo(lerp(f, allLocal.kvCache.bytesPerSequence, full.kvCache.bytesPerSequence), 0);
      const at = (x: SimulationResult) => x.contributions.attention.attnFlopsPerTokenPerLayer!;
      expect(at(r) / lerp(f, at(allLocal), at(full))).toBeCloseTo(1, 9);
      expect(r.comm.cp.bytesPerStep / lerp(f, allLocal.comm.cp.bytesPerStep, full.comm.cp.bytesPerStep)).toBeCloseTo(1, 9);
      // Strictly between the two endpoints.
      expect(r.kvCache.bytesPerSequence).toBeGreaterThan(allLocal.kvCache.bytesPerSequence);
      expect(r.kvCache.bytesPerSequence).toBeLessThan(full.kvCache.bytesPerSequence);
      expect(r.flops.modelFlopsPerStep).toBeGreaterThan(allLocal.flops.modelFlopsPerStep);
      expect(r.flops.modelFlopsPerStep).toBeLessThan(full.flops.modelFlopsPerStep);
    });
  }
});

describe('norm', () => {
  it('DyT adds one learnable scalar α per norm site vs LayerNorm (2 per pre-norm layer + the final norm)', () => {
    const base = presetConfig('gpt3-175b');
    const ln = simulate(swap(base, 'norm', 'layernorm', { placement: 'pre', qkNorm: false }));
    const dyt = simulate(swap(base, 'norm', 'dyt', { placement: 'pre', qkNorm: false }));
    expect(dyt.params.total - ln.params.total).toBeCloseTo(2 * base.model.nLayers + 1, 6);
    const sandwichQk = (id: string) => simulate(swap(base, 'norm', id, { placement: 'sandwich', qkNorm: true }));
    expect(sandwichQk('dyt').params.total - sandwichQk('layernorm').params.total).toBeCloseTo((4 + 2) * base.model.nLayers + 1, 6);
  });
});

/* ────────────────────────────────────────────────────────────────────────── */
/* Looped / recurrent-depth transformers                                      */
/* ────────────────────────────────────────────────────────────────────────── */

describe('looped / recurrent-depth transformer physics', () => {
  // minimal-1b: 16 physical layers, pp = 1. Core [4, 12) × 3 passes → L_eff = 16 + 2·8 = 32.
  const looped = (extra: Partial<ModelDims>): ArchConfig => {
    const c = presetConfig('minimal-1b');
    c.model = { ...c.model, loopStart: 4, loopEnd: 12, loopPasses: 3, ...extra };
    return c;
  };
  const plain = run('minimal-1b');
  const L = plain.context.model.nLayers;
  const full = simulate(looped({}));
  const bp2 = simulate(looped({ backpropPasses: 2 }));
  const bp1 = simulate(looped({ backpropPasses: 1 }));
  const shared = simulate(looped({ shareLoopKv: true }));
  const T = plain.context.derived.tokensPerStep;
  const layerFwd = (r: SimulationResult) =>
    Object.values(r.contributions).reduce((a, c) => a + (c.matmulFlopsPerTokenPerLayer ?? 0) + (c.attnFlopsPerTokenPerLayer ?? 0), 0);

  it('physical params and weights stay at L_phys; effective layers / active params scale with L_eff', () => {
    expect(L).toBe(16);
    for (const r of [full, bp1, shared]) {
      expect(r.params.total).toBe(plain.params.total);
      expect(r.params.active).toBe(plain.params.active);
      expect(r.memory.weights).toBeCloseTo(plain.memory.weights, 0);
      expect(r.memory.optimizer).toBeCloseTo(plain.memory.optimizer, 0);
      expect(r.params.effectiveLayers).toBe(32);
    }
    expect(plain.params.effectiveLayers).toBe(L);
    expect(plain.params.effectiveActive).toBe(plain.params.active);
    expect(full.params.effectiveActive! - plain.params.active).toBeCloseTo((32 - L) * plain.params.activePerLayer, 0);
  });

  it('forward FLOPs scale with L_eff; backward FLOPs and activations scale with L_bwd (truncated BPTT)', () => {
    const fwd = layerFwd(plain);
    expect(full.flops.perTokenFwd - plain.flops.perTokenFwd).toBeCloseTo((32 - L) * fwd, -3);
    // Forward is the same whatever the backprop depth.
    expect(bp1.flops.perTokenFwd).toBe(full.flops.perTokenFwd);
    expect(bp2.flops.perTokenFwd).toBe(full.flops.perTokenFwd);
    // L_bwd: full 32, bp2 = 16 + 8 = 24, bp1 = 16. Model FLOPs = (L_eff + 2·L_bwd)·layer + 3·global.
    expect((full.flops.modelFlopsPerStep - bp1.flops.modelFlopsPerStep) / T).toBeCloseTo(2 * (32 - 16) * fwd, -3);
    expect((bp2.flops.modelFlopsPerStep - bp1.flops.modelFlopsPerStep) / T).toBeCloseTo(2 * (24 - 16) * fwd, -3);
    // Activations: only backpropagated layer-passes are stored → bp1 equals the plain stack.
    expect(bp1.memory.activations).toBeCloseTo(plain.memory.activations, 0);
    const dFull = full.memory.activations - plain.memory.activations;
    const dBp2 = bp2.memory.activations - plain.memory.activations;
    expect(dFull).toBeGreaterThan(0);
    expect(dFull / dBp2).toBeCloseTo((32 - 16) / (24 - 16), 9);
    // A plain stack's 6·N·D bookkeeping generalises to 2·N_eff + 4·N_bwd per token.
    expect(plain.flops.sixNDPerStep).toBeCloseTo(6 * plain.params.active * T, -6);
    expect(full.flops.sixNDPerStep).toBeCloseTo(6 * full.params.effectiveActive! * T, -6);
    expect(bp1.flops.sixNDPerStep).toBeLessThan(full.flops.sixNDPerStep);
  });

  it('KV cache: one slot per pass (L_eff) unless shareLoopKv keeps it at L_phys', () => {
    expect(full.kvCache.bytesPerToken / plain.kvCache.bytesPerToken).toBeCloseTo(32 / L, 12);
    expect(bp1.kvCache.bytesPerToken).toBe(full.kvCache.bytesPerToken); // truncation doesn't affect inference KV
    expect(shared.kvCache.bytesPerToken).toBe(plain.kvCache.bytesPerToken);
  });

  it('looped configs stay finite; truncated BPTT fits where full BPTT’s 2× activations overflow 80 GB', () => {
    for (const r of [full, bp1, bp2, shared]) {
      expect(nonFinitePaths({ params: r.params, flops: r.flops, memory: r.memory, timing: r.timing, kvCache: r.kvCache })).toEqual([]);
      expect(errors(r).filter((i) => !/Out of memory/.test(i.message))).toEqual([]);
    }
    expect(plain.memory.oom).toBe(false);
    expect(bp1.memory.oom).toBe(false);
    expect(full.memory.oom).toBe(true);
    // Full recompute brings the fully backpropagated loop back under capacity.
    const fullRecompute = simulate(swap(looped({}), 'recompute', 'recompute-full', { checkpointedPct: 100 }));
    expect(fullRecompute.memory.oom).toBe(false);
    expect(errors(fullRecompute)).toEqual([]);
  });

  it('sanitizeConfig + compact share links round-trip looped configs and omit loop keys on plain ones', () => {
    const cfg = sanitizeConfig(looped({ backpropPasses: 2, shareLoopKv: true })).config;
    expect(cfg.model).toEqual({ ...presetConfig('minimal-1b').model, loopStart: 4, loopEnd: 12, loopPasses: 3, backpropPasses: 2, shareLoopKv: true });
    const d = decodeShared('#' + encodeSharedCompact({ a: cfg, ab: 'off', zoom: 'layer' }))!;
    expect(sanitizeConfig(d.a)).toEqual({ config: cfg, warnings: [] });

    for (const p of PRESETS) {
      const plainCfg = sanitizeConfig(p.config).config;
      expect(Object.keys(plainCfg.model).sort(), p.id).toEqual(['dModel', 'headDim', 'nHeads', 'nLayers']);
      const back = sanitizeConfig(decodeShared('#' + encodeSharedCompact({ a: plainCfg, ab: 'off', zoom: 'layer' }))!.a).config;
      expect(Object.keys(back.model).sort(), p.id).toEqual(['dModel', 'headDim', 'nHeads', 'nLayers']);
    }
    // loopPasses ≤ 1 is a plain stack: stray loop fields are dropped.
    const one = sanitizeConfig(looped({ loopPasses: 1 })).config;
    expect(Object.keys(one.model).sort()).toEqual(['dModel', 'headDim', 'nHeads', 'nLayers']);
  });

  it('sanitizeConfig clamps out-of-range loop fields', () => {
    const cfg = sanitizeConfig(looped({ loopStart: -3, loopEnd: 999, loopPasses: 500, backpropPasses: 999 })).config;
    expect(cfg.model.loopStart).toBe(0);
    expect(cfg.model.loopEnd).toBe(16);
    expect(cfg.model.loopPasses).toBe(64);
    expect(cfg.model.backpropPasses).toBe(64);
  });
});
