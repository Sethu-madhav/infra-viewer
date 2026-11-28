import { describe, expect, it } from 'vitest';
import { simulate } from '@/engine/simulate';
import { presetConfig, swap } from './helpers';

describe('MoE capacity factor', () => {
  it('padding raises hardware FLOPs and step time but leaves model FLOPs (MFU numerator) unchanged', () => {
    const base = presetConfig('deepseek-v3');
    const dropless = simulate(swap(base, 'ffn', 'moe', { capacityFactor: 1 }));
    const padded = simulate(swap(base, 'ffn', 'moe', { capacityFactor: 1.5 }));
    expect(padded.flops.modelFlopsPerStep).toBeCloseTo(dropless.flops.modelFlopsPerStep, -6);
    expect(padded.flops.hardwareFlopsPerStep).toBeGreaterThan(dropless.flops.hardwareFlopsPerStep);
    expect(padded.timing.stepTimeS).toBeGreaterThan(dropless.timing.stepTimeS);
    expect(padded.throughput.mfu).toBeLessThan(dropless.throughput.mfu);
  });
});

describe('activation recomputation', () => {
  it('fused (Flash) attention recomputes S = QKᵀ in backward, yet selective recompute still saves activation memory', () => {
    const flash = swap(presetConfig('llama3-70b'), 'kernel', 'flash-attention');
    const none = simulate(swap(flash, 'recompute', 'recompute-none'));
    const sel = simulate(swap(flash, 'recompute', 'recompute-selective'));
    // (a) FA2/3/4 backward re-runs QKᵀ on-chip: +0.5 × attention forward per layer, even with no checkpointing.
    const c = none.context;
    const attnPL = none.contributions.attention.attnFlopsPerTokenPerLayer ?? 0;
    const fusedRecompute = 0.5 * c.model.nLayers * attnPL * c.derived.tokensPerStep;
    expect(fusedRecompute).toBeGreaterThan(0);
    expect((none.flops.hardwareFlopsPerStep - none.flops.modelFlopsPerStep) / fusedRecompute).toBeCloseTo(1, 9);
    expect(none.throughput.hfu).toBeGreaterThan(none.throughput.mfu);
    // (b) Selective drops norm outputs + SwiGLU nonlinearities (not just the eager attention core), so it still
    //     stores far fewer activations than none with FlashAttention, for a few % of extra hardware FLOPs.
    expect(sel.memory.activations).toBeLessThan(0.75 * none.memory.activations);
    expect(sel.flops.hardwareFlopsPerStep).toBeGreaterThanOrEqual(none.flops.hardwareFlopsPerStep);
    expect(sel.flops.hardwareFlopsPerStep / none.flops.hardwareFlopsPerStep).toBeLessThan(1.05);
    expect(sel.flops.modelFlopsPerStep).toBe(none.flops.modelFlopsPerStep);
  });

  it('selective recompute with an eager kernel re-runs the attention core only', () => {
    let cfg = presetConfig('llama3-70b');
    cfg = swap(cfg, 'kernel', 'eager-attention');
    cfg = swap(cfg, 'recompute', 'recompute-selective');
    const r = simulate(cfg);
    const c = r.context;
    const attn = c.model.nLayers * (r.contributions.attention.attnFlopsPerTokenPerLayer ?? 0) * c.derived.tokensPerStep;
    expect(r.flops.hardwareFlopsPerStep - r.flops.modelFlopsPerStep).toBeCloseTo(attn, -6);
  });

  it('full recompute at 0 % is identical to no recompute', () => {
    const base = presetConfig('llama3-70b');
    const none = simulate(swap(base, 'recompute', 'recompute-none'));
    const zero = simulate(swap(base, 'recompute', 'recompute-full', { checkpointedPct: 0 }));
    expect(zero.timing.stepTimeS).toBeCloseTo(none.timing.stepTimeS, 12);
    expect(zero.flops.hardwareFlopsPerStep).toBe(none.flops.hardwareFlopsPerStep);
    expect(zero.memory.activations).toBeCloseTo(none.memory.activations, 0);
    expect(zero.memory.total).toBeCloseTo(none.memory.total, 0);
  });
});

describe('sliding-window attention', () => {
  it('KV cache per sequence is min(seqLen, W) tokens of the full per-token size', () => {
    const base = presetConfig('llama3-70b'); // seqLen 8192
    const swa = simulate(swap(base, 'attention', 'swa', { window: 1024 }));
    const gqa = simulate(swap(base, 'attention', 'gqa'));
    expect(swa.kvCache.bytesPerToken).toBe(gqa.kvCache.bytesPerToken);
    expect(swa.kvCache.bytesPerSequence).toBe(1024 * swa.kvCache.bytesPerToken);
    const wide = simulate(swap(base, 'attention', 'swa', { window: 32768 }));
    expect(wide.kvCache.bytesPerSequence).toBe(8192 * wide.kvCache.bytesPerToken);
  });
});

describe('TPU interconnect', () => {
  const tpu = (chips: number) => {
    let cfg = presetConfig('minimal-1b');
    cfg.training = { ...cfg.training, globalBatchSeqs: 32768, microBatchSeqs: 1 };
    cfg = swap(cfg, 'hardware', 'tpu-v5p', { gpuCount: chips });
    cfg = swap(cfg, 'fabric', 'tpu-ici');
    return simulate(cfg);
  };

  it('in-pod data parallelism rides ICI; crossing the pod falls back to DCN', () => {
    const inPod = tpu(4096);
    const multiSlice = tpu(16384);
    expect(inPod.comm.dp.link).toBe('scale-up');
    expect(multiSlice.comm.dp.link).toBe('scale-out');
    const perByte = (r: ReturnType<typeof tpu>) => r.comm.dp.timeS / r.comm.dp.bytesPerStep;
    // ICI ≥ 200 GB/s per axis vs DCN 12.5 GB/s per chip (v6e / v7 100 Gbps egress).
    expect(perByte(multiSlice) / perByte(inPod)).toBeGreaterThan(4);
  });
});

describe('pipeline schedules', () => {
  it('DualPipe has a smaller bubble than 1F1B for the same layout', () => {
    const base = presetConfig('deepseek-v3');
    const dual = simulate(base);
    const oneF1B = simulate(swap(base, 'parallelism', base.slots.parallelism.moduleId, { schedule: '1f1b' }));
    expect(dual.timing.bubbleS).toBeLessThan(oneF1B.timing.bubbleS);
    // DualPipe keeps two parameter copies.
    expect(dual.memory.weights).toBeCloseTo(2 * oneF1B.memory.weights, 0);
  });
});
