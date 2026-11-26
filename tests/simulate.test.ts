import { describe, expect, it } from 'vitest';
import type { ArchConfig } from '@/core/types';
import { registry } from '@/core/registry';
import { SLOT_IDS } from '@/core/slots';
import { PRESETS, DEFAULT_PRESET_ID } from '@/data/presets';
import { simulate } from '@/engine/simulate';
import { simulateCached } from '@/engine/cache';
import { nonFinitePaths, presetConfig, run, swap } from './helpers';

const ALL_IDS = [
  'embedding',
  'rope', 'yarn', 'alibi', 'nope', 'learned-absolute',
  'rmsnorm', 'layernorm',
  'mha', 'gqa', 'mqa', 'mla', 'swa',
  'flash-attention', 'eager-attention',
  'swiglu', 'geglu', 'relu-mlp', 'moe',
  'fp32', 'bf16', 'fp8', 'nvfp4',
  'adamw', 'adam8bit', 'muon', 'adafactor',
  'recompute-none', 'recompute-selective', 'recompute-full',
  'ddp', 'zero1', 'zero2', 'zero3',
  'h100', 'h200', 'b200', 'b300', 'gb300-nvl72', 'mi300x', 'tpu-v5p', 'tpu-v6e',
  'ib-ndr', 'ib-xdr', 'roce-400', 'tpu-ici',
];

describe('registry', () => {
  it('finds every contract module id in its slot', () => {
    for (const id of ALL_IDS) expect(registry.get(id), id).toBeDefined();
    // ≥, not ==: new modules dropped into src/modules/** must not require editing this test.
    expect(registry.all().length).toBeGreaterThanOrEqual(ALL_IDS.length);
  });

  it('every module has a citation and a distinct colour within its slot', () => {
    for (const slot of SLOT_IDS) {
      const mods = registry.forSlot(slot);
      expect(new Set(mods.map((m) => m.meta.color)).size, slot).toBe(mods.length);
      for (const m of mods) expect(m.meta.paperCitation?.url, m.meta.id).toMatch(/^https:\/\//);
    }
  });
});

describe('presets', () => {
  it('default preset exists and every preset fills all 12 slots with registered modules', () => {
    expect(PRESETS.some((p) => p.id === DEFAULT_PRESET_ID)).toBe(true);
    for (const p of PRESETS)
      for (const slot of SLOT_IDS) {
        const sel = p.config.slots[slot];
        expect(registry.get(sel.moduleId)?.meta.slot, `${p.id}/${slot}`).toBe(slot);
      }
  });

  it('every preset simulates without errors and fits in memory', () => {
    for (const p of PRESETS) {
      const r = simulate(p.config);
      expect(r.issues.filter((i) => i.severity === 'error'), p.id).toEqual([]);
      expect(r.memory.oom, p.id).toBe(false);
    }
  });
});

describe('calibration against published runs', () => {
  it('Llama-3.1 405B on 16k H100 lands in a realistic MFU band (Meta reports 38–43%)', () => {
    const mfu = run('llama3-405b').throughput.mfu;
    expect(mfu).toBeGreaterThan(0.25);
    expect(mfu).toBeLessThan(0.6);
  });

  it('DeepSeek-V3 GPU-hours within 0.4–2.5× of the reported 2.664M', () => {
    const ratio = run('deepseek-v3').run.gpuHours / 2.664e6;
    expect(ratio).toBeGreaterThan(0.4);
    expect(ratio).toBeLessThan(2.5);
  });

  it('model FLOPs ≈ 6·N·D plus the causal attention term (Kaplan / Chinchilla accounting)', () => {
    for (const id of ['llama3-70b', 'llama3-405b', 'gpt3-175b', 'deepseek-v3']) {
      const r = run(id);
      const c = r.context;
      const T = c.derived.tokensPerStep;
      const attn = 3 * c.model.nLayers * (r.contributions.attention.attnFlopsPerTokenPerLayer ?? 0) * T;
      // 6ND counts the input-embedding table, which does no matmul → allow a few %.
      expect(Math.abs(r.flops.modelFlopsPerStep / (r.flops.sixNDPerStep + attn) - 1), id).toBeLessThan(0.03);
    }
  });

  it('recomputation raises HFU above MFU', () => {
    const r = run('llama3-405b');
    expect(r.flops.hardwareFlopsPerStep).toBeGreaterThan(r.flops.modelFlopsPerStep);
    expect(r.throughput.hfu).toBeGreaterThan(r.throughput.mfu);
  });
});

describe('memory', () => {
  it('405B with plain DDP on 8× H100 is out of memory', () => {
    let cfg = presetConfig('llama3-405b');
    cfg = swap(cfg, 'hardware', 'h100', { gpuCount: 8 });
    cfg = swap(cfg, 'parallelism', 'ddp', { tp: 1, pp: 1, cp: 1, ep: 1, virtualStages: 1 });
    const r = simulate(cfg);
    expect(r.memory.oom).toBe(true);
    expect(r.bottleneck.dominant).toBe('oom');
    expect(r.issues.some((i) => i.severity === 'error' && /memory/i.test(i.message))).toBe(true);
  });

  it('1B with DDP on 8× H100 fits', () => {
    const r = run('minimal-1b');
    expect(r.memory.oom).toBe(false);
    expect(r.memory.total).toBeLessThan(r.memory.capacity);
  });

  it('ZeRO stages monotonically shrink per-GPU model-state memory', () => {
    const base = presetConfig('llama3-70b');
    const states = ['ddp', 'zero1', 'zero2', 'zero3'].map((id) => {
      const m = simulate(swap(base, 'parallelism', id)).memory;
      return m.weights + m.gradients + m.optimizer + m.masterWeights;
    });
    for (let i = 1; i < states.length; i++) expect(states[i]!).toBeLessThan(states[i - 1]!);
  });

  it('full recomputation stores fewer activations than none', () => {
    const base = presetConfig('llama3-70b');
    const none = simulate(swap(base, 'recompute', 'recompute-none')).memory.activations;
    const full = simulate(swap(base, 'recompute', 'recompute-full')).memory.activations;
    expect(full).toBeLessThan(none / 4);
  });
});

describe('timing', () => {
  it('phases sum exactly to step time for every preset', () => {
    for (const p of PRESETS) {
      const t = simulate(p.config).timing;
      const sum = t.phases.forward + t.phases.loss + t.phases.backward + t.phases.sync;
      expect(sum / t.stepTimeS, p.id).toBeCloseTo(1, 9);
    }
  });

  it('bottleneck covers all 12 slots', () => {
    const r = run('llama3-70b');
    expect(Object.keys(r.bottleneck.bySlot).sort()).toEqual([...SLOT_IDS].sort());
  });

  it('simulate() runs in under 1 ms on average', () => {
    const cfg = presetConfig('deepseek-v3');
    for (let i = 0; i < 50; i++) simulate(cfg);
    const n = 300;
    const t0 = performance.now();
    for (let i = 0; i < n; i++) simulate(cfg);
    expect((performance.now() - t0) / n).toBeLessThan(1);
  });

  it('simulateCached returns the memoised result for identical configs', () => {
    const cfg = presetConfig('llama3-70b');
    expect(simulateCached(cfg)).toBe(simulateCached(presetConfig('llama3-70b')));
  });
});

describe('robustness', () => {
  it('hot-swapping every module into every slot of every preset stays finite and never throws', () => {
    let count = 0;
    for (const p of PRESETS)
      for (const slot of SLOT_IDS)
        for (const m of registry.forSlot(slot)) {
          const cfg = swap(p.config, slot, m.meta.id);
          const r = simulate(cfg);
          expect(nonFinitePaths(r), `${p.id} ${slot}=${m.meta.id}`).toEqual([]);
          expect(r.timing.stepTimeS, `${p.id} ${slot}=${m.meta.id}`).toBeGreaterThan(0);
          count++;
        }
    expect(count).toBe(PRESETS.length * registry.all().length);
  });

  it('inspect() works for every module in every preset', () => {
    for (const p of PRESETS) {
      const r = simulate(p.config);
      for (const slot of SLOT_IDS) {
        const sel = p.config.slots[slot];
        const mod = registry.require(sel.moduleId);
        const info = mod.inspect?.(r.context.config.slots[slot].params, r.context, r);
        expect(info?.equations.length ?? 1, `${p.id}/${sel.moduleId}`).toBeGreaterThan(0);
      }
    }
  });

  it('garbage configs produce error issues instead of throwing', () => {
    const cfg = presetConfig('llama3-70b');
    const bad = {
      ...cfg,
      model: { nLayers: Number.NaN, dModel: -5, nHeads: 0, headDim: Infinity },
      training: { seqLen: 0, globalBatchSeqs: Number.NaN, microBatchSeqs: -1, totalTokens: -1 },
      slots: { ...cfg.slots, attention: { moduleId: 'does-not-exist', params: {} }, ffn: { moduleId: 'h100', params: { gpuCount: 'x' } } },
    } as unknown as ArchConfig;
    const r = simulate(bad);
    expect(r.ok).toBe(false);
    expect(r.issues.some((i) => i.severity === 'error')).toBe(true);
    expect(nonFinitePaths(r)).toEqual([]);
  });

  it('NVFP4 on Hopper is flagged as an error; FP8 on TPU v5p falls back with an issue', () => {
    const nv = simulate(swap(presetConfig('llama3-70b'), 'precision', 'nvfp4'));
    expect(nv.issues.some((i) => i.slot === 'precision' && i.severity === 'error')).toBe(true);
    const tpu = swap(swap(presetConfig('minimal-1b'), 'hardware', 'tpu-v5p'), 'precision', 'fp8');
    expect(simulate(tpu).issues.some((i) => i.slot === 'precision')).toBe(true);
  });

  it('TP beyond the scale-up domain and indivisible meshes are reported', () => {
    const cfg = swap(presetConfig('llama3-70b'), 'parallelism', 'zero1', { tp: 16 });
    expect(simulate(cfg).issues.some((i) => i.slot === 'parallelism' && /scale-up/.test(i.message))).toBe(true);
    const odd = swap(presetConfig('llama3-70b'), 'hardware', 'h100', { gpuCount: 1000 });
    expect(simulate(odd).issues.some((i) => i.severity === 'error' && /divisible/.test(i.message))).toBe(true);
  });

  it('MLA with ALiBi is flagged; learned-absolute beyond maxPositions is an error', () => {
    const mla = swap(presetConfig('deepseek-v3'), 'posenc', 'alibi');
    expect(simulate(mla).issues.some((i) => i.slot === 'attention')).toBe(true);
    const cfg = presetConfig('gpt3-175b');
    cfg.training.seqLen = 8192;
    expect(simulate(cfg).issues.some((i) => i.slot === 'posenc' && i.severity === 'error')).toBe(true);
  });
});
