import { describe, expect, it } from 'vitest';
import { simulate } from '@/engine/simulate';
import { presetConfig, run, swap } from './helpers';

describe('KV-cache ratios vs MHA', () => {
  it('GQA with 8 of 64 KV heads stores 1/8 of MHA', () => {
    const r = run('llama3-70b');
    expect(r.kvCache.bytesPerToken / r.kvCache.mhaBytesPerToken).toBeCloseTo(1 / 8, 10);
  });

  it('MQA stores 1/nHeads of MHA', () => {
    const cfg = swap(presetConfig('llama3-70b'), 'attention', 'mqa');
    const r = simulate(cfg);
    expect(r.kvCache.bytesPerToken / r.kvCache.mhaBytesPerToken).toBeCloseTo(1 / cfg.model.nHeads, 10);
  });

  it('MHA has zero reduction', () => {
    expect(run('gpt3-175b').kvCache.reductionVsMha).toBeCloseTo(0, 10);
  });

  it('MLA (DeepSeek-V3) reduces KV cache by > 97%', () => {
    expect(run('deepseek-v3').kvCache.reductionVsMha).toBeGreaterThan(0.97);
  });

  it('KV cache per sequence = per-token × seqLen', () => {
    const r = run('llama3-70b');
    expect(r.kvCache.bytesPerSequence).toBeCloseTo(r.kvCache.bytesPerToken * 8192, 0);
  });
});
