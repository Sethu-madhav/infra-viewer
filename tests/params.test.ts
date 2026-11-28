import { describe, expect, it } from 'vitest';
import { run } from './helpers';

/** Published totals: Llama-3 70B 70.6B, Llama-3.1 405B 405.9B, DeepSeek-V3 671B / 37B, GPT-3 175B, Llama-3.2-1B 1.24B. */
describe('parameter counts match published models', () => {
  const cases: [string, number, number][] = [
    ['llama3-70b', 70.6e9, 0.02],
    ['llama3-405b', 405e9, 0.02],
    ['deepseek-v3', 671e9, 0.03],
    ['gpt3-175b', 175e9, 0.02],
    ['minimal-1b', 1.24e9, 0.05],
  ];
  for (const [id, expected, tol] of cases)
    it(`${id} ≈ ${(expected / 1e9).toFixed(1)}B (±${tol * 100}%)`, () => {
      const total = run(id).params.total;
      expect(Math.abs(total / expected - 1)).toBeLessThanOrEqual(tol);
    });

  it('DeepSeek-V3 active ≈ 36.6B (within ±2% of the published 36.7B; untied input lookup excluded)', () => {
    const active = run('deepseek-v3').params.active;
    expect(Math.abs(active / 36.7e9 - 1)).toBeLessThanOrEqual(0.02);
    expect(active / 1e9).toBeCloseTo(36.6, 1);
  });

  /*
   * Active params count the LM head (a V·d matmul per token) but not the input embedding, which is a
   * one-row table lookup. Tied models share one V·d matrix (it *is* the head) → active = total; untied
   * dense models carry a second V·d table that is never multiplied → active = total − V·d.
   */
  it('tied-embedding dense models have active = total', () => {
    for (const id of ['gpt3-175b', 'minimal-1b']) {
      const r = run(id);
      expect(r.context.config.slots.embedding.params.tied, id).toBe(true);
      expect(r.params.active, id).toBe(r.params.total);
    }
  });

  it('untied-embedding dense models have active = total − vocab·d_model (input lookup is inactive)', () => {
    for (const id of ['llama3-70b', 'llama3-405b']) {
      const r = run(id);
      const emb = r.context.config.slots.embedding.params;
      expect(emb.tied, id).toBe(false);
      expect(r.params.active, id).toBe(r.params.total - (emb.vocabSize as number) * r.context.model.dModel);
    }
  });
});
