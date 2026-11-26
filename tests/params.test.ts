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

  it('DeepSeek-V3 active ≈ 37B (±6%)', () => {
    const active = run('deepseek-v3').params.active;
    expect(Math.abs(active / 37e9 - 1)).toBeLessThanOrEqual(0.06);
  });

  it('dense models have active = total', () => {
    const r = run('llama3-70b');
    expect(r.params.active).toBe(r.params.total);
  });
});
