/**
 * Opt-in calibration report: `REPORT=1 pnpm test tests/report.test.ts` prints the headline
 * numbers of every preset (skipped in normal runs).
 */
import { it } from 'vitest';
import { PRESETS } from '@/data/presets';
import { simulate } from '@/engine/simulate';

const f = (x: number, d = 2): string =>
  Math.abs(x) >= 1e12 ? `${(x / 1e12).toFixed(d)}T` : Math.abs(x) >= 1e9 ? `${(x / 1e9).toFixed(d)}G` : Math.abs(x) >= 1e6 ? `${(x / 1e6).toFixed(d)}M` : x.toFixed(d);

it.runIf(!!process.env.REPORT)('preset calibration report', () => {
  const lines: string[] = [];
  for (const p of PRESETS) {
    const t0 = performance.now();
    const r = simulate(p.config);
    const dt = performance.now() - t0;
    const m = r.memory;
    const c = r.comm;
    lines.push(
      `\n== ${p.name} (${dt.toFixed(2)} ms) params ${f(r.params.total)} active ${f(r.params.active)}`,
      ` step ${r.timing.stepTimeS.toFixed(2)}s compute ${r.timing.computeS.toFixed(2)} mem ${r.timing.memoryStallS.toFixed(2)} comm ${r.timing.commExposedS.toFixed(2)} bubble ${r.timing.bubbleS.toFixed(2)} opt ${r.timing.optimizerS.toFixed(3)}`,
      ` tok/s ${f(r.throughput.tokensPerSec)} /gpu ${r.throughput.tokensPerSecPerGpu.toFixed(0)} MFU ${(r.throughput.mfu * 100).toFixed(1)}% HFU ${(r.throughput.hfu * 100).toFixed(1)}% TF ${r.throughput.achievedTflopsPerGpu.toFixed(0)}`,
      ` days ${r.run.trainingDays.toFixed(1)} gpuh ${f(r.run.gpuHours)} cost $${f(r.run.costUsd)} MW ${r.run.powerMW.toFixed(2)} MWh ${f(r.run.energyMWh)}`,
      ` mem ${f(m.total)} w ${f(m.weights)} g ${f(m.gradients)} o ${f(m.optimizer)} mw ${f(m.masterWeights)} act ${f(m.activations)} ovh ${f(m.overhead)} oom ${m.oom}`,
      ` flops ${f(r.flops.modelFlopsPerStep)} 6ND ${f(r.flops.sixNDPerStep)} attn ${r.flops.attentionFraction.toFixed(3)} kv/tok ${f(r.kvCache.bytesPerToken)} red ${r.kvCache.reductionVsMha.toFixed(3)}`,
      ` comm tp ${c.tp.timeS.toFixed(2)}/${c.tp.exposedS.toFixed(2)} pp ${c.pp.timeS.toFixed(2)}/${c.pp.exposedS.toFixed(2)} dp ${c.dp.timeS.toFixed(2)}/${c.dp.exposedS.toFixed(2)} ep ${c.ep.timeS.toFixed(2)}/${c.ep.exposedS.toFixed(2)} cp ${c.cp.timeS.toFixed(2)} dominant ${r.bottleneck.dominant}`,
      ...r.issues.map((i) => `  [${i.severity}] ${i.slot ?? ''}: ${i.message}`),
    );
  }
  console.log(lines.join('\n'));
});
