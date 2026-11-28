import type { InspectInfo, Issue, MetricContribution, ParamSchema, PipelineSchedule, SimContext, SimulationResult } from '@/core/types';
import { fmtBytes, fmtPct, fmtTime } from '@/engine/format';
import { parallelismKey } from '@/visuals/visualKeys';

/** Shared schema: identical keys across ddp / zero1 / zero2 / zero3 so hot-swaps carry the mesh over. */
export const PARALLEL_SCHEMA = {
  tp: { type: 'int', label: 'Tensor parallel (TP)', description: 'Megatron row/column sharding + sequence parallel', default: 1, min: 1, max: 64, scale: 'pow2' },
  pp: { type: 'int', label: 'Pipeline parallel (PP)', description: 'Layer stages, 1F1B schedule', default: 1, min: 1, max: 128, scale: 'pow2' },
  cp: { type: 'int', label: 'Context parallel (CP)', description: 'Sequence sharded across ranks, ring attention', default: 1, min: 1, max: 64, scale: 'pow2' },
  ep: { type: 'int', label: 'Expert parallel (EP)', description: 'MoE experts sharded across the data-parallel ranks', default: 1, min: 1, max: 256, scale: 'pow2' },
  virtualStages: { type: 'int', label: 'Virtual stages (interleave)', description: 'Model chunks per PP rank; shrinks the bubble', default: 1, min: 1, max: 16, advanced: true },
  schedule: {
    type: 'enum',
    label: 'Pipeline schedule',
    description: '1F1B switches to interleaved automatically when virtual stages > 1',
    default: '1f1b',
    options: [
      { value: '1f1b', label: '1F1B (interleaved when v > 1)' },
      { value: 'interleaved', label: 'Interleaved 1F1B (Megatron)' },
      { value: 'dualpipe', label: 'DualPipe (DeepSeek-V3)' },
    ],
    advanced: true,
  },
} as const satisfies ParamSchema;

export interface ParallelParams {
  tp: number;
  pp: number;
  cp: number;
  ep: number;
  virtualStages: number;
  schedule: string;
}

/** Effective schedule: DualPipe as chosen; otherwise interleaved iff PP > 1 and v > 1. */
export function effectiveSchedule(p: Pick<ParallelParams, 'pp' | 'virtualStages' | 'schedule'>): PipelineSchedule {
  if (p.pp <= 1) return '1f1b';
  if (p.schedule === 'dualpipe') return 'dualpipe';
  return p.virtualStages > 1 ? 'interleaved' : '1f1b';
}

/** dp = gpuCount / (tp·pp·cp), floored (non-divisible meshes are reported as errors). */
export function parallelMetrics(zeroStage: 0 | 1 | 2 | 3) {
  return (ctx: SimContext, p: ParallelParams): MetricContribution => {
    const mp = p.tp * p.pp * p.cp;
    const schedule = effectiveSchedule(p);
    return {
      parallel: {
        tp: p.tp,
        pp: p.pp,
        cp: p.cp,
        ep: p.ep,
        dp: Math.max(1, Math.floor(ctx.cluster.gpuCount / mp)),
        zeroStage,
        virtualStages: p.pp > 1 && schedule !== 'dualpipe' ? p.virtualStages : 1,
        schedule,
      },
    };
  };
}

export function parallelIssues(ctx: SimContext, p: ParallelParams, zeroStage: number): Issue[] {
  const out: Issue[] = [];
  const n = ctx.cluster.gpuCount;
  const { nLayers, nHeads } = ctx.model;
  const { seqLen, globalBatchSeqs, microBatchSeqs } = ctx.training;
  const mp = p.tp * p.pp * p.cp;
  const dp = ctx.parallel.dp;
  const dom = ctx.cluster.accelerator.scaleUpDomain;
  if (mp > n) out.push({ severity: 'error', message: `TP·PP·CP = ${mp} exceeds ${n} devices` });
  else if (n % mp !== 0) out.push({ severity: 'error', message: `${n} devices not divisible by TP·PP·CP = ${mp} (dp must be an integer)` });
  if (p.tp > dom) out.push({ severity: 'warning', message: `TP=${p.tp} spans beyond the ${dom}-device scale-up domain: TP all-reduces run over the scale-out fabric` });
  if (p.tp * p.cp > dom && p.cp > 1) out.push({ severity: 'info', message: `TP·CP = ${p.tp * p.cp} > scale-up domain: ring-attention KV exchange crosses nodes` });
  if (nHeads % p.tp !== 0) out.push({ severity: 'error', message: `nHeads ${nHeads} not divisible by TP=${p.tp}` });
  if (p.pp > nLayers) out.push({ severity: 'error', message: `PP=${p.pp} exceeds nLayers=${nLayers}` });
  else if (nLayers % (p.pp * Math.max(1, p.virtualStages)) !== 0)
    out.push({ severity: 'warning', message: `nLayers ${nLayers} not divisible by PP·v = ${p.pp * p.virtualStages}: stages are unbalanced` });
  if (p.virtualStages > 1 && p.pp === 1) out.push({ severity: 'info', message: 'Virtual stages only apply when PP > 1' });
  if (p.schedule === 'interleaved' && p.pp > 1 && p.virtualStages <= 1)
    out.push({ severity: 'info', message: 'Interleaved schedule needs virtual stages > 1: running plain 1F1B' });
  if (p.schedule === 'dualpipe') {
    if (p.pp > 1 && p.pp % 2 !== 0) out.push({ severity: 'warning', message: `DualPipe needs an even PP (got ${p.pp})` });
    if (p.pp > 1 && p.virtualStages > 1) out.push({ severity: 'info', message: 'DualPipe ignores virtual stages (its two chunks per rank run in opposite directions)' });
    if (p.pp > 1) out.push({ severity: 'info', message: 'DualPipe keeps two copies of each stage’s parameters (weights + grads + optimizer + master ×2 per rank)' });
  }
  if (globalBatchSeqs % (dp * microBatchSeqs) !== 0)
    out.push({ severity: 'warning', message: `Global batch ${globalBatchSeqs} not divisible by dp·micro-batch = ${dp * microBatchSeqs}` });
  const m = globalBatchSeqs / (dp * microBatchSeqs);
  if (m < 1) out.push({ severity: 'error', message: `Global batch too small: ${globalBatchSeqs} seqs < dp·micro-batch = ${dp * microBatchSeqs}` });
  else if (p.pp > 1 && m < p.pp) out.push({ severity: 'warning', message: `Only ${m.toFixed(1)} micro-batches for PP=${p.pp}: pipeline bubble dominates` });
  if (p.cp > 1 && seqLen % (2 * p.cp) !== 0) out.push({ severity: 'warning', message: `seqLen ${seqLen} not divisible by 2·CP (load-balanced causal sharding)` });
  if (p.ep > 1) {
    if (p.ep > dp * p.cp) out.push({ severity: 'warning', message: `EP=${p.ep} exceeds dp·cp = ${dp * p.cp}: expert groups cannot be formed` });
    else if ((dp * p.cp) % p.ep !== 0) out.push({ severity: 'warning', message: `dp·cp = ${dp * p.cp} not divisible by EP=${p.ep}` });
  }
  if (zeroStage === 3 && p.pp > 1) out.push({ severity: 'warning', message: 'ZeRO-3 with pipeline parallelism re-gathers weights every micro-batch (unsupported in DeepSpeed)' });
  return out;
}

const MEMORY_EQ: Record<number, string> = {
  0: 'M/GPU = (2 + 2 + 12)·Ψ   (weights + grads + Adam states & FP32 master, replicated)',
  1: 'M/GPU = 2Ψ + 2Ψ + 12Ψ / N_d   (optimizer states sharded)',
  2: 'M/GPU = 2Ψ + (2 + 12)Ψ / N_d   (grads + optimizer sharded)',
  3: 'M/GPU = (2 + 2 + 12)Ψ / N_d   (everything sharded, params all-gathered per layer)',
};
const COMM_EQ: Record<number, string> = {
  0: 'DP comm = all-reduce(grads) = 2(N_d−1)/N_d · 2Ψ bytes',
  1: 'DP comm = reduce-scatter(grads) + all-gather(params) = 2(N_d−1)/N_d · 2Ψ',
  2: 'DP comm = m × reduce-scatter(grads) + all-gather(params)',
  3: 'DP comm = m × [2 × all-gather(params) + reduce-scatter(grads)] ≈ 3Ψ per micro-batch',
};

export function parallelInspect(zeroStage: 0 | 1 | 2 | 3) {
  return (p: ParallelParams, ctx: SimContext, r: SimulationResult): InspectInfo => ({
    tensorIO: [
      { label: 'Linear (column ∥)', shape: `[B, L/${p.cp}, d] × [d, d_out/${p.tp}] → [B, L/${p.cp}, d_out/${p.tp}]` },
      { label: 'Stage', shape: `${ctx.model.nLayers} layers → ${p.pp} stages × ${ctx.parallel.virtualStages} chunks (${(ctx.parallel.schedule ?? '1f1b').toUpperCase()})` },
      { label: 'Mesh', shape: `dp ${ctx.parallel.dp} × tp ${p.tp} × pp ${p.pp} × cp ${p.cp} (ep ${p.ep})` },
    ],
    equations: [
      MEMORY_EQ[zeroStage]!,
      COMM_EQ[zeroStage]!,
      ctx.parallel.schedule === 'dualpipe'
        ? 'bubble = (p/2 − 1)(F&B + B − 3W)   (DualPipe, DeepSeek-V3 Table 2; W split fills most of the naive (p/2 − 1)/m; 2× params per rank)'
        : 'bubble = (p − 1) / (v · m)   of ideal step time (1F1B, interleaved)',
      'TP: 4 × all-reduce([b·s/cp, d]) per layer (2 fwd + 2 bwd)',
    ],
    notes: [
      'Rank order tp → cp → dp → pp (Megatron-Core); a group runs on NVLink only if its span fits the scale-up domain.',
      'Activations follow Korthikanti et al.: sequence-parallel TP shards all terms by t; the first PP stage stores min(m, p) micro-batches.',
    ],
    stats: [
      { label: 'Data parallel (dp)', value: String(ctx.parallel.dp) },
      { label: 'Micro-batches / step', value: ctx.derived.microBatchesPerStep.toFixed(1) },
      { label: 'Pipeline bubble', value: `${fmtTime(r.timing.bubbleS)} (${fmtPct(r.timing.bubbleS / r.timing.stepTimeS)})` },
      { label: 'Exposed comm', value: fmtTime(r.comm.totalExposedS) },
      { label: 'DP bytes / GPU / step', value: fmtBytes(r.comm.dp.bytesPerStep) },
      { label: 'Optimizer + master / GPU', value: fmtBytes(r.memory.optimizer + r.memory.masterWeights) },
    ],
    visualKey: parallelismKey(zeroStage, ctx, r),
  });
}
