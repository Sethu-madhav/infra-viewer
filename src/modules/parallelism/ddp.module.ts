import { defineModule } from '@/core/defineModule';
import { PARALLEL_SCHEMA, parallelInspect, parallelIssues, parallelMetrics } from '../_shared/parallelism';
import { createVisual } from './ddp.visual';

/** ZeRO stage 0 on a Megatron 4-D mesh (tp → cp → dp → pp). Interleaved 1F1B: Narayanan et al. arXiv:2104.04473. */
export default defineModule({
  meta: {
    id: 'ddp',
    name: 'Data Parallel (DDP) + TP/PP/CP/EP',
    shortName: 'DDP',
    slot: 'parallelism',
    category: 'Parallelism Strategy',
    tags: ['replicated', 'all-reduce', 'megatron'],
    description: 'Replicates weights, gradients and optimizer states on every data-parallel rank and all-reduces gradients; composes with Megatron TP/PP/CP and expert parallelism.',
    paperCitation: { label: 'Shoeybi et al. 2019 — Megatron-LM (arXiv:1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
    color: '#0ea5e9',
    order: 0,
  },
  schema: PARALLEL_SCHEMA,
  computeMetrics: parallelMetrics(0),
  compatibility: (ctx, p) => parallelIssues(ctx, p, 0),
  inspect: parallelInspect(0),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
