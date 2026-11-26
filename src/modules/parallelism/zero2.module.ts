import { defineModule } from '@/core/defineModule';
import { PARALLEL_SCHEMA, parallelInspect, parallelIssues, parallelMetrics } from '../_shared/parallelism';
import { createVisual } from './zero2.visual';

/** ZeRO stage 2 on a Megatron 4-D mesh (tp → cp → dp → pp). Interleaved 1F1B: Narayanan et al. arXiv:2104.04473. */
export default defineModule({
  meta: {
    id: 'zero2',
    name: 'ZeRO-2 (+ sharded gradients) + 3D',
    shortName: 'ZeRO-2',
    slot: 'parallelism',
    category: 'Parallelism Strategy',
    tags: ['zero', 'reduce-scatter'],
    description: 'Additionally shards gradients: each rank keeps only the reduce-scattered slice it updates.',
    paperCitation: { label: 'Rajbhandari et al. 2019 — ZeRO (arXiv:1910.02054)', url: 'https://arxiv.org/abs/1910.02054' },
    color: '#6366f1',
    order: 2,
  },
  schema: PARALLEL_SCHEMA,
  computeMetrics: parallelMetrics(2),
  compatibility: (ctx, p) => parallelIssues(ctx, p, 2),
  inspect: parallelInspect(2),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
