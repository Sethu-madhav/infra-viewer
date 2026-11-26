import { defineModule } from '@/core/defineModule';
import { PARALLEL_SCHEMA, parallelInspect, parallelIssues, parallelMetrics } from '../_shared/parallelism';
import { createVisual } from './zero1.visual';

/** ZeRO stage 1 on a Megatron 4-D mesh (tp → cp → dp → pp). Interleaved 1F1B: Narayanan et al. arXiv:2104.04473. */
export default defineModule({
  meta: {
    id: 'zero1',
    name: 'ZeRO-1 (sharded optimizer) + 3D',
    shortName: 'ZeRO-1',
    slot: 'parallelism',
    category: 'Parallelism Strategy',
    tags: ['zero', 'distributed-optimizer', 'default'],
    description: 'Shards optimizer states and FP32 master weights across data-parallel ranks (Megatron distributed optimizer); same comm volume as DDP.',
    paperCitation: { label: 'Rajbhandari et al. 2019 — ZeRO (arXiv:1910.02054)', url: 'https://arxiv.org/abs/1910.02054' },
    color: '#38bdf8',
    order: 1,
  },
  schema: PARALLEL_SCHEMA,
  computeMetrics: parallelMetrics(1),
  compatibility: (ctx, p) => parallelIssues(ctx, p, 1),
  inspect: parallelInspect(1),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
