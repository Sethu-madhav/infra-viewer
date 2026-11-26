import { defineModule } from '@/core/defineModule';
import { PARALLEL_SCHEMA, parallelInspect, parallelIssues, parallelMetrics } from '../_shared/parallelism';
import { createVisual } from './zero3.visual';

/** ZeRO stage 3 on a Megatron 4-D mesh (tp → cp → dp → pp). Interleaved 1F1B: Narayanan et al. arXiv:2104.04473. */
export default defineModule({
  meta: {
    id: 'zero3',
    name: 'ZeRO-3 / FSDP + 3D',
    shortName: 'ZeRO-3',
    slot: 'parallelism',
    category: 'Parallelism Strategy',
    tags: ['zero', 'fsdp', 'param-sharding'],
    description: 'Shards parameters too: weights are all-gathered layer by layer for forward and backward, then freed (FSDP).',
    paperCitation: { label: 'Rajbhandari et al. 2019 — ZeRO (arXiv:1910.02054); Zhao et al. 2023 — PyTorch FSDP (arXiv:2304.11277)', url: 'https://arxiv.org/abs/1910.02054' },
    color: '#9fb4e0',
    order: 3,
  },
  schema: PARALLEL_SCHEMA,
  computeMetrics: parallelMetrics(3),
  compatibility: (ctx, p) => parallelIssues(ctx, p, 3),
  inspect: parallelInspect(3),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
