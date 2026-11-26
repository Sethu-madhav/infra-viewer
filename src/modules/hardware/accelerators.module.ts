import type { AcceleratorSpec, AtomicModule, DType, Issue, SimContext } from '@/core/types';
import { defineModule } from '@/core/defineModule';
import { ACCELERATORS } from '@/data/registries/accelerators';
import { fmtBytes, fmtUsd } from '@/engine/format';
import { createVisual } from './accelerator.visual';

/** Per-accelerator badge label and accent colour (UI only). */
const LOOK: Record<string, { short: string; color: string }> = {
  h100: { short: 'H100', color: '#76b900' },
  h200: { short: 'H200', color: '#5fa000' },
  b200: { short: 'B200', color: '#2dd4bf' },
  b300: { short: 'B300', color: '#14b8a6' },
  'gb300-nvl72': { short: 'GB300', color: '#0d9488' },
  mi300x: { short: 'MI300X', color: '#ed1c24' },
  'tpu-v5p': { short: 'v5p', color: '#4285f4' },
  'tpu-v6e': { short: 'v6e', color: '#34a853' },
};

/** Shared schema — identical keys across all accelerators so gpuCount survives a hot-swap. */
const SCHEMA = {
  gpuCount: { type: 'int', label: 'Devices', description: 'Accelerators in the training cluster', default: 1024, min: 1, max: 131072, scale: 'log' },
  pricePerHour: { type: 'float', label: '$ / device-hour', description: '0 = registry on-demand default', default: 0, min: 0, max: 20, step: 0.05, unit: '$' },
} as const;

function clusterIssues(spec: AcceleratorSpec, ctx: SimContext, gpuCount: number): Issue[] {
  const out: Issue[] = [];
  const rack = spec.devicesPerNode > 8 && spec.scaleUpDomain === spec.devicesPerNode;
  if (gpuCount % spec.devicesPerNode !== 0)
    out.push({
      severity: 'info',
      message: rack
        ? `${gpuCount} devices under-fill a ${spec.scaleUpDomain}-GPU NVLink rack (${ctx.derived.nodeCount} racks provisioned)`
        : `${gpuCount} devices leave a partially filled ${spec.devicesPerNode}-device node`,
    });
  if (rack && gpuCount > 8 && ctx.parallel.tp * ctx.parallel.ep < Math.min(spec.scaleUpDomain, gpuCount) / 4)
    out.push({ severity: 'info', message: `Large ${spec.scaleUpDomain}-device scale-up domain: consider higher TP/EP to keep traffic on it` });
  return out;
}

const DTYPES: DType[] = ['fp4', 'fp8', 'bf16', 'tf32', 'fp32'];

function makeAccelerator(spec: AcceleratorSpec, i: number): AtomicModule {
  const look = LOOK[spec.id] ?? { short: spec.id.toUpperCase(), color: '#a3a3a3' };
  return defineModule({
    meta: {
      id: spec.id,
      name: spec.name,
      shortName: look.short,
      slot: 'hardware',
      category: 'Hardware Cluster',
      tags: [spec.vendor.toLowerCase(), spec.family, String(spec.releaseYear)],
      description: `${spec.hbmGB} GB HBM @ ${spec.hbmBandwidthTBs} TB/s, ${spec.peakTflops.bf16 ?? 0} dense BF16 TFLOP/s, ${spec.scaleUpDomain}-device scale-up domain.`,
      paperCitation: spec.sources[0],
      color: look.color,
      order: i,
    },
    schema: SCHEMA,
    computeMetrics: (_ctx, p) => ({
      cluster: { accelerator: spec, gpuCount: p.gpuCount, pricePerHour: p.pricePerHour > 0 ? p.pricePerHour : spec.defaultPricePerHour },
    }),
    compatibility: (ctx, p) => clusterIssues(spec, ctx, p.gpuCount),
    inspect: (p, ctx, r) => ({
      tensorIO: [{ label: 'Cluster', shape: `${p.gpuCount} × ${look.short} = ${ctx.derived.nodeCount} nodes × ${spec.devicesPerNode}` }],
      equations: [
        `ridge = ${(spec.peakTflops.bf16 ?? 0).toFixed(0)} TFLOP/s ÷ ${spec.hbmBandwidthTBs} TB/s = ${((spec.peakTflops.bf16 ?? 0) / spec.hbmBandwidthTBs).toFixed(0)} FLOP/B (BF16)`,
        'cluster peak = N · peak_dtype',
      ],
      notes: [
        `Dense TFLOP/s: ${DTYPES.filter((d) => spec.peakTflops[d]).map((d) => `${d} ${spec.peakTflops[d]}`).join(', ')}`,
        ...(spec.notes ? [spec.notes] : []),
        ...spec.sources.map((s) => `Source: ${s.label}`),
      ],
      stats: [
        { label: 'HBM used / capacity', value: `${fmtBytes(r.memory.total)} / ${fmtBytes(r.memory.capacity)}` },
        { label: 'Scale-up', value: `${spec.scaleUpBandwidthGBs} GB/s × ${spec.scaleUpDomain}` },
        { label: 'Cluster $/hr', value: fmtUsd(r.run.costPerHourUsd) },
        { label: 'IT power', value: `${r.run.powerMW.toFixed(2)} MW` },
      ],
    }),
    createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx, spec),
  });
}

export default ACCELERATORS.map(makeAccelerator);
