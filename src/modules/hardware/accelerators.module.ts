import type { AcceleratorSpec, AtomicModule, DType, Issue, SimContext } from '@/core/types';
import { defineModule } from '@/core/defineModule';
import { ACCELERATORS } from '@/data/registries/accelerators';
import { fmtBytes, fmtUsd } from '@/engine/format';
import { createVisual } from './accelerator.visual';
import { hardwareKey } from '@/visuals/visualKeys';

/** Per-accelerator badge label and accent colour (UI only). */
const LOOK: Record<string, { short: string; color: string }> = {
  h100: { short: 'H100', color: '#76b900' },
  h800: { short: 'H800', color: '#9acd32' },
  h200: { short: 'H200', color: '#5fa000' },
  b200: { short: 'B200', color: '#2dd4bf' },
  b300: { short: 'B300', color: '#14b8a6' },
  'gb300-nvl72': { short: 'GB300', color: '#0d9488' },
  'rubin-nvl72': { short: 'Rubin', color: '#d4a017' },
  mi300x: { short: 'MI300X', color: '#ed1c24' },
  mi325x: { short: 'MI325X', color: '#c2185b' },
  mi355x: { short: 'MI355X', color: '#ff6f3c' },
  'tpu-v5p': { short: 'v5p', color: '#4285f4' },
  'tpu-v6e': { short: 'v6e', color: '#34a853' },
  'tpu-v7': { short: 'v7', color: '#1a73e8' },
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

/** TPU ICI hierarchy: link vs torus axis vs chip aggregate (all per direction unless stated). */
function iciNotes(spec: AcceleratorSpec): string[] {
  const dims = spec.iciTorusDims;
  if (!dims) return [];
  const agg = spec.scaleUpBandwidthGBs / 2;
  const axis = agg / dims;
  return [
    `ICI: ${axis / 2} GB/s per link · ${axis} GB/s per torus axis (2 neighbour links) · ${agg} GB/s chip aggregate over ${dims * 2} links (${dims}D torus; ${spec.scaleUpBandwidthGBs} GB/s bidirectional as marketed).`,
    `A 1-D collective (one mesh axis) gets one torus axis (${axis} GB/s); only groups larger than one axis stripe over several. Beyond the ${spec.scaleUpDomain.toLocaleString()}-chip pod, traffic crosses DCN (≈ 6.25–12.5 GB/s per chip, 8–10 µs).`,
  ];
}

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
      description: `${spec.hbmGB} GB (${(spec.hbmGB * 1e9 / 1024 ** 3).toFixed(0)} GiB) HBM @ ${spec.hbmBandwidthTBs} TB/s, ${spec.peakTflops.bf16 ?? 0} dense BF16 TFLOP/s, ${spec.scaleUpDomain}-device scale-up domain.`,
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
        ...iciNotes(spec),
        ...(spec.notes ? [spec.notes] : []),
        'In the 3D view: HBM stacks fill with HBM used (coral past capacity), dies lift for the busy share (HFU), coolant bands run ∝ power.',
        ...spec.sources.map((s) => `Source: ${s.label}`),
      ],
      stats: [
        { label: 'HBM used / capacity', value: `${fmtBytes(r.memory.total)} / ${fmtBytes(r.memory.capacity)}` },
        { label: spec.iciTorusDims ? 'ICI (bidir) × pod' : 'Scale-up (bidir)', value: `${spec.scaleUpBandwidthGBs} GB/s × ${spec.scaleUpDomain}` },
        { label: 'Cluster $/hr', value: fmtUsd(r.run.costPerHourUsd) },
        { label: 'IT power', value: `${r.run.powerMW.toFixed(2)} MW` },
      ],
      visualKey: hardwareKey(spec, p.gpuCount),
    }),
    createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx, spec),
  });
}

export default ACCELERATORS.map(makeAccelerator);
