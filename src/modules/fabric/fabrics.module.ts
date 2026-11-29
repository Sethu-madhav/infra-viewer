import type { AtomicModule, FabricSpec, Issue, SimContext } from '@/core/types';
import { defineModule } from '@/core/defineModule';
import { FABRICS } from '@/data/registries/fabrics';
import { fmtBytes, fmtTime } from '@/engine/format';
import { createVisual } from './fabric.visual';
import { fabricKey } from '@/visuals/visualKeys';

const LOOK: Record<string, { short: string; color: string }> = {
  'ib-ndr': { short: 'NDR', color: '#f59e0b' },
  'ib-xdr': { short: 'XDR', color: '#f97316' },
  'roce-400': { short: 'RoCE', color: '#eab308' },
  'roce-800': { short: 'RoCE 800', color: '#a3e635' },
  'tpu-ici': { short: 'ICI', color: '#4285f4' },
};

/** Shared schema across fabrics. Effective per-device scale-out bandwidth = bw · nicsPerGpu / oversubscription. */
const SCHEMA = {
  nicsPerGpu: { type: 'int', label: 'NICs per device', description: 'Rails per accelerator (1 = rail-optimised 1:1)', default: 1, min: 1, max: 8 },
  oversubscription: { type: 'float', label: 'Oversubscription', description: 'Spine taper (1 = non-blocking fat tree)', default: 1, min: 1, max: 4, step: 0.5 },
} as const;

function fabricIssues(spec: FabricSpec, ctx: SimContext): Issue[] {
  const tpu = ctx.cluster.accelerator.vendor === 'Google';
  if (spec.kind === 'ici' && !tpu) return [{ severity: 'warning', message: `TPU ICI is only available on Google TPUs, not ${ctx.cluster.accelerator.name}` }];
  if (spec.kind !== 'ici' && tpu) return [{ severity: 'warning', message: `TPU pods use ICI (+ DCN between slices), not ${spec.name}` }];
  return [];
}

function makeFabric(spec: FabricSpec, i: number): AtomicModule {
  const look = LOOK[spec.id] ?? { short: spec.id, color: '#a3a3a3' };
  return defineModule({
    meta: {
      id: spec.id,
      name: spec.name,
      shortName: look.short,
      slot: 'fabric',
      category: 'Hardware Cluster',
      tags: [spec.kind, `${spec.perDeviceBandwidthGBs * 8} Gb/s`],
      description: `${spec.perDeviceBandwidthGBs} GB/s per device per direction, ~${spec.latencyUs} µs hop latency.`,
      paperCitation: spec.sources[0],
      color: look.color,
      order: i,
    },
    schema: SCHEMA,
    computeMetrics: (_ctx, p) => ({
      fabric: { fabric: { ...spec, perDeviceBandwidthGBs: (spec.perDeviceBandwidthGBs * p.nicsPerGpu) / p.oversubscription } },
    }),
    compatibility: (ctx) => fabricIssues(spec, ctx),
    inspect: (p, ctx, r) => ({
      tensorIO: [{ label: 'Per device', shape: `${p.nicsPerGpu} × ${spec.perDeviceBandwidthGBs} GB/s ÷ ${p.oversubscription} = ${Number(ctx.fabric.fabric.perDeviceBandwidthGBs.toFixed(1))} GB/s` }],
      equations: ['T_allreduce = 2(n−1)/n · B / bw + 2·log₂(n)·α', 'T_allgather = T_reducescatter = (n−1)/n · B / bw + log₂(n)·α'],
      notes: [
        ctx.cluster.accelerator.iciTorusDims
          ? `In-pod collectives ride ICI (${ctx.cluster.accelerator.scaleUpBandwidthGBs / 2 / ctx.cluster.accelerator.iciTorusDims} GB/s per torus axis per direction); this fabric carries traffic between pods.`
          : `Scale-up (${ctx.cluster.accelerator.scaleUpBandwidthGBs} GB/s) is used for groups that fit in ${ctx.cluster.accelerator.scaleUpDomain} devices.`,
        spec.kind === 'ici'
          ? 'In the 3D view: band boldness follows the ICI load per phase; wrap-around arcs only on a full cube / pod slice (OCS prisms on 3D tori); DCN bridges between pods run slower.'
          : `In the 3D view: rail-optimised spine-leaf (NIC k of every node → leaf k); band boldness follows the scale-out load per phase (DP sync surge); ${spec.id === 'roce-400' ? 'ECN marks slow the bands first, PFC pauses halt and restart them only under a tapered spine' : spec.kind === 'ethernet' ? 'packets spray across every spine, so tapered links slow but never stall' : 'credit-based and lossless, so tapered links slow but never stall; SHARP reduces in the spine during sync'}; beads queue on tapered spines.`,
        ...spec.sources.map((s) => `Source: ${s.label}`),
      ],
      stats: [
        { label: 'DP traffic / GPU / step', value: fmtBytes(r.comm.dp.bytesPerStep) },
        { label: 'PP traffic / GPU / step', value: fmtBytes(r.comm.pp.bytesPerStep) },
        { label: 'Exposed comm / step', value: fmtTime(r.comm.totalExposedS) },
      ],
      visualKey: fabricKey(spec, p, ctx),
    }),
    createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx, spec),
  });
}

export default FABRICS.map(makeFabric);
