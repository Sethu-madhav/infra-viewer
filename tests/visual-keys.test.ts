import { describe, expect, it } from 'vitest';
import type { ArchConfig, Params, SlotId, VisualKeyItem } from '@/core/types';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { clusterLayout } from '@/core/layout';
import { acceleratorById } from '@/data/registries/accelerators';
import { fabricById } from '@/data/registries/fabrics';
import { simulate } from '@/engine/simulate';
import { MICRO_SLOTS } from '@/state/store';
import { PHASES } from '@/state/clock';
import { NARRATION_MAX, phaseNarration } from '@/ui/narration';
import { formatClusterHeadline } from '@/scene/ClusterTraffic';
import { laneLegend, type Lane } from '@/scene/trafficLanes';
import type { ZoomLevel } from '@/core/types';
import { presetConfig, swap } from './helpers';

const base = () => presetConfig('llama3-70b');

/** Simulate `config` with `moduleId` swapped into its slot and return that module's visual key. */
function keyFor(moduleId: string, overrides: Params = {}, config: ArchConfig = base()): VisualKeyItem[] {
  const mod = registry.require(moduleId);
  const cfg = swap(config, mod.meta.slot, moduleId, overrides);
  const sim = simulate(cfg);
  const info = mod.inspect!(cfg.slots[mod.meta.slot].params, sim.context, sim);
  return info.visualKey ?? [];
}

describe('visual keys', () => {
  it('registry holds 53 modules and every one returns 2–5 coloured key items', () => {
    const all = registry.all();
    expect(all.length).toBe(53);
    for (const mod of all) {
      expect(mod.inspect, mod.meta.id).toBeTypeOf('function');
      const key = keyFor(mod.meta.id);
      expect(key.length, mod.meta.id).toBeGreaterThanOrEqual(2);
      expect(key.length, mod.meta.id).toBeLessThanOrEqual(5);
      for (const k of key) {
        expect(k.swatch, `${mod.meta.id} ${k.label}`).toMatch(/^#[0-9a-f]{6}$/i);
        expect(k.label.trim().length, mod.meta.id).toBeGreaterThan(0);
      }
    }
  });

  it('embedding key changes with tied vs untied head', () => {
    expect(keyFor('embedding', { tied: true })).not.toEqual(keyFor('embedding', { tied: false }));
  });

  it('BF16 key reflects FP32 gradient accumulation', () => {
    expect(keyFor('bf16', { fp32Grads: true })).not.toEqual(keyFor('bf16', { fp32Grads: false }));
  });

  it('NVFP4 key reflects the Hadamard transform', () => {
    const blackwell = swap(base(), 'hardware', 'b200');
    expect(keyFor('nvfp4', { hadamard: true }, blackwell)).not.toEqual(keyFor('nvfp4', { hadamard: false }, blackwell));
  });

  it('every accelerator family draws a different key (H800, B200, Rubin, TPU v6e)', () => {
    const keys = ['h800', 'b200', 'rubin-nvl72', 'tpu-v6e'].map((id) => JSON.stringify(keyFor(id)));
    expect(new Set(keys).size).toBe(4);
  });
});

describe('phase narration', () => {
  const cfg = base();
  const sim = simulate(cfg);
  const zooms: ZoomLevel[] = ['cluster', 'stack', 'layer', 'micro'];

  it('is non-empty, short and distinct across zooms × phases', () => {
    const lines = zooms.flatMap((z) => PHASES.map((p) => phaseNarration(p, z, 'attention', cfg, sim)));
    for (const l of lines) {
      expect(l.trim().length).toBeGreaterThan(0);
      expect(l.length).toBeLessThanOrEqual(NARRATION_MAX);
    }
    expect(new Set(lines).size).toBe(lines.length);
  });

  it('micro narration differs across the six micro slots in every phase', () => {
    for (const p of PHASES) {
      const lines = MICRO_SLOTS.map((s) => phaseNarration(p, 'micro', s, cfg, sim));
      expect(new Set(lines).size, p).toBe(MICRO_SLOTS.length);
    }
  });

  it('works without a simulation result', () => {
    for (const z of zooms) for (const p of PHASES) expect(phaseNarration(p, z, 'ffn', cfg, null).length).toBeGreaterThan(0);
  });
});

describe('cluster headline', () => {
  const head = (id: string, gpus: number) => {
    const acc = acceleratorById(id)!;
    return formatClusterHeadline(acc, clusterLayout(gpus, acc.devicesPerNode), gpus);
  };

  it('counts NVL72 racks and reports a partly populated rack', () => {
    expect(head('gb300-nvl72', 144)).toBe('2 racks × 72 GB300 = 144 GPUs');
    expect(head('gb300-nvl72', 72)).toBe('1 rack × 72 GB300 = 72 GPUs');
    expect(head('gb300-nvl72', 36)).toBe('1 rack (36 / 72 populated) = 36 GPUs');
  });

  it('names TPU trays, chips and pods, never GPUs', () => {
    expect(head('tpu-v6e', 64)).toBe('8 TPU trays × 8 v6e = 64 TPU chips · 1 pod');
    const big = head('tpu-v6e', 512);
    expect(big).toContain('512 TPU chips');
    expect(big).toContain('2 pods');
    expect(big).not.toContain('GPU');
  });

  it('reports a partial HGX node honestly', () => {
    expect(head('h100', 12)).toBe('2 HGX nodes × 8 H100 (last node 4 / 8) = 12 GPUs');
    expect(head('mi300x', 16)).toContain('OAM nodes');
  });
});

describe('lane legend transport tags', () => {
  const lane = (kind: Lane['kind']): Lane => ({ from: [0, 0, 0], to: [1, 0, 0], kind, height: 1, both: true });
  const stat = (link: 'scale-up' | 'scale-out' | 'none') => ({ bytesPerStep: 1, timeS: 1, exposedS: 0, link });
  const comm = { tp: stat('scale-up'), pp: stat('scale-out'), dp: stat('scale-out'), ep: stat('none'), cp: stat('scale-up'), totalExposedS: 0 };
  const opts = { schedule: '1f1b' as const, virtualStages: 1, zeroStage: 1 };
  const lanes = [lane('tp'), lane('pp'), lane('dp')];
  const labels = (acc: string, fabric: string) => Object.fromEntries(laneLegend(lanes, opts, comm, acceleratorById(acc), fabricById(fabric)).map((l) => [l.kind, l.label]));

  it('tags NVLink and InfiniBand on NVIDIA + NDR', () => {
    const l = labels('h100', 'ib-ndr');
    expect(l.tp).toBe('TP all-reduce · NVLink');
    expect(l.dp).toBe('DP all-reduce · IB');
  });

  it('tags Infinity Fabric on AMD and ICI / DCN on TPU', () => {
    expect(labels('mi300x', 'ib-ndr').tp).toContain('IF');
    const t = labels('tpu-v6e', 'ib-ndr');
    expect(t.tp).toContain('ICI');
    expect(t.pp).toContain('DCN');
  });

  it('leaves labels untagged without comm stats', () => {
    expect(laneLegend(lanes, opts).find((l) => l.kind === 'tp')!.label).toBe('TP all-reduce');
  });
});

// Keep the SLOTS import honest: every module's slot is a real slot.
it('every module targets a declared slot', () => {
  const ids = new Set<SlotId>(SLOTS.map((s) => s.id));
  for (const m of registry.all()) expect(ids.has(m.meta.slot), m.meta.id).toBe(true);
});
