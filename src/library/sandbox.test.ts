import { describe, expect, it } from 'vitest';
import { Box3, Vector3 } from 'three';
import { visibleBounds } from '@/scene/bounds';
import type { AtomicModule, VisualHandle } from '@/core/types';
import { registry } from '@/core/registry';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from '@/visuals/theme';
import { simulate } from '@/engine/simulate';
import { resolveSelection } from '@/state/library';
import {
  allModules,
  defaultView,
  effectiveView,
  gridPositions,
  groupModules,
  hasMicro,
  libraryParams,
  moduleMatches,
  sandboxConfig,
  sculptureZoom,
  type GroupBy,
  type LibraryView,
} from './sandbox';

const MODS = allModules();

function build(mod: AtomicModule, view: LibraryView): VisualHandle {
  const params = libraryParams(mod);
  const config = sandboxConfig(mod, params);
  const fn = view === 'micro' ? mod.createMicroGeometry! : mod.createGeometry;
  return fn.call(mod, params, THEME, {
    theme: THEME,
    view: view === 'micro' ? 'micro' : sculptureZoom(mod.meta.slot),
    slot: mod.meta.slot,
    config,
    sim: simulate(config),
    anchors: LAYER_ANCHORS,
    quality: 'low',
  });
}

describe('module library sandbox', () => {
  it('lists every registered module once', () => {
    expect(MODS.length).toBe(registry.all().length);
    expect(new Set(MODS.map((m) => m.meta.id)).size).toBe(MODS.length);
  });

  it.each<GroupBy>(['slot', 'tier', 'role'])('groups by %s put each module in exactly one group', (by) => {
    const ids = groupModules(by).flatMap((g) => g.ids);
    expect(ids.length).toBe(MODS.length);
    expect(new Set(ids).size).toBe(MODS.length);
  });

  it('tag groups cover every module and only keep shared tags', () => {
    const groups = groupModules('tag');
    expect(new Set(groups.flatMap((g) => g.ids)).size).toBe(MODS.length);
    for (const g of groups) if (g.key !== 'tag-other') expect(g.ids.length).toBeGreaterThanOrEqual(2);
  });

  it('simulates every module in the sandbox, with the module in its slot', () => {
    for (const m of MODS) {
      const cfg = sandboxConfig(m, libraryParams(m));
      expect(cfg.slots[m.meta.slot].moduleId).toBe(m.meta.id);
      expect(() => simulate(cfg), m.meta.id).not.toThrow();
    }
  });

  it('pairs cluster pieces coherently: hardware brings its fabric, a fabric brings matching hardware', () => {
    const v5p = registry.require('tpu-v5p');
    expect(sandboxConfig(v5p, libraryParams(v5p)).slots.fabric.moduleId).toBe('tpu-ici');
    const ici = registry.require('tpu-ici');
    const hw = sandboxConfig(ici, libraryParams(ici)).slots.hardware.moduleId;
    expect(registry.require(hw).meta.tags).toContain('google');
  });

  it('sizes sandbox clusters to a few nodes, not a full training run', () => {
    expect(libraryParams(registry.require('h100')).gpuCount).toBe(32);
    expect(libraryParams(registry.require('h100'), { gpuCount: 64 }).gpuCount).toBe(64);
  });

  it('builds every module in every view it offers, with real bounds', () => {
    for (const m of MODS) {
      const views: LibraryView[] = hasMicro(m) ? ['sculpture', 'micro'] : ['sculpture'];
      for (const v of views) {
        const h = build(m, v);
        const box = visibleBounds(h.object);
        expect(box.isEmpty(), `${m.meta.id} ${v}`).toBe(false);
        // Never larger than the full bounds (which also count hidden halos / pick targets).
        const all = new Box3().setFromObject(h.object);
        expect(all.containsBox(box.clone().expandByScalar(-1e-3)), `${m.meta.id} ${v} visible ⊄ all`).toBe(true);
        h.dispose();
      }
    }
  });

  it('measures a piece by its visible body, not its hidden selection halo', () => {
    const h = build(registry.require('rope'), 'sculpture');
    const all = new Box3().setFromObject(h.object).getSize(new Vector3());
    const vis = visibleBounds(h.object).getSize(new Vector3());
    expect(vis.z).toBeLessThan(all.z * 0.6);
    h.dispose();
  });

  it('falls back to the sculpture when a module has no close-up', () => {
    const noMicro = MODS.find((m) => !hasMicro(m))!;
    expect(effectiveView(noMicro, 'micro')).toBe('sculpture');
    expect(defaultView(registry.require('rmsnorm'))).toBe('micro');
    expect(defaultView(registry.require('gqa'))).toBe('sculpture');
  });

  it('searches names, tags and slots', () => {
    const gqa = registry.require('gqa');
    expect(moduleMatches(gqa, 'gqa')).toBe(true);
    expect(moduleMatches(gqa, 'kv-sharing')).toBe(true);
    expect(moduleMatches(gqa, 'attention')).toBe(true);
    expect(moduleMatches(gqa, 'optimizer')).toBe(false);
  });

  it('lays a group out on a centred grid', () => {
    const p = gridPositions(5);
    expect(p).toHaveLength(5);
    const xs = p.map((q) => q[0]);
    expect(Math.min(...xs) + Math.max(...xs)).toBeCloseTo(0);
    expect(new Set(p.map((q) => `${q[0]},${q[2]}`)).size).toBe(5);
  });

  it('resolves selections, including user groups and missing modules', () => {
    expect(resolveSelection({ kind: 'module', id: 'gqa' }, []).ids).toEqual(['gqa']);
    const att = resolveSelection({ kind: 'group', by: 'slot', key: 'attention' }, []);
    expect(att.ids).toEqual(registry.forSlot('attention').map((m) => m.meta.id));
    const user = resolveSelection({ kind: 'group', by: 'user', key: 'g1' }, [{ id: 'g1', name: 'Mine', ids: ['gqa', 'no-such-module', 'swiglu'] }]);
    expect(user.title).toBe('Mine');
    expect(user.ids).toEqual(['gqa', 'swiglu']);
    expect(resolveSelection({ kind: 'group', by: 'user', key: 'gone' }, []).ids).toEqual([]);
  });
});
