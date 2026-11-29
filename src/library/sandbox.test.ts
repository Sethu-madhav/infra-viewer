import { describe, expect, it } from 'vitest';
import { Box3, Vector3 } from 'three';
import { visibleBounds } from '@/scene/bounds';
import type { AtomicModule, VisualHandle } from '@/core/types';
import { registry } from '@/core/registry';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from '@/visuals/theme';
import { simulate } from '@/engine/simulate';
import { parsePersisted, resolveSelection } from '@/state/library';
import {
  GRID_PITCH,
  GRID_ROW_PITCH,
  allModules,
  defaultView,
  displayedView,
  effectiveView,
  gridCols,
  gridPositions,
  groupModules,
  hasMicro,
  libraryParams,
  moduleMatches,
  sandboxConfig,
  sculptureZoom,
  stepModuleId,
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
    // Norms open in their sculpture like every other module (the close-up stays one click away).
    for (const id of ['rmsnorm', 'layernorm', 'dyt', 'gqa']) expect(defaultView(registry.require(id)), id).toBe('sculpture');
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

  it('spaces grid rows deeper than columns, so a tag on a tile front edge clears the row in front', () => {
    expect(GRID_ROW_PITCH).toBeGreaterThan(GRID_PITCH);
    const n = 7;
    const cols = gridCols(n);
    const p = gridPositions(n);
    expect(p[1]![0] - p[0]![0]).toBeCloseTo(GRID_PITCH);
    expect(p[cols]![2] - p[0]![2]).toBeCloseTo(GRID_ROW_PITCH);
    // Rows are centred in depth too.
    const zs = p.map((q) => q[2]);
    expect(Math.min(...zs) + Math.max(...zs)).toBeCloseTo(0);
    // An explicit pitch keeps the same row/column proportion; an explicit row pitch is used as is.
    const q = gridPositions(n, 10);
    expect(q[cols]![2] - q[0]![2]).toBeCloseTo(10 * (GRID_ROW_PITCH / GRID_PITCH));
    const sq = gridPositions(n, 10, 10);
    expect(sq[cols]![2] - sq[0]![2]).toBeCloseTo(10);
  });

  it('steps through the index, wrapping, and from a group opens its first / last member', () => {
    const order = MODS.map((m) => m.meta.id);
    const second = order[1]!;
    expect(stepModuleId(order, { kind: 'module', ids: [order[0]!] }, 1)).toBe(second);
    expect(stepModuleId(order, { kind: 'module', ids: [second] }, -1)).toBe(order[0]);
    expect(stepModuleId(order, { kind: 'module', ids: [order[0]!] }, -1)).toBe(order[order.length - 1]);
    expect(stepModuleId(order, { kind: 'module', ids: [order[order.length - 1]!] }, 1)).toBe(order[0]);
    const att = registry.forSlot('attention').map((m) => m.meta.id);
    expect(stepModuleId(order, { kind: 'group', ids: att }, 1)).toBe(att[0]);
    expect(stepModuleId(order, { kind: 'group', ids: att }, -1)).toBe(att[att.length - 1]);
    expect(stepModuleId(order, { kind: 'group', ids: [] }, 1)).toBe(order[0]);
    expect(stepModuleId(order, { kind: 'module', ids: ['no-such-module'] }, 1)).toBe(order[0]);
    expect(stepModuleId([], { kind: 'module', ids: ['gqa'] }, 1)).toBeNull();
  });

  it('reports the view on screen: explicit choice, else what every member opens in', () => {
    const rms = registry.require('rmsnorm');
    const gqa = registry.require('gqa');
    expect(displayedView([rms], 'auto')).toBe('sculpture');
    expect(displayedView([rms], 'micro')).toBe('micro');
    expect(displayedView([gqa], 'auto')).toBe('sculpture');
    expect(displayedView([rms, gqa], 'auto')).toBe('sculpture');
    expect(displayedView([gqa], 'micro')).toBe('micro');
    expect(displayedView([], 'auto')).toBe('sculpture');
  });

  it('loads saved library blobs, old ones (no turntable) included', () => {
    expect(parsePersisted({ groupBy: 'tag', userGroups: [{ id: 'g1', name: 'Mine', ids: ['gqa', 'gone'] }] })).toEqual({
      groupBy: 'tag',
      userGroups: [{ id: 'g1', name: 'Mine', ids: ['gqa'] }],
      turntable: true,
    });
    expect(parsePersisted({ groupBy: 'slot', userGroups: [], turntable: false }).turntable).toBe(false);
    expect(parsePersisted({ turntable: 'yes', groupBy: 'nope' })).toEqual({ groupBy: 'slot', userGroups: [], turntable: true });
    expect(parsePersisted(null)).toEqual({ groupBy: 'slot', userGroups: [], turntable: true });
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
