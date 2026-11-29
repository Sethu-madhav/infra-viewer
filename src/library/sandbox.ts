import type { ArchConfig, AtomicModule, ModuleSelection, Params, SlotId, ZoomLevel } from '@/core/types';
import { registry } from '@/core/registry';
import { UI_SLOT_ORDER, slotDef } from '@/core/slots';
import { defaultsOf, normalizeParams } from '@/core/defineModule';
import { acceleratorById, ACCELERATORS } from '@/data/registries/accelerators';
import { fallbackConfig } from '@/state/presets';
import { sanitizeConfig } from '@/state/sanitize';

/**
 * Module library: every registered module shown on its own, outside the user's architecture.
 * Each module is built against a fixed, neutral sandbox config (the 8B-class slot-default model on
 * a small cluster) with only its own slot swapped in, so what the library shows never depends on
 * the preset or edits in the main view.
 */

/** Library view of a module: its main sculpture, or the close-up kernel when it has one. */
export type LibraryView = 'sculpture' | 'micro';

/** Devices per sandbox cluster, in nodes: enough to show the node/fabric structure, small enough to read. */
const SANDBOX_NODES = 4;

/** Library defaults: the schema defaults, with clusters sized to a few nodes instead of a full run. */
export function libraryDefaults(mod: AtomicModule): Params {
  const p = defaultsOf(mod.schema);
  if (mod.meta.slot === 'hardware' && 'gpuCount' in p) {
    const spec = acceleratorById(mod.meta.id);
    p.gpuCount = (spec?.devicesPerNode ?? 8) * SANDBOX_NODES;
  }
  return p;
}

/** Library params for a module: its library defaults with the user's overrides, normalised. */
export function libraryParams(mod: AtomicModule, overrides?: Params): Params {
  return normalizeParams(mod.schema, { ...libraryDefaults(mod), ...overrides });
}

const selection = (mod: AtomicModule, params?: Params): ModuleSelection => ({ moduleId: mod.meta.id, params: params ?? libraryDefaults(mod) });

let base: ArchConfig | null = null;
/** The neutral sandbox every library module is built in (built lazily: the registry must be loaded). */
function sandboxBase(): ArchConfig {
  if (!base) {
    const cfg = fallbackConfig();
    const hw = registry.get(cfg.slots.hardware.moduleId);
    if (hw) cfg.slots.hardware = selection(hw);
    base = sanitizeConfig({ ...cfg, name: 'Module library sandbox' }).config;
  }
  return base;
}

/**
 * Sandbox config for one module: the neutral base with this module (and params) in its slot.
 * Hardware brings its native fabric, and a fabric brings an accelerator that ships with it, so
 * cluster visuals always show a coherent pairing (TPU ICI on TPUs, not on H100s).
 */
export function sandboxConfig(mod: AtomicModule, params: Params): ArchConfig {
  const cfg = sandboxBase();
  const slots: Record<SlotId, ModuleSelection> = { ...cfg.slots, [mod.meta.slot]: { moduleId: mod.meta.id, params } };
  if (mod.meta.slot === 'hardware') {
    const fab = registry.get(acceleratorById(mod.meta.id)?.defaultFabricId ?? '');
    if (fab?.meta.slot === 'fabric') slots.fabric = selection(fab);
  } else if (mod.meta.slot === 'fabric') {
    const hw = registry.get(ACCELERATORS.find((a) => a.defaultFabricId === mod.meta.id)?.id ?? '');
    if (hw?.meta.slot === 'hardware') slots.hardware = selection(hw);
  }
  return { ...cfg, name: `Library · ${mod.meta.name}`, slots };
}

/** The zoom level a slot's main sculpture is built for (layer for the block parts, cluster for hardware). */
export function sculptureZoom(slot: SlotId): ZoomLevel {
  const views = slotDef(slot).views;
  return views.includes('layer') ? 'layer' : views[0]!;
}

export function hasMicro(mod: AtomicModule): boolean {
  return !!mod.createMicroGeometry && slotDef(mod.meta.slot).views.includes('micro');
}

/**
 * The view a module opens in. Normalization's sculpture is a set of collars spread over the whole
 * layer (it lives at every residual site), so on its own the close-up reads better.
 */
export function defaultView(mod: AtomicModule): LibraryView {
  return mod.meta.slot === 'norm' && hasMicro(mod) ? 'micro' : 'sculpture';
}

/** The view actually built: a close-up request falls back to the sculpture when there is none. */
export function effectiveView(mod: AtomicModule, view: LibraryView): LibraryView {
  return view === 'micro' && !hasMicro(mod) ? 'sculpture' : view;
}

/* ───────────────────────── Group layout ───────────────────────── */

/** Distance between grid columns on the library stage (each piece is scaled to fit an 8-unit cell). */
export const GRID_PITCH = 12.5;

/**
 * Distance between grid rows. Deeper than the column pitch: each piece's name tag sits on the front
 * edge of its floor tile, and the extra depth keeps the row in front from standing over that tag.
 */
export const GRID_ROW_PITCH = 17.5;

/** Grid columns for n pieces: a little wider than deep, as the camera looks from the front. */
export function gridCols(n: number): number {
  return Math.max(1, Math.min(n, Math.ceil(Math.sqrt(n * 1.8))));
}

/**
 * Centred grid positions (x across, z toward the viewer row by row); a short last row is centred.
 * `pitch` spaces the columns and `rowPitch` the rows (by default deeper than `pitch` in the same
 * proportion as GRID_ROW_PITCH to GRID_PITCH).
 */
export function gridPositions(n: number, pitch = GRID_PITCH, rowPitch = pitch * (GRID_ROW_PITCH / GRID_PITCH)): [number, number, number][] {
  const cols = gridCols(n);
  const rows = Math.ceil(n / cols);
  return Array.from({ length: n }, (_, i) => {
    const r = Math.floor(i / cols);
    const c = i % cols;
    const inRow = r === rows - 1 ? n - r * cols : cols;
    return [(c - (inRow - 1) / 2) * pitch, 0, (r - (rows - 1) / 2) * rowPitch];
  });
}

/* ───────────────────────── Stepping & view ───────────────────────── */

/**
 * The module one step from what is shown, in `order` (index order), wrapping at the ends. From a
 * single module: its neighbour. From a group: forward opens its first member, back its last.
 * Null when nothing can be stepped to.
 */
export function stepModuleId(order: readonly string[], shown: { kind: 'module' | 'group'; ids: readonly string[] }, dir: 1 | -1): string | null {
  if (order.length === 0) return null;
  if (shown.kind === 'group') {
    const members = shown.ids.filter((id) => order.includes(id));
    if (members.length > 0) return dir > 0 ? members[0]! : members[members.length - 1]!;
    return dir > 0 ? order[0]! : order[order.length - 1]!;
  }
  const i = order.indexOf(shown.ids[0] ?? '');
  if (i < 0) return dir > 0 ? order[0]! : order[order.length - 1]!;
  return order[(i + dir + order.length) % order.length]!;
}

/** The view on screen for these modules: the explicit choice, else what every member opens in. */
export function displayedView(mods: readonly AtomicModule[], view: LibraryView | 'auto'): LibraryView {
  if (view !== 'auto') return view;
  return mods.length > 0 && mods.every((m) => effectiveView(m, defaultView(m)) === 'micro') ? 'micro' : 'sculpture';
}

/* ───────────────────────── Grouping ───────────────────────── */

export type GroupBy = 'slot' | 'tier' | 'role' | 'tag';

export const GROUP_BY: readonly { id: GroupBy; label: string; hint: string }[] = [
  { id: 'slot', label: 'Slot', hint: 'The slot a module plugs into (Attention, FFN, Optimizer…)' },
  { id: 'tier', label: 'Tier', hint: 'Taxonomy tier, from input embedding up to the hardware cluster' },
  { id: 'role', label: 'Role', hint: 'Network structure, training runtime, or hardware' },
  { id: 'tag', label: 'Tag', hint: 'Shared tags (llama, deepseek, long-context…); a module can sit in several' },
];

export interface ModuleGroup {
  /** Stable key, unique within one grouping. */
  key: string;
  label: string;
  /** Small mono badge before the label (tier number, slot count…). */
  badge?: string;
  ids: string[];
}

const ROLE: { key: string; label: string; test: (slot: SlotId) => boolean }[] = [
  { key: 'structure', label: 'Network structure', test: (s) => slotDef(s).phase === 'structure' },
  { key: 'runtime', label: 'Training runtime', test: (s) => slotDef(s).phase === 'policy' && s !== 'hardware' && s !== 'fabric' },
  { key: 'hardware', label: 'Hardware & fabric', test: (s) => s === 'hardware' || s === 'fabric' },
];

/** Every module, in UI slot order then the slot's own order. */
export function allModules(): AtomicModule[] {
  return UI_SLOT_ORDER.flatMap((d) => [...registry.forSlot(d.id)]);
}

/** Group the modules (in `allModules` order). Tag groups need ≥ 2 members; the rest land in "Other". */
export function groupModules(by: GroupBy, mods: readonly AtomicModule[] = allModules()): ModuleGroup[] {
  if (by === 'slot' || by === 'tier') {
    const out: ModuleGroup[] = [];
    for (const d of UI_SLOT_ORDER) {
      const ids = mods.filter((m) => m.meta.slot === d.id).map((m) => m.meta.id);
      if (ids.length === 0) continue;
      const key = by === 'slot' ? d.id : `tier-${d.tier}`;
      const g = out.find((x) => x.key === key);
      if (g) g.ids.push(...ids);
      else out.push({ key, label: by === 'slot' ? d.label : d.tierLabel, badge: String(d.tier).padStart(2, '0'), ids });
    }
    return out;
  }
  if (by === 'role') {
    return ROLE.map((r) => ({ key: r.key, label: r.label, ids: mods.filter((m) => r.test(m.meta.slot)).map((m) => m.meta.id) })).filter((g) => g.ids.length > 0);
  }
  const byTag = new Map<string, string[]>();
  for (const m of mods) for (const t of new Set(m.meta.tags.map((x) => x.toLowerCase()))) byTag.set(t, [...(byTag.get(t) ?? []), m.meta.id]);
  const groups = [...byTag]
    .filter(([, ids]) => ids.length >= 2)
    .sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0]))
    .map(([tag, ids]) => ({ key: `tag-${tag}`, label: tag, ids }));
  const placed = new Set(groups.flatMap((g) => g.ids));
  const rest = mods.filter((m) => !placed.has(m.meta.id)).map((m) => m.meta.id);
  if (rest.length > 0) groups.push({ key: 'tag-other', label: 'Other', ids: rest });
  return groups;
}

const norm = (s: string) => s.toLowerCase();

/** Does a module match a search query (name, short name, id, tags, category, slot)? */
export function moduleMatches(mod: AtomicModule, q: string): boolean {
  if (!q) return true;
  const def = slotDef(mod.meta.slot);
  return [mod.meta.id, mod.meta.name, mod.meta.shortName, mod.meta.category, def.label, def.tierLabel, ...mod.meta.tags].some((t) => norm(t).includes(q));
}
