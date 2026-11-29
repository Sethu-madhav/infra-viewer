import { useMemo } from 'react';
import { create } from 'zustand';
import type { ParamValue, Params } from '@/core/types';
import { registry } from '@/core/registry';
import { slotDef } from '@/core/slots';
import { allModules, displayedView, groupModules, hasMicro, stepModuleId, type GroupBy, type LibraryView } from '@/library/sandbox';
import { useStore } from './store';

/** A named collection of modules the user put together in the library. */
export interface UserGroup {
  id: string;
  name: string;
  ids: string[];
}

/** What the library stage shows: one module on its own, or every module of a group side by side. */
export type LibrarySelection = { kind: 'module'; id: string } | { kind: 'group'; by: GroupBy | 'user'; key: string };

export interface LibraryState {
  /** The library page replaces the architecture view while open. */
  open: boolean;
  /** Left index (module list) and right details panel. */
  indexOpen: boolean;
  infoOpen: boolean;
  groupBy: GroupBy;
  selection: LibrarySelection;
  /** 'auto' = each module's own default view. */
  view: LibraryView | 'auto';
  /** Per-module param overrides (library only; never touches the architecture). */
  params: Record<string, Params>;
  userGroups: UserGroup[];
  /** Bumped to re-frame the camera on the current selection. */
  flyNonce: number;
  /** Slowly turn a single module about its vertical axis (never under reduced motion). */
  turntable: boolean;

  setOpen(open: boolean): void;
  setIndexOpen(open: boolean): void;
  setInfoOpen(open: boolean): void;
  setGroupBy(by: GroupBy): void;
  selectModule(id: string): void;
  selectGroup(by: GroupBy | 'user', key: string): void;
  setView(view: LibraryView | 'auto'): void;
  setParam(moduleId: string, key: string, value: ParamValue): void;
  resetParams(moduleId: string): void;
  /** Create a group (optionally seeded with one module); returns its id. */
  createGroup(name: string, seed?: string): string;
  renameGroup(id: string, name: string): void;
  deleteGroup(id: string): void;
  /** Add the module to the group, or take it out when it is already there. */
  toggleInGroup(groupId: string, moduleId: string): void;
  reframe(): void;
  setTurntable(on: boolean): void;
}

const KEY = 'latentblocks.library.v1';

export interface Persisted {
  groupBy: GroupBy;
  userGroups: UserGroup[];
  /** Added later: blobs saved before it load with the default (on). */
  turntable: boolean;
}

const GROUP_BYS: readonly GroupBy[] = ['slot', 'tier', 'role', 'tag'];

function load(): Persisted {
  try {
    return parsePersisted(JSON.parse(localStorage.getItem(KEY) ?? '{}'));
  } catch {
    // Storage unavailable or corrupt: start from defaults.
    return parsePersisted(null);
  }
}

/** Read a saved library blob, field by field: anything missing or malformed falls back to its default. */
export function parsePersisted(raw: unknown): Persisted {
  const out: Persisted = { groupBy: 'slot', userGroups: [], turntable: true };
  if (typeof raw !== 'object' || raw === null) return out;
  const r = raw as Record<string, unknown>;
  if (GROUP_BYS.includes(r.groupBy as GroupBy)) out.groupBy = r.groupBy as GroupBy;
  if (typeof r.turntable === 'boolean') out.turntable = r.turntable;
  if (Array.isArray(r.userGroups)) {
    out.userGroups = r.userGroups.flatMap((g): UserGroup[] => {
      if (typeof g !== 'object' || g === null) return [];
      const { id, name, ids } = g as Record<string, unknown>;
      if (typeof id !== 'string' || typeof name !== 'string' || !Array.isArray(ids)) return [];
      // Drop modules that no longer exist (renamed or removed since the group was saved).
      return [{ id, name, ids: ids.filter((x): x is string => typeof x === 'string' && !!registry.get(x)) }];
    });
  }
  return out;
}

function save(s: Persisted): void {
  try {
    localStorage.setItem(KEY, JSON.stringify({ groupBy: s.groupBy, userGroups: s.userGroups, turntable: s.turntable }));
  } catch {
    // Storage unavailable (private mode / quota): groups live for this session only.
  }
}

const persisted: Persisted = typeof localStorage !== 'undefined' ? load() : { groupBy: 'slot', userGroups: [], turntable: true };
let groupSeq = 0;
const newGroupId = () => `g${Date.now().toString(36)}${(groupSeq++).toString(36)}`;

export const useLibrary = create<LibraryState>()((set, get) => {
  const persist = () => save(get());
  return {
    open: false,
    indexOpen: true,
    infoOpen: typeof window === 'undefined' || window.innerWidth >= 1100,
    groupBy: persisted.groupBy,
    // First visit: the attention family side by side shows both the visuals and the grouping.
    selection: { kind: 'group', by: 'slot', key: 'attention' },
    view: 'auto',
    params: {},
    userGroups: persisted.userGroups,
    flyNonce: 0,
    turntable: persisted.turntable,

    setOpen(open) {
      set((s) => ({ open, indexOpen: open ? true : s.indexOpen, flyNonce: s.flyNonce + 1 }));
    },
    setIndexOpen(indexOpen) {
      set({ indexOpen });
    },
    setInfoOpen(infoOpen) {
      set({ infoOpen });
    },
    setGroupBy(groupBy) {
      set({ groupBy });
      persist();
    },
    selectModule(id) {
      set((s) => ({ selection: { kind: 'module', id }, view: 'auto', flyNonce: s.flyNonce + 1 }));
    },
    selectGroup(by, key) {
      set((s) => ({ selection: { kind: 'group', by, key }, view: 'auto', flyNonce: s.flyNonce + 1 }));
    },
    setView(view) {
      set((s) => ({ view, flyNonce: s.flyNonce + 1 }));
    },
    setParam(moduleId, key, value) {
      set((s) => ({ params: { ...s.params, [moduleId]: { ...s.params[moduleId], [key]: value } } }));
    },
    resetParams(moduleId) {
      set((s) => {
        const { [moduleId]: _drop, ...rest } = s.params;
        return { params: rest };
      });
    },
    createGroup(name, seed) {
      const id = newGroupId();
      set((s) => ({ userGroups: [...s.userGroups, { id, name: name.trim() || 'Untitled group', ids: seed ? [seed] : [] }] }));
      persist();
      return id;
    },
    renameGroup(id, name) {
      const n = name.trim();
      if (!n) return;
      set((s) => ({ userGroups: s.userGroups.map((g) => (g.id === id ? { ...g, name: n } : g)) }));
      persist();
    },
    deleteGroup(id) {
      set((s) => {
        const sel = s.selection;
        const showing = sel.kind === 'group' && sel.by === 'user' && sel.key === id;
        return {
          userGroups: s.userGroups.filter((g) => g.id !== id),
          ...(showing ? { selection: { kind: 'group', by: 'slot', key: 'attention' } as const, flyNonce: s.flyNonce + 1 } : {}),
        };
      });
      persist();
    },
    toggleInGroup(groupId, moduleId) {
      set((s) => ({
        userGroups: s.userGroups.map((g) =>
          g.id !== groupId ? g : { ...g, ids: g.ids.includes(moduleId) ? g.ids.filter((x) => x !== moduleId) : [...g.ids, moduleId] },
        ),
      }));
      persist();
    },
    reframe() {
      set((s) => ({ flyNonce: s.flyNonce + 1 }));
    },
    setTurntable(turntable) {
      set({ turntable });
      persist();
    },
  };
});

/* ───────────────────────── Resolved selection ───────────────────────── */

export interface LibraryShown {
  kind: 'module' | 'group';
  /** Heading for the stage and the details panel. */
  title: string;
  /** Where the selection comes from: the slot of a module, the grouping of a group. */
  context: string;
  ids: string[];
  /** The user group shown, if any. */
  userGroup?: UserGroup;
}

const GROUPING_LABEL: Record<GroupBy | 'user', string> = { slot: 'Slot', tier: 'Tier', role: 'Role', tag: 'Tag', user: 'My group' };

/** Resolve a selection to the modules it shows (empty when a group no longer exists). */
export function resolveSelection(sel: LibrarySelection, userGroups: readonly UserGroup[]): LibraryShown {
  if (sel.kind === 'module') {
    const mod = registry.get(sel.id);
    return { kind: 'module', title: mod?.meta.name ?? sel.id, context: mod ? slotDef(mod.meta.slot).label : 'Module', ids: mod ? [sel.id] : [] };
  }
  if (sel.by === 'user') {
    const g = userGroups.find((x) => x.id === sel.key);
    return { kind: 'group', title: g?.name ?? 'Group', context: GROUPING_LABEL.user, ids: g?.ids.filter((id) => !!registry.get(id)) ?? [], userGroup: g };
  }
  const g = groupModules(sel.by).find((x) => x.key === sel.key);
  return { kind: 'group', title: g?.label ?? sel.key, context: GROUPING_LABEL[sel.by], ids: g?.ids ?? [] };
}

/** The current selection, resolved; stable while the selection and user groups are unchanged. */
export function useLibraryShown(): LibraryShown {
  const selection = useLibrary((s) => s.selection);
  const userGroups = useLibrary((s) => s.userGroups);
  return useMemo(() => resolveSelection(selection, userGroups), [selection, userGroups]);
}

/** Open or close the module library; opening drops the architecture's selection and hover. */
export function openLibrary(open: boolean): void {
  if (open) {
    const st = useStore.getState();
    st.select(null);
    st.hover(null);
  }
  useLibrary.getState().setOpen(open);
}

/** Step to the previous / next module in index order (from a group: its first / last member). */
export function stepLibrary(dir: 1 | -1): void {
  const st = useLibrary.getState();
  const shown = resolveSelection(st.selection, st.userGroups);
  const id = stepModuleId(
    allModules().map((m) => m.meta.id),
    shown,
    dir,
  );
  if (id) st.selectModule(id);
}

/** Flip the shown module(s) between sculpture and close-up; a no-op when none has a close-up. */
export function toggleLibraryView(): void {
  const st = useLibrary.getState();
  const mods = resolveSelection(st.selection, st.userGroups)
    .ids.map((id) => registry.get(id))
    .filter((m): m is NonNullable<typeof m> => !!m);
  if (!mods.some(hasMicro)) return;
  st.setView(displayedView(mods, st.view) === 'micro' ? 'sculpture' : 'micro');
}
