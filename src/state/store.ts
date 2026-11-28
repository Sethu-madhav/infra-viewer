import { create } from 'zustand';
import type { ArchConfig, ModelDims, ParamValue, SlotId, TrainingConfig, ZoomLevel } from '@/core/types';
import { registry } from '@/core/registry';
import { slotDef } from '@/core/slots';
import { carryOverParams, defaultsOf, normalizeParams } from '@/core/defineModule';
import { acceleratorById } from '@/data/registries/accelerators';
import { AB_DEMO, DEFAULT_PRESET_ID, PRESETS, getPreset } from './presets';
import { sanitizeConfig } from './sanitize';
import { loadUserPresets, saveUserPresets } from './userPresets';
import type { Preset } from '@/data/presets';
import { decodeShared, encodeSharedCompact, type SharedState } from './url';

export type Side = 'a' | 'b';
export type AbMode = 'off' | 'split' | 'ghost';
export type MicroSlot = 'embedding' | 'posenc' | 'norm' | 'attention' | 'kernel' | 'ffn';
export const MICRO_SLOTS: readonly MicroSlot[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn'];
export const ZOOM_LEVELS: readonly ZoomLevel[] = ['cluster', 'stack', 'layer', 'micro'];
/** Speed choices as shown in the HUD; 1× is the base pace. */
export const SPEEDS: readonly number[] = [0.5, 0.75, 1, 1.25, 1.5, 2, 4, 8, 16];
/** Real playback multiplier behind a 1× label: the labelled speed × this drives the clock and the visuals. */
export const SPEED_SCALE = 0.5;

export interface Toast {
  id: number;
  kind: 'info' | 'success' | 'warning' | 'error';
  message: string;
}

export interface AppState {
  configs: Record<Side, ArchConfig>;
  /** Preset each side was loaded from (null = custom / URL). */
  presetIds: Record<Side, string | null>;
  /** True until the side is edited after loading a preset. */
  pristine: Record<Side, boolean>;
  activeSide: Side;
  abMode: AbMode;
  zoom: ZoomLevel;
  /** Incremented on every zoom request so re-pressing the same level re-frames the camera. */
  flyNonce: number;
  microSlot: MicroSlot;
  selectedSlot: SlotId | null;
  hoveredSlot: SlotId | null;
  hoveredSide: Side;
  playing: boolean;
  speed: number;
  heatmap: boolean;
  sidebarOpen: boolean;
  telemetryOpen: boolean;
  toasts: Toast[];
  /** Presets the user added (e.g. imported from Hugging Face), persisted in localStorage. */
  userPresets: Preset[];

  setModule(side: Side, slot: SlotId, moduleId: string): void;
  setParam(side: Side, slot: SlotId, key: string, value: ParamValue): void;
  setModel(side: Side, patch: Partial<ModelDims>): void;
  setTraining(side: Side, patch: Partial<TrainingConfig>): void;
  loadPreset(side: Side, presetId: string): void;
  /** Add (or replace by id) a user preset, persist it, and load it into `side`. */
  addUserPreset(preset: Preset, side: Side): void;
  /** Delete a user preset; sides showing it keep their config as a custom one. */
  removeUserPreset(id: string): void;
  /** Reload the preset this side came from, discarding edits (no-op for custom / URL configs). */
  resetPreset(side: Side): void;
  /** Load the spec's A/B demo pair (Classic Baseline vs Frontier Showcase) and enter split mode. */
  loadAbDemo(): void;
  loadConfigs(input: { a: unknown; b?: unknown; ab?: AbMode; zoom?: ZoomLevel; micro?: MicroSlot; heat?: boolean }, source: string): void;
  swapAB(): void;
  copyAtoB(): void;
  setActiveSide(side: Side): void;
  setAbMode(mode: AbMode): void;
  cycleAbMode(): void;
  setZoom(zoom: ZoomLevel): void;
  setMicroSlot(slot: MicroSlot): void;
  select(slot: SlotId | null): void;
  /**
   * Select a slot and, when the current zoom doesn't show it, fly to the zoom that does (layer
   * first). In micro view a micro-capable slot becomes the close-up subject instead.
   */
  focusSlot(slot: SlotId | null): void;
  hover(slot: SlotId | null, side?: Side): void;
  /** Re-frame the camera on the current zoom level (also clears the selection). */
  reframe(): void;
  togglePlay(): void;
  setPlaying(playing: boolean): void;
  setSpeed(speed: number): void;
  toggleHeatmap(): void;
  setSidebarOpen(open: boolean): void;
  setTelemetryOpen(open: boolean): void;
  pushToast(kind: Toast['kind'], message: string): void;
  dismissToast(id: number): void;
}

let toastSeq = 1;

/** Below this width a split view collapses both side panels so each viewport keeps room. */
export const SPLIT_COLLAPSE_PX = 1500;

/** Panel state to apply when entering `mode`: split on a narrow window closes the side panels. */
function narrowSplit(mode: AbMode): Partial<Pick<AppState, 'sidebarOpen' | 'telemetryOpen'>> {
  const wide = typeof window !== 'undefined' ? window.innerWidth : 1600;
  return mode === 'split' && wide < SPLIT_COLLAPSE_PX ? { sidebarOpen: false, telemetryOpen: false } : {};
}

function presetConfig(id: string): ArchConfig {
  const p = getPreset(id) ?? PRESETS[0]!;
  return sanitizeConfig(p.config).config;
}

/** B for A/B: the preset's declared `abPartner`, else a copy of A (a "what-if" sandbox). */
function defaultB(aPresetId: string | null, a: ArchConfig): { config: ArchConfig; presetId: string | null } {
  const partner = aPresetId ? getPreset(aPresetId)?.abPartner : undefined;
  if (partner && getPreset(partner)) return { config: presetConfig(partner), presetId: partner };
  return { config: a, presetId: aPresetId };
}

function initialState() {
  const warnings: string[] = [];
  let a: ArchConfig;
  let b: ArchConfig;
  let ab: AbMode = 'off';
  let zoom: ZoomLevel = 'layer';
  let micro: MicroSlot = 'attention';
  let heat = false;
  let presetA: string | null = DEFAULT_PRESET_ID;
  let presetB: string | null = DEFAULT_PRESET_ID;
  const shared = typeof location !== 'undefined' ? decodeShared(location.hash) : null;
  if (shared) {
    const sa = sanitizeConfig(shared.a);
    a = sa.config;
    warnings.push(...sa.warnings);
    if (shared.b) {
      const sb = sanitizeConfig(shared.b);
      b = sb.config;
      warnings.push(...sb.warnings);
    } else b = a;
    ab = shared.ab;
    zoom = shared.zoom;
    micro = shared.micro ?? 'attention';
    heat = shared.heat ?? false;
    presetA = null;
    presetB = null;
  } else {
    a = presetConfig(DEFAULT_PRESET_ID);
    const d = defaultB(DEFAULT_PRESET_ID, a);
    b = d.config;
    presetB = d.presetId;
  }
  const wide = typeof window !== 'undefined' ? window.innerWidth : 1600;
  return { a, b, ab, zoom, micro, heat, presetA, presetB, warnings, sidebarOpen: wide >= 1024, telemetryOpen: wide >= 1440 };
}

const init = initialState();

function withSlot(cfg: ArchConfig, slot: SlotId, moduleId: string, params: ArchConfig['slots'][SlotId]['params']): ArchConfig {
  return { ...cfg, slots: { ...cfg.slots, [slot]: { moduleId, params } } };
}

export const useStore = create<AppState>()((set, get) => {
  /** Built-in or user preset by id. */
  const findPreset = (id: string): Preset | undefined => getPreset(id) ?? get().userPresets.find((p) => p.id === id);

  /** Apply an edit to one side; marks it non-pristine. */
  const edit = (side: Side, fn: (c: ArchConfig) => ArchConfig) =>
    set((s) => ({ configs: { ...s.configs, [side]: fn(s.configs[side]) }, pristine: { ...s.pristine, [side]: false } }));

  return {
    configs: { a: init.a, b: init.b },
    presetIds: { a: init.presetA, b: init.presetB },
    pristine: { a: init.presetA !== null, b: init.presetB !== null },
    activeSide: 'a',
    abMode: init.ab,
    zoom: init.zoom,
    flyNonce: 0,
    microSlot: init.micro,
    selectedSlot: null,
    hoveredSlot: null,
    hoveredSide: 'a',
    playing: true,
    speed: 1,
    heatmap: init.heat,
    sidebarOpen: init.sidebarOpen,
    telemetryOpen: init.telemetryOpen,
    toasts: init.warnings.map((m) => ({ id: toastSeq++, kind: 'warning' as const, message: m })),
    userPresets: typeof localStorage !== 'undefined' ? loadUserPresets() : [],

    setModule(side, slot, moduleId) {
      const mod = registry.get(moduleId);
      if (!mod) {
        get().pushToast('error', `Unknown module "${moduleId}"`);
        return;
      }
      let fabricNote: string | null = null;
      edit(side, (c) => {
        const old = c.slots[slot];
        if (old?.moduleId === moduleId) return c;
        const params = old ? carryOverParams(mod.schema, old.params) : defaultsOf(mod.schema);
        if (slot !== 'hardware') return withSlot(c, slot, moduleId, params);
        // A preset's $/hr override belongs to its accelerator — the new one starts on its registry price.
        let next = withSlot(c, slot, moduleId, normalizeParams(mod.schema, { ...params, pricePerHour: 0 }));
        // Follow the accelerator's native scale-out fabric (keeping NICs / oversubscription).
        const fabId = acceleratorById(moduleId)?.defaultFabricId;
        const fabMod = fabId ? registry.get(fabId) : undefined;
        if (fabId && fabMod && fabMod.meta.slot === 'fabric' && c.slots.fabric?.moduleId !== fabId) {
          const fabParams = c.slots.fabric ? carryOverParams(fabMod.schema, c.slots.fabric.params) : defaultsOf(fabMod.schema);
          next = withSlot(next, 'fabric', fabId, fabParams);
          fabricNote = `Switched fabric to ${fabMod.meta.name}`;
        }
        return next;
      });
      if (fabricNote) get().pushToast('info', fabricNote);
    },

    setParam(side, slot, key, value) {
      edit(side, (c) => {
        const sel = c.slots[slot];
        const mod = registry.get(sel.moduleId);
        const params = { ...sel.params, [key]: value };
        return withSlot(c, slot, sel.moduleId, mod ? normalizeParams(mod.schema, params) : params);
      });
    },

    setModel(side, patch) {
      edit(side, (c) => ({ ...c, model: { ...c.model, ...patch } }));
    },

    setTraining(side, patch) {
      edit(side, (c) => ({ ...c, training: { ...c.training, ...patch } }));
    },

    loadPreset(side, presetId) {
      const p = findPreset(presetId);
      if (!p) {
        get().pushToast('error', `Unknown preset "${presetId}"`);
        return;
      }
      const { config, warnings } = sanitizeConfig(p.config);
      set((s) => ({
        configs: { ...s.configs, [side]: config },
        presetIds: { ...s.presetIds, [side]: presetId },
        pristine: { ...s.pristine, [side]: true },
      }));
      warnings.forEach((w) => get().pushToast('warning', w));
      if (side === 'a' && p.abPartner && get().pristine.b) {
        const d = defaultB(presetId, config);
        set((s) => ({ configs: { ...s.configs, b: d.config }, presetIds: { ...s.presetIds, b: d.presetId } }));
      }
    },

    resetPreset(side) {
      const id = get().presetIds[side];
      if (!id) return;
      const p = findPreset(id);
      if (!p) return;
      const { config } = sanitizeConfig(p.config);
      set((s) => ({ configs: { ...s.configs, [side]: config }, pristine: { ...s.pristine, [side]: true } }));
      get().pushToast('info', `Reset ${side.toUpperCase()} to "${p.name}"`);
    },

    addUserPreset(preset, side) {
      const userPresets = [...get().userPresets.filter((p) => p.id !== preset.id), preset];
      saveUserPresets(userPresets);
      set({ userPresets });
      get().loadPreset(side, preset.id);
      set((s) => ({ flyNonce: s.flyNonce + 1, selectedSlot: null }));
    },

    removeUserPreset(id) {
      const p = get().userPresets.find((u) => u.id === id);
      if (!p) return;
      const userPresets = get().userPresets.filter((u) => u.id !== id);
      saveUserPresets(userPresets);
      set((s) => ({
        userPresets,
        presetIds: { a: s.presetIds.a === id ? null : s.presetIds.a, b: s.presetIds.b === id ? null : s.presetIds.b },
        pristine: { a: s.presetIds.a === id ? false : s.pristine.a, b: s.presetIds.b === id ? false : s.pristine.b },
      }));
      get().pushToast('info', `Removed preset "${p.name}"`);
    },

    loadAbDemo() {
      get().loadPreset('a', AB_DEMO.a);
      get().loadPreset('b', AB_DEMO.b);
      const mode = get().abMode === 'off' ? 'split' : get().abMode;
      set((s) => ({ abMode: mode, flyNonce: s.flyNonce + 1, ...narrowSplit(mode) }));
    },

    loadConfigs(input, source) {
      const sa = sanitizeConfig(input.a);
      const sb = input.b !== undefined ? sanitizeConfig(input.b) : null;
      set((s) => ({
        configs: { a: sa.config, b: sb ? sb.config : s.configs.b },
        presetIds: { a: null, b: sb ? null : s.presetIds.b },
        pristine: { a: false, b: sb ? false : s.pristine.b },
        abMode: input.ab ?? (sb ? s.abMode : s.abMode),
        zoom: input.zoom ?? s.zoom,
        microSlot: input.micro ?? s.microSlot,
        heatmap: input.heat ?? s.heatmap,
        flyNonce: s.flyNonce + 1,
        selectedSlot: null,
      }));
      [...sa.warnings, ...(sb?.warnings ?? [])].forEach((w) => get().pushToast('warning', w));
      get().pushToast('success', `Loaded configuration from ${source}`);
    },

    swapAB() {
      set((s) => ({
        configs: { a: s.configs.b, b: s.configs.a },
        presetIds: { a: s.presetIds.b, b: s.presetIds.a },
        pristine: { a: s.pristine.b, b: s.pristine.a },
      }));
    },

    copyAtoB() {
      set((s) => ({ configs: { ...s.configs, b: s.configs.a }, presetIds: { ...s.presetIds, b: s.presetIds.a }, pristine: { ...s.pristine, b: s.pristine.a } }));
    },

    setActiveSide(side) {
      if (get().activeSide !== side) set({ activeSide: side, selectedSlot: null });
    },

    setAbMode(mode) {
      set((s) => ({ abMode: mode, activeSide: mode === 'off' ? 'a' : s.activeSide, selectedSlot: mode === 'off' && s.activeSide === 'b' ? null : s.selectedSlot, ...(mode !== s.abMode ? narrowSplit(mode) : {}) }));
    },

    cycleAbMode() {
      const order: AbMode[] = ['off', 'split', 'ghost'];
      get().setAbMode(order[(order.indexOf(get().abMode) + 1) % order.length]!);
    },

    setZoom(zoom) {
      set((s) => ({ zoom, flyNonce: s.flyNonce + 1, hoveredSlot: null, selectedSlot: zoom === s.zoom ? s.selectedSlot : null }));
    },

    setMicroSlot(slot) {
      set((s) => {
        if (s.microSlot === slot) return {};
        return {
          microSlot: slot,
          // Re-frame onto the new close-up when it's on screen; drop a selection of another slot.
          flyNonce: s.zoom === 'micro' ? s.flyNonce + 1 : s.flyNonce,
          selectedSlot: s.selectedSlot && s.selectedSlot !== slot ? null : s.selectedSlot,
        };
      });
    },

    select(slot) {
      set({ selectedSlot: slot });
    },

    focusSlot(slot) {
      if (slot === null) {
        set({ selectedSlot: null });
        return;
      }
      const def = slotDef(slot);
      const home: ZoomLevel = def.views.includes('layer') ? 'layer' : def.views[0]!;
      set((s) => {
        if (s.zoom === 'micro') {
          if (MICRO_SLOTS.includes(slot as MicroSlot))
            return { microSlot: slot as MicroSlot, selectedSlot: slot, hoveredSlot: null, flyNonce: s.microSlot !== slot ? s.flyNonce + 1 : s.flyNonce };
          return { zoom: home, selectedSlot: slot, hoveredSlot: null, flyNonce: s.flyNonce + 1 };
        }
        if (def.views.includes(s.zoom)) return { selectedSlot: slot };
        return { zoom: home, selectedSlot: slot, hoveredSlot: null, flyNonce: s.flyNonce + 1 };
      });
    },

    hover(slot, side = 'a') {
      const s = get();
      if (s.hoveredSlot !== slot || s.hoveredSide !== side) set({ hoveredSlot: slot, hoveredSide: side });
    },

    reframe() {
      set((s) => ({ selectedSlot: null, flyNonce: s.flyNonce + 1 }));
    },

    togglePlay() {
      set((s) => ({ playing: !s.playing }));
    },

    setPlaying(playing) {
      set({ playing });
    },

    setSpeed(speed) {
      set({ speed });
    },

    toggleHeatmap() {
      set((s) => ({ heatmap: !s.heatmap }));
    },

    setSidebarOpen(open) {
      set({ sidebarOpen: open });
    },

    setTelemetryOpen(open) {
      set({ telemetryOpen: open });
    },

    pushToast(kind, message) {
      const id = toastSeq++;
      set((s) => ({ toasts: [...s.toasts.slice(-4), { id, kind, message }] }));
      setTimeout(() => get().dismissToast(id), kind === 'error' ? 7000 : 4500);
    },

    dismissToast(id) {
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
    },
  };
});

// Auto-dismiss toasts that were created during initial state construction.
for (const t of useStore.getState().toasts) setTimeout(() => useStore.getState().dismissToast(t.id), 6000);

/**
 * Zoom request from the HUD (keys 1–4, the zoom links): entering micro while a micro-capable slot is
 * selected makes that slot the close-up subject, so "4" on a selected MoE opens the MoE kernel.
 */
export function goToZoom(zoom: ZoomLevel): void {
  const st = useStore.getState();
  const sel = st.selectedSlot;
  if (zoom === 'micro' && sel && MICRO_SLOTS.includes(sel as MicroSlot)) st.setMicroSlot(sel as MicroSlot);
  st.setZoom(zoom);
}

/* ────────────────────────── URL hash sync ────────────────────────── */

/** Full state for JSON export (B only while A/B is on). */
export function currentShared(): SharedState {
  const s = useStore.getState();
  const shared: SharedState = { a: s.configs.a, ab: s.abMode, zoom: s.zoom, micro: s.microSlot, heat: s.heatmap };
  if (s.abMode !== 'off') shared.b = s.configs.b;
  return shared;
}

export function shareUrl(): string {
  return `${location.origin}${location.pathname}#${encodeSharedCompact(currentShared())}`;
}

let lastWrittenHash = '';

/** Install debounced hash writes + hashchange listener. Returns an unsubscribe function. */
export function installUrlSync(): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const unsub = useStore.subscribe((s, prev) => {
    if (s.configs === prev.configs && s.abMode === prev.abMode && s.zoom === prev.zoom && s.microSlot === prev.microSlot && s.heatmap === prev.heatmap) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      const hash = '#' + encodeSharedCompact(currentShared());
      if (hash !== location.hash) {
        lastWrittenHash = hash;
        history.replaceState(null, '', hash);
      }
    }, 400);
  });
  const onHash = () => {
    if (location.hash === lastWrittenHash) return;
    const d = decodeShared(location.hash);
    if (d) useStore.getState().loadConfigs(d, 'link');
  };
  window.addEventListener('hashchange', onHash);
  return () => {
    unsub();
    clearTimeout(timer);
    window.removeEventListener('hashchange', onHash);
  };
}
