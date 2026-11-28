import { create } from 'zustand';
import type { ArchConfig, ModelDims, ParamValue, SlotId, TrainingConfig, ZoomLevel } from '@/core/types';
import { registry } from '@/core/registry';
import { slotDef } from '@/core/slots';
import { carryOverParams, defaultsOf, normalizeParams } from '@/core/defineModule';
import { acceleratorById } from '@/data/registries/accelerators';
import { DEFAULT_PRESET_ID, PRESETS, getPreset } from './presets';
import { sanitizeConfig } from './sanitize';
import { loadUserPresets, saveUserPresets } from './userPresets';
import type { Preset } from '@/data/presets';
import { decodeShared, encodeSharedCompact, type SharedState } from './url';

export type MicroSlot = 'embedding' | 'posenc' | 'norm' | 'attention' | 'kernel' | 'ffn';
export const MICRO_SLOTS: readonly MicroSlot[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn'];
export const ZOOM_LEVELS: readonly ZoomLevel[] = ['cluster', 'stack', 'layer', 'micro'];
/** Speed choices as shown in the HUD; 1× is the base pace. */
export const SPEEDS: readonly number[] = [0.5, 0.75, 1, 1.25, 1.5, 2, 4, 8, 16];
/** Real playback multiplier behind a 1× label: the labelled speed × this drives the clock and the visuals. */
export const SPEED_SCALE = 0.5;

const LABELS_KEY = 'lb.labels';

function readLabelsCompact(): boolean {
  try {
    return typeof localStorage !== 'undefined' && localStorage.getItem(LABELS_KEY) === 'compact';
  } catch {
    return false;
  }
}

export interface Toast {
  id: number;
  kind: 'info' | 'success' | 'warning' | 'error';
  message: string;
}

export interface AppState {
  config: ArchConfig;
  /** Preset the config was loaded from (null = custom / URL). */
  presetId: string | null;
  /** True until the config is edited after loading a preset. */
  pristine: boolean;
  zoom: ZoomLevel;
  /** Incremented on every zoom request so re-pressing the same level re-frames the camera. */
  flyNonce: number;
  microSlot: MicroSlot;
  selectedSlot: SlotId | null;
  hoveredSlot: SlotId | null;
  playing: boolean;
  speed: number;
  heatmap: boolean;
  /** Layer-view callouts shrink to a one-line chip (module name) and open up on hover. Per viewer. */
  labelsCompact: boolean;
  sidebarOpen: boolean;
  telemetryOpen: boolean;
  toasts: Toast[];
  /** Presets the user added (e.g. imported from Hugging Face), persisted in localStorage. */
  userPresets: Preset[];

  setModule(slot: SlotId, moduleId: string): void;
  setParam(slot: SlotId, key: string, value: ParamValue): void;
  setModel(patch: Partial<ModelDims>): void;
  setTraining(patch: Partial<TrainingConfig>): void;
  loadPreset(presetId: string): void;
  /** Add (or replace by id) a user preset, persist it, and load it. */
  addUserPreset(preset: Preset): void;
  /** Delete a user preset; if currently shown, keep its config as a custom one. */
  removeUserPreset(id: string): void;
  /** Reload the preset this config came from, discarding edits (no-op for custom / URL configs). */
  resetPreset(): void;
  loadConfig(input: { a: unknown; zoom?: ZoomLevel; micro?: MicroSlot; heat?: boolean }, source: string): void;
  setZoom(zoom: ZoomLevel): void;
  setMicroSlot(slot: MicroSlot): void;
  select(slot: SlotId | null): void;
  /**
   * Select a slot and, when the current zoom doesn't show it, fly to the zoom that does (layer
   * first). In micro view a micro-capable slot becomes the close-up subject instead.
   */
  focusSlot(slot: SlotId | null): void;
  hover(slot: SlotId | null): void;
  /** Re-frame the camera on the current zoom level (also clears the selection). */
  reframe(): void;
  togglePlay(): void;
  setPlaying(playing: boolean): void;
  setSpeed(speed: number): void;
  toggleHeatmap(): void;
  toggleLabelsCompact(): void;
  setSidebarOpen(open: boolean): void;
  setTelemetryOpen(open: boolean): void;
  pushToast(kind: Toast['kind'], message: string): void;
  dismissToast(id: number): void;
}

let toastSeq = 1;

function presetConfig(id: string): ArchConfig {
  const p = getPreset(id) ?? PRESETS[0]!;
  return sanitizeConfig(p.config).config;
}

function initialState() {
  const warnings: string[] = [];
  let config: ArchConfig;
  let zoom: ZoomLevel = 'layer';
  let micro: MicroSlot = 'attention';
  let heat = false;
  let presetId: string | null = DEFAULT_PRESET_ID;
  const shared = typeof location !== 'undefined' ? decodeShared(location.hash) : null;
  if (shared) {
    const sa = sanitizeConfig(shared.a);
    config = sa.config;
    warnings.push(...sa.warnings);
    zoom = shared.zoom;
    micro = shared.micro ?? 'attention';
    heat = shared.heat ?? false;
    presetId = null;
  } else {
    config = presetConfig(DEFAULT_PRESET_ID);
  }
  const wide = typeof window !== 'undefined' ? window.innerWidth : 1600;
  return { config, zoom, micro, heat, presetId, warnings, sidebarOpen: wide >= 1024, telemetryOpen: wide >= 1440 };
}

const init = initialState();

function withSlot(cfg: ArchConfig, slot: SlotId, moduleId: string, params: ArchConfig['slots'][SlotId]['params']): ArchConfig {
  return { ...cfg, slots: { ...cfg.slots, [slot]: { moduleId, params } } };
}

export const useStore = create<AppState>()((set, get) => {
  /** Built-in or user preset by id. */
  const findPreset = (id: string): Preset | undefined => getPreset(id) ?? get().userPresets.find((p) => p.id === id);

  /** Apply an edit to the active config; marks it non-pristine. */
  const edit = (fn: (c: ArchConfig) => ArchConfig) => set((s) => ({ config: fn(s.config), pristine: false }));

  return {
    config: init.config,
    presetId: init.presetId,
    pristine: init.presetId !== null,
    zoom: init.zoom,
    flyNonce: 0,
    microSlot: init.micro,
    selectedSlot: null,
    hoveredSlot: null,
    playing: true,
    speed: 1,
    heatmap: init.heat,
    labelsCompact: readLabelsCompact(),
    sidebarOpen: init.sidebarOpen,
    telemetryOpen: init.telemetryOpen,
    toasts: init.warnings.map((m) => ({ id: toastSeq++, kind: 'warning' as const, message: m })),
    userPresets: typeof localStorage !== 'undefined' ? loadUserPresets() : [],

    setModule(slot, moduleId) {
      const mod = registry.get(moduleId);
      if (!mod) {
        get().pushToast('error', `Unknown module "${moduleId}"`);
        return;
      }
      let fabricNote: string | null = null;
      edit((c) => {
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

    setParam(slot, key, value) {
      edit((c) => {
        const sel = c.slots[slot];
        const mod = registry.get(sel.moduleId);
        const params = { ...sel.params, [key]: value };
        return withSlot(c, slot, sel.moduleId, mod ? normalizeParams(mod.schema, params) : params);
      });
    },

    setModel(patch) {
      edit((c) => ({ ...c, model: { ...c.model, ...patch } }));
    },

    setTraining(patch) {
      edit((c) => ({ ...c, training: { ...c.training, ...patch } }));
    },

    loadPreset(presetId) {
      const p = findPreset(presetId);
      if (!p) {
        get().pushToast('error', `Unknown preset "${presetId}"`);
        return;
      }
      const { config, warnings } = sanitizeConfig(p.config);
      set({ config, presetId, pristine: true });
      warnings.forEach((w) => get().pushToast('warning', w));
    },

    resetPreset() {
      const id = get().presetId;
      if (!id) return;
      const p = findPreset(id);
      if (!p) return;
      const { config } = sanitizeConfig(p.config);
      set({ config, pristine: true });
      get().pushToast('info', `Reset to "${p.name}"`);
    },

    addUserPreset(preset) {
      const userPresets = [...get().userPresets.filter((p) => p.id !== preset.id), preset];
      saveUserPresets(userPresets);
      set({ userPresets });
      get().loadPreset(preset.id);
      set((s) => ({ flyNonce: s.flyNonce + 1, selectedSlot: null }));
    },

    removeUserPreset(id) {
      const p = get().userPresets.find((u) => u.id === id);
      if (!p) return;
      const userPresets = get().userPresets.filter((u) => u.id !== id);
      saveUserPresets(userPresets);
      set((s) => ({
        userPresets,
        presetId: s.presetId === id ? null : s.presetId,
        pristine: s.presetId === id ? false : s.pristine,
      }));
      get().pushToast('info', `Removed preset "${p.name}"`);
    },

    loadConfig(input, source) {
      const sa = sanitizeConfig(input.a);
      set((s) => ({
        config: sa.config,
        presetId: null,
        pristine: false,
        zoom: input.zoom ?? s.zoom,
        microSlot: input.micro ?? s.microSlot,
        heatmap: input.heat ?? s.heatmap,
        flyNonce: s.flyNonce + 1,
        selectedSlot: null,
      }));
      sa.warnings.forEach((w) => get().pushToast('warning', w));
      get().pushToast('success', `Loaded configuration from ${source}`);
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

    hover(slot) {
      if (get().hoveredSlot !== slot) set({ hoveredSlot: slot });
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

    toggleLabelsCompact() {
      const labelsCompact = !get().labelsCompact;
      set({ labelsCompact });
      try {
        localStorage.setItem(LABELS_KEY, labelsCompact ? 'compact' : 'full');
      } catch {
        // storage unavailable (private mode): the toggle still works for this session
      }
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

/** Full state for JSON export. */
export function currentShared(): SharedState {
  const s = useStore.getState();
  return { a: s.config, zoom: s.zoom, micro: s.microSlot, heat: s.heatmap };
}

export function shareUrl(): string {
  return `${location.origin}${location.pathname}#${encodeSharedCompact(currentShared())}`;
}

let lastWrittenHash = '';

/** Install debounced hash writes + hashchange listener. Returns an unsubscribe function. */
export function installUrlSync(): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const unsub = useStore.subscribe((s, prev) => {
    if (s.config === prev.config && s.zoom === prev.zoom && s.microSlot === prev.microSlot && s.heatmap === prev.heatmap) return;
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
    if (d) useStore.getState().loadConfig(d, 'link');
  };
  window.addEventListener('hashchange', onHash);
  return () => {
    unsub();
    clearTimeout(timer);
    window.removeEventListener('hashchange', onHash);
  };
}
