import { useMemo, useSyncExternalStore, type ReactNode } from 'react';
import { SceneHtml } from './SceneHtml';
import { Box3, Vector3 } from 'three';
import type { SlotId, Vec3, VisualKeyItem } from '@/core/types';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { useStore, type Side } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { getMounted, mountedVersion, subscribeMounted } from './mounted';
import { useScene } from './sceneContext';
import { VIEW_ORIGIN } from './views';

const box = new Box3();

/** World-space anchor (bbox centre / top / bottom-front / radius) of a mounted slot visual, recomputed on rebuild. */
export function useSlotAnchor(side: Side, slot: SlotId | null): { center: Vector3; top: Vector3; bottom: Vector3; radius: number } | null {
  const version = useSyncExternalStore(subscribeMounted, mountedVersion);
  return useMemo(() => {
    if (!slot) return null;
    const e = getMounted(side, slot);
    if (!e) return null;
    const o = e.handle.object;
    o.updateWorldMatrix(true, true);
    box.setFromObject(o);
    if (box.isEmpty()) return null;
    const center = box.getCenter(new Vector3());
    const size = box.getSize(new Vector3());
    const radius = e.handle.radius ?? size.length() / 2;
    return { center, top: new Vector3(center.x, box.max.y, center.z), bottom: new Vector3(center.x, box.min.y, box.max.z), radius };
    // version: recompute whenever visuals are (re)mounted
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [side, slot, version]);
}

/** Two-digit index of a slot's tier, shared with the sidebar's tier badges ("04" = attention). */
const tierIndex = (slot: SlotId) => String(SLOTS.find((s) => s.id === slot)!.tier).padStart(2, '0');

/** Name tag above the hovered slot, on a short stem (only in the scene that owns the hover). */
export function HoverTooltip() {
  const scene = useScene();
  const hovered = useStore((s) => (s.hoveredSide === scene.side ? s.hoveredSlot : null));
  const selected = useStore((s) => (s.activeSide === scene.side ? s.selectedSlot : null));
  const config = useStore((s) => s.configs[scene.side]);
  const slot = hovered && hovered !== selected ? hovered : null;
  const anchor = useSlotAnchor(scene.side, slot);
  if (!slot || !anchor) return null;
  const mod = registry.get(config.slots[slot].moduleId);
  const def = SLOTS.find((s) => s.id === slot)!;
  return (
    <SceneHtml position={anchor.top} pointerEvents="none">
      <div className="lb-tooltip" style={{ ['--c' as string]: mod?.meta.color ?? '#8e948d' }}>
        <span className="lb-dot" />
        <span className="lb-callout-n">{tierIndex(slot)}</span>
        <span className="lb-muted">{def.label}</span>
        <b>{mod?.meta.name ?? config.slots[slot].moduleId}</b>
      </div>
    </SceneHtml>
  );
}

/**
 * Callout anchored in 3D: a dot on the anchor, a thin ink leader, then a card with the tier index,
 * the slot name and the module in bold. Clicking selects the slot; the selected one turns ink.
 */
export function SlotLabel({ slot, position, align = 'left', children }: { slot: SlotId; position: Vec3; align?: 'left' | 'right'; children?: ReactNode }) {
  const scene = useScene();
  const sel = useStore((s) => s.configs[scene.side].slots[slot]);
  const isSelected = useStore((s) => s.selectedSlot === slot && s.activeSide === scene.side);
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === slot)!;
  const color = mod?.meta.color ?? '#8e948d';
  return (
    <SceneHtml position={position as unknown as [number, number, number]}>
      <button
        type="button"
        className={`lb-scene-label ${align === 'right' ? 'lb-scene-label--right' : ''} ${isSelected ? 'is-selected' : ''}`}
        style={{ ['--c' as string]: color }}
        aria-pressed={isSelected}
        onPointerDown={(e) => e.stopPropagation()}
        onClick={(e) => {
          e.stopPropagation();
          const st = useStore.getState();
          st.setActiveSide(scene.side);
          st.select(slot);
        }}
      >
        <span className="lb-scene-label-k">
          <span className="lb-dot" />
          <span className="lb-callout-n">{tierIndex(slot)}</span>
          {def.label}
        </span>
        <span className="lb-scene-label-v">{mod?.meta.shortName ?? sel.moduleId}</span>
        {children}
      </button>
    </SceneHtml>
  );
}

/** Caption position (micro-group local) when no close-up is mounted (module without micro geometry). */
const FALLBACK_CAPTION_POS = new Vector3(0, -4.2, 0);
const MICRO_ORIGIN = new Vector3(...VIEW_ORIGIN.micro);

/** Caption under the micro-kernel close-up. */
export function MicroCaption() {
  const scene = useScene();
  const microSlot = useStore((s) => s.microSlot);
  const sel = useStore((s) => s.configs[scene.side].slots[microSlot]);
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === microSlot)!;
  const hasMicro = !!mod?.createMicroGeometry;
  // Hang the caption from the bottom-front edge of the mounted close-up (world space), so it never
  // covers geometry that reaches below a fixed line (e.g. the GQA mask tile under the KV bar).
  // Rendered inside the VIEW_ORIGIN.micro group, so convert the world-space anchor to local.
  const anchor = useSlotAnchor(scene.side, microSlot);
  const pos = useMemo(() => (anchor ? anchor.bottom.clone().sub(MICRO_ORIGIN) : FALLBACK_CAPTION_POS), [anchor]);
  const config = useStore((s) => s.configs[scene.side]);
  const sim = simulateSafe(config);
  let keys: VisualKeyItem[] = [];
  if (hasMicro && mod?.inspect && sim) {
    try {
      keys = mod.inspect(sel.params, sim.context, sim).visualKey?.slice(0, 4) ?? [];
    } catch {
      keys = [];
    }
  }
  return (
    <SceneHtml position={pos} pointerEvents="none" style={{ transform: 'translate3d(-50%, 14px, 0)' }}>
      <div className="lb-caption" style={{ ['--c' as string]: mod?.meta.color ?? '#8e948d' }}>
        <div className="lb-muted">
          <span className="lb-callout-n">{tierIndex(microSlot)}</span>
          {def.label} · micro-kernel
        </div>
        <div className="lb-caption-v">
          <span className="lb-dot" />
          {mod?.meta.name ?? sel.moduleId}
        </div>
        {keys.length > 0 && (
          <div className="lb-micro-key">
            {keys.map((k, i) => (
              <span key={i} title={k.detail}>
                <span className="lb-dot" style={{ ['--c' as string]: k.swatch }} />
                {k.label}
              </span>
            ))}
          </div>
        )}
        {!hasMicro && <div className="lb-muted">No close-up available for this module</div>}
      </div>
    </SceneHtml>
  );
}
