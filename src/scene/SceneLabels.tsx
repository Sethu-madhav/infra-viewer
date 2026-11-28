import { useMemo, useRef, useSyncExternalStore, type ReactNode } from 'react';
import { SceneHtml } from './SceneHtml';
import { Box3, Vector3 } from 'three';
import type { SlotId, Vec3, VisualKeyItem } from '@/core/types';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { allMounted, getMounted, mountedVersion, subscribeMounted } from './mounted';
import { VIEW_ORIGIN } from './views';
import { solidBox, surfacePoint } from './calloutAnchor';

const box = new Box3();

/** World-space anchor (bbox centre / top / bottom-front / radius) of a mounted slot visual, recomputed on rebuild. */
export function useSlotAnchor(slot: SlotId | null): { center: Vector3; top: Vector3; bottom: Vector3; radius: number } | null {
  const version = useSyncExternalStore(subscribeMounted, mountedVersion);
  return useMemo(() => {
    if (!slot) return null;
    const e = getMounted(slot);
    if (!e) return null;
    // Solid meshes only: a visual's invisible pick plane is wider than the model and would push the
    // box (and the tooltip / inspect card hung off it) out into empty space.
    solidBox(e.handle.object, box);
    if (box.isEmpty()) return null;
    const center = box.getCenter(new Vector3());
    const size = box.getSize(new Vector3());
    const radius = e.handle.radius ?? size.length() / 2;
    return { center, top: new Vector3(center.x, box.max.y, center.z), bottom: new Vector3(center.x, box.min.y, box.max.z), radius };
    // version: recompute whenever visuals are (re)mounted
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [slot, version]);
}

/** Two-digit index of a slot's tier, shared with the sidebar's tier badges ("04" = attention). */
const tierIndex = (slot: SlotId) => String(SLOTS.find((s) => s.id === slot)!.tier).padStart(2, '0');

/** Name tag above the hovered slot, on a short stem. */
export function HoverTooltip() {
  const hovered = useStore((s) => s.hoveredSlot);
  const selected = useStore((s) => s.selectedSlot);
  const config = useStore((s) => s.config);
  const slot = hovered && hovered !== selected ? hovered : null;
  const anchor = useSlotAnchor(slot);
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
 * Pin for a callout, in the parent group's local space: where the sight line from `eye` to `aim`
 * first meets the slot's mounted visual (so the pin is on the module, on its camera-facing side),
 * recomputed whenever visuals are (re)mounted. Falls back to `aim` before the visual mounts.
 */
export function useSurfacePin(slot: SlotId, aim: Vec3, eye: Vec3, origin: Vec3): Vector3 {
  const version = useSyncExternalStore(subscribeMounted, mountedVersion);
  const [ax, ay, az] = aim;
  const [ex, ey, ez] = eye;
  const [ox, oy, oz] = origin;
  return useMemo(() => {
    const local = new Vector3(ax, ay, az);
    const e = getMounted(slot);
    if (!e) return local;
    const o = new Vector3(ox, oy, oz);
    const others = allMounted().map((m) => m.handle.object);
    const hit = surfacePoint(e.handle.object, local.clone().add(o), new Vector3(ex, ey, ez).add(o), others);
    return hit ? hit.sub(o) : local;
    // version: recompute whenever visuals are (re)mounted
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [slot, ax, ay, az, ex, ey, ez, ox, oy, oz, version]);
}

/**
 * Callout: a pin on the module's surface, a thin ink leader, then a card (tier index · slot name,
 * module in bold) standing in open space at `card`. Both ends are projected every frame, so the
 * leader stays attached while the camera orbits. Clicking selects the slot; the selected one turns ink.
 * In compact mode the card is a one-line chip (dot + module) that opens to the full card on hover,
 * keyboard focus or selection.
 */
export function SlotLabel({
  slot,
  card,
  pin,
  align = 'left',
  children,
}: {
  slot: SlotId;
  card: Vec3;
  pin: Vector3;
  align?: 'left' | 'right';
  children?: ReactNode;
}) {
  const sel = useStore((s) => s.config.slots[slot]);
  const isSelected = useStore((s) => s.selectedSlot === slot);
  const compact = useStore((s) => s.labelsCompact);
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === slot)!;
  const color = mod?.meta.color ?? '#8e948d';
  const leader = useRef<HTMLSpanElement>(null);
  const dot = useRef<HTMLSpanElement>(null);
  const last = useRef('');
  // Leader from the card's near edge (the wrapper origin) to the projected pin.
  const place = (_el: HTMLDivElement, x: number, y: number, tx: number, ty: number) => {
    const dx = tx - x, dy = ty - y;
    const key = `${dx.toFixed(1)},${dy.toFixed(1)}`;
    if (key === last.current || !leader.current || !dot.current) return;
    last.current = key;
    leader.current.style.width = `${Math.hypot(dx, dy).toFixed(1)}px`;
    leader.current.style.transform = `rotate(${Math.atan2(dy, dx).toFixed(4)}rad)`;
    dot.current.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
  };
  return (
    <SceneHtml position={card as unknown as [number, number, number]} target={pin} onFrame={place}>
      <span ref={leader} className="lb-callout-leader" aria-hidden="true" />
      <span ref={dot} className="lb-callout-pin" aria-hidden="true" />
      <button
        type="button"
        className={`lb-scene-label ${align === 'right' ? 'lb-scene-label--right' : ''} ${isSelected ? 'is-selected' : ''} ${compact ? 'is-compact' : ''}`}
        style={{ ['--c' as string]: color }}
        aria-pressed={isSelected}
        aria-label={`${def.label}: ${mod?.meta.shortName ?? sel.moduleId}`}
        onPointerDown={(e) => e.stopPropagation()}
        onClick={(e) => {
          e.stopPropagation();
          useStore.getState().select(slot);
        }}
      >
        <span className="lb-scene-label-kwrap">
          <span className="lb-scene-label-k">
            <span className="lb-dot" />
            <span className="lb-callout-n">{tierIndex(slot)}</span>
            {def.label}
          </span>
        </span>
        <span className="lb-scene-label-v">
          <span className="lb-dot lb-scene-label-chip" />
          {mod?.meta.shortName ?? sel.moduleId}
        </span>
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
  const microSlot = useStore((s) => s.microSlot);
  const sel = useStore((s) => s.config.slots[microSlot]);
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === microSlot)!;
  const hasMicro = !!mod?.createMicroGeometry;
  // Hang the caption from the bottom-front edge of the mounted close-up (world space), so it never
  // covers geometry that reaches below a fixed line (e.g. the GQA mask tile under the KV bar).
  // Rendered inside the VIEW_ORIGIN.micro group, so convert the world-space anchor to local.
  const anchor = useSlotAnchor(microSlot);
  const pos = useMemo(() => (anchor ? anchor.bottom.clone().sub(MICRO_ORIGIN) : FALLBACK_CAPTION_POS), [anchor]);
  const config = useStore((s) => s.config);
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
