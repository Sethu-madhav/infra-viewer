import { useLayoutEffect, useMemo, useRef } from 'react';
import type { ThreeEvent } from '@react-three/fiber';
import type { Group, Material, Mesh } from 'three';
import type { ModuleSelection, SlotId, Vec3, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { registry } from '@/core/registry';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from '@/visuals/theme';
import { enableShadows } from '@/visuals/lib/shadows';
import { GHOST_OPACITY } from '@/visuals/lib/heat';
import { useStore } from '@/state/store';
import { registerMounted, unregisterMounted } from './mounted';
import { useScene, type RuntimeEntry } from './sceneContext';

interface Props {
  slot: SlotId;
  selection: ModuleSelection;
  view: ZoomLevel;
  position: Vec3;
  /** Uniform scale of the mounted object (layer view docks the posenc visual smaller). */
  scale?: number;
  /** Extra structural-equality key components that should trigger a rebuild. */
  depsKey?: string;
}

const warned = new Set<string>();
function warnOnce(key: string, msg: string, err?: unknown) {
  if (warned.has(key)) return;
  warned.add(key);
  console.warn(`[LatentBlocks] ${msg}`, err ?? '');
}

/**
 * Ghost (B overlay) rendering: side-B tint via the visual's `uGhost` uniform / HeatFx, then every
 * material translucent with depthWrite=false so A stays readable through it.
 */
function ghostify(handle: VisualHandle) {
  handle.setGhost?.(true);
  handle.object.traverse((o) => {
    const mat = (o as Mesh).material as Material | Material[] | undefined;
    if (!mat) return;
    for (const m of Array.isArray(mat) ? mat : [mat]) {
      m.transparent = true;
      m.opacity = Math.min(m.opacity, 1) * GHOST_OPACITY;
      m.depthWrite = false;
    }
    o.renderOrder = 10;
    o.raycast = () => {};
  });
}

/**
 * Mounts one slot's visual imperatively. Rebuilds ONLY when module id / params / view (and
 * `depsKey`) change — structural key — and disposes the previous handle on swap & unmount.
 */
export function SlotVisual({ slot, selection, view, position, scale = 1, depsKey = '' }: Props) {
  const scene = useScene();
  const group = useRef<Group>(null);
  const key = useMemo(() => JSON.stringify([selection.moduleId, selection.params, view, depsKey]), [selection, view, depsKey]);

  useLayoutEffect(() => {
    const g = group.current;
    const mod = registry.get(selection.moduleId);
    if (!g || !mod) return;
    const build = view === 'micro' ? mod.createMicroGeometry : mod.createGeometry;
    if (!build) return;
    const ctx: VisualBuildContext = {
      theme: THEME,
      view,
      slot,
      config: scene.config.current,
      sim: scene.sim.current,
      anchors: LAYER_ANCHORS,
      quality: scene.quality,
    };
    let handle: VisualHandle;
    try {
      handle = build.call(mod, selection.params, THEME, ctx);
    } catch (err) {
      warnOnce(`${mod.meta.id}:${view}`, `createGeometry failed for "${mod.meta.id}" (${view})`, err);
      return;
    }
    handle.object.userData.slot = slot;
    if (scene.ghost) ghostify(handle);
    enableShadows(handle.object);
    g.add(handle.object);
    const entry: RuntimeEntry = { side: scene.side, slot, handle, ghost: scene.ghost };
    scene.entries.add(entry);
    registerMounted(entry);
    return () => {
      g.remove(handle.object);
      scene.entries.delete(entry);
      unregisterMounted(entry);
      try {
        handle.dispose();
      } catch (err) {
        warnOnce(`${mod.meta.id}:dispose`, `dispose failed for "${mod.meta.id}"`, err);
      }
    };
    // `key` captures module id + params + view + depsKey structurally.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, scene]);

  const interactive = !scene.ghost;
  const handlers = interactive
    ? {
        onPointerOver: (e: ThreeEvent<PointerEvent>) => {
          e.stopPropagation();
          useStore.getState().hover(slot, scene.side);
          document.body.style.cursor = 'pointer';
        },
        onPointerOut: (_e: ThreeEvent<PointerEvent>) => {
          const st = useStore.getState();
          if (st.hoveredSlot === slot) st.hover(null, scene.side);
          document.body.style.cursor = '';
        },
        onClick: (e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          const st = useStore.getState();
          st.setActiveSide(scene.side);
          st.select(slot);
        },
        // Double-click a node in the cluster view to drill into the Model Stack it trains.
        ...(view === 'cluster'
          ? {
              onDoubleClick: (e: ThreeEvent<MouseEvent>) => {
                e.stopPropagation();
                const st = useStore.getState();
                st.setActiveSide(scene.side);
                st.setZoom('stack');
              },
            }
          : {}),
      }
    : {};

  return <group ref={group} position={position as unknown as [number, number, number]} scale={scale} userData={{ slot }} {...handlers} />;
}
