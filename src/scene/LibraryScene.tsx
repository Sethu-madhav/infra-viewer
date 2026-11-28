import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { Box3, Matrix4, Vector3, type Group } from 'three';
import type { AtomicModule, FrameState, Params, SlotBottleneck, VisualHandle, VisualKeyItem } from '@/core/types';
import { registry } from '@/core/registry';
import { LAYER_ANCHORS, slotDef } from '@/core/slots';
import { THEME } from '@/visuals/theme';
import { enableShadows } from '@/visuals/lib/shadows';
import { SPEED_SCALE, useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { clock } from '@/state/clock';
import { useLibrary, useLibraryShown } from '@/state/library';
import { defaultView, effectiveView, gridPositions, libraryParams, sandboxConfig, sculptureZoom, type LibraryView } from '@/library/sandbox';
import { useStageTone } from '@/ui/stage';
import { cam, flyTo, stageHalfTans } from './CameraRig';
import { visibleBounds } from './bounds';
import { SceneHtml } from './SceneHtml';

/**
 * Module library stage: one module on its own (at its natural size), or a whole group laid out on
 * a grid, each piece scaled to the same footprint so a cluster and a norm kernel sit side by side.
 * Every visual is built against the library sandbox config (src/library/sandbox.ts), never the
 * architecture in the main view.
 */

const IDLE: SlotBottleneck = { kind: 'idle', score: 0 };
/** Grid cell: each group member is scaled so its largest extent is CELL (on the sandbox's grid pitch). */
const CELL = 8;

interface Entry {
  id: string;
  handle: VisualHandle;
  broken?: boolean;
}

interface Runtime {
  entries: Set<Entry>;
  /** Module under the pointer (group view); read every frame, so not React state. */
  hovered: { id: string | null };
}

function makeFrame(): FrameState {
  return {
    time: 0,
    dt: 0,
    phase: 'forward',
    phaseT: 0,
    stepT: 0,
    stepIndex: 0,
    playing: true,
    heatmap: false,
    severity: IDLE,
    heatColor: THEME.bottleneck.idle,
    hovered: false,
    selected: false,
  };
}

/** The library's frame loop: advances the shared clock and animates every mounted piece. */
function LibraryDriver({ rt }: { rt: Runtime }) {
  const frame = useMemo(makeFrame, []);
  const night = useRef(false);
  night.current = useStageTone() === 'night';
  useFrame((state, dt) => {
    clock.tick(performance.now());
    const st = useStore.getState();
    frame.time = state.clock.elapsedTime;
    frame.dt = dt;
    clock.phaseInto(frame);
    frame.playing = st.playing;
    frame.heatmap = false;
    frame.speed = st.speed * SPEED_SCALE;
    frame.stepRate = 1;
    frame.night = night.current;
    for (const e of rt.entries) {
      if (e.broken || !e.handle.update) continue;
      frame.hovered = rt.hovered.id === e.id;
      try {
        e.handle.update(frame);
      } catch (err) {
        e.broken = true;
        console.warn(`[LatentBlocks] update() failed for library module ${e.id}; visual frozen`, err);
      }
    }
    frame.hovered = false;
  });
  return null;
}

const tmpBox = new Box3();
const tmpSize = new Vector3();
const tmpCenter = new Vector3();
const tmpInv = new Matrix4();

interface Fit {
  /** Footprint after recentring / scaling, in the item's local frame. */
  halfW: number;
  halfD: number;
  height: number;
}

interface ItemProps {
  mod: AtomicModule;
  params: Params;
  view: LibraryView;
  position: [number, number, number];
  /** Scale the piece so its largest extent is this (group view); natural size when omitted. */
  cell?: number;
  rt: Runtime;
  quality: 'high' | 'low';
  pickable: boolean;
  onFit?: (id: string, fit: Fit) => void;
}

/**
 * One module's visual, built imperatively (like SlotVisual) and rebuilt only when its params or
 * view change. Its bounds are measured once after the build to stand it on the floor, centred on
 * its grid cell.
 */
function LibraryItem({ mod, params, view, position, cell, rt, quality, pickable, onFit }: ItemProps) {
  const outer = useRef<Group>(null);
  const inner = useRef<Group>(null);
  const config = useMemo(() => sandboxConfig(mod, params), [mod, params]);
  const key = useMemo(() => JSON.stringify([mod.meta.id, params, view, cell ?? 0]), [mod, params, view, cell]);
  const onFitRef = useRef(onFit);
  onFitRef.current = onFit;

  useLayoutEffect(() => {
    const o = outer.current;
    const g = inner.current;
    if (!o || !g) return;
    const build = view === 'micro' ? mod.createMicroGeometry : mod.createGeometry;
    if (!build) return;
    const sim = simulateSafe(config);
    let handle: VisualHandle;
    try {
      handle = build.call(mod, params, THEME, {
        theme: THEME,
        view: view === 'micro' ? 'micro' : sculptureZoom(mod.meta.slot),
        slot: mod.meta.slot,
        config,
        sim,
        anchors: LAYER_ANCHORS,
        quality,
      });
    } catch (err) {
      console.warn(`[LatentBlocks] library build failed for "${mod.meta.id}" (${view})`, err);
      return;
    }
    enableShadows(handle.object);
    g.position.set(0, 0, 0);
    g.scale.setScalar(1);
    g.add(handle.object);
    // Measure in the outer group's frame, then stand the piece on the floor, centred.
    o.updateWorldMatrix(true, true);
    // Visible geometry only: selection halos and pick targets would otherwise inflate the footprint.
    visibleBounds(handle.object, tmpBox);
    if (tmpBox.isEmpty()) tmpBox.setFromObject(handle.object);
    tmpBox.applyMatrix4(tmpInv.copy(o.matrixWorld).invert());
    if (!tmpBox.isEmpty()) {
      tmpBox.getSize(tmpSize);
      tmpBox.getCenter(tmpCenter);
      const s = cell ? cell / Math.max(1e-3, tmpSize.x, tmpSize.y, tmpSize.z) : 1;
      g.scale.setScalar(s);
      g.position.set(-tmpCenter.x * s, -tmpBox.min.y * s, -tmpCenter.z * s);
      onFitRef.current?.(mod.meta.id, { halfW: (tmpSize.x * s) / 2, halfD: (tmpSize.z * s) / 2, height: tmpSize.y * s });
    }
    const entry: Entry = { id: mod.meta.id, handle };
    rt.entries.add(entry);
    return () => {
      g.remove(handle.object);
      rt.entries.delete(entry);
      if (rt.hovered.id === mod.meta.id) rt.hovered.id = null;
      try {
        handle.dispose();
      } catch (err) {
        console.warn(`[LatentBlocks] dispose failed for "${mod.meta.id}"`, err);
      }
    };
    // `key` captures module + params + view + cell structurally; config follows params.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, rt, quality]);

  const handlers = pickable
    ? {
        onPointerOver: (e: ThreeEvent<PointerEvent>) => {
          e.stopPropagation();
          rt.hovered.id = mod.meta.id;
          document.body.style.cursor = 'pointer';
        },
        onPointerOut: () => {
          if (rt.hovered.id === mod.meta.id) rt.hovered.id = null;
          document.body.style.cursor = '';
        },
        onClick: (e: ThreeEvent<MouseEvent>) => {
          e.stopPropagation();
          document.body.style.cursor = '';
          useLibrary.getState().selectModule(mod.meta.id);
        },
      }
    : {};
  return (
    <group ref={outer} position={position} {...handlers}>
      <group ref={inner} />
    </group>
  );
}

/** Caption under a single module: its name, which view this is, and how to read it. */
function SoloCaption({ mod, params, view, fit }: { mod: AtomicModule; params: Params; view: LibraryView; fit: Fit | undefined }) {
  const keys = useMemo<VisualKeyItem[]>(() => {
    const config = sandboxConfig(mod, params);
    const sim = simulateSafe(config);
    if (!mod.inspect || !sim) return [];
    try {
      return mod.inspect(params, sim.context, sim).visualKey?.slice(0, 4) ?? [];
    } catch {
      return [];
    }
  }, [mod, params]);
  const pos: [number, number, number] = [0, 0, (fit?.halfD ?? 3) + 0.4];
  return (
    <SceneHtml position={pos} pointerEvents="none" style={{ transform: 'translate3d(-50%, 14px, 0)' }}>
      <div className="lb-caption" style={{ ['--c' as string]: mod.meta.color }}>
        <div className="lb-muted">
          {slotDef(mod.meta.slot).label} · {view === 'micro' ? 'close-up kernel' : 'sculpture'}
        </div>
        <div className="lb-caption-v">
          <span className="lb-dot" />
          {mod.meta.name}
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
      </div>
    </SceneHtml>
  );
}

/** Name tag in front of a group member; clicking it opens the module on its own. */
function ItemTag({ mod, at, fit, compact }: { mod: AtomicModule; at: [number, number, number]; fit: Fit | undefined; compact: boolean }) {
  const pos: [number, number, number] = [at[0], 0, at[2] + (fit?.halfD ?? CELL / 2) + 0.3];
  return (
    <SceneHtml position={pos} style={{ transform: 'translate3d(-50%, 10px, 0)' }}>
      <button type="button" className="lb-caption lb-caption--pick" style={{ ['--c' as string]: mod.meta.color }} onClick={() => useLibrary.getState().selectModule(mod.meta.id)} title={`Open ${mod.meta.name} on its own`}>
        <span className="lb-caption-v">
          <span className="lb-dot" />
          {mod.meta.shortName}
        </span>
        {!compact && <span className="lb-muted">{mod.meta.name}</span>}
      </button>
    </SceneHtml>
  );
}

const BOX_CORNERS = [0, 1, 2, 3, 4, 5, 6, 7].map(() => new Vector3());

/**
 * Camera distance from `target` along `dir` at which every corner of `box` projects inside the
 * stage (half-tangents tanH / tanV). Exact for the box, so a wide, flat grid of pieces fills the
 * stage between the panels instead of being fitted by its (much rounder) bounding sphere.
 */
function fitDistance(box: Box3, target: Vector3, dir: Vector3, tanH: number, tanV: number): number {
  const right = new Vector3().crossVectors(new Vector3(0, 1, 0), dir).normalize();
  if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
  const up = new Vector3().crossVectors(dir, right).normalize();
  const { min, max } = box;
  let d = 2;
  BOX_CORNERS.forEach((c, i) => {
    c.set(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z).sub(target);
    const toward = c.dot(dir);
    d = Math.max(d, toward + Math.abs(c.dot(right)) / tanH, toward + Math.abs(c.dot(up)) / tanV);
  });
  return d;
}

/** Frames the camera on the mounted pieces whenever the selection or view changes. */
function LibraryCamera({ rt }: { rt: Runtime }) {
  const flyNonce = useLibrary((s) => s.flyNonce);
  const size = useThree((s) => s.size);
  const sizeRef = useRef(size);
  sizeRef.current = size;
  useEffect(() => {
    const fit = () => {
      const box = new Box3();
      for (const e of rt.entries) box.union(visibleBounds(e.handle.object, tmpBox));
      if (box.isEmpty()) return;
      const group = rt.entries.size > 1;
      const { width, height } = sizeRef.current;
      const { indexOpen, infoOpen } = useLibrary.getState();
      const dir = new Vector3(group ? 0.2 : 0.42, group ? 0.78 : 0.4, 1).normalize();
      const tans = stageHalfTans(width, height, indexOpen, infoOpen, group ? 96 : 160);
      const target = box.getCenter(new Vector3());
      flyTo(target.clone().addScaledVector(dir, fitDistance(box, target, dir, tans.h, tans.v)), target);
    };
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(fit);
    });
    // Pieces pose their instanced parts on their first animated frames; settle the framing once
    // they have, unless the user has already taken the camera.
    const settle = window.setTimeout(() => {
      if (!cam.userDriving) fit();
    }, 400);
    return () => {
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
      window.clearTimeout(settle);
    };
  }, [flyNonce, rt]);
  return null;
}

export function LibraryScene({ quality }: { quality: 'high' | 'low' }) {
  const shown = useLibraryShown();
  const view = useLibrary((s) => s.view);
  const overrides = useLibrary((s) => s.params);
  const rt = useMemo<Runtime>(() => ({ entries: new Set(), hovered: { id: null } }), []);
  const [fits, setFits] = useState<Record<string, Fit>>({});
  const onFit = useMemo(
    () => (id: string, f: Fit) =>
      setFits((prev) => {
        const p = prev[id];
        return p && p.halfW === f.halfW && p.halfD === f.halfD && p.height === f.height ? prev : { ...prev, [id]: f };
      }),
    [],
  );

  const mods = shown.ids.map((id) => registry.get(id)).filter((m): m is AtomicModule => !!m);
  const solo = shown.kind === 'module';
  const positions = solo ? [[0, 0, 0] as [number, number, number]] : gridPositions(mods.length);
  // Params objects are memoised per module so an unrelated override doesn't rebuild every piece.
  const paramsOf = useMemo(() => {
    const cache = new Map<string, Params>();
    return (m: AtomicModule) => {
      let p = cache.get(m.meta.id);
      if (!p) cache.set(m.meta.id, (p = libraryParams(m, overrides[m.meta.id])));
      return p;
    };
  }, [overrides]);
  const viewOf = (m: AtomicModule): LibraryView => effectiveView(m, view === 'auto' ? defaultView(m) : view);

  return (
    <group>
      <LibraryDriver rt={rt} />
      <LibraryCamera rt={rt} />
      {mods.map((m, i) => {
        const v = viewOf(m);
        const p = paramsOf(m);
        return (
          <group key={`${m.meta.id}:${v}`}>
            <LibraryItem mod={m} params={p} view={v} position={positions[i]!} cell={solo ? undefined : CELL} rt={rt} quality={quality} pickable={!solo} onFit={onFit} />
            {solo ? <SoloCaption mod={m} params={p} view={v} fit={fits[m.meta.id]} /> : <ItemTag mod={m} at={positions[i]!} fit={fits[m.meta.id]} compact={mods.length > 8} />}
          </group>
        );
      })}
    </group>
  );
}
