import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { Box3, BufferGeometry, Float32BufferAttribute, Matrix4, MeshBasicMaterial, Path, RingGeometry, Shape, ShapeGeometry, Vector3, type Group } from 'three';
import type { AtomicModule, FrameState, Params, SlotBottleneck, VisualHandle } from '@/core/types';
import { registry } from '@/core/registry';
import { LAYER_ANCHORS } from '@/core/slots';
import { STAGE_TONES, THEME } from '@/visuals/theme';
import { enableShadows } from '@/visuals/lib/shadows';
import { SPEED_SCALE, useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { clock } from '@/state/clock';
import { useLibrary, useLibraryShown } from '@/state/library';
import { defaultView, effectiveView, gridPositions, libraryParams, sandboxConfig, sculptureZoom, type LibraryView } from '@/library/sandbox';
import {
  ENTER_MS,
  HOVER_LIFT,
  SPIN_DELAY_MS,
  SPIN_RATE,
  SPIN_RESUME_MS,
  approach,
  enterPose,
  turntableRadius,
  turntableTicks,
  type EnterPose,
} from '@/library/staging';
import { useStageTone } from '@/ui/stage';
import { reducedMotion, useReducedMotion } from '@/ui/motion';
import { cam, flyTo, stageBand } from './CameraRig';
import { frameOnStage, measureHudBand, sweptPoints, visiblePoints } from './framing';
import { visibleBounds } from './bounds';
import { SceneHtml } from './SceneHtml';

/**
 * Module library stage: one module on its own (at its natural size, on a turntable), or a whole
 * group laid out on a grid of floor tiles, each piece scaled to the same footprint so a cluster and
 * a norm kernel sit side by side. Every visual is built against the library sandbox config
 * (src/library/sandbox.ts), never the architecture in the main view. The solo caption is a HUD
 * dock (LibraryCaptionDock in src/ui/Library.tsx), not part of the scene.
 */

const IDLE: SlotBottleneck = { kind: 'idle', score: 0 };
/** Grid cell: each group member is scaled so its largest extent is CELL (on the sandbox's grid pitch). */
const CELL = 8;
/** Half the side of the floor tile under each group member (the cell plus a little air). */
const TILE_HALF = CELL / 2 + 0.9;
/** Floor marks sit just above the shadow-catching floor (y = −0.01 in Stage.tsx). */
const MARK_Y = 0.01;
const TAU = Math.PI * 2;

/**
 * Per-piece animation state, mutated by the frame loop (never React state): the enter settle,
 * the group view's hover lift and floor-tile glow, and the solo turntable.
 */
interface Motion {
  /** Animated wrapper of the piece; the floor mark stays outside it, still. */
  pose: Group | null;
  /** performance.now() at which the enter settle starts. */
  bornAt: number;
  /** Footprint and height after recentring / scaling, in the piece's local frame. */
  halfW: number;
  halfD: number;
  height: number;
  solo: boolean;
  /** 0…1: turntable speed (eased), hover lift (eased). */
  spin: number;
  lift: number;
  tile: MeshBasicMaterial | null;
  tileBase: number;
  tileHover: number;
}

interface Entry {
  id: string;
  handle: VisualHandle;
  broken?: boolean;
  motion: Motion;
}

interface Runtime {
  entries: Set<Entry>;
  /** Module under the pointer (group view); read every frame, so not React state. */
  hovered: { id: string | null };
  /** Extra floor area the group framing keeps on screen (tiles and their front-edge tags). */
  floor: Box3;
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

/** The library's frame loop: advances the shared clock, poses and animates every mounted piece. */
function LibraryDriver({ rt }: { rt: Runtime }) {
  const frame = useMemo(makeFrame, []);
  const pose = useMemo<EnterPose>(() => ({ scale: 1, drop: 0 }), []);
  const night = useRef(false);
  night.current = useStageTone() === 'night';
  useFrame((state, dt) => {
    const now = performance.now();
    clock.tick(now);
    const st = useStore.getState();
    frame.time = state.clock.elapsedTime;
    frame.dt = dt;
    clock.phaseInto(frame);
    frame.playing = st.playing;
    frame.heatmap = false;
    frame.speed = st.speed * SPEED_SCALE;
    frame.stepRate = 1;
    frame.night = night.current;
    const reduced = reducedMotion();
    const step = Math.min(0.1, dt);
    const spinOn = useLibrary.getState().turntable && !reduced && !cam.interacting && now - cam.lastInteract > SPIN_RESUME_MS;
    for (const e of rt.entries) {
      const m = e.motion;
      const g = m.pose;
      if (g) {
        const elapsed = now - m.bornAt;
        let scale = 1;
        let y = 0;
        if (!reduced && elapsed < ENTER_MS) {
          enterPose(elapsed, pose);
          scale = pose.scale;
          y = pose.drop * m.height;
        }
        const hot = rt.hovered.id === e.id ? 1 : 0;
        m.lift = reduced ? hot : approach(m.lift, hot, 12, step);
        if (!m.solo) y += m.lift * HOVER_LIFT * CELL;
        if (g.scale.x !== scale) g.scale.setScalar(scale);
        g.position.y = y;
        if (m.tile) m.tile.opacity = m.tileBase + (m.tileHover - m.tileBase) * m.lift;
        if (m.solo) {
          const want = spinOn && elapsed > SPIN_DELAY_MS ? 1 : 0;
          // Spin up over about a second; stop a little quicker when the user grabs the camera.
          m.spin = reduced ? 0 : approach(m.spin, want, want ? 3 : 7, step);
          if (m.spin > 1e-4) {
            g.rotation.y += m.spin * SPIN_RATE * step;
            if (g.rotation.y > TAU) g.rotation.y -= TAU;
          }
        }
      }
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
  halfW: number;
  halfD: number;
  height: number;
}

/* ───────────────────────── Floor marks ───────────────────────── */

const markMaterial = () => new MeshBasicMaterial({ transparent: true, depthWrite: false, toneMapped: false, fog: false });

/** Thin radial quads (unit radius) for the turntable ticks: every 15°, longer at the quarters. */
function tickGeometry(): BufferGeometry {
  const ticks = turntableTicks();
  const pos: number[] = [];
  const idx: number[] = [];
  const hw = 0.0035;
  ticks.forEach((t, i) => {
    const r0 = 1.03;
    const r1 = t.major ? 1.1 : 1.065;
    const cx = Math.cos(t.angle);
    const sy = Math.sin(t.angle);
    // Perpendicular (tangent) direction for the tick's width.
    const px = -sy * hw;
    const py = cx * hw;
    pos.push(cx * r0 - px, sy * r0 - py, 0, cx * r0 + px, sy * r0 + py, 0, cx * r1 + px, sy * r1 + py, 0, cx * r1 - px, sy * r1 - py, 0);
    const b = i * 4;
    idx.push(b, b + 2, b + 1, b, b + 3, b + 2);
  });
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  // Flat, unlit: normals are only there so the geometry is complete.
  g.computeVertexNormals();
  return g;
}

/**
 * Floor "turntable" under a solo piece: a thin ring in the module colour, a fainter outer ring and
 * tick marks every 15°. Flush with the floor, unlit and transparent (the contact shadow still
 * reads through it); lighter lines on the night stage, darker on the pale ones. Built at unit
 * radius once and scaled, so a rebuild of the piece never rebuilds the mark.
 */
function TurntableMark({ radius, color }: { radius: number; color: string }) {
  const light = STAGE_TONES[useStageTone()].light;
  const parts = useMemo(() => {
    const ring = new RingGeometry(0.997, 1.003, 192);
    const outer = new RingGeometry(1.137, 1.14, 192);
    const ticks = tickGeometry();
    return { ring, outer, ticks, ringMat: markMaterial(), inkMat: markMaterial(), outerMat: markMaterial() };
  }, []);
  useEffect(
    () => () => {
      parts.ring.dispose();
      parts.outer.dispose();
      parts.ticks.dispose();
      parts.ringMat.dispose();
      parts.inkMat.dispose();
      parts.outerMat.dispose();
    },
    [parts],
  );
  useEffect(() => {
    const ink = light ? '#10181c' : '#e9eeec';
    parts.ringMat.color.set(color);
    parts.ringMat.opacity = light ? 0.55 : 0.6;
    parts.inkMat.color.set(ink);
    parts.inkMat.opacity = light ? 0.22 : 0.2;
    parts.outerMat.color.set(ink);
    parts.outerMat.opacity = light ? 0.12 : 0.11;
  }, [parts, color, light]);
  return (
    <group position-y={MARK_Y} rotation-x={-Math.PI / 2} scale={radius}>
      <mesh geometry={parts.ring} material={parts.ringMat} renderOrder={-5} />
      <mesh geometry={parts.outer} material={parts.outerMat} renderOrder={-5} />
      <mesh geometry={parts.ticks} material={parts.inkMat} renderOrder={-5} />
    </group>
  );
}

function roundedSquare(p: Path, h: number, r: number): void {
  p.moveTo(-h + r, -h);
  p.lineTo(h - r, -h);
  p.quadraticCurveTo(h, -h, h, -h + r);
  p.lineTo(h, h - r);
  p.quadraticCurveTo(h, h, h - r, h);
  p.lineTo(-h + r, h);
  p.quadraticCurveTo(-h, h, -h, h - r);
  p.lineTo(-h, -h + r);
  p.quadraticCurveTo(-h, -h, -h + r, -h);
}

/** Unit rounded-square outline (half-side 1) for the group view's floor tiles. */
function tileOutline(): ShapeGeometry {
  const s = new Shape();
  roundedSquare(s, 1, 0.14);
  const hole = new Path();
  roundedSquare(hole, 0.982, 0.122);
  s.holes.push(hole);
  return new ShapeGeometry(s, 6);
}

/* ───────────────────────── Pieces ───────────────────────── */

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
  /** Stagger of the enter settle (ms), so a group lands piece by piece. */
  delay?: number;
  /** Shared tile outline (group view); the solo view draws a turntable instead. */
  tileGeo?: ShapeGeometry | null;
}

/**
 * One module's visual, built imperatively (like SlotVisual) and rebuilt only when its params or
 * view change. Its bounds are measured once after the build to stand it on the floor, centred on
 * its grid cell. Structure: anchor (floor mark, pointer handlers) → pose (animated) → the piece.
 */
function LibraryItem({ mod, params, view, position, cell, rt, quality, pickable, delay = 0, tileGeo }: ItemProps) {
  const pose = useRef<Group>(null);
  const inner = useRef<Group>(null);
  const config = useMemo(() => sandboxConfig(mod, params), [mod, params]);
  const key = useMemo(() => JSON.stringify([mod.meta.id, params, view, cell ?? 0]), [mod, params, view, cell]);
  const motion = useMemo<Motion>(
    () => ({ pose: null, bornAt: -Infinity, halfW: 0, halfD: 0, height: 0, solo: !cell, spin: 0, lift: 0, tile: null, tileBase: 0.3, tileHover: 0.85 }),
    // One per mounted item: a selection or view change mounts a fresh item.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  const [fit, setFit] = useState<Fit | null>(null);
  const light = STAGE_TONES[useStageTone()].light;
  const tileMat = useMemo(() => (tileGeo ? markMaterial() : null), [tileGeo]);
  useEffect(() => () => tileMat?.dispose(), [tileMat]);
  useEffect(() => {
    motion.tile = tileMat;
    if (!tileMat) return;
    tileMat.color.set(mod.meta.color);
    motion.tileBase = light ? 0.38 : 0.32;
    motion.tileHover = light ? 0.95 : 0.9;
    tileMat.opacity = motion.tileBase + (motion.tileHover - motion.tileBase) * motion.lift;
  }, [tileMat, mod, light, motion]);

  useLayoutEffect(() => {
    const p = pose.current;
    const g = inner.current;
    if (!p || !g) return;
    motion.pose = p;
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
        standalone: true,
      });
    } catch (err) {
      console.warn(`[LatentBlocks] library build failed for "${mod.meta.id}" (${view})`, err);
      return;
    }
    enableShadows(handle.object);
    g.position.set(0, 0, 0);
    g.scale.setScalar(1);
    g.add(handle.object);
    // Measure in the pose group's frame (whatever its current settle / spin), then stand the piece
    // on the floor, centred on the turntable axis.
    p.updateWorldMatrix(true, true);
    // Visible geometry only: selection halos and pick targets would otherwise inflate the footprint.
    visibleBounds(handle.object, tmpBox);
    if (tmpBox.isEmpty()) tmpBox.setFromObject(handle.object);
    tmpBox.applyMatrix4(tmpInv.copy(p.matrixWorld).invert());
    if (!tmpBox.isEmpty()) {
      tmpBox.getSize(tmpSize);
      tmpBox.getCenter(tmpCenter);
      const s = cell ? cell / Math.max(1e-3, tmpSize.x, tmpSize.y, tmpSize.z) : 1;
      g.scale.setScalar(s);
      g.position.set(-tmpCenter.x * s, -tmpBox.min.y * s, -tmpCenter.z * s);
      motion.halfW = (tmpSize.x * s) / 2;
      motion.halfD = (tmpSize.z * s) / 2;
      motion.height = tmpSize.y * s;
      const next: Fit = { halfW: motion.halfW, halfD: motion.halfD, height: motion.height };
      setFit((prev) => (prev && prev.halfW === next.halfW && prev.halfD === next.halfD && prev.height === next.height ? prev : next));
    }
    // The settle plays once per mount (a new selection or view), not on every param rebuild.
    if (motion.bornAt === -Infinity) motion.bornAt = performance.now() + delay;
    const entry: Entry = { id: mod.meta.id, handle, motion };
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
    <group position={position} {...handlers}>
      {tileGeo && tileMat ? (
        <mesh geometry={tileGeo} material={tileMat} rotation-x={-Math.PI / 2} position-y={MARK_Y} scale={TILE_HALF} renderOrder={-5} />
      ) : (
        !cell && fit && <TurntableMark radius={turntableRadius(fit.halfW, fit.halfD)} color={mod.meta.color} />
      )}
      <group ref={pose}>
        <group ref={inner} />
      </group>
    </group>
  );
}

/**
 * Name tag of a group member: a compact pill (dot + short name) on the front edge of its floor
 * tile, at floor level; the full name opens on hover / focus (CSS). Hovering it lifts the piece;
 * clicking opens the module on its own.
 */
function ItemTag({ mod, at, rt }: { mod: AtomicModule; at: [number, number, number]; rt: Runtime }) {
  const pos = useMemo<[number, number, number]>(() => [at[0], 0, at[2] + TILE_HALF], [at]);
  const id = mod.meta.id;
  const on = () => {
    rt.hovered.id = id;
  };
  const off = () => {
    if (rt.hovered.id === id) rt.hovered.id = null;
  };
  return (
    <SceneHtml position={pos} center>
      <button
        type="button"
        className="lb-caption lb-caption--pick"
        style={{ ['--c' as string]: mod.meta.color }}
        onClick={() => useLibrary.getState().selectModule(id)}
        onPointerEnter={on}
        onPointerLeave={off}
        onFocus={on}
        onBlur={off}
        title={`Open ${mod.meta.name} on its own`}
        aria-label={`Open ${mod.meta.name} on its own`}
      >
        <span className="lb-dot" />
        <span className="lb-caption-short">{mod.meta.shortName}</span>
        {mod.meta.name !== mod.meta.shortName && <span className="lb-caption-full">{mod.meta.name}</span>}
      </button>
    </SceneHtml>
  );
}

/* ───────────────────────── Camera ───────────────────────── */

const SOLO_DIR = new Vector3(0.42, 0.4, 1).normalize();
/** Steeper than the solo view, so a row never stands over the tags of the row behind it. */
const GROUP_DIR = new Vector3(0.2, 0.95, 1).normalize();
/**
 * Share of the free band's limiting dimension the projected silhouette fills (measured on the
 * projected part corners, not on a bounding box: see src/scene/framing.ts).
 */
const SOLO_FILL = 0.7;
const GROUP_FILL = 0.88;
/** Turntable angles sampled when fitting a spinning piece by what it sweeps. */
const SWEEP_STEPS = 8;

/**
 * Free stage band (canvas px) between the library status pill and the caption dock (solo) or
 * the timeline (group), read from the HUD as laid out right now.
 */
function measureBand(canvas: HTMLCanvasElement, solo: boolean): { top: number; bottom: number } {
  return measureHudBand(canvas, '.lb-status--lib', solo ? '.lb-dock' : null);
}

/**
 * Frames the camera on the mounted pieces whenever the selection or view changes: their
 * silhouette (rest pose, so a settling piece is measured at full size) centred in the band
 * between the status pill and the caption dock, filling a set share of it. While the turntable
 * spins, a solo piece is fitted by what it sweeps, so turning never carries it off stage. Floor
 * marks are not entries, so the turntable ring never enters the fit; in a group the tiles (and the
 * tags on their front edges) do.
 */
function LibraryCamera({ rt, solo }: { rt: Runtime; solo: boolean }) {
  const flyNonce = useLibrary((s) => s.flyNonce);
  const turntable = useLibrary((s) => s.turntable);
  const reduced = useReducedMotion();
  const spinning = solo && turntable && !reduced;
  const size = useThree((s) => s.size);
  const gl = useThree((s) => s.gl);
  const live = useRef({ size, solo, spinning, canvas: gl.domElement });
  live.current = { size, solo, spinning, canvas: gl.domElement };

  const fit = useMemo(
    () => () => {
      if (rt.entries.size === 0) return;
      const { size: sz, solo: isSolo, spinning: spin, canvas } = live.current;
      const pts: Vector3[] = [];
      for (const e of rt.entries) {
        const g = e.motion.pose;
        // Measure at rest: no settle scale / drop, no hover lift (the spin angle is kept).
        const saved = g ? [g.scale.x, g.position.y] : null;
        if (g) {
          g.scale.setScalar(1);
          g.position.y = 0;
        }
        const own = visiblePoints(e.handle.object);
        // Appended in a loop: instance-heavy pieces (rack accelerators) yield far too many points to spread.
        const add = isSolo && spin && g?.parent ? sweptPoints(own, g.parent.getWorldPosition(new Vector3()), SWEEP_STEPS) : own;
        for (const p of add) pts.push(p);
        if (g && saved) {
          g.scale.setScalar(saved[0]!);
          g.position.y = saved[1]!;
          g.updateWorldMatrix(false, true);
        }
      }
      if (!isSolo && !rt.floor.isEmpty()) {
        const { min, max } = rt.floor;
        for (let c = 0; c < 4; c++) pts.push(new Vector3(c & 1 ? max.x : min.x, 0, c & 2 ? max.z : min.z));
      }
      const { width, height } = sz;
      const { indexOpen, infoOpen } = useLibrary.getState();
      const band = measureBand(canvas, isSolo);
      const tans = stageBand(width, height, indexOpen, infoOpen, band.top, band.bottom);
      const pose = frameOnStage(pts, isSolo ? SOLO_DIR : GROUP_DIR, tans, isSolo ? SOLO_FILL : GROUP_FILL);
      if (pose) flyTo(pose.pos, pose.target);
    },
    [rt],
  );

  useEffect(() => {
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
  }, [flyNonce, fit]);

  // Turning the turntable on / off changes what has to stay in frame: refit, unless the user has
  // taken the camera (the first run is the mount, which the effect above already frames).
  const mounted = useRef(false);
  useEffect(() => {
    if (!mounted.current) {
      mounted.current = true;
      return;
    }
    if (!cam.userDriving) fit();
  }, [spinning, fit]);
  return null;
}

/* ───────────────────────── Stage ───────────────────────── */

export function LibraryScene({ quality }: { quality: 'high' | 'low' }) {
  const shown = useLibraryShown();
  const view = useLibrary((s) => s.view);
  const overrides = useLibrary((s) => s.params);
  const rt = useMemo<Runtime>(() => ({ entries: new Set(), hovered: { id: null }, floor: new Box3() }), []);

  const mods = shown.ids.map((id) => registry.get(id)).filter((m): m is AtomicModule => !!m);
  const solo = shown.kind === 'module';
  const positions = useMemo(() => (solo ? [[0, 0, 0] as [number, number, number]] : gridPositions(mods.length)), [solo, mods.length]);
  const tileGeo = useMemo(() => (solo ? null : tileOutline()), [solo]);
  useEffect(() => () => tileGeo?.dispose(), [tileGeo]);
  // The group framing keeps every tile (and the tag on its front edge) on screen.
  useLayoutEffect(() => {
    rt.floor.makeEmpty();
    if (solo) return;
    for (const [x, , z] of positions) {
      rt.floor.expandByPoint(tmpCenter.set(x - TILE_HALF, 0, z - TILE_HALF));
      rt.floor.expandByPoint(tmpCenter.set(x + TILE_HALF, 0, z + TILE_HALF + 1.2));
    }
  }, [rt, solo, positions]);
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
      <LibraryCamera rt={rt} solo={solo} />
      {mods.map((m, i) => {
        const v = viewOf(m);
        const p = paramsOf(m);
        return (
          <group key={`${m.meta.id}:${v}`}>
            <LibraryItem
              mod={m}
              params={p}
              view={v}
              position={positions[i]!}
              cell={solo ? undefined : CELL}
              rt={rt}
              quality={quality}
              pickable={!solo}
              delay={solo ? 0 : Math.min(i, 12) * 24}
              tileGeo={tileGeo}
            />
            {!solo && <ItemTag mod={m} at={positions[i]!} rt={rt} />}
          </group>
        );
      })}
    </group>
  );
}
