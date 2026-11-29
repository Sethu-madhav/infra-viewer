import { useEffect, useRef, type ComponentRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Box3, Sphere, Vector3, type Object3D, type PerspectiveCamera } from 'three';
import type { Vec3 } from '@/core/types';
import { useStore } from '@/state/store';
import { useLibrary } from '@/state/library';
import { simulateSafe } from '@/state/sim';
import { allMounted, getMounted } from './mounted';
import { viewPose } from './views';
import { frameOnStage, measureHudBand, visiblePoints } from './framing';

/**
 * Shared camera state. Fly-to animations damp `pos/target` toward `goal*`; when the user drags
 * OrbitControls, `userDriving` writes the live pose back so Stage's key light can follow it.
 * `userDriving` stays set until the next fly-to; `interacting` is only true while a drag / zoom
 * gesture is in progress, and `lastInteract` (performance.now() ms) is when the last one ended.
 */
export const cam = {
  pos: new Vector3(30, 20, 40),
  target: new Vector3(0, 8, 0),
  goalPos: new Vector3(30, 20, 40),
  goalTarget: new Vector3(0, 8, 0),
  flying: false,
  userDriving: false,
  interacting: false,
  lastInteract: -Infinity,
  last: -1,
  initialised: false,
};

const FOV = 40;
const tmpBox = new Box3();
const tmpBox2 = new Box3();
const tmpSphere = new Sphere();
const tmpDir = new Vector3();

export function flyTo(pos: Vec3 | Vector3, target: Vec3 | Vector3, instant = false): void {
  if (pos instanceof Vector3) cam.goalPos.copy(pos);
  else cam.goalPos.set(pos[0], pos[1], pos[2]);
  if (target instanceof Vector3) cam.goalTarget.copy(target);
  else cam.goalTarget.set(target[0], target[1], target[2]);
  cam.userDriving = false;
  cam.flying = true;
  if (instant || !cam.initialised) {
    cam.pos.copy(cam.goalPos);
    cam.target.copy(cam.goalTarget);
    cam.initialised = true;
  }
}

/** Frame a set of objects, keeping the current viewing direction (or `dir` if given). */
export function fitObjects(objects: Object3D[], padding = 1.25, dir?: Vector3): boolean {
  tmpBox.makeEmpty();
  for (const o of objects) {
    o.updateWorldMatrix(true, true);
    tmpBox2.setFromObject(o);
    if (!tmpBox2.isEmpty()) tmpBox.union(tmpBox2);
  }
  if (tmpBox.isEmpty()) return false;
  return fitBox(tmpBox, padding, dir);
}

/** Frame a world-space box, keeping the current viewing direction (or `dir` if given). */
export function fitBox(box: Box3, padding = 1.25, dir?: Vector3): boolean {
  if (box.isEmpty()) return false;
  box.getBoundingSphere(tmpSphere);
  const r = Math.max(1.2, tmpSphere.radius);
  const dist = (r / Math.sin(((FOV / 2) * Math.PI) / 180)) * padding;
  if (dir) tmpDir.copy(dir).normalize();
  else tmpDir.copy(cam.pos).sub(cam.target).normalize();
  if (tmpDir.lengthSq() < 1e-6) tmpDir.set(0.3, 0.3, 1).normalize();
  flyTo(tmpSphere.center.clone().addScaledVector(tmpDir, dist), tmpSphere.center.clone());
  return true;
}

/** Advance the fly-to animation (wall-clock based). */
function stepCam(nowMs: number) {
  if (cam.last < 0) cam.last = nowMs;
  const dt = Math.min(0.1, (nowMs - cam.last) / 1000);
  cam.last = nowMs;
  if (!cam.flying || dt <= 0) return;
  const k = 1 - Math.exp(-dt * 4.2);
  cam.pos.lerp(cam.goalPos, k);
  cam.target.lerp(cam.goalTarget, k);
  if (cam.pos.distanceToSquared(cam.goalPos) < 1e-4 && cam.target.distanceToSquared(cam.goalTarget) < 1e-4) {
    cam.pos.copy(cam.goalPos);
    cam.target.copy(cam.goalTarget);
    cam.flying = false;
  }
}

/**
 * Pixel shift of the projection centre so it sits mid-way between the open HUD panels. Null when no
 * shift applies: phones, or when the panels leave < 200px.
 */
function panelInsets(w: number, sidebarOpen: boolean, telemetryOpen: boolean) {
  return { leftW: sidebarOpen ? (w <= 1280 ? 292 : 320) : 0, rightW: telemetryOpen ? (w <= 1280 ? 316 : 360) : 0, topH: 56, botH: 60 };
}

/**
 * Half-extent tangents (horizontal, vertical) of the stage the HUD panels leave free, with `margin`
 * px to spare: a point at depth d in front of the camera stays on stage while |x| ≤ d·h, |y| ≤ d·v.
 */
export function stageHalfTans(w: number, h: number, sidebarOpen: boolean, telemetryOpen: boolean, margin = 48): { h: number; v: number } {
  const t = Math.tan(((FOV / 2) * Math.PI) / 180);
  if (w <= 0 || h <= 0) return { h: t, v: t };
  const p = w < 760 ? panelInsets(w, false, false) : panelInsets(w, sidebarOpen, telemetryOpen);
  const uw = Math.max(160, w - p.leftW - p.rightW - margin);
  const uh = Math.max(160, h - p.topH - p.botH - margin);
  return { h: (t * uw) / h, v: (t * uh) / h };
}

/**
 * Library framing: the free stage between the open panels and, vertically, between `top` and
 * `bottom` (canvas px: the status pill's lower edge and the caption dock's / timeline's upper edge),
 * less `margin` px. Returns its half-extent tangents (as stageHalfTans) and `dy`, how far that
 * band's centre sits below the projection centre (px; negative = above), so a fit can aim the
 * camera to centre a piece in the band instead of in the whole stage.
 */
export function stageBand(
  w: number,
  h: number,
  sidebarOpen: boolean,
  telemetryOpen: boolean,
  top: number,
  bottom: number,
  margin = 0,
): { h: number; v: number; dy: number; cy: number } {
  const t = Math.tan(((FOV / 2) * Math.PI) / 180);
  if (w <= 0 || h <= 0) return { h: t, v: t, dy: 0, cy: 0 };
  const p = w < 760 ? panelInsets(w, false, false) : panelInsets(w, sidebarOpen, telemetryOpen);
  const uw = Math.max(160, w - p.leftW - p.rightW - margin);
  const lo = Math.max(0, Math.min(top, h));
  const hi = Math.max(lo, Math.min(bottom, h));
  const uh = Math.max(120, hi - lo - margin);
  const centre = h / 2 + (stageOffset(w, h, sidebarOpen, telemetryOpen)?.dy ?? 0);
  const dy = (lo + hi) / 2 - centre;
  // cy: the same offset as a view-plane tangent (screen y grows down, tangents grow up).
  return { h: (t * uw) / h, v: (t * uh) / h, dy, cy: (-dy * 2 * t) / h };
}

const FIT_CORNERS = [0, 1, 2, 3, 4, 5, 6, 7].map(() => new Vector3());

/**
 * Camera distance from `target` along `dir` at which every point (or every corner of a box)
 * projects inside the stage (half-tangents tanH / tanV). Exact for the points, so a wide, flat grid
 * of pieces fills the stage between the panels instead of being fitted by its (much rounder)
 * bounding sphere.
 */
export function fitDistance(shape: Box3 | readonly Vector3[], target: Vector3, dir: Vector3, tanH: number, tanV: number): number {
  const right = new Vector3().crossVectors(new Vector3(0, 1, 0), dir).normalize();
  if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
  const up = new Vector3().crossVectors(dir, right).normalize();
  let pts: readonly Vector3[];
  if (shape instanceof Box3) {
    const { min, max } = shape;
    FIT_CORNERS.forEach((c, i) => c.set(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z));
    pts = FIT_CORNERS;
  } else pts = shape;
  const c = new Vector3();
  let d = 2;
  for (const p of pts) {
    c.copy(p).sub(target);
    const toward = c.dot(dir);
    d = Math.max(d, toward + Math.abs(c.dot(right)) / tanH, toward + Math.abs(c.dot(up)) / tanV);
  }
  return d;
}

/** Camera "up" for a viewing direction (unit vector from target to eye), as fitDistance uses it. */
export function viewUp(dir: Vector3, out = new Vector3()): Vector3 {
  const right = new Vector3().crossVectors(new Vector3(0, 1, 0), dir).normalize();
  if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
  return out.crossVectors(dir, right).normalize();
}

/** Vertical field of view tangent (half-angle), for converting screen px to world units at a depth. */
export const FOV_HALF_TAN = Math.tan(((FOV / 2) * Math.PI) / 180);

export function stageOffset(w: number, h: number, sidebarOpen: boolean, telemetryOpen: boolean): { dx: number; dy: number } | null {
  if (w < 760 || h <= 0) return null;
  const { leftW, rightW, topH, botH } = panelInsets(w, sidebarOpen, telemetryOpen);
  if (w - leftW - rightW < 200) return null;
  const dx = (leftW - rightW) / 2;
  const dy = (topH - botH) / 2;
  return dx === 0 && dy === 0 ? null : { dx, dy };
}

/** OrbitControls + pose sync for the canvas. */
export function CameraRig() {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const camera = useThree((s) => s.camera) as PerspectiveCamera;
  const width = useThree((s) => s.size.width);
  const height = useThree((s) => s.size.height);
  // The library has its own left index and right details panel in place of the sidebar / drawer.
  const library = useLibrary((s) => s.open);
  const libIndex = useLibrary((s) => s.indexOpen);
  const libInfo = useLibrary((s) => s.infoOpen);
  const archSidebar = useStore((s) => s.sidebarOpen);
  const archDrawer = useStore((s) => s.telemetryOpen);
  const sidebarOpen = library ? libIndex : archSidebar;
  const telemetryOpen = library ? libInfo : archDrawer;

  useEffect(() => {
    camera.fov = FOV;
    camera.near = 0.1;
    camera.far = 1500;
    camera.updateProjectionMatrix();
  }, [camera]);

  // Centre the projection on the stage left between the HUD panels (sidebar, telemetry drawer,
  // top bar, timeline) instead of the full canvas, so framed visuals are not hidden behind them.
  useEffect(() => {
    const off = stageOffset(width, height, sidebarOpen, telemetryOpen);
    if (off) camera.setViewOffset(width, height, -off.dx, -off.dy, width, height);
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  }, [camera, width, height, sidebarOpen, telemetryOpen]);

  useEffect(
    () => () => {
      camera.clearViewOffset();
      camera.updateProjectionMatrix();
    },
    [camera],
  );

  useFrame(() => {
    stepCam(performance.now());
    const c = controls.current;
    if (!c) return;
    if (cam.userDriving && !cam.flying) {
      cam.pos.copy(camera.position);
      cam.target.copy(c.target);
    } else {
      camera.position.copy(cam.pos);
      c.target.copy(cam.target);
      camera.lookAt(cam.target);
    }
  });

  return (
    <OrbitControls
      ref={controls}
      makeDefault
      enableDamping
      dampingFactor={0.09}
      rotateSpeed={0.6}
      zoomSpeed={0.8}
      minDistance={1.5}
      maxDistance={600}
      maxPolarAngle={Math.PI * 0.495}
      onStart={() => {
        cam.userDriving = true;
        cam.interacting = true;
        cam.flying = false;
      }}
      onEnd={() => {
        cam.interacting = false;
        cam.lastInteract = performance.now();
      }}
    />
  );
}

/**
 * Flies the camera when the zoom level changes (or is re-requested),
 * fits to mounted visuals for cluster/micro views, and focuses the selected slot.
 */
/** Share of the free band's limiting dimension a micro-kernel visual's silhouette fills. */
const MICRO_FILL = 0.7;

export function CameraDirector() {
  const gl = useThree((s) => s.gl);
  const size = useThree((s) => s.size);
  const live = useRef({ canvas: gl.domElement, size });
  live.current = { canvas: gl.domElement, size };
  const zoom = useStore((s) => s.zoom);
  const flyNonce = useStore((s) => s.flyNonce);
  const selectedSlot = useStore((s) => s.selectedSlot);
  const microSlot = useStore((s) => s.microSlot);

  useEffect(() => {
    const config = useStore.getState().config;
    const pose = viewPose(zoom, config, simulateSafe(config));
    flyTo(pose.pos, pose.target);
    if (zoom !== 'cluster' && zoom !== 'micro') return;
    // Visuals mount in the same commit; wait two frames so world matrices are valid, then fit.
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(() => {
        const objs = allMounted().map((e) => e.handle.object);
        if (objs.length === 0) return;
        const dir = new Vector3(pose.pos[0] - pose.target[0], pose.pos[1] - pose.target[1], pose.pos[2] - pose.target[2]);
        if (zoom !== 'micro') {
          fitObjects(objs, 1.05, dir);
          return;
        }
        // Micro: frame the kernel's silhouette in the band between the status pill and the
        // caption dock (as the module library does), so the dock never covers the visual.
        const { canvas, size: sz } = live.current;
        const pts: Vector3[] = [];
        for (const o of objs) visiblePoints(o, pts);
        const band = measureHudBand(canvas, '.lb-status', '.lb-dock');
        const { sidebarOpen, telemetryOpen } = useStore.getState();
        const tans = stageBand(sz.width, sz.height, sidebarOpen, telemetryOpen, band.top, band.bottom);
        const f = frameOnStage(pts, dir.normalize(), tans, MICRO_FILL);
        if (f) flyTo(f.pos, f.target);
        else fitObjects(objs, 1.15, dir);
      });
    });
    return () => {
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
    };
  }, [zoom, flyNonce, microSlot]);

  useEffect(() => {
    if (!selectedSlot) return;
    const now = getMounted(selectedSlot);
    if (now) {
      fitObjects([now.handle.object], 1.6);
      return;
    }
    // A cross-zoom jump (focusSlot) mounts the slot's visual in this same commit: retry after it lands.
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(() => {
        const e = getMounted(selectedSlot);
        if (e) fitObjects([e.handle.object], 1.6);
      });
    });
    return () => {
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
    };
  }, [selectedSlot]);

  return null;
}
