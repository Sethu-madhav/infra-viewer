import { useEffect, useRef, type ComponentRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Box3, Sphere, Vector3, type Object3D, type PerspectiveCamera } from 'three';
import type { Vec3 } from '@/core/types';
import { useStore, type Side } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { allMounted, getMounted } from './mounted';
import { viewPose } from './views';

/**
 * Shared camera state. All canvases (A, and B in split mode) render from this pose, so their
 * cameras stay in sync. The canvas the user is dragging becomes the `leader` and writes its
 * OrbitControls pose back; fly-to animations damp `pos/target` toward `goal*`.
 */
export const cam = {
  pos: new Vector3(30, 20, 40),
  target: new Vector3(0, 8, 0),
  goalPos: new Vector3(30, 20, 40),
  goalTarget: new Vector3(0, 8, 0),
  flying: false,
  leader: null as Side | null,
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
  cam.leader = null;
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
  tmpBox.getBoundingSphere(tmpSphere);
  const r = Math.max(1.2, tmpSphere.radius);
  const dist = (r / Math.sin(((FOV / 2) * Math.PI) / 180)) * padding;
  if (dir) tmpDir.copy(dir).normalize();
  else tmpDir.copy(cam.pos).sub(cam.target).normalize();
  if (tmpDir.lengthSq() < 1e-6) tmpDir.set(0.3, 0.3, 1).normalize();
  flyTo(tmpSphere.center.clone().addScaledVector(tmpDir, dist), tmpSphere.center.clone());
  return true;
}

/** Advance the fly-to animation (wall-clock based; safe to call from several canvases). */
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

/** OrbitControls + shared-pose sync for one canvas. */
export function CameraRig({ side }: { side: Side }) {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const camera = useThree((s) => s.camera) as PerspectiveCamera;

  useEffect(() => {
    camera.fov = FOV;
    camera.near = 0.1;
    camera.far = 1500;
    camera.updateProjectionMatrix();
  }, [camera]);

  useFrame(() => {
    stepCam(performance.now());
    const c = controls.current;
    if (!c) return;
    if (cam.leader === side && !cam.flying) {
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
        cam.leader = side;
        cam.flying = false;
      }}
    />
  );
}

/**
 * Lives in canvas A. Flies the camera when the zoom level changes (or is re-requested),
 * fits to mounted visuals for cluster/micro views, and focuses the selected slot.
 */
export function CameraDirector() {
  const zoom = useStore((s) => s.zoom);
  const flyNonce = useStore((s) => s.flyNonce);
  const selectedSlot = useStore((s) => s.selectedSlot);
  const activeSide = useStore((s) => s.activeSide);

  useEffect(() => {
    const st = useStore.getState();
    const config = st.configs.a;
    const pose = viewPose(zoom, config, simulateSafe(config));
    flyTo(pose.pos, pose.target);
    if (zoom !== 'cluster' && zoom !== 'micro') return;
    // Visuals mount in the same commit; wait two frames so world matrices are valid, then fit.
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(() => {
        const objs = allMounted('a')
          .filter((e) => !e.ghost)
          .map((e) => e.handle.object);
        if (objs.length === 0) return;
        const dir = new Vector3(pose.pos[0] - pose.target[0], pose.pos[1] - pose.target[1], pose.pos[2] - pose.target[2]);
        fitObjects(objs, zoom === 'micro' ? 1.15 : 1.05, dir);
      });
    });
    return () => {
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
    };
  }, [zoom, flyNonce]);

  useEffect(() => {
    if (!selectedSlot) return;
    const e = getMounted(activeSide, selectedSlot);
    if (e) fitObjects([e.handle.object], 1.6);
  }, [selectedSlot, activeSide]);

  return null;
}
