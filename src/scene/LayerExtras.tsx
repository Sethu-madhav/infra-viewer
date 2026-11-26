import { useLayoutEffect, useRef } from 'react';
import {
  AdditiveBlending,
  BoxGeometry,
  CatmullRomCurve3,
  Color,
  CylinderGeometry,
  DynamicDrawUsage,
  Group,
  InstancedMesh,
  LineCurve3,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  Object3D,
  SphereGeometry,
  TorusGeometry,
  TubeGeometry,
  Vector3,
} from 'three';
import type { FrameState } from '@/core/types';
import { LAYER_ANCHORS as A, SLOTS } from '@/core/slots';
import { THEME } from '@/visuals/theme';
import { DAIS_X, SPINE_X } from './views';
import { useSceneUpdater } from './sceneContext';
import { SlotLabel } from './SceneLabels';

const N_PARTICLES = 220;
const dummy = new Object3D();

interface Built {
  group: Group;
  update(f: FrameState): void;
  dispose(): void;
}

function glow(hex: string, k: number) {
  return new Color(hex).multiplyScalar(k);
}

function buildExtras(): Built {
  const group = new Group();
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);
  const bottom = A.layerBottomY + 0.4;
  const top = A.layerTopY - 0.4;
  const bh = A.blockHalfHeight;

  // Residual-stream spine
  const spineGeo = track(new TubeGeometry(new LineCurve3(new Vector3(SPINE_X, bottom, 0), new Vector3(SPINE_X, top, 0)), 8, 0.13, 12, false));
  const spineMat = track(new MeshBasicMaterial({ color: glow(THEME.accent.cobalt, 1.25), toneMapped: false, transparent: true, opacity: 0.85 }));
  group.add(new Mesh(spineGeo, spineMat));
  const haloGeo = track(new TubeGeometry(new LineCurve3(new Vector3(SPINE_X, bottom, 0), new Vector3(SPINE_X, top, 0)), 8, 0.42, 16, false));
  const haloMat = track(new MeshBasicMaterial({ color: THEME.accent.cobalt, transparent: true, opacity: 0.07, depthWrite: false, blending: AdditiveBlending }));
  group.add(new Mesh(haloGeo, haloMat));

  // Skip-connection arcs: spine → sub-block input, sub-block output → ⊕ at residualY
  const arcMat = track(new MeshBasicMaterial({ color: glow(THEME.accent.ice, 0.9), toneMapped: false, transparent: true, opacity: 0.55 }));
  const arc = (pts: [number, number, number][]) => {
    const g = track(new TubeGeometry(new CatmullRomCurve3(pts.map((p) => new Vector3(...p))), 32, 0.05, 8, false));
    group.add(new Mesh(g, arcMat));
  };
  for (const [y, resY] of [
    [A.attentionY, A.residual1Y],
    [A.ffnY, A.residual2Y],
  ] as const) {
    arc([
      [SPINE_X, y - bh - 0.9, 0],
      [SPINE_X + 1.6, y - bh - 0.75, 0.4],
      [-1.2, y - bh - 0.35, 0.3],
      [0, y - bh + 0.1, 0],
    ]);
    arc([
      [0, y + bh - 0.1, 0],
      [-1.2, resY - 0.1, 0.3],
      [SPINE_X + 1.6, resY + 0.05, 0.4],
      [SPINE_X + 0.5, resY, 0],
    ]);
  }
  // Embedding → spine, spine → LM head
  arc([
    [0, A.embeddingY + 0.9, 0],
    [-2.5, A.embeddingY + 1.3, 0.3],
    [SPINE_X, A.embeddingY + 2.0, 0],
  ]);

  // ⊕ residual add nodes
  const torusGeo = track(new TorusGeometry(0.48, 0.07, 10, 40));
  const barGeo = track(new BoxGeometry(0.62, 0.07, 0.07));
  const addMat = track(new MeshBasicMaterial({ color: glow(THEME.accent.gold, 1.8), toneMapped: false }));
  for (const y of [A.residual1Y, A.residual2Y]) {
    const g = new Group();
    g.position.set(SPINE_X, y, 0);
    g.add(new Mesh(torusGeo, addMat));
    const h = new Mesh(barGeo, addMat);
    const v = new Mesh(barGeo, addMat);
    v.rotation.z = Math.PI / 2;
    g.add(h, v);
    group.add(g);
  }

  // Forward / backward particle ribbons (two helical strands) along the spine
  const pGeo = track(new SphereGeometry(0.085, 8, 6));
  const pMat = track(new MeshBasicMaterial({ color: '#ffffff', toneMapped: false }));
  const particles = new InstancedMesh(pGeo, pMat, N_PARTICLES);
  particles.instanceMatrix.setUsage(DynamicDrawUsage);
  particles.frustumCulled = false;
  group.add(particles);

  // Control dais: base, glass pylon and four plinths for the policy glyphs
  const daisSlots = SLOTS.filter((s) => s.views.includes('layer') && s.layerAnchor[0] === DAIS_X);
  const daisMat = track(new MeshStandardMaterial({ color: '#141038', metalness: 0.8, roughness: 0.22, emissive: '#0c0930', emissiveIntensity: 1 }));
  const rimMat = track(new MeshBasicMaterial({ color: glow(THEME.accent.ultraviolet, 1.4), toneMapped: false }));
  const baseGeo = track(new CylinderGeometry(3.4, 3.8, 0.6, 48));
  const base = new Mesh(baseGeo, daisMat);
  const minY = Math.min(...daisSlots.map((s) => s.layerAnchor[1]), -6);
  const maxY = Math.max(...daisSlots.map((s) => s.layerAnchor[1]), 6);
  base.position.set(DAIS_X, minY - 2.4, 0);
  group.add(base);
  const rimGeo = track(new TorusGeometry(3.6, 0.04, 6, 64));
  const rim = new Mesh(rimGeo, rimMat);
  rim.rotation.x = Math.PI / 2;
  rim.position.set(DAIS_X, minY - 2.1, 0);
  group.add(rim);
  const pylonGeo = track(new BoxGeometry(0.22, maxY - minY + 4.5, 0.22));
  const pylon = new Mesh(pylonGeo, rimMat);
  pylon.position.set(DAIS_X, (minY + maxY) / 2, -2.2);
  group.add(pylon);
  const plinthGeo = track(new CylinderGeometry(1.5, 1.5, 0.1, 6));
  const plinthEdgeGeo = track(new TorusGeometry(1.5, 0.025, 4, 6));
  for (const s of daisSlots) {
    const p = new Mesh(plinthGeo, daisMat);
    p.position.set(DAIS_X, s.layerAnchor[1] - 1.45, 0);
    group.add(p);
    const e = new Mesh(plinthEdgeGeo, rimMat);
    e.rotation.x = Math.PI / 2;
    e.position.set(DAIS_X, s.layerAnchor[1] - 1.4, 0);
    group.add(e);
  }

  const fwd = glow(THEME.phase.forward, 2.4);
  const bwd = glow(THEME.phase.backward, 2.4);
  const loss = glow(THEME.phase.loss, 2.4);
  const sync = glow(THEME.phase.sync, 1.4);
  const span = top - bottom;

  return {
    group,
    update(f) {
      const t = f.time;
      const dir = f.phase === 'backward' ? -1 : 1;
      pMat.color.copy(f.phase === 'forward' ? fwd : f.phase === 'backward' ? bwd : f.phase === 'loss' ? loss : sync);
      // activation wave front: forward climbs, backward descends
      const front = f.phase === 'forward' ? f.phaseT : f.phase === 'backward' ? 1 - f.phaseT : 1;
      for (let i = 0; i < N_PARTICLES; i++) {
        const strand = i & 1;
        const base = (i >> 1) / (N_PARTICLES >> 1);
        let u = (base + dir * t * 0.12) % 1;
        if (u < 0) u += 1;
        let s = 1;
        if (f.phase === 'forward') s = u <= front ? 1 : 0;
        else if (f.phase === 'backward') s = u >= front ? 1 : 0;
        else if (f.phase === 'loss') s = u > 0.85 ? 1.6 : 0.25;
        else s = 0.55;
        // leading-edge emphasis
        const edge = Math.abs(u - front);
        if ((f.phase === 'forward' || f.phase === 'backward') && edge < 0.04) s *= 1.9;
        const ang = u * Math.PI * 14 + strand * Math.PI + t * 0.6;
        const r = 0.34 + 0.06 * Math.sin(u * 40 + t);
        dummy.position.set(SPINE_X + Math.cos(ang) * r, bottom + u * span, Math.sin(ang) * r);
        dummy.scale.setScalar(s);
        dummy.updateMatrix();
        particles.setMatrixAt(i, dummy.matrix);
      }
      particles.instanceMatrix.needsUpdate = true;
      spineMat.opacity = 0.6 + 0.25 * Math.sin(t * 2);
      rim.rotation.z = t * 0.2;
    },
    dispose() {
      disposables.forEach((d) => d.dispose());
      particles.dispose();
    },
  };
}

/** Residual spine, skip arcs, particle ribbons, policy dais and floating labels (layer view). */
export function LayerExtras() {
  const holder = useRef<Group>(null);
  const built = useRef<Built | null>(null);

  useLayoutEffect(() => {
    const h = holder.current;
    if (!h) return;
    const b = buildExtras();
    h.add(b.group);
    built.current = b;
    return () => {
      h.remove(b.group);
      b.dispose();
      built.current = null;
    };
  }, []);

  useSceneUpdater((f) => built.current?.update(f));

  const lx = 4.6;
  return (
    <>
      <group ref={holder} />
      <SlotLabel slot="embedding" position={[lx, A.embeddingY, 0]} />
      <SlotLabel slot="posenc" position={[lx, A.posencY, 0]} />
      <SlotLabel slot="attention" position={[lx, A.attentionY + 0.7, 0]} />
      <SlotLabel slot="kernel" position={[lx, A.attentionY - 0.9, 0]} />
      <SlotLabel slot="ffn" position={[lx, A.ffnY, 0]} />
      <SlotLabel slot="norm" position={[SPINE_X - 0.8, A.residual1Y, 0]} align="right" />
      {SLOTS.filter((s) => s.views.includes('layer') && s.layerAnchor[0] === DAIS_X).map((s) => (
        <SlotLabel key={s.id} slot={s.id} position={[DAIS_X + 2.2, s.layerAnchor[1], 0]} />
      ))}
    </>
  );
}
