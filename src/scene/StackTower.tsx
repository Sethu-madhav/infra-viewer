import { useLayoutEffect, useMemo, useRef } from 'react';
import { SceneHtml } from './SceneHtml';
import {
  BoxGeometry,
  Color,
  DynamicDrawUsage,
  Group,
  InstancedMesh,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  Object3D,
  AdditiveBlending,
} from 'three';
import type { FrameState, SimulationResult } from '@/core/types';
import { registry } from '@/core/registry';
import { THEME } from '@/visuals/theme';
import { useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { ppOf, towerMetrics, VIEW_ORIGIN, type TowerMetrics } from './views';
import { useScene, useSceneUpdater } from './sceneContext';

/** Ghost (B overlay) tint, shared with the shader `uGhost` colour. */
const GHOST_TINT = new Color('#d99a82'); // side B colour

const STAGE_PALETTE = [
  THEME.accent.cobalt,
  THEME.accent.ultraviolet,
  THEME.accent.teal,
  THEME.accent.violet,
  THEME.accent.cyan,
  THEME.accent.rose,
  THEME.accent.emerald,
  THEME.accent.amber,
];

interface TowerSpec {
  nLayers: number;
  pp: number;
  attnColor: string;
  ffnColor: string;
  embColor: string;
  moe: boolean;
  numExperts: number;
  denseLayers: number;
}

interface BuiltTower {
  group: Group;
  m: TowerMetrics;
  update(f: FrameState, sim: SimulationResult | null, ghost: boolean): void;
  dispose(): void;
}

const dummy = new Object3D();
const tmpC = new Color();
const tmpC2 = new Color();

function buildTower(spec: TowerSpec): BuiltTower {
  const m = towerMetrics(spec.nLayers, spec.pp);
  const group = new Group();
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);

  const slabY = new Float32Array(m.slabs);
  const slabStage = new Uint16Array(m.slabs);
  const slabMoE = new Uint8Array(m.slabs);
  const stageOf = (layer: number) => Math.min(spec.pp - 1, Math.floor((layer * spec.pp) / spec.nLayers));
  for (let i = 0; i < m.slabs; i++) {
    const layer = i * m.layersPerSlab;
    const st = stageOf(layer);
    slabStage[i] = st;
    slabY[i] = i * m.spacing + Math.min(st, m.slabs) * m.stageGap + m.thickness / 2;
    slabMoE[i] = spec.moe && layer >= spec.denseLayers ? 1 : 0;
  }

  // Slabs
  const slabGeo = track(new BoxGeometry(m.width, m.thickness, m.depth));
  const slabMat = track(new MeshStandardMaterial({ color: '#ffffff', metalness: 0.55, roughness: 0.28, emissive: '#0d1110', emissiveIntensity: 1 }));
  const slabs = new InstancedMesh(slabGeo, slabMat, m.slabs);
  slabs.instanceMatrix.setUsage(DynamicDrawUsage);
  const baseColors: Color[] = [];
  for (let i = 0; i < m.slabs; i++) {
    dummy.position.set(0, slabY[i]!, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    slabs.setMatrixAt(i, dummy.matrix);
    const c = new Color(STAGE_PALETTE[slabStage[i]! % STAGE_PALETTE.length]!).lerp(new Color('#0c100f'), 0.55);
    baseColors.push(c);
    slabs.setColorAt(i, c);
  }
  group.add(slabs);

  // Attention stripe (all layers) — front-left
  const stripeH = m.thickness * 0.5;
  const attnGeo = track(new BoxGeometry(3.7, stripeH, 0.08));
  const attnMat = track(new MeshBasicMaterial({ color: new Color(spec.attnColor).multiplyScalar(1.6), toneMapped: false }));
  const attn = new InstancedMesh(attnGeo, attnMat, m.slabs);
  for (let i = 0; i < m.slabs; i++) {
    dummy.position.set(-2.3, slabY[i]!, m.depth / 2 + 0.05);
    dummy.updateMatrix();
    attn.setMatrixAt(i, dummy.matrix);
  }
  group.add(attn);

  // FFN: continuous stripe for dense layers, expert cubes for MoE layers — front-right
  const denseCount = slabMoE.reduce((a, v) => a + (v ? 0 : 1), 0);
  const moeCount = m.slabs - denseCount;
  const ffnColor = new Color(spec.ffnColor).multiplyScalar(1.6);
  if (denseCount > 0) {
    const g = track(new BoxGeometry(3.7, stripeH, 0.08));
    const mat = track(new MeshBasicMaterial({ color: ffnColor, toneMapped: false }));
    const dense = new InstancedMesh(g, mat, denseCount);
    let k = 0;
    for (let i = 0; i < m.slabs; i++) {
      if (slabMoE[i]) continue;
      dummy.position.set(2.3, slabY[i]!, m.depth / 2 + 0.05);
      dummy.updateMatrix();
      dense.setMatrixAt(k++, dummy.matrix);
    }
    group.add(dense);
  }
  if (moeCount > 0) {
    const E = Math.max(2, Math.min(8, spec.numExperts));
    const cubeW = 3.7 / E - 0.08;
    const g = track(new BoxGeometry(cubeW, m.thickness * 0.72, 0.16));
    const mat = track(new MeshBasicMaterial({ color: ffnColor, toneMapped: false }));
    const experts = new InstancedMesh(g, mat, moeCount * E);
    let k = 0;
    for (let i = 0; i < m.slabs; i++) {
      if (!slabMoE[i]) continue;
      for (let e = 0; e < E; e++) {
        dummy.position.set(0.45 + (e + 0.5) * (3.7 / E), slabY[i]!, m.depth / 2 + 0.09);
        dummy.updateMatrix();
        experts.setMatrixAt(k++, dummy.matrix);
      }
    }
    group.add(experts);
  }

  // Base plinth (embedding) and LM-head cap
  const capGeo = track(new BoxGeometry(m.width + 1.4, 0.22, m.depth + 1.4));
  const embMat = track(new MeshStandardMaterial({ color: '#141a18', metalness: 0.7, roughness: 0.25, emissive: new Color(spec.embColor), emissiveIntensity: 0.25 }));
  const base = new Mesh(capGeo, embMat);
  base.position.y = -0.2;
  group.add(base);
  const top = new Mesh(capGeo, embMat);
  top.position.y = m.height + 0.25;
  group.add(top);

  // Activation pulse plane
  const pulseGeo = track(new BoxGeometry(m.width + 0.8, 0.05, m.depth + 0.8));
  const pulseMat = track(new MeshBasicMaterial({ color: '#ffffff', toneMapped: false, transparent: true, opacity: 0.85, blending: AdditiveBlending, depthWrite: false }));
  const pulse = new Mesh(pulseGeo, pulseMat);
  group.add(pulse);

  const phaseColors = {
    forward: new Color(THEME.phase.forward).multiplyScalar(2.2),
    loss: new Color(THEME.phase.loss).multiplyScalar(2.2),
    backward: new Color(THEME.phase.backward).multiplyScalar(2.2),
    sync: new Color(THEME.phase.sync).multiplyScalar(1.6),
  };
  const glowColor = new Color();

  return {
    group,
    m,
    update(f, sim, ghost) {
      const H = m.height;
      let py = 0;
      if (f.phase === 'forward') py = f.phaseT * H;
      else if (f.phase === 'backward') py = (1 - f.phaseT) * H;
      else py = H;
      pulse.position.y = py;
      pulse.visible = !ghost && f.phase !== 'sync';
      pulseMat.color.copy(phaseColors[f.phase]);
      if (f.phase === 'loss') pulse.scale.set(1 + 0.08 * Math.sin(f.phaseT * Math.PI), 1, 1 + 0.08 * Math.sin(f.phaseT * Math.PI));
      else pulse.scale.set(1, 1, 1);
      glowColor.set(THEME.phase[f.phase]);
      const heat = f.heatmap && sim ? THEME.bottleneck[sim.bottleneck.dominant] : null;
      const sigma = Math.max(m.spacing * 3, H * 0.05);
      for (let i = 0; i < m.slabs; i++) {
        const y = slabY[i]!;
        let g = 0;
        if (f.phase === 'forward' || f.phase === 'backward') {
          const d = (y - py) / sigma;
          g = Math.exp(-d * d) * 0.9;
        } else if (f.phase === 'sync') g = 0.25 + 0.2 * Math.sin(f.time * 5 + i * 0.35);
        else g = 0.15 * f.phaseT;
        tmpC.copy(baseColors[i]!);
        if (heat) tmpC.lerp(tmpC2.set(heat), 0.55);
        tmpC.lerp(glowColor, Math.min(0.85, g));
        slabs.setColorAt(i, tmpC);
      }
      if (slabs.instanceColor) slabs.instanceColor.needsUpdate = true;
    },
    dispose() {
      disposables.forEach((d) => d.dispose());
      group.traverse((o) => {
        if (o instanceof InstancedMesh) o.dispose();
      });
    },
  };
}

/** Scene-built "Model Stack" tower: nLayers slabs coloured by pipeline stage. */
export function StackTower() {
  const scene = useScene();
  const config = useStore((s) => s.configs[scene.side]);
  const sim = simulateSafe(config);
  const holder = useRef<Group>(null);
  const built = useRef<BuiltTower | null>(null);

  const fp = config.slots.ffn.params;
  const numExperts = typeof fp.numExperts === 'number' ? fp.numExperts : 0;
  const spec: TowerSpec = {
    nLayers: config.model.nLayers,
    pp: Math.max(1, Math.min(ppOf(config, sim), config.model.nLayers)),
    attnColor: registry.get(config.slots.attention.moduleId)?.meta.color ?? THEME.slot.attention,
    ffnColor: registry.get(config.slots.ffn.moduleId)?.meta.color ?? THEME.slot.ffn,
    embColor: registry.get(config.slots.embedding.moduleId)?.meta.color ?? THEME.slot.embedding,
    moe: numExperts > 1,
    numExperts,
    denseLayers: typeof fp.denseLayers === 'number' ? fp.denseLayers : 0,
  };
  const specKey = JSON.stringify(spec);
  const m = useMemo(() => towerMetrics(spec.nLayers, spec.pp), [spec.nLayers, spec.pp]);

  useLayoutEffect(() => {
    const h = holder.current;
    if (!h) return;
    const t = buildTower(JSON.parse(specKey) as TowerSpec);
    if (scene.ghost) {
      t.group.traverse((o) => {
        const mat = (o as Mesh).material as MeshBasicMaterial | undefined;
        if (mat && 'opacity' in mat) {
          mat.transparent = true;
          mat.opacity = 0.2;
          mat.depthWrite = false;
          if ((mat as MeshBasicMaterial).color) mat.color.lerp(GHOST_TINT, 0.6); // side-B clay, as the slot visuals
        }
        o.raycast = () => {};
      });
    }
    h.add(t.group);
    built.current = t;
    return () => {
      h.remove(t.group);
      t.dispose();
      built.current = null;
    };
  }, [specKey, scene.ghost]);

  useSceneUpdater((f) => built.current?.update(f, scene.sim.current, scene.ghost));

  const stages = spec.pp;
  const stageLabels =
    !scene.ghost && stages > 1 && stages <= 16
      ? Array.from({ length: stages }, (_, s) => {
          const first = Math.floor((s * spec.nLayers) / stages);
          const last = Math.floor(((s + 1) * spec.nLayers) / stages) - 1;
          const midLayer = (first + last) / 2;
          const slab = midLayer / m.layersPerSlab;
          const y = slab * m.spacing + s * m.stageGap;
          return { s, first, last, y };
        })
      : [];

  return (
    <group position={VIEW_ORIGIN.stack as unknown as [number, number, number]}>
      <group
        ref={holder}
        onClick={
          scene.ghost
            ? undefined
            : (e) => {
                e.stopPropagation();
                useStore.getState().setZoom('layer');
              }
        }
        onPointerOver={
          scene.ghost
            ? undefined
            : (e) => {
                e.stopPropagation();
                document.body.style.cursor = 'zoom-in';
              }
        }
        onPointerOut={scene.ghost ? undefined : () => (document.body.style.cursor = '')}
      />
      {!scene.ghost && (
        <>
          <SceneHtml position={[0, m.height + 1.6, 0]} center pointerEvents="none">
            <div className="lb-caption">
              <div>
                <b>{spec.nLayers}</b> layers{stages > 1 ? ` · ${stages} pipeline stages` : ''}
              </div>
              <div className="lb-muted">
                {spec.moe ? `MoE · ${spec.numExperts} experts${spec.denseLayers > 0 ? ` · first ${spec.denseLayers} dense` : ''}` : 'Dense FFN'}
                {m.layersPerSlab > 1 ? ` · 1 slab = ${m.layersPerSlab} layers` : ''}
              </div>
            </div>
          </SceneHtml>
          {stageLabels.map((l) => (
            <SceneHtml key={l.s} position={[-m.width / 2 - 0.6, l.y, 0]} pointerEvents="none">
              <div className="lb-stage-label" style={{ ['--c' as string]: STAGE_PALETTE[l.s % STAGE_PALETTE.length] }}>
                PP{l.s} · L{l.first}–{l.last}
              </div>
            </SceneHtml>
          ))}
          <SceneHtml position={[-1.4, -0.2, m.depth / 2 + 0.8]} center pointerEvents="none">
            <div className="lb-legend-mini">
              <span style={{ background: spec.attnColor }} /> attn <span style={{ background: spec.ffnColor }} /> {spec.moe ? 'experts' : 'ffn'}
            </div>
          </SceneHtml>
        </>
      )}
    </group>
  );
}
