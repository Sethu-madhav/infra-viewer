import { useLayoutEffect, useMemo, useRef } from 'react';
import { SceneHtml } from './SceneHtml';
import { Color, Group, InstancedMesh, Mesh, MeshBasicMaterial, Object3D, SphereGeometry } from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { FrameState, SimulationResult } from '@/core/types';
import { registry } from '@/core/registry';
import { CLAY, THEME } from '@/visuals/theme';
import { stagePalette } from '@/visuals/lib/hardware';
import { enableShadows } from '@/visuals/lib/shadows';
import { ClockIntegrator } from '@/visuals/lib/kit';
import { GHOST_COLOR, GHOST_OPACITY } from '@/visuals/lib/heat';
import { makeClayMaterial } from '@/visuals/lib/materials';
import { useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { ppOf, towerMetrics, VIEW_ORIGIN, type TowerMetrics } from './views';
import { useScene, useSceneUpdater } from './sceneContext';

/** Ghost (B overlay) tint, shared with the shader `uGhost` colour. */
const GHOST_TINT = new Color(GHOST_COLOR); // side B colour

/** Same stage colours as the cluster diorama's stepped platforms. */
const STAGE_PALETTE = stagePalette(THEME);

/** Bone plinth under the tower, and the embedding slab that sits on it below layer 0. */
const PLINTH_H = 0.9;
const EMB_H = 0.28;
const EMB_Y = -0.2;
const PLINTH_TOP = EMB_Y - EMB_H / 2;
/** Raise so the plinth's base rests on the stage floor (VIEW_ORIGIN.stack is the tower's y = 0). */
const RAISE = PLINTH_H - PLINTH_TOP - VIEW_ORIGIN.stack[1];
/** Pipeline stages jog left / right so they read as separate groups, not one column. */
const STAGE_JOG = 0.3;
const BALL_R = 0.42;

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

const clay = (color: string | Color, roughness = 0.8) => makeClayMaterial(color, { roughness });
const rbox = (w: number, h: number, d: number, r: number, seg = 2) => new RoundedBoxGeometry(w, h, d, seg, Math.max(0.005, Math.min(r, w / 2, h / 2, d / 2) * 0.98));

/**
 * The model stack as a clay tower on a bone plinth: one rounded slab per layer group in its
 * pipeline-stage colour (stages separated by a gap and a sideways jog), attention / FFN inlays on
 * the front face (expert cubes for MoE layers), the embedding slab at the base and the LM-head cap
 * on top. A ball rides a pink track up the side with the forward pass and back down with the
 * backward pass; the slabs it passes take on the phase colour.
 */
function buildTower(spec: TowerSpec): BuiltTower {
  const m = towerMetrics(spec.nLayers, spec.pp);
  const group = new Group();
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);

  const slabY = new Float32Array(m.slabs);
  const slabX = new Float32Array(m.slabs);
  const slabStage = new Uint16Array(m.slabs);
  const slabMoE = new Uint8Array(m.slabs);
  const stageOf = (layer: number) => Math.min(spec.pp - 1, Math.floor((layer * spec.pp) / spec.nLayers));
  for (let i = 0; i < m.slabs; i++) {
    const layer = i * m.layersPerSlab;
    const st = stageOf(layer);
    slabStage[i] = st;
    slabY[i] = i * m.spacing + Math.min(st, m.slabs) * m.stageGap + m.thickness / 2;
    slabX[i] = spec.pp > 1 ? (st % 2 ? STAGE_JOG : -STAGE_JOG) : 0;
    slabMoE[i] = spec.moe && layer >= spec.denseLayers ? 1 : 0;
  }
  const frontZ = m.depth / 2;

  // Slabs
  const slabGeo = track(rbox(m.width, m.thickness, m.depth, Math.min(0.24, m.thickness * 0.42)));
  const slabMat = track(clay('#ffffff'));
  const slabs = new InstancedMesh(slabGeo, slabMat, m.slabs);
  const baseColors: Color[] = [];
  for (let i = 0; i < m.slabs; i++) {
    dummy.position.set(slabX[i]!, slabY[i]!, 0);
    dummy.updateMatrix();
    slabs.setMatrixAt(i, dummy.matrix);
    const c = new Color(STAGE_PALETTE[slabStage[i]! % STAGE_PALETTE.length]!);
    baseColors.push(c);
    slabs.setColorAt(i, c);
  }
  group.add(slabs);

  // Clay inlays on the front face: attention (all layers) front-left, FFN front-right.
  const inlayH = m.thickness * 0.55;
  const inlayD = 0.2;
  const attnGeo = track(rbox(3.7, inlayH, inlayD, inlayH * 0.45, 1));
  const attn = new InstancedMesh(attnGeo, track(clay(spec.attnColor, 0.7)), m.slabs);
  for (let i = 0; i < m.slabs; i++) {
    dummy.position.set(slabX[i]! - 2.3, slabY[i]!, frontZ + inlayD * 0.3);
    dummy.updateMatrix();
    attn.setMatrixAt(i, dummy.matrix);
  }
  group.add(attn);

  // FFN: continuous bar for dense layers, expert cubes for MoE layers.
  const denseCount = slabMoE.reduce((a, v) => a + (v ? 0 : 1), 0);
  const moeCount = m.slabs - denseCount;
  const ffnMat = track(clay(spec.ffnColor, 0.7));
  if (denseCount > 0) {
    const dense = new InstancedMesh(track(rbox(3.7, inlayH, inlayD, inlayH * 0.45, 1)), ffnMat, denseCount);
    let k = 0;
    for (let i = 0; i < m.slabs; i++) {
      if (slabMoE[i]) continue;
      dummy.position.set(slabX[i]! + 2.3, slabY[i]!, frontZ + inlayD * 0.3);
      dummy.updateMatrix();
      dense.setMatrixAt(k++, dummy.matrix);
    }
    group.add(dense);
  }
  if (moeCount > 0) {
    const E = Math.max(2, Math.min(8, spec.numExperts));
    const cubeW = 3.7 / E - 0.1;
    const cubeH = m.thickness * 0.72;
    const experts = new InstancedMesh(track(rbox(cubeW, cubeH, 0.3, Math.min(cubeW, cubeH) * 0.3, 1)), ffnMat, moeCount * E);
    let k = 0;
    for (let i = 0; i < m.slabs; i++) {
      if (!slabMoE[i]) continue;
      for (let e = 0; e < E; e++) {
        dummy.position.set(slabX[i]! + 0.45 + (e + 0.5) * (3.7 / E), slabY[i]!, frontZ + 0.08);
        dummy.updateMatrix();
        experts.setMatrixAt(k++, dummy.matrix);
      }
    }
    group.add(experts);
  }

  // Bone plinth, embedding slab on it, LM-head cap on top.
  const jog = spec.pp > 1 ? STAGE_JOG : 0;
  const plinth = new Mesh(track(rbox(m.width + 2 * jog + 3.6, PLINTH_H, m.depth + 3.2, 0.45, 4)), track(clay(CLAY.bone, 0.85)));
  plinth.position.set(0.5, PLINTH_TOP - PLINTH_H / 2, 0);
  group.add(plinth);
  const capGeo = track(rbox(m.width + 2 * jog + 0.8, EMB_H, m.depth + 0.8, 0.13, 3));
  const embMat = track(clay(spec.embColor, 0.75));
  const base = new Mesh(capGeo, embMat);
  base.position.y = EMB_Y;
  group.add(base);
  const top = new Mesh(capGeo, embMat);
  top.position.y = m.height + 0.25;
  group.add(top);

  // Pink track up the front-right corner with the pulse ball riding it.
  const trackX = m.width / 2 + jog + 1.05;
  const trackZ = frontZ - 0.55;
  const railH = m.height + 0.6 - PLINTH_TOP;
  const rail = new Mesh(track(rbox(0.7, railH, 0.7, 0.3, 3)), track(clay(THEME.accent.rose, 0.75)));
  rail.position.set(trackX, PLINTH_TOP + railH / 2, trackZ);
  group.add(rail);
  const ballMat = track(makeClayMaterial(THEME.accent.gold, { roughness: 0.6, emissiveIntensity: 0.08 }));
  const ball = new Mesh(track(new SphereGeometry(BALL_R, 24, 16)), ballMat);
  ball.position.set(trackX, 0, trackZ + 0.35 + BALL_R * 0.75);
  group.add(ball);

  const phaseColors = {
    forward: new Color(THEME.accent.gold),
    loss: new Color(THEME.phase.loss),
    backward: new Color(THEME.phase.backward),
    sync: new Color(THEME.phase.sync),
  };

  const clk = new ClockIntegrator();

  return {
    group,
    m,
    update(f, sim, ghost) {
      const t = clk.step(f).t;
      const H = m.height;
      let py = 0;
      if (f.phase === 'forward') py = f.phaseT * H;
      else if (f.phase === 'backward') py = (1 - f.phaseT) * H;
      else py = H;
      const pc = phaseColors[f.phase];
      ball.position.y = Math.max(BALL_R, py);
      ball.visible = !ghost && f.phase !== 'sync';
      ball.scale.setScalar(f.phase === 'loss' ? 1 + 0.18 * Math.sin(f.phaseT * Math.PI) : 1);
      ballMat.color.copy(pc);
      ballMat.emissive.copy(pc);
      const heat = f.heatmap && sim ? THEME.bottleneck[sim.bottleneck.dominant] : null;
      const sigma = Math.max(m.spacing * 3, H * 0.05);
      for (let i = 0; i < m.slabs; i++) {
        const y = slabY[i]!;
        let g = 0;
        if (f.phase === 'forward' || f.phase === 'backward') {
          const d = (y - py) / sigma;
          g = Math.exp(-d * d) * 0.65;
        } else if (f.phase === 'sync') g = 0.18 + 0.14 * Math.sin(t * 5 + i * 0.35);
        else g = 0.12 * f.phaseT;
        tmpC.copy(baseColors[i]!);
        if (heat) tmpC.lerp(tmpC2.set(heat), 0.55);
        tmpC.lerp(pc, Math.min(0.65, g));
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

/** Scene-built "Model Stack" tower: clay slabs per layer group, coloured by pipeline stage, on a plinth. */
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
          mat.opacity = GHOST_OPACITY;
          mat.depthWrite = false;
          if ((mat as MeshBasicMaterial).color) mat.color.lerp(GHOST_TINT, 0.6); // side-B clay, as the slot visuals
        }
        o.raycast = () => {};
      });
    }
    // After the ghost pass, so the translucent overlay neither casts nor receives.
    enableShadows(t.group);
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
    <group position={[VIEW_ORIGIN.stack[0], VIEW_ORIGIN.stack[1] + RAISE, VIEW_ORIGIN.stack[2]]}>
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
            <SceneHtml key={l.s} position={[-m.width / 2 - STAGE_JOG - 0.6, l.y, 0]} pointerEvents="none">
              <div className="lb-stage-label" style={{ ['--c' as string]: STAGE_PALETTE[l.s % STAGE_PALETTE.length] }}>
                PP{l.s} · L{l.first}–{l.last}
              </div>
            </SceneHtml>
          ))}
          <SceneHtml position={[-1.4, PLINTH_TOP - PLINTH_H / 2, m.depth / 2 + 1.7]} center pointerEvents="none">
            <div className="lb-legend-mini">
              <span style={{ background: spec.attnColor }} /> attn <span style={{ background: spec.ffnColor }} /> {spec.moe ? 'experts' : 'ffn'}
            </div>
          </SceneHtml>
        </>
      )}
    </group>
  );
}
