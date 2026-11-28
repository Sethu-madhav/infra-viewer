import { useLayoutEffect, useRef } from 'react';
import {
  CatmullRomCurve3,
  Color,
  DynamicDrawUsage,
  Group,
  InstancedMesh,
  LatheGeometry,
  Mesh,
  type MeshPhysicalMaterial,
  Object3D,
  SphereGeometry,
  TubeGeometry,
  Vector2,
  Vector3,
  type BufferGeometry,
} from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { FrameState } from '@/core/types';
import { LAYER_ANCHORS as A, SLOTS } from '@/core/slots';
import { CLAY, THEME } from '@/visuals/theme';
import { enableShadows } from '@/visuals/lib/shadows';
import { makeClayMaterial } from '@/visuals/lib/materials';
import { ClockIntegrator } from '@/visuals/lib/kit';
import { DAIS_X, SPINE_X, VIEW_ORIGIN } from './views';
import { useSceneUpdater } from './sceneContext';
import { SlotLabel } from './SceneLabels';
import { SceneHtml } from './SceneHtml';

const N_BALLS = 18;
const BALL_R = 0.26;
const dummy = new Object3D();

/** The layer's bone plinth: its top is the layer's bottom, its base the stage floor. */
const PLINTH_TOP = A.layerBottomY;
const PLINTH_BOTTOM = -VIEW_ORIGIN.layer[1];
/** Footprint: from just left of the residual track to just right of the policy dais. */
const PLINTH_X0 = SPINE_X - 2.4;
const PLINTH_X1 = DAIS_X + 4.4;
const PLINTH_D = 10.5;
/** Residual track cross-section (x × z); the balls ride its front face. */
const TRACK_W = 0.9;
const TRACK_D = 0.55;

interface Built {
  group: Group;
  update(f: FrameState): void;
  dispose(): void;
}

const clay = (color: string | Color, roughness = 0.8) => makeClayMaterial(color, { roughness });
const rbox = (w: number, h: number, d: number, r: number, seg = 3) => new RoundedBoxGeometry(w, h, d, seg, Math.max(0.005, Math.min(r, w / 2, h / 2, d / 2) * 0.98));

/** Clay puck (axis Y, centred): a lathed profile with a rounded rim, so discs read as clay, not cylinders. */
function puck(r: number, h: number, bevel = Math.min(h * 0.4, r * 0.3)): LatheGeometry {
  const pts = [new Vector2(0, -h / 2)];
  const n = 5;
  for (let i = 0; i <= n; i++) {
    const a = -Math.PI / 2 + (i / n) * (Math.PI / 2);
    pts.push(new Vector2(r - bevel + Math.cos(a) * bevel, -h / 2 + bevel + Math.sin(a) * bevel));
  }
  for (let i = 0; i <= n; i++) {
    const a = (i / n) * (Math.PI / 2);
    pts.push(new Vector2(r - bevel + Math.cos(a) * bevel, h / 2 - bevel + Math.sin(a) * bevel));
  }
  pts.push(new Vector2(0, h / 2));
  return new LatheGeometry(pts, 48);
}

/**
 * Layer-view scaffolding as one Soft 3D diorama: a bone plinth under the whole layer, a pale deck
 * under the module column, the residual stream as a pink clay track with balls riding up it
 * (forward) or down it (backward), thin pink skip pipes into and out of each sub-block, gold clay
 * pucks for the residual adds, and a stepped clay dais with shelves for the policy glyphs.
 */
function buildExtras(): Built {
  const group = new Group();
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);
  const add = (geo: BufferGeometry, mat: MeshPhysicalMaterial, x: number, y: number, z: number) => {
    const m = new Mesh(geo, mat);
    m.position.set(x, y, z);
    group.add(m);
    return m;
  };
  const bh = A.blockHalfHeight;

  // Plinth and the deck under the module column.
  const boneMat = track(clay(CLAY.bone, 0.85));
  const paleMat = track(clay(CLAY.boneLight, 0.85));
  const plinthH = PLINTH_TOP - PLINTH_BOTTOM;
  add(track(rbox(PLINTH_X1 - PLINTH_X0, plinthH, PLINTH_D, 0.5, 4)), boneMat, (PLINTH_X0 + PLINTH_X1) / 2, PLINTH_BOTTOM + plinthH / 2, 0);
  const deckH = 0.3;
  add(track(rbox(9, deckH, 8.6, 0.14)), paleMat, 0, PLINTH_TOP + deckH / 2, 0);

  // Residual stream: a pink clay track from the plinth to the top of the layer.
  const bottom = PLINTH_TOP;
  const top = A.layerTopY - 0.4;
  const span = top - bottom;
  const pink = track(clay(THEME.accent.rose, 0.75));
  add(track(rbox(TRACK_W, span, TRACK_D, 0.26)), pink, SPINE_X, bottom + span / 2, 0);

  // Skip pipes: spine → sub-block input, sub-block output → ⊕ at residualY.
  const pipeMat = track(clay(new Color(THEME.accent.rose).lerp(new Color('#ffffff'), 0.25), 0.75));
  const pipe = (pts: [number, number, number][]) => {
    group.add(new Mesh(track(new TubeGeometry(new CatmullRomCurve3(pts.map((p) => new Vector3(...p))), 32, 0.09, 10, false)), pipeMat));
  };
  for (const [y, resY] of [
    [A.attentionY, A.residual1Y],
    [A.ffnY, A.residual2Y],
  ] as const) {
    pipe([
      [SPINE_X, y - bh - 0.9, 0],
      [SPINE_X + 1.6, y - bh - 0.75, 0.4],
      [-1.2, y - bh - 0.35, 0.3],
      [0, y - bh + 0.1, 0],
    ]);
    pipe([
      [0, y + bh - 0.1, 0],
      [-1.2, resY - 0.1, 0.3],
      [SPINE_X + 1.6, resY + 0.05, 0.4],
      [SPINE_X + 0.5, resY, 0],
    ]);
  }
  // Embedding → spine
  pipe([
    [0, A.embeddingY + 0.9, 0],
    [-2.5, A.embeddingY + 1.3, 0.3],
    [SPINE_X, A.embeddingY + 2.0, 0],
  ]);

  // ⊕ residual adds: a gold clay collar on the track with a cream plus on its front.
  const addMat = track(clay(THEME.accent.gold, 0.7));
  const plusMat = track(clay(CLAY.cream, 0.7));
  const collarGeo = track(puck(0.72, 0.5));
  const barGeo = track(rbox(0.42, 0.1, 0.1, 0.04, 1));
  for (const y of [A.residual1Y, A.residual2Y]) {
    add(collarGeo, addMat, SPINE_X, y, 0);
    add(barGeo, plusMat, SPINE_X, y, 0.74);
    add(barGeo, plusMat, SPINE_X, y, 0.74).rotation.z = Math.PI / 2;
  }

  // Activation balls riding the track's front face.
  const ballMat = track(clay(THEME.accent.gold, 0.6));
  const balls = new InstancedMesh(track(new SphereGeometry(BALL_R, 16, 12)), ballMat, N_BALLS);
  balls.instanceMatrix.setUsage(DynamicDrawUsage);
  balls.frustumCulled = false;
  group.add(balls);
  const ballZ = TRACK_D / 2 + BALL_R * 0.8;

  // Policy dais: three stepped clay discs, a clay column and one shelf per policy glyph.
  const daisSlots = SLOTS.filter((s) => s.views.includes('layer') && s.layerAnchor[0] === DAIS_X);
  const maxY = Math.max(...daisSlots.map((s) => s.layerAnchor[1]), 6);
  let daisTop = PLINTH_TOP;
  for (const [r, h, mat] of [
    [3.9, 0.5, boneMat],
    [3.4, 0.45, paleMat],
    [2.9, 0.4, boneMat],
  ] as const) {
    add(track(puck(r, h, 0.16)), mat, DAIS_X, daisTop + h / 2, 0);
    daisTop += h;
  }
  const colZ = -1.85;
  const colTop = maxY + 1.2;
  add(track(rbox(0.7, colTop - daisTop, 0.7, 0.3)), paleMat, DAIS_X, (daisTop + colTop) / 2, colZ);
  const shelfGeo = track(puck(1.6, 0.3, 0.12));
  // Shelf top at layerAnchor − 1.15, flush with the glyphs' base (GLYPH_HALO.y in glyphs.ts).
  for (const s of daisSlots) add(shelfGeo, paleMat, DAIS_X, s.layerAnchor[1] - 1.3, 0);

  enableShadows(group);

  const ballColor = {
    forward: new Color(THEME.accent.gold),
    backward: new Color(THEME.phase.backward),
    loss: new Color(THEME.phase.loss),
    sync: new Color(CLAY.cream),
  };

  // Shared clock rules: the balls pause with playback, follow speed × stepRate, and ease through
  // forward ↔ backward reversals instead of jumping.
  const clk = new ClockIntegrator();

  return {
    group,
    update(f) {
      const flow = clk.step(f).flow;
      ballMat.color.copy(ballColor[f.phase]);
      // Activation front: forward climbs, backward descends.
      const front = f.phase === 'forward' ? f.phaseT : f.phase === 'backward' ? 1 - f.phaseT : 1;
      for (let i = 0; i < N_BALLS; i++) {
        let u = (i / N_BALLS + flow * 0.06) % 1;
        if (u < 0) u += 1;
        let s = 1;
        if (f.phase === 'forward') s = u <= front ? 1 : 0;
        else if (f.phase === 'backward') s = u >= front ? 1 : 0;
        else if (f.phase === 'loss') s = u > 0.85 ? 1.25 : 0.6;
        else s = 0.85;
        // The ball at the front is a little larger, so the wave reads at a glance.
        if ((f.phase === 'forward' || f.phase === 'backward') && Math.abs(u - front) < 0.05) s *= 1.3;
        // Grow in at the bottom and shrink out at the top instead of popping.
        s *= Math.min(1, u / 0.04, (1 - u) / 0.04);
        dummy.position.set(SPINE_X, bottom + BALL_R + u * (span - 2 * BALL_R), ballZ);
        dummy.scale.setScalar(Math.max(0, s));
        dummy.updateMatrix();
        balls.setMatrixAt(i, dummy.matrix);
      }
      balls.instanceMatrix.needsUpdate = true;
    },
    dispose() {
      disposables.forEach((d) => d.dispose());
      balls.dispose();
    },
  };
}

/** Layer plinth, residual track with riding balls, skip pipes, add pucks, policy dais and floating labels (layer view). */
/** Same pink as the residual track the balls ride. */
const RESIDUAL_TAG = THEME.accent.rose;

function ScaffoldTag({ position, color, center, children }: { position: [number, number, number]; color: string; center?: boolean; children: string }) {
  return (
    <SceneHtml position={position} pointerEvents="none">
      <div className={`lb-scaffold-tag${center ? ' lb-scaffold-tag--center' : ''}`} style={{ ['--c' as string]: color }}>
        {children}
      </div>
    </SceneHtml>
  );
}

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
      {/* Passive callouts naming the scaffold itself (not clickable, clear of every slot label). */}
      <ScaffoldTag position={[SPINE_X - 0.55, A.posencY, 0]} color={RESIDUAL_TAG}>
        Residual stream
      </ScaffoldTag>
      <ScaffoldTag position={[SPINE_X - 0.55, A.residual2Y, 0]} color={RESIDUAL_TAG}>
        ⊕ Residual add
      </ScaffoldTag>
      <ScaffoldTag position={[DAIS_X, A.layerBottomY + 0.65, 3.1]} color={CLAY.slate} center>
        Training policies
      </ScaffoldTag>
    </>
  );
}
