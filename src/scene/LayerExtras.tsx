import { useLayoutEffect, useRef } from 'react';
import {
  Color,
  DynamicDrawUsage,
  Group,
  InstancedMesh,
  LatheGeometry,
  Mesh,
  type MeshPhysicalMaterial,
  Object3D,
  SphereGeometry,
  TorusGeometry,
  TubeGeometry,
  Vector2,
  Vector3,
  type BufferGeometry,
} from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { FrameState, Vec3 } from '@/core/types';
import { BENCH_SLOTS, LAYER_ANCHORS as A, RUNTIME_BENCH as B, posencDock, type BenchSlot } from '@/core/slots';
import { CLAY, THEME } from '@/visuals/theme';
import { enableShadows } from '@/visuals/lib/shadows';
import { makeClayMaterial } from '@/visuals/lib/materials';
import { ClockIntegrator, phaseProgress } from '@/visuals/lib/kit';
import { useStore } from '@/state/store';
import { SPINE_X, VIEW_ORIGIN } from './views';
import { useScene, useSceneUpdater } from './sceneContext';
import { SlotLabel, useSurfacePin } from './SceneLabels';
import { SceneHtml } from './SceneHtml';
import {
  ADD_R,
  BAYS,
  BENCH_X,
  HERO_DECK,
  LANE_R,
  LAYER_EYE,
  LANE_Z,
  LAYER_FRAME as F,
  PIPE_R,
  PLINTH,
  SERVICE_LANES,
  SPINE,
  TAP_Y,
  bayInPath,
  bayOutPath,
  embedPaths,
  headPath,
  laneActivity,
  lanePath,
  layerLabelSpots,
  layerTagSpots,
  roundedPath,
  tagText,
  type LabelSpot,
  type TagSpot,
} from './layerLayout';

const N_BALLS = 22;
const BALL_R = 0.26;
const BEADS_PER_LANE = 6;
const BEAD_R = 0.14;
/** Bead speed along a service lane (world units per animation second). */
const BEAD_SPEED = 2.4;
const SAMPLES = 220;
const dummy = new Object3D();

interface Built {
  group: Group;
  update(f: FrameState, recomputeId: string): void;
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

const SLOT_COLOR: Record<BenchSlot, string> = {
  precision: THEME.slot.precision,
  recompute: THEME.slot.recompute,
  optimizer: THEME.slot.optimizer,
  parallelism: THEME.slot.parallelism,
};

/**
 * Layer-view scaffolding as one Soft 3D diorama:
 * - a bone plinth with a low stepped front bench (the training runtime) holding the four policy
 *   instruments side by side, each on a pad ringed in its slot colour;
 * - the residual stream as an authoritative pink highway from the embedding junction to the head
 *   crossover, activation balls riding it, a fork collar where each skip branch leaves and a gold
 *   ⊕ collar where it returns; each branch is one connected U (highway → under the pre-norm collar
 *   → into the sub-block floor, out of its top → back into the ⊕);
 * - a standing clay frame around the repeated layer (Attention bay | FFN bay) with the Embedding
 *   below and the final norm + LM head above it; its right post is the runtime service riser,
 *   where one lane per instrument climbs from the bench to what it governs, beads pulsing in the
 *   phase colour while that policy is at work;
 * - the cradle (and feed) for the positional encoding wherever it docks (see `posencDock`).
 */
function buildExtras(posencId: string): Built {
  const group = new Group();
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);
  const add = (geo: BufferGeometry, mat: MeshPhysicalMaterial, x: number, y: number, z: number) => {
    const m = new Mesh(geo, mat);
    m.position.set(x, y, z);
    group.add(m);
    return m;
  };
  /** Box spanning [x0,x1] × [y0,y1] × [z0,z1]. */
  const slab = (mat: MeshPhysicalMaterial, x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, r: number, seg = 3) =>
    add(track(rbox(x1 - x0, y1 - y0, z1 - z0, r, seg)), mat, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
  const tube = (pts: Vec3[], mat: MeshPhysicalMaterial, r = PIPE_R, corner = 0.45) => {
    const curve = roundedPath(pts, corner);
    const seg = Math.max(24, Math.ceil(curve.getLength() * 6));
    group.add(new Mesh(track(new TubeGeometry(curve, seg, r, 10, false)), mat));
    return curve;
  };

  const boneMat = track(clay(CLAY.bone, 0.85));
  const paleMat = track(clay(CLAY.boneLight, 0.85));
  const frameMat = track(clay('#d6ccbb', 0.82));
  const pink = track(clay(THEME.accent.rose, 0.75));
  const pipeMat = track(clay(new Color(THEME.accent.rose).lerp(new Color('#ffffff'), 0.25), 0.75));
  const addMat = track(clay(THEME.accent.gold, 0.7));
  const plusMat = track(clay(CLAY.cream, 0.7));

  // ── Plinth, runtime bench, hero deck ──────────────────────────────────────────────
  slab(boneMat, PLINTH.x0, PLINTH.x1, PLINTH.bottom, PLINTH.top, PLINTH.z0, PLINTH.z1, 0.5, 4);
  // The bench tucks under the plinth's front face, one step lower.
  slab(boneMat, BENCH_X.x0, BENCH_X.x1, PLINTH.bottom, B.topY, B.z0 - 0.6, B.z1, 0.24, 4);
  // A pale console lip along the bench front.
  slab(paleMat, BENCH_X.x0 + 0.35, BENCH_X.x1 - 0.35, B.topY - 0.02, B.topY + 0.07, B.z1 - 0.55, B.z1 - 0.2, 0.04, 2);
  const deckTop = PLINTH.top + HERO_DECK.h;
  slab(paleMat, HERO_DECK.x0, HERO_DECK.x1, PLINTH.top - 0.05, deckTop, HERO_DECK.z0, HERO_DECK.z1, 0.14);
  // Pedestal under the embedding plinth (its bottom sits 1 under embeddingY).
  slab(boneMat, -2.0, 2.0, deckTop - 0.05, A.embeddingY - 0.98, -1.35, 1.35, 0.2);

  // Bench stations: a pale pad per instrument, ringed in its slot colour (the ring warms with activity).
  const padGeo = track(puck(B.padR, B.padH, 0.07));
  const ringGeo = track(new TorusGeometry(B.padR + 0.03, 0.075, 10, 64));
  ringGeo.rotateX(Math.PI / 2);
  const laneMats = {} as Record<BenchSlot, MeshPhysicalMaterial>;
  const laneIdle = {} as Record<BenchSlot, Color>;
  const laneHot = {} as Record<BenchSlot, Color>;
  for (const s of BENCH_SLOTS) {
    laneHot[s] = new Color(SLOT_COLOR[s]);
    laneIdle[s] = new Color(SLOT_COLOR[s]).lerp(new Color(CLAY.bone), 0.5);
    laneMats[s] = track(clay(laneIdle[s], 0.72));
    const x = B.stations[s];
    add(padGeo, paleMat, x, B.topY + B.padH / 2, B.stationZ);
    add(ringGeo, laneMats[s], x, B.topY + 0.06, B.stationZ);
  }

  // ── The repeated-layer frame ──────────────────────────────────────────────────────
  const fz0 = F.z - F.depth / 2, fz1 = F.z + F.depth / 2;
  const barTop = F.topY + F.barH / 2;
  // Left leg on the hero deck, right (service) post on the plinth.
  slab(frameMat, F.x0 - F.postW / 2, F.x0 + F.postW / 2, deckTop - 0.05, barTop, fz0, fz1, 0.16);
  slab(frameMat, F.x1 - F.serviceW / 2, F.x1 + F.serviceW / 2, PLINTH.top - 0.05, barTop, fz0, fz1, 0.16);
  // Boundary bars (below the attention fork, above the last ⊕) and the bay divider.
  for (const y of [F.bottomY, F.topY]) slab(frameMat, F.x0 - F.postW / 2, F.x1 + F.serviceW / 2, y - F.barH / 2, y + F.barH / 2, fz0 - 0.02, fz1 + 0.02, 0.12);
  slab(frameMat, F.x0, F.x1, F.dividerY - 0.07, F.dividerY + 0.07, F.z - 0.1, F.z + 0.1, 0.06, 2);
  // Tap clamps across the lanes and stubs from the service post into the sub-block plinths.
  for (const [y, tx, tz] of [
    [TAP_Y.attention, 2.45, -1.7],
    [TAP_Y.ffn, 2.0, -1.45],
  ] as const) {
    slab(paleMat, F.x1 - F.serviceW / 2 - 0.05, F.x1 + F.serviceW / 2 + 0.05, y - 0.11, y + 0.11, fz1 - 0.02, LANE_Z + LANE_R + 0.06, 0.05, 2);
    tube(
      [
        [F.x1 - F.serviceW / 2 + 0.1, y, F.z],
        [tx, y, tz],
      ],
      boneMat,
      0.1,
    );
  }

  // ── Residual highway ─────────────────────────────────────────────────────────────
  const junctionBottom = SPINE.junctionY - SPINE.junctionH / 2;
  slab(boneMat, SPINE_X - 0.36, SPINE_X + 0.36, deckTop - 0.05, junctionBottom + 0.05, -0.24, 0.24, 0.14);
  slab(paleMat, SPINE_X - 0.7, SPINE_X + 0.7, junctionBottom, SPINE.junctionY + SPINE.junctionH / 2, -0.5, 0.5, 0.26);
  const span = SPINE.topY - SPINE.bottomY;
  add(track(rbox(SPINE.w, span, SPINE.d, 0.3)), pink, SPINE_X, SPINE.bottomY + span / 2, 0);

  // Fork collars where each skip branch leaves; ⊕ collars where it returns.
  const forkGeo = track(puck(0.7, 0.3, 0.1));
  const collarGeo = track(puck(ADD_R + 0.06, 0.5));
  const barGeo = track(rbox(0.42, 0.1, 0.1, 0.04, 1));
  for (const b of BAYS) {
    add(forkGeo, paleMat, SPINE_X, b.forkY, 0);
    add(collarGeo, addMat, SPINE_X, b.resY, 0);
    add(barGeo, plusMat, SPINE_X, b.resY, ADD_R + 0.08);
    add(barGeo, plusMat, SPINE_X, b.resY, ADD_R + 0.08).rotation.z = Math.PI / 2;
    tube(bayInPath(b), pipeMat);
    tube(bayOutPath(b), pipeMat);
  }
  for (const p of embedPaths(posencId)) tube(p, pipeMat);
  tube(headPath(), pipeMat);

  // ── Positional-encoding cradle at its dock ───────────────────────────────────────
  const dock = posencDock(posencId);
  const [dx, , dz] = dock.anchor;
  const posMat = track(clay(new Color(THEME.slot.posenc).lerp(new Color('#ffffff'), 0.15), 0.72));
  if (dock.kind === 'qk-wing') {
    const cx0 = dx - dock.halfW - 0.2, cx1 = dx + dock.halfW + 0.2;
    slab(paleMat, cx0, cx1, dock.cradleTop - 0.2, dock.cradleTop, dz - dock.halfD - 0.22, dz + dock.halfD + 0.22, 0.08);
    // Arm bolted into the attention plinth's right face.
    slab(boneMat, 2.6, cx0 + 0.3, dock.cradleTop - 0.2, dock.cradleTop - 0.03, -0.45, 0.45, 0.07);
    // Feed: from the posenc plinth over into the attention tray (the Q/K input side).
    tube(
      [
        [dx - dock.halfW + 0.35, dock.cradleTop + 0.1, 0.35],
        [dx - dock.halfW + 0.35, dock.cradleTop + 0.55, 0.35],
        [2.35, dock.cradleTop + 0.55, 0.35],
        [2.35, dock.cradleTop + 0.1, 0.35],
      ],
      posMat,
      0.085,
      0.22,
    );
  } else if (dock.kind === 'score-board') {
    const cx0 = dx - dock.halfW - 0.2, cx1 = dx + dock.halfW + 0.2;
    slab(paleMat, cx0, cx1, dock.cradleTop - 0.2, dock.cradleTop, dz - dock.halfD - 0.2, dz + dock.halfD + 0.2, 0.08);
    // Arm off the kernel's score board, passing behind the service post.
    slab(boneMat, 2.2, cx0 + 0.3, dock.cradleTop - 0.2, dock.cradleTop - 0.03, -4.05, -3.65, 0.07);
    // Feed: bias into the score matrix tiles.
    tube(
      [
        [dx - dock.halfW + 0.35, dock.cradleTop + 0.1, dz - 0.5],
        [dx - dock.halfW + 0.35, dock.cradleTop + 0.8, -3.5],
        [2.0, dock.cradleTop + 0.8, -3.5],
      ],
      posMat,
      0.085,
      0.3,
    );
  }

  // ── Runtime service lanes ────────────────────────────────────────────────────────
  interface Lane {
    slot: BenchSlot;
    pts: Vector3[];
    len: number;
    act: number;
  }
  const lanes: Lane[] = BENCH_SLOTS.map((slot) => {
    const curve = tube(lanePath(slot), laneMats[slot], LANE_R, 0.35);
    return { slot, pts: curve.getSpacedPoints(SAMPLES), len: curve.getLength(), act: 0 };
  });
  // A cap where the optimizer / parallelism lanes end, under the top boundary bar.
  slab(paleMat, F.x1 - 0.05, F.x1 + F.serviceW / 2 + 0.05, SERVICE_LANES.optimizer.endY - 0.12, SERVICE_LANES.optimizer.endY + 0.1, fz1 - 0.02, LANE_Z + LANE_R + 0.06, 0.05, 2);

  const beadMat = track(clay('#ffffff', 0.55));
  const beads = new InstancedMesh(track(new SphereGeometry(1, 12, 10)), beadMat, lanes.length * BEADS_PER_LANE);
  beads.instanceMatrix.setUsage(DynamicDrawUsage);
  beads.frustumCulled = false;
  const tmpC = new Color();
  for (let i = 0; i < beads.count; i++) beads.setColorAt(i, tmpC.set(THEME.phase.forward));
  group.add(beads);

  // ── Activation balls riding the highway ──────────────────────────────────────────
  const ballMat = track(clay(THEME.accent.gold, 0.6));
  const balls = new InstancedMesh(track(new SphereGeometry(BALL_R, 16, 12)), ballMat, N_BALLS);
  balls.instanceMatrix.setUsage(DynamicDrawUsage);
  balls.frustumCulled = false;
  group.add(balls);
  const ballZ = SPINE.d / 2 + BALL_R * 0.8;
  const ballLo = SPINE.bottomY + 0.1, ballHi = SPINE.topY - 0.1;

  enableShadows(group);
  // Beads are light, moving accents: they neither cast nor need shadows.
  beads.castShadow = false;

  const ballColor = {
    forward: new Color(THEME.accent.gold),
    backward: new Color(THEME.phase.backward),
    loss: new Color(THEME.phase.loss),
    sync: new Color(CLAY.cream),
  };
  const phaseColor = {
    forward: new Color(THEME.phase.forward),
    backward: new Color(THEME.phase.backward),
    loss: new Color(THEME.phase.loss),
    sync: new Color(THEME.phase.sync),
  };

  // Shared clock rules: the balls pause with playback, follow speed × stepRate, and ease through
  // forward ↔ backward reversals instead of jumping.
  const clk = new ClockIntegrator();
  const p = new Vector3();

  return {
    group,
    update(f, recomputeId) {
      clk.step(f);
      const flow = clk.flow;
      ballMat.color.copy(ballColor[f.phase]);
      // Activation front: forward climbs, backward descends (in four jumps under reduced motion).
      const prog = phaseProgress(f.phaseT);
      const front = f.phase === 'forward' ? prog : f.phase === 'backward' ? 1 - prog : 1;
      for (let i = 0; i < N_BALLS; i++) {
        let u = (i / N_BALLS + flow * 0.05) % 1;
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
        dummy.position.set(SPINE_X, ballLo + BALL_R + u * (ballHi - ballLo - 2 * BALL_R), ballZ);
        dummy.scale.setScalar(Math.max(0, s));
        dummy.updateMatrix();
        balls.setMatrixAt(i, dummy.matrix);
      }
      balls.instanceMatrix.needsUpdate = true;

      // Service lanes: each eases toward its phase activity; beads travel bench → target.
      const k = Math.min(1, clk.dt * 5);
      const pc = phaseColor[f.phase];
      lanes.forEach((lane, li) => {
        lane.act += (laneActivity(lane.slot, f.phase, recomputeId) - lane.act) * k;
        const a = lane.act;
        const m = laneMats[lane.slot];
        m.color.copy(laneIdle[lane.slot]).lerp(laneHot[lane.slot], a);
        m.emissive.copy(laneHot[lane.slot]);
        m.emissiveIntensity = 0.22 * a;
        const n = lane.pts.length - 1;
        for (let j = 0; j < BEADS_PER_LANE; j++) {
          let u = (j / BEADS_PER_LANE + (clk.t * BEAD_SPEED) / lane.len) % 1;
          if (u < 0) u += 1;
          const x = u * n, i0 = Math.floor(x), i1 = Math.min(n, i0 + 1);
          p.lerpVectors(lane.pts[i0], lane.pts[i1], x - i0);
          // Fade in leaving the bench and out arriving at the target.
          const s = BEAD_R * a * Math.min(1, u / 0.05, (1 - u) / 0.05);
          dummy.position.copy(p);
          dummy.scale.setScalar(Math.max(0, s));
          dummy.updateMatrix();
          const idx = li * BEADS_PER_LANE + j;
          beads.setMatrixAt(idx, dummy.matrix);
          beads.setColorAt(idx, tmpC.copy(pc).lerp(laneHot[lane.slot], 0.25));
        }
      });
      beads.instanceMatrix.needsUpdate = true;
      if (beads.instanceColor) beads.instanceColor.needsUpdate = true;
    },
    dispose() {
      disposables.forEach((d) => d.dispose());
      balls.dispose();
      beads.dispose();
    },
  };
}

/** Scaffold tag dots: highway pink, ⊕ gold, bookends in the embedding colour, frame and bench neutral. */
const TAG_COLOR: Record<TagSpot['kind'], string> = {
  residual: THEME.accent.rose,
  add: THEME.accent.gold,
  layer: CLAY.slate,
  input: THEME.slot.embedding,
  output: THEME.slot.embedding,
  bench: CLAY.slate,
};

function ScaffoldTag({ position, color, side, children }: { position: Vec3; color: string; side: TagSpot['side']; children: string }) {
  const mod = side === 'center' ? ' lb-scaffold-tag--center' : side === 'east' ? ' lb-scaffold-tag--east' : '';
  return (
    <SceneHtml position={position} pointerEvents="none">
      <div className={`lb-scaffold-tag${mod}`} style={{ ['--c' as string]: color }}>
        {children}
      </div>
    </SceneHtml>
  );
}

/** A slot callout whose pin is resolved onto the mounted visual's surface. */
function LayerCallout({ spot }: { spot: LabelSpot }) {
  const pin = useSurfacePin(spot.slot, spot.aim, LAYER_EYE, VIEW_ORIGIN.layer);
  return <SlotLabel slot={spot.slot} card={spot.card} pin={pin} align={spot.align} />;
}

/**
 * Layer plinth and runtime bench, residual highway with riding balls, connected skip branches and ⊕
 * collars, the repeated-layer frame with its service lanes, the posenc cradle, and the floating
 * slot labels and scaffold tags (layer view).
 */
export function LayerExtras() {
  const scene = useScene();
  const posencId = useStore((s) => s.config.slots.posenc.moduleId);
  const nLayers = useStore((s) => s.config.model.nLayers);
  const normParams = useStore((s) => s.config.slots.norm.params);
  const holder = useRef<Group>(null);
  const built = useRef<Built | null>(null);

  useLayoutEffect(() => {
    const h = holder.current;
    if (!h) return;
    const b = buildExtras(posencId);
    h.add(b.group);
    built.current = b;
    return () => {
      h.remove(b.group);
      b.dispose();
      built.current = null;
    };
  }, [posencId]);

  useSceneUpdater((f) => built.current?.update(f, scene.config.current.slots.recompute?.moduleId ?? 'recompute-selective'));

  return (
    <>
      <group ref={holder} />
      {layerLabelSpots(posencId, normParams).map((l) => (
        <LayerCallout key={l.slot} spot={l} />
      ))}
      {/* Passive callouts naming the scaffold itself (not clickable, clear of every slot label). */}
      {layerTagSpots().map((t) => (
        <ScaffoldTag key={t.kind} position={t.position} color={TAG_COLOR[t.kind]} side={t.side}>
          {tagText(t.kind, nLayers)}
        </ScaffoldTag>
      ))}
    </>
  );
}
