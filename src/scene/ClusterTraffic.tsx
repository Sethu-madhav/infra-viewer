import { useLayoutEffect, useRef } from 'react';
import { SceneHtml } from './SceneHtml';
import {
  Color,
  DynamicDrawUsage,
  Group,
  InstancedMesh,
  Mesh,
  Object3D,
  SphereGeometry,
  TubeGeometry,
  Vector3,
  type BufferGeometry,
} from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { FrameState, TrainingPhase, Vec3 } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { registry } from '@/core/registry';
import { THEME } from '@/visuals/theme';
import { FnCurve } from '@/visuals/lib/geo';
import { ClockIntegrator } from '@/visuals/lib/kit';
import { makeClayMaterial } from '@/visuals/lib/materials';
import { clusterStages, nodeTopFor } from '@/visuals/lib/hardware';
import { useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { clusterInfo } from './views';
import { useScene, useSceneUpdater } from './sceneContext';
import { fmtInt } from '@/ui/format';

type LaneKind = 'pp' | 'dp' | 'ep';
interface Lane {
  from: Vec3;
  to: Vec3;
  kind: LaneKind;
  height: number;
  /** DP all-reduce runs both ways along one pipe: alternate balls travel back. */
  both: boolean;
}

const PER_LANE = 4;
const KINDS: LaneKind[] = ['pp', 'dp', 'ep'];
/** Pipe and ball radius per lane kind: PP is the chunky pipe between stages, DP / EP thinner overhead. */
const PIPE_R: Record<LaneKind, number> = { pp: 0.17, dp: 0.08, ep: 0.1 };
const BALL_R: Record<LaneKind, number> = { pp: 0.32, dp: 0.24, ep: 0.26 };
/** Ball colours (also the legend): yellow activations, cobalt gradients, orange expert tokens. */
const BALL_COLOR: Record<LaneKind, string> = { pp: THEME.accent.gold, dp: THEME.accent.cobalt, ep: THEME.accent.magenta };
const dummy = new Object3D();

/** Which lane kinds are active (and in which direction) per phase. */
function laneActivity(kind: LaneKind, phase: TrainingPhase): number {
  if (kind === 'dp') return phase === 'sync' ? 1 : 0;
  if (kind === 'pp') return phase === 'forward' ? 1 : phase === 'backward' ? -1 : 0;
  return phase === 'forward' || phase === 'backward' ? 1 : 0;
}

/** Point on a lane at u ∈ [0, 1]: straight in plan, arched by `height` (pipes and balls share it). */
function lanePoint(l: Lane, u: number, out: Vector3): Vector3 {
  return out.set(
    l.from[0] + (l.to[0] - l.from[0]) * u,
    l.from[1] + (l.to[1] - l.from[1]) * u + Math.sin(u * Math.PI) * l.height,
    l.from[2] + (l.to[2] - l.from[2]) * u,
  );
}

/**
 * Lanes between visible nodes (positions are already the tops of the nodes on their platforms).
 * PP: node → the next column where the pipeline stage changes (up the steps). DP: each node and its
 * replica half the cluster away. EP: a fixed random sample of node pairs.
 */
function buildLanes(positions: Vec3[], cols: number, stageOf: number[], pp: number, dp: number, ep: number): Lane[] {
  const n = positions.length;
  const lanes: Lane[] = [];
  if (n < 2) return lanes;
  if (pp > 1)
    for (let i = 0; i < n; i++) {
      const c = i % cols;
      const j = i + 1;
      if (c + 1 < cols && j < n && stageOf[j] !== stageOf[i]) lanes.push({ from: positions[i]!, to: positions[j]!, kind: 'pp', height: 1.4, both: false });
    }
  if (dp > 1) {
    const half = Math.max(1, Math.floor(n / 2));
    for (let i = 0; i < n; i++) {
      const j = (i + half) % n;
      if (j > i) lanes.push({ from: positions[i]!, to: positions[j]!, kind: 'dp', height: 5.5, both: true });
    }
  }
  if (ep > 1) {
    let seed = 1337;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let k = 0; k < Math.min(24, n * 2); k++) {
      const a = Math.floor(rnd() * n);
      let b = Math.floor(rnd() * n);
      if (b === a) b = (a + 1) % n;
      lanes.push({ from: positions[a]!, to: positions[b]!, kind: 'ep', height: 3.4, both: false });
    }
  }
  return lanes.slice(0, 96);
}

/**
 * PP / DP / EP traffic as clay balls riding pink pipes between the visible nodes, plus the
 * real-count overlay (cluster view). The pipes stay put; a lane's balls only roll while its
 * collective runs (PP forward and back, EP in both passes, DP during gradient sync).
 */
export function ClusterTraffic() {
  const scene = useScene();
  const config = useStore((s) => s.configs[scene.side]);
  const sim = simulateSafe(config);
  const holder = useRef<Group>(null);
  const updater = useRef<((f: FrameState) => void) | null>(null);

  const { gpuCount, devicesPerNode } = clusterInfo(config, sim);
  // Same visible-node cap as the cluster builder, so the pipes land on drawn nodes at low quality too.
  const layout = clusterLayout(gpuCount, devicesPerNode, scene.quality === 'low' ? 16 : 32);
  const par = sim?.context.parallel;
  const pr = config.slots.parallelism?.params ?? {};
  const pp = par?.pp ?? (typeof pr.pp === 'number' ? pr.pp : 1);
  const ep = par?.ep ?? (typeof pr.ep === 'number' ? pr.ep : 1);
  const tp = par?.tp ?? (typeof pr.tp === 'number' ? pr.tp : 1);
  const cp = par?.cp ?? (typeof pr.cp === 'number' ? pr.cp : 1);
  const dp = par?.dp ?? Math.max(1, Math.floor(gpuCount / Math.max(1, tp * pp * cp)));
  const stages = clusterStages(layout, pp);
  const top = nodeTopFor(sim?.context.cluster.accelerator) + 0.15;
  const ports = layout.nodePositions.map((p, i): Vec3 => [p[0], p[1] + stages.nodeLift[i]! + top, p[2]]);
  const key = JSON.stringify([ports, layout.cols, stages.nodeStage, pp, dp, ep]);

  useLayoutEffect(() => {
    const h = holder.current;
    if (!h) return;
    const [positions, cols, stageOf, ppv, dpv, epv] = JSON.parse(key) as [Vec3[], number, number[], number, number, number];
    const lanes = buildLanes(positions, cols, stageOf, ppv, dpv, epv);
    const group = new Group();
    const disposables: { dispose(): void }[] = [];
    const track = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);

    // Pipes: one merged pink tube mesh per lane kind.
    const pipeMat = track(makeClayMaterial(THEME.accent.rose, { roughness: 0.75 }));
    for (const kind of KINDS) {
      const parts: BufferGeometry[] = [];
      for (const l of lanes) {
        if (l.kind !== kind) continue;
        parts.push(new TubeGeometry(new FnCurve((u, out) => lanePoint(l, u, out)), 32, PIPE_R[kind], 8, false));
      }
      if (parts.length === 0) continue;
      const merged = parts.length === 1 ? parts[0]! : mergeGeometries(parts, false);
      if (parts.length > 1) parts.forEach((p) => p.dispose());
      if (!merged) continue;
      const mesh = new Mesh(track(merged), pipeMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      group.add(mesh);
    }

    // Balls: one instanced mesh, coloured per lane kind, sitting on top of the pipe.
    const count = Math.max(1, lanes.length * PER_LANE);
    const geo = track(new SphereGeometry(1, 16, 12));
    const mat = track(makeClayMaterial('#ffffff', { roughness: 0.6, emissive: '#000000' }));
    const balls = new InstancedMesh(geo, mat, count);
    balls.instanceMatrix.setUsage(DynamicDrawUsage);
    balls.frustumCulled = false;
    balls.castShadow = true;
    const colors: Record<LaneKind, Color> = { pp: new Color(BALL_COLOR.pp), dp: new Color(BALL_COLOR.dp), ep: new Color(BALL_COLOR.ep) };
    lanes.forEach((l, li) => {
      for (let k = 0; k < PER_LANE; k++) balls.setColorAt(li * PER_LANE + k, colors[l.kind]);
    });
    if (balls.instanceColor) balls.instanceColor.needsUpdate = true;
    group.add(balls);
    h.add(group);

    const p = new Vector3();
    // Paused-aware clock: traffic stops when playback pauses and scales with speed × stepRate.
    const clk = new ClockIntegrator();
    updater.current = (f) => {
      const t = clk.step(f).t;
      for (let li = 0; li < lanes.length; li++) {
        const l = lanes[li]!;
        const act = laneActivity(l.kind, f.phase);
        const r = BALL_R[l.kind];
        for (let k = 0; k < PER_LANE; k++) {
          const idx = li * PER_LANE + k;
          if (act === 0) {
            dummy.scale.setScalar(0);
            dummy.position.set(0, -100, 0);
          } else {
            let u = (k / PER_LANE + t * 0.35 + li * 0.137) % 1;
            if (act < 0 || (l.both && k % 2)) u = 1 - u;
            lanePoint(l, u, p);
            // Ride on the pipe, and roll on / off at the ends rather than popping.
            dummy.position.set(p.x, p.y + PIPE_R[l.kind] + r * 0.85, p.z);
            dummy.scale.setScalar(r * Math.min(1, u / 0.08, (1 - u) / 0.08));
          }
          dummy.updateMatrix();
          balls.setMatrixAt(idx, dummy.matrix);
        }
      }
      balls.instanceMatrix.needsUpdate = true;
    };
    return () => {
      updater.current = null;
      h.remove(group);
      balls.dispose();
      disposables.forEach((d) => d.dispose());
    };
  }, [key]);

  useSceneUpdater((f) => updater.current?.(f));

  const hw = registry.get(config.slots.hardware.moduleId);
  const span = Math.max(layout.rows, layout.cols) * layout.spacing;
  return (
    <>
      <group ref={holder} />
      <SceneHtml position={[0, 7 + span * 0.12, -(layout.rows * layout.spacing) / 2 - 3]} center pointerEvents="none">
        <div className="lb-caption lb-caption--lg">
          <div>
            <b>{fmtInt(layout.nodeCount)}</b> nodes × {devicesPerNode} {hw?.meta.shortName ?? 'GPU'} = <b>{fmtInt(gpuCount)}</b> GPUs
          </div>
          <div className="lb-muted lb-mono">
            TP {tp} · PP {pp} · DP {fmtInt(dp)} · EP {ep} · CP {cp}
          </div>
          {layout.visibleNodes < layout.nodeCount && (
            <div className="lb-muted">
              showing {layout.visibleNodes} of {fmtInt(layout.nodeCount)} nodes
            </div>
          )}
          <div className="lb-traffic-legend">
            <span style={{ ['--c' as string]: BALL_COLOR.pp }}>PP activations</span>
            <span style={{ ['--c' as string]: BALL_COLOR.dp }}>DP all-reduce</span>
            <span style={{ ['--c' as string]: BALL_COLOR.ep }}>EP all-to-all</span>
          </div>
        </div>
      </SceneHtml>
    </>
  );
}
