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
import type { AcceleratorSpec, FrameState, PipelineSchedule, Vec3 } from '@/core/types';
import { clusterLayout, type ClusterLayout } from '@/core/layout';
import { registry } from '@/core/registry';
import { THEME } from '@/visuals/theme';
import { FnCurve } from '@/visuals/lib/geo';
import { ClockIntegrator } from '@/visuals/lib/kit';
import { makeClayMaterial } from '@/visuals/lib/materials';
import { clusterStages, dpLaneActivity, laneBalls, nodeTopFor, trafficRates, type TrafficRates } from '@/visuals/lib/hardware';
import { reducedMotion } from '@/ui/motion';
import { useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { clusterInfo } from './views';
import { useScene, useSceneUpdater } from './sceneContext';
import { BALL_COLOR, BALL_R, buildLanes, DUALPIPE_BACK, KINDS, laneActivity, laneLegend, PIPE_R, type Lane, type LaneInput, type LaneKind } from './trafficLanes';
import { fmtInt } from '@/ui/format';

const PER_LANE = 4;
const dummy = new Object3D();

/** Point on a lane at u ∈ [0, 1]: straight in plan, arched by `height` (pipes and balls share it). */
function lanePoint(l: Lane, u: number, out: Vector3): Vector3 {
  return out.set(
    l.from[0] + (l.to[0] - l.from[0]) * u,
    l.from[1] + (l.to[1] - l.from[1]) * u + Math.sin(u * Math.PI) * l.height,
    l.from[2] + (l.to[2] - l.from[2]) * u,
  );
}

/**
 * TP / CP / PP / DP / EP traffic as clay balls riding pink pipes between (and over) the visible
 * nodes, plus the real-count overlay (cluster view). The pipes stay put; a lane's balls only roll
 * while its collective runs (see trafficLanes: laneActivity follows the pipeline schedule and the
 * ZeRO stage, and EP only appears on MoE models; DP follows sim.comm.dp: overlapped in backward,
 * exposed in sync, ZeRO-3 gathers in forward too). With a simulation, the ball count on a lane is
 * the share of the phase its collective is on the wire and the roll speed ∝ its achieved GB/s.
 */
/**
 * Cluster caption in the hardware's own units: NVL72 racks, HGX / OAM nodes or TPU trays and pods,
 * with a partly populated last node or rack reported as such (never rounded up to a full one).
 */
export function formatClusterHeadline(acc: AcceleratorSpec | null | undefined, layout: Pick<ClusterLayout, 'nodeCount'>, gpuCount: number, shortName?: string): string {
  const n = Math.max(0, Math.round(gpuCount));
  if (!acc) return `${fmtInt(layout.nodeCount)} nodes = ${fmtInt(n)} GPUs`;
  const dpn = Math.max(1, acc.devicesPerNode);
  const short = shortName ?? registry.get(acc.id)?.meta.shortName ?? acc.id.toUpperCase();
  const nodes = Math.max(1, layout.nodeCount);
  const rem = n % dpn;
  const plural = (k: number, w: string) => `${fmtInt(k)} ${w}${k === 1 ? '' : 's'}`;
  if (acc.vendor === 'Google') {
    const pods = Math.max(1, Math.ceil(n / Math.max(1, acc.scaleUpDomain)));
    const last = rem && nodes > 1 ? ` (last tray ${rem} / ${dpn})` : rem ? ` (${rem} / ${dpn} populated)` : '';
    return `${plural(nodes, 'TPU tray')} × ${dpn} ${short}${last} = ${fmtInt(n)} TPU chips · ${plural(pods, 'pod')}`;
  }
  if (dpn >= 36) {
    if (n < dpn) return `1 rack (${n} / ${dpn} populated) = ${fmtInt(n)} GPUs`;
    return `${plural(nodes, 'rack')} × ${dpn} ${short}${rem ? ` (last rack ${rem} / ${dpn})` : ''} = ${fmtInt(n)} GPUs`;
  }
  const unit = acc.vendor === 'AMD' ? 'OAM node' : 'HGX node';
  if (n < dpn) return `1 ${unit} (${n} / ${dpn} populated) = ${fmtInt(n)} GPUs`;
  return `${plural(nodes, unit)} × ${dpn} ${short}${rem ? ` (last node ${rem} / ${dpn})` : ''} = ${fmtInt(n)} GPUs`;
}

export function ClusterTraffic() {
  const scene = useScene();
  const config = useStore((s) => s.config);
  const sim = simulateSafe(config);
  const holder = useRef<Group>(null);
  const updater = useRef<((f: FrameState) => void) | null>(null);
  // sim.comm-driven rates, refreshed every render without rebuilding the pipes (null: fixed rates).
  const rates = useRef<TrafficRates | null>(null);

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
  const virtualStages = par?.virtualStages ?? (typeof pr.virtualStages === 'number' ? pr.virtualStages : 1);
  const schedule: PipelineSchedule =
    par?.schedule ?? (pp > 1 && pr.schedule === 'dualpipe' ? 'dualpipe' : pp > 1 && virtualStages > 1 ? 'interleaved' : '1f1b');
  const zeroStage = par?.zeroStage ?? Number(/zero(\d)/.exec(config.slots.parallelism?.moduleId ?? '')?.[1] ?? 0);
  const hasEpTraffic = ep > 1 && (sim ? sim.comm.ep.bytesPerStep > 0 : config.slots.ffn?.moduleId === 'moe');
  const stages = clusterStages(layout, pp);
  const top = nodeTopFor(sim?.context.cluster.accelerator) + 0.15;
  const ports = layout.nodePositions.map((p, i): Vec3 => [p[0], p[1] + stages.nodeLift[i]! + top, p[2]]);
  const input: LaneInput = { positions: ports, cols: layout.cols, stageOf: stages.nodeStage, devicesPerNode, tp, cp, pp, dp, ep, virtualStages, schedule, zeroStage, hasEpTraffic };
  const key = JSON.stringify(input);
  rates.current = trafficRates(sim);
  const legend = laneLegend(buildLanes(input), input, sim?.comm, sim?.context.cluster.accelerator, sim?.context.fabric.fabric);

  useLayoutEffect(() => {
    const h = holder.current;
    if (!h) return;
    const lane = JSON.parse(key) as LaneInput;
    const lanes = buildLanes(lane);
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
    const colors = Object.fromEntries(KINDS.map((k) => [k, new Color(BALL_COLOR[k])])) as Record<LaneKind, Color>;
    const back = new Color(DUALPIPE_BACK);
    lanes.forEach((l, li) => {
      // DualPipe: even balls are forward micro-batches (gold), odd ones the overlapped backward (coral).
      for (let k = 0; k < PER_LANE; k++) balls.setColorAt(li * PER_LANE + k, l.dualpipe && k % 2 ? back : colors[l.kind]);
    });
    if (balls.instanceColor) balls.instanceColor.needsUpdate = true;
    group.add(balls);
    h.add(group);

    const p = new Vector3();
    // Paused-aware clock: traffic stops when playback pauses and scales with speed × stepRate.
    const clk = new ClockIntegrator();
    // Per-kind travel phase, so each collective rolls at its own link's speed without jumps.
    const kindT = new Float64Array(KINDS.length);
    const kindIdx = Object.fromEntries(KINDS.map((k, i) => [k, i])) as Record<LaneKind, number>;
    let lastT = 0;
    updater.current = (f) => {
      const t = clk.step(f).t;
      const dt = t - lastT;
      lastT = t;
      const r = rates.current;
      const still = reducedMotion();
      for (let i = 0; i < KINDS.length; i++) kindT[i] += dt * 0.35 * (r ? r.speed[KINDS[i]!] : 1);
      for (let li = 0; li < lanes.length; li++) {
        const l = lanes[li]!;
        // DP follows sim.comm.dp (backward overlap + exposed sync, ZeRO-3 in forward too).
        const act = l.kind === 'dp' ? dpLaneActivity(f.phase, lane.zeroStage, r) : laneActivity(l, f.phase, lane.zeroStage);
        // Busier collectives put more balls on the pipe (sim.comm wire time ÷ phase length).
        const shown = act === 0 ? 0 : r ? laneBalls(r.busy[l.kind][f.phase], PER_LANE) : PER_LANE;
        const br = BALL_R[l.kind];
        const kt = kindT[kindIdx[l.kind]]!;
        for (let k = 0; k < PER_LANE; k++) {
          const idx = li * PER_LANE + k;
          if (k >= shown) {
            dummy.scale.setScalar(0);
            dummy.position.set(0, -100, 0);
          } else {
            // Reduced motion: balls held evenly spaced along the pipe while the collective runs.
            let u = still ? (k + 0.5) / shown : (k / shown + kt + li * 0.137) % 1;
            if (act < 0 || (l.both && k % 2)) u = 1 - u;
            lanePoint(l, u, p);
            // Ride on the pipe, and roll on / off at the ends rather than popping.
            dummy.position.set(p.x, p.y + PIPE_R[l.kind] + br * 0.85, p.z);
            dummy.scale.setScalar(br * Math.min(1, u / 0.08, (1 - u) / 0.08));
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
            <b>{formatClusterHeadline(sim?.context.cluster.accelerator ?? null, layout, gpuCount, hw?.meta.shortName)}</b>
          </div>
          <div className="lb-muted lb-mono">
            TP {tp} · PP {pp} · DP {fmtInt(dp)} · EP {ep} · CP {cp}
          </div>
          {layout.visibleNodes < layout.nodeCount && (
            <div className="lb-muted">
              showing {layout.visibleNodes} of {fmtInt(layout.nodeCount)} nodes
            </div>
          )}
          {legend.length > 0 && (
            <div className="lb-traffic-legend">
              {legend.map((b) => (
                <span key={b.kind} style={{ ['--c' as string]: b.color }}>
                  {b.label}
                </span>
              ))}
            </div>
          )}
        </div>
      </SceneHtml>
    </>
  );
}
