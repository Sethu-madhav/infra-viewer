import { useLayoutEffect, useRef } from 'react';
import { SceneHtml } from './SceneHtml';
import { Color, DynamicDrawUsage, Group, InstancedMesh, MeshBasicMaterial, Object3D, SphereGeometry } from 'three';
import type { FrameState, TrainingPhase, Vec3 } from '@/core/types';
import { registry } from '@/core/registry';
import { THEME } from '@/visuals/theme';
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
}

const PER_LANE = 5;
const LIFT = 2.6;
const dummy = new Object3D();

/** Which lane kinds are active (and in which direction) per phase. */
function laneActivity(kind: LaneKind, phase: TrainingPhase): number {
  if (kind === 'dp') return phase === 'sync' ? 1 : 0;
  if (kind === 'pp') return phase === 'forward' ? 1 : phase === 'backward' ? -1 : 0;
  return phase === 'forward' || phase === 'backward' ? 1 : 0;
}

function buildLanes(positions: Vec3[], pp: number, dp: number, ep: number): Lane[] {
  const n = positions.length;
  const lanes: Lane[] = [];
  if (n < 2) return lanes;
  if (pp > 1) for (let i = 0; i < n - 1; i++) lanes.push({ from: positions[i]!, to: positions[i + 1]!, kind: 'pp', height: 1.6 });
  if (dp > 1) for (let i = 0; i < n; i++) lanes.push({ from: positions[i]!, to: positions[(i + Math.max(1, Math.floor(n / 2))) % n]!, kind: 'dp', height: 5.5 });
  if (ep > 1) {
    let seed = 1337;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let k = 0; k < Math.min(24, n * 2); k++) {
      const a = Math.floor(rnd() * n);
      let b = Math.floor(rnd() * n);
      if (b === a) b = (a + 1) % n;
      lanes.push({ from: positions[a]!, to: positions[b]!, kind: 'ep', height: 3.4 });
    }
  }
  return lanes.slice(0, 96);
}

/** DP / PP / EP traffic pulses between visible nodes + real-count overlay (cluster view). */
export function ClusterTraffic() {
  const scene = useScene();
  const config = useStore((s) => s.configs[scene.side]);
  const sim = simulateSafe(config);
  const holder = useRef<Group>(null);
  const updater = useRef<((f: FrameState) => void) | null>(null);

  const { gpuCount, devicesPerNode, layout } = clusterInfo(config, sim);
  const par = sim?.context.parallel;
  const pr = config.slots.parallelism?.params ?? {};
  const pp = par?.pp ?? (typeof pr.pp === 'number' ? pr.pp : 1);
  const ep = par?.ep ?? (typeof pr.ep === 'number' ? pr.ep : 1);
  const tp = par?.tp ?? (typeof pr.tp === 'number' ? pr.tp : 1);
  const cp = par?.cp ?? (typeof pr.cp === 'number' ? pr.cp : 1);
  const dp = par?.dp ?? Math.max(1, Math.floor(gpuCount / Math.max(1, tp * pp * cp)));
  const key = JSON.stringify([layout.nodePositions, pp, dp, ep]);

  useLayoutEffect(() => {
    const h = holder.current;
    if (!h) return;
    const [positions, ppv, dpv, epv] = JSON.parse(key) as [Vec3[], number, number, number];
    const lanes = buildLanes(positions, ppv, dpv, epv);
    const count = Math.max(1, lanes.length * PER_LANE);
    const geo = new SphereGeometry(0.16, 8, 6);
    const mat = new MeshBasicMaterial({ color: '#ffffff', toneMapped: false });
    const mesh = new InstancedMesh(geo, mat, count);
    mesh.instanceMatrix.setUsage(DynamicDrawUsage);
    mesh.frustumCulled = false;
    const colors: Record<LaneKind, Color> = {
      pp: new Color(THEME.phase.forward).multiplyScalar(2.2),
      dp: new Color(THEME.phase.sync).multiplyScalar(2.2),
      ep: new Color(THEME.accent.magenta).multiplyScalar(2.2),
    };
    lanes.forEach((l, li) => {
      for (let k = 0; k < PER_LANE; k++) mesh.setColorAt(li * PER_LANE + k, colors[l.kind]);
    });
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    h.add(mesh);
    updater.current = (f) => {
      for (let li = 0; li < lanes.length; li++) {
        const l = lanes[li]!;
        const act = laneActivity(l.kind, f.phase);
        for (let k = 0; k < PER_LANE; k++) {
          const idx = li * PER_LANE + k;
          if (act === 0) {
            dummy.scale.setScalar(0);
            dummy.position.set(0, -100, 0);
          } else {
            let u = (k / PER_LANE + f.time * 0.55 + li * 0.137) % 1;
            if (act < 0) u = 1 - u;
            const x = l.from[0] + (l.to[0] - l.from[0]) * u;
            const z = l.from[2] + (l.to[2] - l.from[2]) * u;
            const y = LIFT + Math.sin(u * Math.PI) * l.height;
            dummy.position.set(x, y, z);
            dummy.scale.setScalar(0.6 + 0.6 * Math.sin(u * Math.PI));
          }
          dummy.updateMatrix();
          mesh.setMatrixAt(idx, dummy.matrix);
        }
      }
      mesh.instanceMatrix.needsUpdate = true;
    };
    return () => {
      updater.current = null;
      h.remove(mesh);
      mesh.dispose();
      geo.dispose();
      mat.dispose();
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
            <span style={{ ['--c' as string]: THEME.phase.forward }}>PP activations</span>
            <span style={{ ['--c' as string]: THEME.phase.sync }}>DP all-reduce</span>
            <span style={{ ['--c' as string]: THEME.accent.magenta }}>EP all-to-all</span>
          </div>
        </div>
      </SceneHtml>
    </>
  );
}
