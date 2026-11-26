import { BoxGeometry, TorusGeometry, Vector3, type Curve, type ShaderMaterial } from 'three';
import type { FabricSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { createKit, finishKit } from '../lib/kit';
import { crystalMat, glowMat } from '../lib/materials';
import { commit, instanced, setTRS } from '../lib/instancing';
import { arcCurve, lineCurve } from '../lib/geo';
import { beamBundle } from '../lib/beams';
import { nodeTopFor } from '../lib/hardware';
import { num } from '../lib/params';

/**
 * Scale-out fabric: animated fibre highways between the clusterLayout node positions.
 * InfiniBand / RoCE: spine-leaf (nodes → overhead spine switches); thickness & pulse speed ∝ bandwidth.
 * NDR = cobalt single lane, XDR = bright ice double lane, RoCE = jittery orange, TPU ICI = teal 3D torus.
 */
export function buildFabric(params: Params, theme: Theme, ctx: VisualBuildContext, spec: FabricSpec): VisualHandle {
  const kit = createKit(theme, ctx, `fabric-${spec.id}`);
  const acc = ctx.sim?.context.cluster.accelerator ?? null;
  const dpn = acc?.devicesPerNode ?? 8;
  const gpuCount = Math.round(ctx.sim?.context.cluster.gpuCount ?? num(params, 'gpuCount', num(ctx.config.slots.hardware?.params, 'gpuCount', 64), 1, 1e7));
  const L = clusterLayout(gpuCount, dpn, kit.low ? 16 : 32);
  const top = nodeTopFor(acc);
  const bw = Math.max(1, spec.perDeviceBandwidthGBs || 50);
  const bwN = Math.min(3, Math.max(0.4, bw / 50));
  const radius = 0.016 + 0.016 * bwN;
  const speed = 0.25 + bw / 70;
  const isIci = spec.kind === 'ici';
  const isEth = spec.kind === 'ethernet';
  const isXdr = !isIci && !isEth && (spec.id.includes('xdr') || bw >= 90);
  const color = isIci ? theme.accent.teal : isEth ? theme.accent.amber : isXdr ? theme.accent.ice : theme.accent.cobalt;
  const nodes = L.nodePositions.map((p) => new Vector3(p[0], top + 0.25, p[2]));
  const curves: Curve<Vector3>[] = [];
  let spineY = top;
  if (!isIci) {
    const S = Math.max(1, Math.min(Math.ceil(nodes.length / 4), kit.low ? 3 : 6));
    const width = Math.max(0, (L.cols - 1) * L.spacing * 0.8);
    spineY = top + 4.5 + Math.min(3, L.rows * 0.4);
    const spines: Vector3[] = [];
    for (let s = 0; s < S; s++) spines.push(new Vector3(S === 1 ? 0 : -width / 2 + (width * s) / (S - 1), spineY, 0));
    const sw = instanced(kit, kit.bag.add(new BoxGeometry(1.8, 0.45, 1.1)), crystalMat(kit, { color, intensity: 2, body: 0.9, rim: 2, opacity: 0.85, base: -0.225, height: 0.45, depthWrite: true }), S, 'spine-switches');
    spines.forEach((p, i) => setTRS(sw, i, p.x, p.y, p.z));
    commit(sw);
    kit.root.add(sw);
    const leaf = instanced(kit, kit.bag.add(new BoxGeometry(1.0, 0.18, 0.6)), glowMat(kit, color, 2), nodes.length, 'leaf-switches');
    nodes.forEach((p, i) => setTRS(leaf, i, p.x, p.y, p.z));
    commit(leaf);
    kit.root.add(leaf);
    const fanout = Math.min(S, kit.low ? 2 : 4);
    const lanes = isXdr ? [-0.09, 0.09] : [0];
    for (const n of nodes) {
      const order = spines.map((s, i) => ({ i, d: Math.abs(s.x - n.x) })).sort((a, b) => a.d - b.d).slice(0, fanout);
      for (const o of order)
        for (const off of lanes) {
          const a = n.clone().add(new Vector3(off, 0.1, 0));
          const b = spines[o.i].clone().add(new Vector3(off, -0.22, 0));
          curves.push(arcCurve(a, b, 1.2 + Math.abs(n.z) * 0.08));
        }
    }
  } else {
    const idx = (r: number, c: number) => r * L.cols + c;
    const at = (r: number, c: number) => nodes[idx(r, c)];
    for (let r = 0; r < L.rows; r++)
      for (let c = 0; c < L.cols; c++) {
        const p = at(r, c);
        if (!p) continue;
        const right = c + 1 < L.cols ? at(r, c + 1) : null;
        const down = r + 1 < L.rows ? at(r + 1, c) : null;
        if (right) curves.push(lineCurve(p, right));
        if (down) curves.push(lineCurve(p, down));
      }
    // Torus wrap-around links.
    for (let r = 0; r < L.rows; r++) {
      const last = Math.min(L.cols - 1, nodes.length - 1 - r * L.cols);
      if (last >= 2) curves.push(arcCurve(at(r, 0), at(r, last), 2.2));
    }
    for (let c = 0; c < L.cols; c++) {
      let last = L.rows - 1;
      while (last > 0 && !at(last, c)) last--;
      if (last >= 2) curves.push(arcCurve(at(0, c), at(last, c), 2.2));
    }
    // Third torus dimension: vertical loop above each node.
    const loops = instanced(kit, kit.bag.add(new TorusGeometry(0.7, radius * 1.2, 6, kit.seg(32, 16))), glowMat(kit, color, 2.4), nodes.length, 'ici-z-loops');
    nodes.forEach((p, i) => setTRS(loops, i, p.x, p.y + 0.75, p.z, 0, Math.PI / 4, 0));
    commit(loops);
    kit.root.add(loops);
  }
  const bundle = beamBundle(kit, curves, { radius, tubular: isIci ? 24 : 32, radial: 5 }, { color, intensity: isXdr ? 2.8 : 2.2, base: 0.3, dash: isIci ? 2 : 4, speed, jitter: isEth, phaseMix: 0.2 });
  kit.root.add(bundle);
  const mat = bundle.material as ShaderMaterial;
  const baseI = mat.uniforms.uIntensity.value as number;
  return finishKit(kit, {
    radius: Math.max(4, Math.hypot(L.cols, L.rows) * L.spacing * 0.5 + 3, spineY),
    halo: false,
    update(a) {
      const boost = a.phase === 'sync' ? 1.7 + 0.3 * Math.sin(a.t * 9) : 1;
      mat.uniforms.uIntensity.value = baseI * boost * (0.6 + 0.4 * a.activity);
    },
  });
}
