import { Color, SphereGeometry, TorusGeometry, Vector3, type Curve, type InstancedMesh, type Mesh, type ShaderMaterial } from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { FabricSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { CLAY } from '../theme';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { plinth, puckGeo, roundedBoxGeo } from '../lib/clay';
import { commit, instanced, setTRS } from '../lib/instancing';
import { arcCurve, lineCurve } from '../lib/geo';
import { beamBundle } from '../lib/beams';
import { clusterPP, clusterStages, commDrive, linkPhaseLoad, nodeTopFor, type CommLink, type PhaseLoad } from '../lib/hardware';
import { reducedMotion } from '@/ui/motion';
import type { TrainingPhase } from '@/core/types';
import { num } from '../lib/params';

/** Per-fabric look: cable colour, band boldness and behaviour. */
interface FabricLook {
  color: string;
  /** Base band intensity (fwd / bwd); sync boosts it ~1.8–2.15× under beam.ts's 3.2 ceiling. */
  intensity: number;
  jitter: boolean;
  /** XDR: two cores per rail and twin port strips per switch. */
  dual: boolean;
  /** Adaptive packet spraying: every leaf uplinks to every spine. */
  spray: boolean;
}

function fabricLook(spec: FabricSpec, theme: Theme): FabricLook {
  const a = theme.accent;
  const fast = spec.perDeviceBandwidthGBs >= 90;
  switch (spec.id) {
    case 'ib-ndr':
      return { color: a.cobalt, intensity: 0.85, jitter: false, dual: false, spray: false };
    case 'ib-xdr':
      return { color: new Color(a.ice).lerp(new Color(a.cyan), 0.35).getStyle(), intensity: 1.15, jitter: false, dual: true, spray: false };
    case 'roce-400':
      return { color: a.amber, intensity: 0.85, jitter: true, dual: false, spray: false };
    case 'roce-800':
      // Spectrum-X800 / Ultra Ethernet: lime-gold, loss-resilient packet spraying (no PFC stutter).
      return { color: new Color(a.amber).lerp(new Color(a.emerald), 0.38).getStyle(), intensity: 1.15, jitter: false, dual: false, spray: true };
    case 'tpu-ici':
      return { color: a.teal, intensity: 1.0, jitter: false, dual: false, spray: false };
  }
  if (spec.kind === 'ici') return { color: a.teal, intensity: 1.0, jitter: false, dual: false, spray: false };
  if (spec.kind === 'ethernet') return { color: fast ? new Color(a.amber).lerp(new Color(a.emerald), 0.38).getStyle() : a.amber, intensity: fast ? 1.15 : 0.85, jitter: !fast, dual: false, spray: fast };
  return { color: fast ? a.ice : a.cobalt, intensity: fast ? 1.15 : 0.85, jitter: false, dual: fast, spray: false };
}

/** Cable radius / band speed from a link bandwidth in GB/s. */
const cableR = (bw: number) => 0.03 + 0.022 * Math.min(3, Math.max(0.4, bw / 50));
const bandSpeed = (bw: number) => 0.25 + Math.min(200, bw) / 70;

/** Parallel rails per node-to-spine uplink for `nicsPerGpu` NICs (1, 2, 3, 4 bundles). */
export function railCount(nicsPerGpu: number, low = false): number {
  const n = nicsPerGpu <= 1 ? 1 : nicsPerGpu <= 2 ? 2 : nicsPerGpu <= 4 ? 3 : 4;
  return Math.min(low ? 2 : 4, n);
}

/** Spine switches for a non-blocking fat tree, tapered by the oversubscription ratio. */
export function spineCount(nodes: number, oversubscription: number, low = false): number {
  const full = Math.max(nodes > 1 ? 2 : 1, Math.min(Math.ceil(nodes / 2), low ? 4 : 8));
  return Math.max(1, Math.round(full / Math.max(1, oversubscription)));
}

/** Beads per spine queue (high quality) and their radius. */
const QUEUE_MAX = 6;
const QUEUE_R = 0.11;

/** Library / first-frame fallback: quiet links in forward / backward, the gradient-sync surge. */
const FALLBACK_LOAD: PhaseLoad = { forward: 0.3, loss: 0.1, backward: 0.45, sync: 1 };

/** Band boldness multiplier for a link busy `load` (0..1) of the phase: faint when idle, ~2× when saturated. */
export const loadGain = (load: number) => 0.25 + 1.75 * Math.min(1, Math.max(0, load));

/**
 * Busy share of a link class per phase from the simulation (sim.comm: exposed DP in sync, overlapped
 * DP in backward, TP / EP / CP / PP in forward and backward), or the fallback without a full sim.
 */
export function fabricLoad(ctx: Pick<VisualBuildContext, 'sim'>, link: CommLink): PhaseLoad {
  const d = commDrive(ctx.sim);
  return d ? linkPhaseLoad(d, link) : FALLBACK_LOAD;
}

/**
 * Share of offered uplink traffic above what a tapered spine can carry: load × (1 − 1/oversubscription).
 * Zero on a non-blocking (1:1) tree.
 */
export const congestion = (load: number, over: number) => Math.min(1, Math.max(0, load)) * (1 - 1 / Math.max(1, over));

/**
 * Wire clock of one fabric (drives its bands). InfiniBand is credit-based and lossless: under a
 * tapered spine senders slow smoothly, never stop. Spectrum-X RoCE (adaptive routing + congestion
 * control) behaves the same way. RoCE 400 without adaptive routing relies on PFC: congested queues
 * send PAUSE frames and the band halts, then resumes (stop-and-go).
 */
export interface WireState {
  t: number;
  paused: boolean;
}
export function stepWire(w: WireState, dt: number, load: number, over: number, pfc: boolean, cycleT: number): void {
  const cg = congestion(load, over);
  const rate = 1 - 0.75 * cg;
  if (pfc) {
    // ECMP collisions pause a 400G RoCE fabric even at 1:1 under heavy collectives; taper adds to it.
    const pausedFrac = Math.min(0.7, 0.3 * Math.max(0, load) + 0.6 * cg);
    w.paused = (cycleT % 0.45) / 0.45 < pausedFrac;
  } else w.paused = false;
  if (!w.paused) w.t += dt * rate;
}

function switches(kit: Kit, at: Vector3[], color: string, name: string, w = 1.9): void {
  const sw = instanced(kit, kit.bag.add(new RoundedBoxGeometry(w, 0.6, 1.2, kit.seg(3, 1), 0.22)), clayMat(kit, color, { roughness: 0.7, clearcoat: 0.2 }), at.length, name);
  at.forEach((p, i) => setTRS(sw, i, p.x, p.y, p.z));
  commit(sw);
  kit.root.add(sw);
}

/**
 * Standalone ground for the fabric: a thin bone plinth whose top is the lowest node baseline
 * (`floor`), covering the node footprint and the spine row with a margin. Nodes above the floor
 * (lifted pipeline stages) get a slim post; ICI nodes get a low socket where their links meet.
 */
function standaloneBase(kit: Kit, nodes: Vector3[], floor: number, spineHalf: number, ici: boolean): void {
  let x0 = -spineHalf, x1 = spineHalf, z0 = Infinity, z1 = -Infinity;
  for (const p of nodes) {
    x0 = Math.min(x0, p.x);
    x1 = Math.max(x1, p.x);
    z0 = Math.min(z0, p.z);
    z1 = Math.max(z1, p.z);
  }
  const M = 1.0, PH = 0.28;
  const base = plinth(kit, x1 - x0 + 2 * M, PH, z1 - z0 + 2 * M, floor - PH, CLAY.bone, 0.14, 'fabric-plinth');
  base.position.x = (x0 + x1) / 2;
  base.position.z = (z0 + z1) / 2;
  kit.root.add(base);
  // Node baseline: nodes sit 0.13 above their stage top (see `nodes` in buildFabric).
  const lifted = nodes.filter((p) => p.y - 0.13 > floor + 0.01);
  if (lifted.length) {
    const posts = instanced(kit, roundedBoxGeo(kit, 0.22, 1, 0.22, 0.06), clayMat(kit, CLAY.bone, { roughness: 0.85 }), lifted.length, 'fabric-node-posts');
    lifted.forEach((p, i) => {
      const h = p.y - 0.13 - floor;
      setTRS(posts, i, p.x, floor + h / 2, p.z, 0, 0, 0, 1, h, 1);
    });
    commit(posts);
    kit.root.add(posts);
  }
  if (ici) {
    const sockets = instanced(kit, puckGeo(kit, 0.34, 0.14), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), nodes.length, 'ici-sockets');
    nodes.forEach((p, i) => setTRS(sockets, i, p.x, p.y - 0.06, p.z));
    commit(sockets);
    kit.root.add(sockets);
  }
}

/**
 * Scale-out fabric as clay cabling between the clusterLayout nodes (on their stage platforms).
 * InfiniBand / RoCE: spine-leaf. A leaf pad on every node, rounded spine switches overhead (fewer as
 * the oversubscription tapers the tree), and solid clay cables with a painted band that travels
 * along each; one cable per rail (`nicsPerGpu`), thickness and band speed from the effective
 * bandwidth. NDR = cobalt, XDR = ice-cyan dual-core with twin port strips, RoCE 400 = amber with
 * a stuttering PFC band, RoCE 800 = lime-gold sprayed to every spine.
 * Behaviour (from sim.comm): band boldness per phase = how busy the link is (cross-node TP / EP /
 * CP / PP in forward and backward, overlapped DP in backward, exposed DP in sync), so a job whose
 * traffic all stays on NVLink leaves the cables faint. A tapered spine (oversubscription > 1)
 * piles coral packet beads on each spine switch while the uplinks are over capacity; InfiniBand
 * (credit-based) and Spectrum-X slow smoothly, RoCE 400 halts and restarts under PFC pauses.
 * TPU ICI: a teal torus at the chip's real ICI axis bandwidth (grid links and wrap-around arcs,
 * plus a loop over each node for the third axis on 3D-torus chips only), busy with the in-pod
 * (scale-up) traffic. Past one pod, the torus stays inside each pod slice and thinner, slower DCN
 * bridges join the pods through gateways, busy with the cross-pod (scale-out) traffic.
 * Standalone (`ctx.standalone`, the module library: no node grid underneath) the fabric stands on a
 * thin bone plinth sized to its footprint, with a small socket under every ICI node and a post under
 * any node a pipeline stage lifts above the lowest one. Inside the cluster view nothing changes.
 */
export function buildFabric(params: Params, theme: Theme, ctx: VisualBuildContext, spec: FabricSpec): VisualHandle {
  const kit = createKit(theme, ctx, `fabric-${spec.id}`);
  const acc = ctx.sim?.context.cluster.accelerator ?? null;
  const dpn = acc?.devicesPerNode ?? 8;
  const gpuCount = Math.round(ctx.sim?.context.cluster.gpuCount ?? num(params, 'gpuCount', num(ctx.config.slots.hardware?.params, 'gpuCount', 64), 1, 1e7));
  const L = clusterLayout(gpuCount, dpn, kit.low ? 16 : 32, 7, acc?.scaleUpDomain);
  const stages = clusterStages(L, clusterPP(ctx));
  const top = nodeTopFor(acc);
  const look = fabricLook(spec, theme);
  const nics = Math.round(num(params, 'nicsPerGpu', 1, 1, 8));
  const over = num(params, 'oversubscription', 1, 1, 4);
  const specBw = Math.max(1, spec.perDeviceBandwidthGBs || 50);
  // Matches sim.context.fabric.fabric.perDeviceBandwidthGBs: bw · NICs / oversubscription.
  const effBw = (specBw * nics) / over;
  const isIci = spec.kind === 'ici';
  const nodes = L.nodePositions.map((p, i) => new Vector3(p[0], top + stages.nodeLift[i] + 0.13, p[2]));
  const highest = top + Math.max(0, ...stages.nodeLift);
  const curves: Curve<Vector3>[] = [];
  const dcn: Curve<Vector3>[] = [];
  let spineY = highest;
  let radius = cableR(specBw / over);
  let speed = bandSpeed(effBw);
  // Band boldness follows the effective bandwidth a little (NICs up, oversubscription down).
  let intensity = look.intensity * Math.min(1.25, Math.max(0.7, 0.85 + (0.15 * effBw) / specBw));
  /** Half-width of the spine-switch row (for the standalone plinth). */
  let spineHalf = 0;
  /** Spine queue beads (oversubscribed spine-leaf only). */
  let queue: { mesh: InstancedMesh; per: number } | null = null;
  if (!isIci) {
    const S = spineCount(nodes.length, over, kit.low);
    const width = Math.max((L.cols - 1) * L.spacing * 0.8, (S - 1) * 2.4);
    spineY = highest + 4.5 + Math.min(3, L.rows * 0.4);
    const spines: Vector3[] = [];
    for (let s = 0; s < S; s++) spines.push(new Vector3(S === 1 ? 0 : -width / 2 + (width * s) / (S - 1), spineY, 0));
    spineHalf = (S === 1 ? 0 : width / 2) + 0.95;
    switches(kit, spines, look.color, 'spine-switches');
    // Navy port strips under each spine, where the cables plug in (XDR: twin strips).
    const strips = look.dual ? [-0.24, 0.24] : [0];
    const ports = instanced(kit, kit.bag.add(new RoundedBoxGeometry(1.6, 0.14, look.dual ? 0.42 : 0.9, 1, 0.05)), clayMat(kit, CLAY.navy), S * strips.length, 'spine-ports');
    let pi = 0;
    for (const p of spines) for (const dz of strips) setTRS(ports, pi++, p.x, p.y - 0.34, p.z + dz);
    commit(ports);
    kit.root.add(ports);
    if (over > 1) {
      // Tapered spine: packets queue on top of each spine switch while the uplinks are oversubscribed.
      const per = kit.low ? 3 : QUEUE_MAX;
      const qm = instanced(kit, kit.bag.add(new SphereGeometry(1, kit.seg(12, 8), kit.seg(8, 6))), clayMat(kit, theme.accent.coral, { roughness: 0.6 }), S * per, 'spine-queue');
      let qi = 0;
      for (const p of spines) for (let k = 0; k < per; k++) setTRS(qm, qi++, p.x - 0.7 + (1.4 * k) / Math.max(1, per - 1), p.y + 0.3 + QUEUE_R, p.z, 0, 0, 0, 0);
      commit(qm);
      kit.root.add(qm);
      queue = { mesh: qm, per };
    }
    const leaf = instanced(kit, kit.bag.add(new RoundedBoxGeometry(1.1, 0.26, 0.7, 1, 0.1)), clayMat(kit, look.color, { roughness: 0.75 }), nodes.length, 'leaf-switches');
    nodes.forEach((p, i) => setTRS(leaf, i, p.x, p.y, p.z));
    commit(leaf);
    kit.root.add(leaf);
    // One cable per rail, two cores per rail on XDR.
    const rails = railCount(nics, kit.low);
    const offs: number[] = [];
    for (let r = 0; r < rails; r++) {
      const c = (r - (rails - 1) / 2) * (look.dual ? 0.26 : 0.16);
      if (look.dual) offs.push(c - 0.055, c + 0.055);
      else offs.push(c);
    }
    let fanout = look.spray ? S : Math.min(S, kit.low ? 2 : 4);
    const budget = kit.low ? 256 : 640;
    while (fanout > 1 && nodes.length * fanout * offs.length > budget) fanout--;
    for (const n of nodes) {
      const order = spines.map((s, i) => ({ i, d: Math.abs(s.x - n.x) })).sort((a, b) => a.d - b.d).slice(0, fanout);
      for (const o of order)
        for (const off of offs) {
          const a = n.clone().add(new Vector3(off, 0.12, 0));
          const b = spines[o.i].clone().add(new Vector3(off * 0.6, -0.4, 0));
          curves.push(arcCurve(a, b, 1.2 + Math.abs(n.z) * 0.08));
        }
    }
    if (look.dual) radius *= 0.8;
  } else {
    // In-pod links ride the chip's ICI torus (scaleUp / 2 / dims per axis per direction), not DCN.
    const dims = acc?.iciTorusDims ?? 3;
    const iciAxisBw = acc?.iciTorusDims ? acc.scaleUpBandwidthGBs / 2 / acc.iciTorusDims : 200;
    radius = cableR(iciAxisBw);
    speed = 0.25 + iciAxisBw / 140;
    intensity = look.intensity;
    const multiPod = gpuCount > (acc?.scaleUpDomain ?? Infinity) && L.scaleUpGroups.length > 1;
    const groups = multiPod ? L.scaleUpGroups : [nodes.map((_, i) => i)];
    const groupOf = new Int32Array(nodes.length);
    groups.forEach((g, gi) => g.forEach((i) => (groupOf[i] = gi)));
    const idx = (r: number, c: number) => r * L.cols + c;
    const at = (r: number, c: number) => (idx(r, c) < nodes.length ? nodes[idx(r, c)] : undefined);
    const same = (a: number, b: number) => groupOf[a] === groupOf[b];
    for (let r = 0; r < L.rows; r++)
      for (let c = 0; c < L.cols; c++) {
        const i = idx(r, c);
        const p = at(r, c);
        if (!p) continue;
        const right = c + 1 < L.cols ? at(r, c + 1) : undefined;
        const down = r + 1 < L.rows ? at(r + 1, c) : undefined;
        if (right && same(i, i + 1)) curves.push(lineCurve(p, right));
        if (down && same(i, idx(r + 1, c))) curves.push(lineCurve(p, down));
      }
    // Torus wrap-around links inside each pod slice (lower arcs where a ring is only two nodes).
    for (let g = 0; g < groups.length; g++) {
      for (let r = 0; r < L.rows; r++) {
        const cs: number[] = [];
        for (let c = 0; c < L.cols; c++) if (at(r, c) && groupOf[idx(r, c)] === g) cs.push(c);
        if (cs.length >= 2) curves.push(arcCurve(at(r, cs[0])!, at(r, cs[cs.length - 1])!, cs.length === 2 ? 1.0 : 2.2));
      }
      for (let c = 0; c < L.cols; c++) {
        const rs: number[] = [];
        for (let r = 0; r < L.rows; r++) if (at(r, c) && groupOf[idx(r, c)] === g) rs.push(r);
        if (rs.length >= 2) curves.push(arcCurve(at(rs[0], c)!, at(rs[rs.length - 1], c)!, rs.length === 2 ? 1.0 : 2.2));
      }
    }
    // Third torus axis (v5p / v7 only): an upright clay loop over each node.
    if (dims === 3) {
      const loops = instanced(kit, kit.bag.add(new TorusGeometry(0.7, radius * 1.3, kit.seg(10, 6), kit.seg(32, 16))), clayMat(kit, look.color, { roughness: 0.7 }), nodes.length, 'ici-z-loops');
      nodes.forEach((p, i) => setTRS(loops, i, p.x, p.y + 0.62, p.z, 0, Math.PI / 4, 0));
      commit(loops);
      kit.root.add(loops);
    }
    if (multiPod) {
      // DCN between pods: a gateway over each pod slice, an uplink from its nearest node, and
      // bridges between every pair of gateways at the (much slower) data-centre bandwidth.
      spineY = highest + 4.0;
      const gates = groups.map((g) => {
        const c = g.reduce((s, i) => s.add(nodes[i]), new Vector3()).multiplyScalar(1 / g.length);
        return new Vector3(c.x, spineY, c.z);
      });
      switches(kit, gates, theme.accent.cobalt, 'dcn-gateways', 1.5);
      groups.forEach((g, gi) => {
        const near = g.reduce((b, i) => (nodes[i].distanceToSquared(gates[gi]) < nodes[b].distanceToSquared(gates[gi]) ? i : b), g[0]);
        dcn.push(lineCurve(nodes[near].clone().add(new Vector3(0, 0.3, 0)), gates[gi].clone().add(new Vector3(0, -0.32, 0))));
      });
      for (let a = 0; a < gates.length; a++) for (let b = a + 1; b < gates.length; b++) dcn.push(arcCurve(gates[a], gates[b], 1.6));
    }
  }
  if (ctx.standalone && nodes.length) standaloneBase(kit, nodes, top + Math.min(...stages.nodeLift), spineHalf, isIci);
  // Link loads per phase from sim.comm: cables carry the scale-out fabric (spine-leaf) or the
  // in-pod ICI torus (TPU), DCN bridges the scale-out traffic between pods.
  const cableLoad = fabricLoad(ctx, isIci ? 'scale-up' : 'scale-out');
  const dcnLoad = fabricLoad(ctx, 'scale-out');
  const pfc = spec.kind === 'ethernet' && !look.spray;
  const beams: { mat: ShaderMaterial; base: number; load: PhaseLoad; level: number; wire: WireState; dcn: boolean }[] = [];
  const addBeams = (list: Curve<Vector3>[], name: string, r: number, color: string, sp: number, base: number, jitter: boolean, dash: number, load: PhaseLoad, isDcn: boolean) => {
    if (!list.length) return;
    const mesh: Mesh = beamBundle(kit, list, { radius: r, tubular: isIci ? 24 : 32, radial: 6 }, { color, intensity: base, base: 0.3, dash, speed: sp, jitter, phaseMix: 0.2 });
    mesh.name = name;
    kit.root.add(mesh);
    const mat = mesh.material as ShaderMaterial;
    const wire: WireState = { t: 0, paused: false };
    // Own clock per bundle: the wire clock below (credit throttling, PFC pauses, reduced motion).
    mat.uniforms.uTime = { value: 0 };
    beams.push({ mat, base: mat.uniforms.uIntensity.value as number, load, level: load.forward, wire, dcn: isDcn });
  };
  addBeams(curves, 'fabric-cables', radius, look.color, speed, intensity, look.jitter, isIci ? 2 : 4, cableLoad, false);
  addBeams(dcn, 'dcn-bridges', cableR(specBw) * 0.7, theme.accent.cobalt, bandSpeed(specBw), 0.85, false, 3, dcnLoad, true);
  let queueLevel = 0;
  let lastT = 0;
  return finishKit(kit, {
    radius: Math.max(4, Math.hypot(L.cols, L.rows) * L.spacing * 0.5 + 3, spineY),
    halo: false,
    update(a) {
      const still = reducedMotion();
      const dt = Math.max(0, a.t - lastT);
      lastT = a.t;
      const k = Math.min(1, Math.max(0, a.dt) * 6);
      const phase: TrainingPhase = a.phase;
      for (const b of beams) {
        // Band boldness follows how busy the link is in this phase (exposed DP in sync, overlapped
        // DP in backward, cross-node TP / EP / PP in forward and backward).
        const target = b.load[phase];
        b.level += (target - b.level) * k;
        const shimmer = phase === 'sync' && !still ? 0.3 * Math.sin(a.t * 9) * b.level : 0;
        b.mat.uniforms.uIntensity.value = b.base * (loadGain(b.level) + shimmer) * (0.6 + 0.4 * a.activity);
        if (!still) stepWire(b.wire, dt, b.level, b.dcn || isIci ? 1 : over, pfc && !b.dcn, a.t);
        (b.mat.uniforms.uTime as { value: number }).value = b.wire.t;
      }
      if (queue) {
        // Queue depth ∝ traffic above the tapered uplinks; fills fast, drains as the phase quietens.
        const target = Math.min(1, 1.6 * congestion(cableLoad[phase], over));
        queueLevel = still ? Math.min(1, 1.6 * congestion(cableLoad.sync, over)) : queueLevel + (target - queueLevel) * Math.min(1, Math.max(0, a.dt) * (target > queueLevel ? 5 : 2));
        const { mesh, per } = queue;
        const arr = mesh.instanceMatrix.array as Float32Array;
        const shown = queueLevel * per;
        for (let i = 0; i < mesh.count; i++) {
          const s = QUEUE_R * Math.min(1, Math.max(0, shown - (i % per)));
          arr[i * 16] = s;
          arr[i * 16 + 5] = s;
          arr[i * 16 + 10] = s;
        }
        mesh.instanceMatrix.needsUpdate = true;
      }
    },
  });
}
