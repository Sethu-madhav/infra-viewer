import { Color, ConeGeometry, SphereGeometry, TorusGeometry, Vector3, type Curve, type InstancedMesh, type Mesh, type ShaderMaterial } from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { AcceleratorSpec, FabricSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { CLAY } from '../theme';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { plinth, puckGeo, roundedBoxGeo } from '../lib/clay';
import { commit, instanced, setTRS } from '../lib/instancing';
import { arcCurve, lineCurve, polyCurve } from '../lib/geo';
import { beamBundle } from '../lib/beams';
import { hash01 } from '../lib/rng';
import { clusterPP, clusterStages, commDrive, linkPhaseLoad, nodeTopFor, type CommLink, type PhaseLoad } from '../lib/hardware';
import { reducedMotion } from '@/ui/motion';
import type { TrainingPhase } from '@/core/types';
import { num } from '../lib/params';

/** Per-fabric look: cable colour, band boldness and behaviour. */
interface FabricLook {
  color: string;
  /** Base band intensity (fwd / bwd); sync boosts it ~1.8–2.15× under beam.ts's 3.2 ceiling. */
  intensity: number;
  /** XDR: denser 800G switches, drawn as twin port strips per spine (each port is still one link). */
  dual: boolean;
  /** Adaptive per-packet spraying: short packet bands on every leaf → spine uplink at once. */
  spray: boolean;
  /** InfiniBand: SHARP in-network reduction in the spine during the gradient sync. */
  sharp: boolean;
}

function fabricLook(spec: FabricSpec, theme: Theme): FabricLook {
  const a = theme.accent;
  const fast = spec.perDeviceBandwidthGBs >= 90;
  switch (spec.id) {
    case 'ib-ndr':
      return { color: a.cobalt, intensity: 0.85, dual: false, spray: false, sharp: true };
    case 'ib-xdr':
      return { color: new Color(a.ice).lerp(new Color(a.cyan), 0.35).getStyle(), intensity: 1.15, dual: true, spray: false, sharp: true };
    case 'roce-400':
      return { color: a.amber, intensity: 0.85, dual: false, spray: false, sharp: false };
    case 'roce-800':
      // Spectrum-X800 / Ultra Ethernet: lime-gold, loss-resilient packet spraying (no PFC stutter).
      return { color: new Color(a.amber).lerp(new Color(a.emerald), 0.38).getStyle(), intensity: 1.15, dual: false, spray: true, sharp: false };
    case 'tpu-ici':
      return { color: a.teal, intensity: 1.0, dual: false, spray: false, sharp: false };
  }
  if (spec.kind === 'ici') return { color: a.teal, intensity: 1.0, dual: false, spray: false, sharp: false };
  if (spec.kind === 'ethernet') return { color: fast ? new Color(a.amber).lerp(new Color(a.emerald), 0.38).getStyle() : a.amber, intensity: fast ? 1.15 : 0.85, dual: false, spray: fast, sharp: false };
  return { color: fast ? a.ice : a.cobalt, intensity: fast ? 1.15 : 0.85, dual: fast, spray: false, sharp: true };
}

/** Cable radius / band speed from a link bandwidth in GB/s. */
const cableR = (bw: number) => 0.03 + 0.022 * Math.min(3, Math.max(0.4, bw / 50));
const bandSpeed = (bw: number) => 0.25 + Math.min(200, bw) / 70;

/**
 * Rails of a rail-optimised fabric: one per NIC in a node (GPUs per node × NICs per GPU). NIC k of
 * every node cables to the leaf of rail k, so a pod has one leaf per rail, shared by all its nodes.
 */
export function railCount(devicesPerNode: number, nicsPerGpu: number): number {
  return Math.max(1, Math.round(devicesPerNode)) * Math.max(1, Math.round(nicsPerGpu));
}

/** Rails drawn, one leaf switch each: every rail up to 8 (the 8-rail HGX pod), 4 at low quality. */
export const drawnRails = (rails: number, low = false) => Math.max(1, Math.min(rails, low ? 4 : 8));

/** Spine switches for a non-blocking fat tree, tapered by the oversubscription ratio. */
export function spineCount(nodes: number, oversubscription: number, low = false): number {
  const full = Math.max(nodes > 1 ? 2 : 1, Math.min(Math.ceil(nodes / 2), low ? 4 : 8));
  return Math.max(1, Math.round(full / Math.max(1, oversubscription)));
}

/** SHARP aggregation root: the middle spine. */
export const sharpRoot = (spines: number) => Math.floor((Math.max(1, spines) - 1) / 2);

/** Chips in one TPU cube (4 × 4 × 4): the unit the OCS joins into a 3D torus. */
export const ICI_CUBE = 64;

/**
 * Whether a TPU slice closes into a torus (wrap-around links). A 3D-torus chip (v5p / v7) wraps
 * once the slice is at least a full 4×4×4 cube, through the optical circuit switches; a 2D chip
 * (v6e) only on the full pod. Smaller slices are open meshes.
 */
export function iciWrapAround(acc: Pick<AcceleratorSpec, 'iciTorusDims' | 'scaleUpDomain'> | null | undefined, gpuCount: number): boolean {
  const dims = acc?.iciTorusDims ?? 3;
  const pod = acc?.scaleUpDomain ?? Infinity;
  const slice = Math.min(Math.max(0, gpuCount), pod);
  return dims === 3 ? slice >= ICI_CUBE : Number.isFinite(pod) && slice >= pod;
}

/** Beads per spine queue (high quality) and their radius. */
const QUEUE_MAX = 6;
const QUEUE_R = 0.11;
/** Band repeats per cable: node → leaf, leaf → spine (ECMP / sprayed), the one SHARP result band. */
const DASH_CABLE = 4;
const DASH_UPLINK = 3;
const DASH_SPRAY = 9;
const DASH_SHARP = 1;
/** Band level on an uplink carrying little (ECMP-unpicked path, non-root spine during SHARP). */
const PATH_IDLE = 0.3;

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
 * ECN marking on a RoCE (DCQCN) link, 0..1: hash collisions mark a little under heavy collectives
 * even at 1:1, and a tapered spine marks almost everything once it is over capacity.
 */
export const ecnMark = (load: number, over: number) => Math.min(1, 0.3 * Math.min(1, Math.max(0, load)) + 1.4 * congestion(load, over));

/**
 * Share of time a RoCE link spends PFC-paused: the last resort once ECN cannot slow senders enough.
 * Zero on a non-blocking tree; only real over-capacity (congestion > 0.2, so a taper of ~1.25:1 or
 * more under full load) sends PAUSE frames.
 */
export const pfcPause = (load: number, over: number) => Math.min(0.6, Math.max(0, congestion(load, over) - 0.2) * 1.1);

/**
 * Wire clock of one fabric (drives its bands). InfiniBand is credit-based and lossless: under a
 * tapered spine senders slow smoothly, never stop. Spectrum-X RoCE (adaptive routing + congestion
 * control) behaves the same way. RoCE 400 (`ecn`) slows first through ECN marks (DCQCN cuts the
 * send rate, `mark` tints the band) and only under real congestion falls back to PFC: congested
 * queues send PAUSE frames and the band halts, then resumes (stop-and-go).
 */
export interface WireState {
  t: number;
  paused: boolean;
  /** ECN marking level 0..1 (RoCE 400 only). */
  mark: number;
}
export function stepWire(w: WireState, dt: number, load: number, over: number, ecn: boolean, cycleT: number): void {
  const cg = congestion(load, over);
  w.mark = ecn ? ecnMark(load, over) : 0;
  const rate = 1 - 0.75 * cg - 0.3 * w.mark;
  const pausedFrac = ecn ? pfcPause(load, over) : 0;
  w.paused = pausedFrac > 0 && (cycleT % 0.45) / 0.45 < pausedFrac;
  if (!w.paused) w.t += dt * Math.max(0.05, rate);
}

function switches(kit: Kit, at: Vector3[], color: string, name: string, w = 1.9, h = 0.6, d = 1.2): void {
  const sw = instanced(kit, kit.bag.add(new RoundedBoxGeometry(w, h, d, kit.seg(3, 1), Math.min(0.22, h * 0.4))), clayMat(kit, color, { roughness: 0.7, clearcoat: 0.2 }), at.length, name);
  at.forEach((p, i) => setTRS(sw, i, p.x, p.y, p.z));
  commit(sw);
  kit.root.add(sw);
}

/**
 * Standalone ground for the fabric: a thin bone plinth whose top is the lowest node baseline
 * (`floor`), covering the node footprint and the switch rows with a margin. Nodes above the floor
 * (lifted pipeline stages) get a slim post; ICI nodes get a low socket where their links meet.
 */
function standaloneBase(kit: Kit, nodes: Vector3[], floor: number, spineHalf: number, ici: boolean, zHalf = 0): void {
  let x0 = -spineHalf, x1 = spineHalf, z0 = -zHalf, z1 = zHalf;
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

/** Cluster view (not the library sculpture, more than a handful of nodes): trunks + cable trays. */
export const trayed = (ctx: Pick<VisualBuildContext, 'standalone'>, nodes: number) => !ctx.standalone && nodes > 4;
/** Tray height above the tallest node top: under the PP (1.4) and DP-ring (4.8) traffic arcs' peaks. */
export const TRAY_RISE = 0.9;
/** Switch row behind the back node row (× spacing) and its leaf height above the node tops. */
const TRAY_BACK = 0.75;
const TRAY_LEAF_Y = 3.6;

export interface TrayLayout {
  y: number;
  /** One tray per pair of columns, in the gap between them (the last odd column uses its right gap). */
  lanes: { x: number; zFront: number; nodes: number }[];
  /** Tray index of every node. */
  laneOf: Int32Array;
}

/** Cable-tray lanes for the cluster view's bundled fabric (shared by the builder and the tests). */
export function trayLayout(cols: number, spacing: number, nodes: Vector3[], highest: number, _low = false): TrayLayout {
  const laneCount = Math.max(1, Math.ceil(cols / 2));
  const x0 = -((cols - 1) / 2) * spacing;
  const lanes = Array.from({ length: laneCount }, (_, l) => ({ x: x0 + (2 * l + 0.5) * spacing, zFront: -Infinity, nodes: 0 }));
  const laneOf = new Int32Array(nodes.length);
  nodes.forEach((n, i) => {
    const c = Math.round((n.x - x0) / spacing);
    const l = Math.min(laneCount - 1, Math.floor(c / 2));
    laneOf[i] = l;
    lanes[l].zFront = Math.max(lanes[l].zFront, n.z);
    lanes[l].nodes++;
  });
  return { y: highest + TRAY_RISE, lanes, laneOf };
}

/** One band bundle with its own wire clock and per-phase load. */
interface Beam {
  mesh: Mesh;
  mat: ShaderMaterial;
  base: number;
  load: PhaseLoad;
  level: number;
  wire: WireState;
  /** Oversubscription this bundle feels (1 off the tapered uplinks). */
  over: number;
  /** RoCE 400: ECN marks tint and slow it, PFC pauses it under taper. */
  ecn: boolean;
  baseColor: Color;
}

/**
 * Scale-out fabric as clay cabling between the clusterLayout nodes (on their stage platforms).
 * InfiniBand / RoCE: a rail-optimised two-tier spine-leaf. Every node carries one navy NIC per rail
 * (GPUs per node × NICs per GPU, up to 8 drawn); NIC k of every node cables to the leaf of rail k,
 * so a row of shared leaves hangs over the cluster (one per rail, never one per node), and every
 * leaf uplinks to every spine overhead (fewer spines and thinner uplinks as the oversubscription
 * tapers the tree). Cables are solid clay with a painted band that travels along each; thickness
 * from the per-port bandwidth, band speed from the effective per-device bandwidth. NDR = cobalt,
 * XDR = ice-cyan single 800G links (thicker) with twin port strips on the denser spines, RoCE 400 =
 * amber, RoCE 800 = lime-gold.
 * Behaviour (from sim.comm): band boldness per phase = how busy the link is (cross-node TP / EP /
 * CP / PP in forward and backward, overlapped DP in backward, exposed DP in sync), so a job whose
 * traffic all stays on NVLink leaves the cables faint. A tapered spine piles coral packet beads on
 * each spine switch while the uplinks are over capacity.
 * - InfiniBand: credit-based and lossless, bands slow smoothly under taper and never stop. In sync,
 *   SHARP reduces in the network: every leaf's uplink band runs up into the root spine (the other
 *   uplinks fade) and one reduced band per leaf returns down a gold return cable.
 * - RoCE 400: ECMP pins each leaf's flows to a few hashed spines (re-hashed every step); ECN marks
 *   tint the bands coral and slow them first, PFC pauses (stop-and-go) only under a tapered spine.
 * - RoCE 800: adaptive per-packet spray, short dense bands on every uplink at once, no PFC stalls.
 * TPU ICI: a teal grid at the chip's real ICI axis bandwidth, closed by wrap-around arcs only when
 * the slice is a full cube (3D tori, via ice OCS prisms at the cube faces) or a full pod (2D), plus
 * a loop over each node for the third axis on 3D-torus chips, busy with the in-pod (scale-up)
 * traffic. Past one pod, the torus stays inside each pod slice and thinner, slower DCN bridges join
 * the pods through slate gateways, busy with the cross-pod (scale-out) traffic.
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
  const ecn = spec.kind === 'ethernet' && !look.spray;
  const nodes = L.nodePositions.map((p, i) => new Vector3(p[0], top + stages.nodeLift[i] + 0.13, p[2]));
  const highest = top + Math.max(0, ...stages.nodeLift);
  const curves: Curve<Vector3>[] = [];
  /** Per-curve radius of `curves` on spine-leaf (trunks and trays are thicker than single rails). */
  const radii: number[] = [];
  const uplinks: Curve<Vector3>[] = [];
  const sharpDown: Curve<Vector3>[] = [];
  const wraps: Curve<Vector3>[] = [];
  const dcn: Curve<Vector3>[] = [];
  let spineY = highest;
  let radius = cableR(specBw);
  let upRadius = cableR(specBw / over);
  let speed = bandSpeed(effBw);
  // Band boldness follows the effective bandwidth a little (NICs up, oversubscription down).
  let intensity = look.intensity * Math.min(1.25, Math.max(0.7, 0.85 + (0.15 * effBw) / specBw));
  /** Half-width of the switch rows (for the standalone plinth). */
  let spineHalf = 0;
  /** Half-depth of parts outside the node grid (the OCS prisms), for the standalone plinth. */
  let zHalf = 0;
  /** Spine queue beads (oversubscribed spine-leaf only). */
  let queue: { mesh: InstancedMesh; per: number } | null = null;
  let R = 0, S = 0;
  if (!isIci) {
    R = drawnRails(railCount(L.devicesPerNode, nics), kit.low);
    S = spineCount(nodes.length, over, kit.low);
    const gridW = (L.cols - 1) * L.spacing;
    const gridD = (L.rows - 1) * L.spacing;
    const rise = Math.min(1.6, L.rows * 0.25);
    // Cluster view: trunks + cable trays to a switch row behind the board (see trayLayout).
    const bundled = trayed(ctx, nodes.length);
    const zBack = bundled ? Math.min(...nodes.map((n) => n.z)) - L.spacing * TRAY_BACK : 0;
    // Library: leaves above the tallest traffic arcs (DP rings arch ~4.8 over the nodes); cluster:
    // behind the back row, lower, since no cable crosses the board.
    const leafY = bundled ? highest + TRAY_LEAF_Y : highest + 5.2 + rise;
    spineY = leafY + 3.4 + (bundled ? 0 : rise * 0.5);
    const leafPitch = R > 1 ? Math.max(1.5, (gridW * 0.8) / (R - 1)) : 0;
    const leaves: Vector3[] = [];
    for (let r = 0; r < R; r++) leaves.push(new Vector3((r - (R - 1) / 2) * leafPitch, leafY, zBack));
    const spineW = Math.max(gridW * 0.8, (S - 1) * 2.4);
    const spines: Vector3[] = [];
    for (let s = 0; s < S; s++) spines.push(new Vector3(S === 1 ? 0 : -spineW / 2 + (spineW * s) / (S - 1), spineY, zBack));
    spineHalf = Math.max(S === 1 ? 0 : spineW / 2, ((R - 1) / 2) * leafPitch) + 0.95;
    switches(kit, spines, look.color, 'spine-switches');
    switches(kit, leaves, look.color, 'leaf-switches', 1.1, 0.32, 0.8);
    // Navy port strips under each spine, where the cables plug in (XDR: twin strips, denser switch).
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
    // One navy NIC per drawn rail on every node, in a row across the node top.
    const nicPitch = 0.42;
    const nicX = (k: number) => (k - (R - 1) / 2) * nicPitch;
    const nicMesh = instanced(kit, roundedBoxGeo(kit, 0.3, 0.16, 0.42, 0.05), clayMat(kit, CLAY.navy, { roughness: 0.6 }), nodes.length * R, 'fabric-nics');
    let ni = 0;
    for (const n of nodes) for (let k = 0; k < R; k++) setTRS(nicMesh, ni++, n.x + nicX(k), n.y, n.z);
    commit(nicMesh);
    kit.root.add(nicMesh);
    const halfW = Math.max(1, gridW / 2), halfD = Math.max(1, gridD / 2);
    if (bundled) {
      // Each node's rails leave as ONE trunk: up from the end of its NIC row to tray height, then
      // across into the cable tray in the gap beside its column. A tray (one per pair of columns)
      // runs straight back along the gap to the switch row, rises, and only there fans out to the
      // leaves: one fan cable per tray per leaf. Trunk and tray girth grow with what they carry.
      const t = trayLayout(L.cols, L.spacing, nodes, highest, kit.low);
      const trunkR = radius * (1 + 0.12 * Math.sqrt(R));
      const fanY = leafY - 1.6;
      const lanes = t.lanes.length;
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const lane = t.lanes[t.laneOf[i]];
        const side = Math.sign(lane.x - n.x) || 1;
        const ex = n.x + side * (((R - 1) / 2) * nicPitch + 0.25);
        curves.push(polyCurve([new Vector3(ex, n.y + 0.04, n.z), new Vector3(ex, t.y, n.z), new Vector3(lane.x, t.y, n.z)]));
        radii.push(trunkR);
      }
      t.lanes.forEach((lane) => {
        curves.push(polyCurve([new Vector3(lane.x, t.y, lane.zFront), new Vector3(lane.x, t.y, zBack), new Vector3(lane.x, fanY, zBack)]));
        radii.push(trunkR * (1 + 0.15 * Math.sqrt(lane.nodes)));
      });
      t.lanes.forEach((lane, li) => {
        for (let k = 0; k < R; k++) {
          const b = leaves[k].clone().add(new Vector3(lanes > 1 ? ((li - (lanes - 1) / 2) / (lanes - 1)) * 0.5 : 0, -0.16, 0));
          curves.push(lineCurve(new Vector3(lane.x, fanY, zBack), b));
          radii.push(radius);
        }
      });
    } else
      // Rail-optimised: NIC k of every node → leaf k. Cables land spread over the leaf's underside.
      for (const n of nodes)
        for (let k = 0; k < R; k++) {
          const a = new Vector3(n.x + nicX(k), n.y + 0.08, n.z);
          const b = leaves[k].clone().add(new Vector3((n.x / halfW) * 0.42, -0.16, (n.z / halfD) * 0.3));
          curves.push(arcCurve(a, b, 0.7));
          radii.push(radius);
        }
    // Two-tier Clos: every leaf uplinks to every spine (index r · S + s, the order uActive reads).
    for (let r = 0; r < R; r++)
      for (let s = 0; s < S; s++) {
        const a = leaves[r].clone().add(new Vector3(S > 1 ? ((s - (S - 1) / 2) / (S - 1)) * 0.8 : 0, 0.16, 0));
        const b = spines[s].clone().add(new Vector3(R > 1 ? ((r - (R - 1) / 2) / (R - 1)) * 1.3 : 0, -0.4, 0));
        uplinks.push(arcCurve(a, b, 0.4));
      }
    if (look.sharp) {
      // SHARP: the root spine returns one reduced result to every leaf on a return cable beside the uplink.
      const root = spines[sharpRoot(S)];
      for (let r = 0; r < R; r++) {
        const a = root.clone().add(new Vector3(R > 1 ? ((r - (R - 1) / 2) / (R - 1)) * 1.3 : 0, -0.4, 0.42));
        const b = leaves[r].clone().add(new Vector3(0, 0.16, 0.3));
        sharpDown.push(arcCurve(a, b, 0.4));
      }
    }
  } else {
    // In-pod links ride the chip's ICI torus (scaleUp / 2 / dims per axis per direction), not DCN.
    const dims = acc?.iciTorusDims ?? 3;
    const iciAxisBw = acc?.iciTorusDims ? acc.scaleUpBandwidthGBs / 2 / acc.iciTorusDims : 200;
    radius = cableR(iciAxisBw);
    upRadius = radius;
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
    const wrap = iciWrapAround(acc, gpuCount);
    if (wrap) {
      // Torus wrap-around links inside each pod slice (lower arcs where a ring is only two nodes).
      for (let g = 0; g < groups.length; g++) {
        for (let r = 0; r < L.rows; r++) {
          const cs: number[] = [];
          for (let c = 0; c < L.cols; c++) if (at(r, c) && groupOf[idx(r, c)] === g) cs.push(c);
          if (cs.length >= 2) wraps.push(arcCurve(at(r, cs[0])!, at(r, cs[cs.length - 1])!, cs.length === 2 ? 1.0 : 2.2));
        }
        for (let c = 0; c < L.cols; c++) {
          const rs: number[] = [];
          for (let r = 0; r < L.rows; r++) if (at(r, c) && groupOf[idx(r, c)] === g) rs.push(r);
          if (rs.length >= 2) wraps.push(arcCurve(at(rs[0], c)!, at(rs[rs.length - 1], c)!, rs.length === 2 ? 1.0 : 2.2));
        }
      }
    }
    if (wrap && dims === 3) {
      // Optical circuit switches at the four faces of every cube (16 trays of 4 chips); they close
      // the torus between cubes and across the slice.
      const trays = Math.max(1, Math.round(ICI_CUBE / Math.max(1, L.devicesPerNode)));
      const faces: Vector3[] = [];
      for (const g of groups)
        for (let s = 0; s < g.length; s += trays) {
          let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, y = -Infinity;
          for (const i of g.slice(s, s + trays)) {
            const p = nodes[i];
            x0 = Math.min(x0, p.x);
            x1 = Math.max(x1, p.x);
            z0 = Math.min(z0, p.z);
            z1 = Math.max(z1, p.z);
            y = Math.max(y, p.y);
          }
          const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, m = L.spacing * 0.42, py = y + 0.5;
          faces.push(new Vector3(cx, py, z0 - m), new Vector3(cx, py, z1 + m), new Vector3(x0 - m, py, cz), new Vector3(x1 + m, py, cz));
        }
      const ocs = instanced(kit, kit.bag.add(new ConeGeometry(0.42, 0.8, 3)), clayMat(kit, theme.accent.ice, { roughness: 0.35, clearcoat: 0.5 }), faces.length, 'fabric-ocs');
      faces.forEach((p, i) => setTRS(ocs, i, p.x, p.y, p.z, 0, Math.PI / 6, 0));
      commit(ocs);
      kit.root.add(ocs);
      for (const p of faces) {
        spineHalf = Math.max(spineHalf, Math.abs(p.x) + 0.5);
        zHalf = Math.max(zHalf, Math.abs(p.z) + 0.5);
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
      switches(kit, gates, CLAY.slate, 'dcn-gateways', 1.5);
      groups.forEach((g, gi) => {
        const near = g.reduce((b, i) => (nodes[i].distanceToSquared(gates[gi]) < nodes[b].distanceToSquared(gates[gi]) ? i : b), g[0]);
        dcn.push(lineCurve(nodes[near].clone().add(new Vector3(0, 0.3, 0)), gates[gi].clone().add(new Vector3(0, -0.32, 0))));
      });
      for (let a = 0; a < gates.length; a++) for (let b = a + 1; b < gates.length; b++) dcn.push(arcCurve(gates[a], gates[b], 1.6));
    }
  }
  if (ctx.standalone && nodes.length) standaloneBase(kit, nodes, top + Math.min(...stages.nodeLift), spineHalf, isIci, zHalf);
  // Link loads per phase from sim.comm: cables carry the scale-out fabric (spine-leaf) or the
  // in-pod ICI torus (TPU), DCN bridges the scale-out traffic between pods.
  const cableLoad = fabricLoad(ctx, isIci ? 'scale-up' : 'scale-out');
  const dcnLoad = fabricLoad(ctx, 'scale-out');
  const beams: Beam[] = [];
  interface BeamSpec {
    r: number | ((i: number) => number);
    color: string;
    speed: number;
    base: number;
    dash: number;
    load: PhaseLoad;
    over: number;
    ecn: boolean;
    active?: boolean;
    tubular?: number;
  }
  const addBeams = (list: Curve<Vector3>[], name: string, o: BeamSpec): Beam | null => {
    if (!list.length) return null;
    const mesh: Mesh = beamBundle(kit, list, { radius: o.r, tubular: o.tubular ?? (isIci ? 24 : 32), radial: 6 }, { color: o.color, intensity: o.base, base: 0.3, dash: o.dash, speed: o.speed, jitter: false, phaseMix: 0.2, ...(o.active ? { active: true } : {}) });
    mesh.name = name;
    kit.root.add(mesh);
    const mat = mesh.material as ShaderMaterial;
    // Own clock per bundle: the wire clock below (credit throttling, ECN / PFC, reduced motion).
    mat.uniforms.uTime = { value: 0 };
    const b: Beam = { mesh, mat, base: mat.uniforms.uIntensity.value as number, load: o.load, level: o.load.forward, wire: { t: 0, paused: false, mark: 0 }, over: o.over, ecn: o.ecn, baseColor: (mat.uniforms.uColor.value as Color).clone() };
    beams.push(b);
    return b;
  };
  // Node → leaf links run below the taper; the leaf → spine uplinks carry it.
  addBeams(curves, 'fabric-cables', { r: radii.length === curves.length ? (i: number) => radii[i] : radius, color: look.color, speed, base: intensity, dash: isIci ? 2 : DASH_CABLE, load: cableLoad, over: 1, ecn, tubular: isIci ? 24 : 20 });
  addBeams(wraps, 'ici-wraparound', { r: radius, color: look.color, speed, base: intensity, dash: 2, load: cableLoad, over: 1, ecn: false });
  const up = addBeams(uplinks, 'fabric-uplinks', {
    r: upRadius,
    color: look.color,
    speed: look.spray ? speed * 1.6 : speed,
    base: intensity,
    dash: look.spray ? DASH_SPRAY : DASH_UPLINK,
    load: cableLoad,
    over,
    ecn,
    active: look.sharp || ecn,
    tubular: 24,
  });
  const sharp = addBeams(sharpDown, 'sharp-return', { r: upRadius * 0.85, color: new Color(look.color).lerp(new Color(theme.accent.gold), 0.6).getStyle(), speed: speed * 0.8, base: intensity, dash: DASH_SHARP, load: cableLoad, over, ecn: false, tubular: 24 });
  if (sharp) sharp.mesh.visible = false;
  addBeams(dcn, 'dcn-bridges', { r: cableR(specBw) * 0.7, color: CLAY.slate, speed: bandSpeed(specBw), base: 0.85, dash: 3, load: dcnLoad, over: 1, ecn: false });
  const upActive = up && (look.sharp || ecn) ? (up.mat.uniforms.uActive.value as number[]) : null;
  const root = sharpRoot(S);
  const ecmpPaths = Math.max(1, Math.round(S / 3));
  const markColor = new Color(theme.accent.coral);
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
        // RoCE 400: ECN marks (from the eased level, so a held pose keeps them) fade and tint the band.
        const mark = b.ecn ? ecnMark(b.level, b.over) : 0;
        b.mat.uniforms.uIntensity.value = b.base * (loadGain(b.level) + shimmer) * (0.6 + 0.4 * a.activity) * (1 - 0.3 * mark);
        if (b.ecn) (b.mat.uniforms.uColor.value as Color).copy(b.baseColor).lerp(markColor, 0.55 * mark);
        if (!still) stepWire(b.wire, dt, b.level, b.over, b.ecn, a.t);
        (b.mat.uniforms.uTime as { value: number }).value = b.wire.t;
      }
      if (sharp) sharp.mesh.visible = phase === 'sync';
      if (upActive) {
        if (look.sharp) {
          // SHARP sync: every leaf feeds the root spine's aggregation tree; the other uplinks fade.
          const sync = phase === 'sync';
          for (let r = 0; r < R; r++) for (let s = 0; s < S; s++) upActive[r * S + s] = !sync || s === root ? 1 : PATH_IDLE;
        } else {
          // ECMP: each leaf's flows hash onto a few spines, re-hashed every step (held under reduced motion).
          const seed = still ? 0 : Math.max(0, a.stepIndex);
          for (let r = 0; r < R; r++) {
            const first = Math.floor(hash01(r * 131 + seed, 47) * S);
            for (let s = 0; s < S; s++) upActive[r * S + s] = (s - first + S) % S < ecmpPaths ? 1 : PATH_IDLE;
          }
        }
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
