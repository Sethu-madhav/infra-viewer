import { BufferAttribute, CatmullRomCurve3, Color, Mesh, QuadraticBezierCurve3, TorusGeometry, Vector3, type BufferGeometry, type Curve, type InstancedMesh, type Material, type MeshPhysicalMaterial, type ShaderMaterial } from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { AcceleratorSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { clusterLayout, type ClusterLayout } from '@/core/layout';
import { CLAY } from '../theme';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setTRS } from '../lib/instancing';
import { beamBundle, tubeBundle } from '../lib/beams';
import { clusterPP, clusterStages, COPPER, deviceDrive, EMPTY_SOCKET, familyStyle, HBM_CLAY, hbmFillAt, NIC_CAGE, stagePalette, type FamilyStyle } from '../lib/hardware';
import { reducedMotion } from '@/ui/motion';
import { nodeRecipe, type Box, type Pipe } from '../lib/nodeRecipes';
import { num } from '../lib/params';

type NodePos = readonly [number, number, number];

/** Instanced boxes plus the node and device slot of every instance (for per-device motion). */
interface Placed {
  mesh: InstancedMesh;
  node: Int32Array;
  slot: Int32Array;
}

/**
 * Devices populated on each visible node: the last node of a fully drawn cluster may be partly
 * filled (gb300-nvl72 at 36 GPUs is half a rack, h100 at 4 GPUs half an HGX tray); the chassis
 * keeps its physical slot count either way.
 */
export function activeDevicesPerNode(L: Pick<ClusterLayout, 'visibleNodes' | 'nodeCount'>, gpuCount: number, physDpn: number): number[] {
  return Array.from({ length: L.visibleNodes }, (_, i) => {
    if (gpuCount < physDpn) return Math.max(1, gpuCount);
    if (L.visibleNodes === L.nodeCount && i === L.visibleNodes - 1) return Math.min(physDpn, Math.max(1, gpuCount - (L.nodeCount - 1) * physDpn));
    return physDpn;
  });
}

/**
 * Instanced rounded boxes: one InstancedMesh per distinct box size, so the corner radius never
 * stretches. A box with a device slot is drawn only on nodes where that slot is populated (or, with
 * `empty`, only where it is not: the dark socket pads).
 */
function rboxes(kit: Kit, list: Box[] | undefined, nodes: readonly NodePos[], active: number[], mat: Material, name: string, round: number, empty = false): Placed[] {
  if (!list || list.length === 0 || nodes.length === 0) return [];
  const groups = new Map<string, Box[]>();
  for (const b of list) {
    const key = `${b[3].toFixed(3)}|${b[4].toFixed(3)}|${b[5].toFixed(3)}`;
    const g = groups.get(key);
    if (g) g.push(b);
    else groups.set(key, [b]);
  }
  const shown = (b: Box, n: number) => (b[6] === undefined ? !empty : (b[6] < active[n]) !== empty);
  const out: Placed[] = [];
  for (const g of groups.values()) {
    let count = 0;
    for (let n = 0; n < nodes.length; n++) for (const b of g) if (shown(b, n)) count++;
    if (count === 0) continue;
    const [, , , w, h, d] = g[0];
    const big = Math.max(w, h, d) > 2;
    const r = Math.min(w, h, d) * round;
    const geo = kit.bag.add(new RoundedBoxGeometry(w, h, d, big && !kit.low ? 3 : 1, Math.max(0.005, r)));
    const m = instanced(kit, geo, mat, count, name);
    const node = new Int32Array(count);
    const slot = new Int32Array(count);
    let i = 0;
    nodes.forEach((p, n) => {
      for (const b of g) {
        if (!shown(b, n)) continue;
        node[i] = n;
        slot[i] = b[6] ?? 0;
        setTRS(m, i++, p[0] + b[0], p[1] + b[1], p[2] + b[2]);
      }
    });
    commit(m);
    kit.root.add(m);
    out.push({ mesh: m, node, slot });
  }
  return out;
}

/** Part name → clay (colour, corner rounding, finish) for one accelerator style. */
function partLook(st: FamilyStyle): Record<string, { color: string; round: number; rough?: number; coat?: number }> {
  const iod = '#' + new Color(st.blade).lerp(new Color(CLAY.navy), 0.55).getHexString();
  return {
    'node-trays': { color: st.chassis, round: 0.12, rough: 0.7 },
    'tray-shelves': { color: st.chassis, round: 0.2, rough: 0.75 },
    'empty-sockets': { color: EMPTY_SOCKET, round: 0.2, rough: 0.9 },
    'gpu-packages': { color: CLAY.navy, round: 0.2 },
    'iod-dies': { color: iod, round: 0.25 },
    'gpu-dies': { color: st.blade, round: 0.22, rough: 0.65, coat: 0.2 },
    'nv-hbi-seams': { color: st.seam, round: 0.3, rough: 0.5 },
    'hbm-stacks': { color: HBM_CLAY, round: 0.3 },
    'hbm4-base-dies': { color: st.trim, round: 0.3, rough: 0.55 },
    'heatsink-bases': { color: st.fin, round: 0.2, rough: 0.6 },
    'heatsink-towers': { color: st.fin, round: 0.3, rough: 0.55 },
    'cold-plates': { color: st.plate, round: 0.3, rough: 0.45, coat: 0.25 },
    'coolant-stubs': { color: st.glow, round: 0.35, rough: 0.6 },
    'nic-cages': { color: NIC_CAGE, round: 0.2, rough: 0.6 },
    'cpu-tiles': { color: st.cpu, round: 0.25 },
    'scale-up-bus': { color: st.trim, round: 0.3, rough: 0.7 },
    'nvlink-traces': { color: st.trim, round: 0.3, rough: 0.7 },
    'nvlink-cable-spine': { color: COPPER, round: 0.35, rough: 0.6 },
    'tray-manifolds': { color: st.glow, round: 0.35, rough: 0.6 },
  };
}

const PIPE_NAME: Record<Pipe['tone'], string> = { glow: 'cooling-loops', supply: 'coolant-supply', return: 'coolant-return' };

/** Uniforms of the HBM fill shader (shared by every HBM stack mesh of one cluster). */
export interface HbmFillUniforms {
  uLbFill: { value: number };
  uLbOver: { value: number };
  uLbFillColor: { value: Color };
  uLbOverColor: { value: Color };
}

/** `aLevel` = 0 at the bottom of a stack, 1 at its top (per vertex, in the instance's own frame). */
function addLevelAttribute(geo: BufferGeometry): void {
  if (geo.getAttribute('aLevel')) return;
  const pos = geo.getAttribute('position');
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    if (y < lo) lo = y;
    if (y > hi) hi = y;
  }
  const span = Math.max(1e-6, hi - lo);
  const lv = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) lv[i] = (pos.getY(i) - lo) / span;
  geo.setAttribute('aLevel', new BufferAttribute(lv, 1));
}

/**
 * HBM stacks as fill gauges: clay below `uLbFill` (0..1 of the stack height) is painted in the
 * memory colour, the rest stays unpainted grey; `uLbOver` (0..1) turns the paint coral once the
 * level passes capacity (OOM). One uniform write per frame drives every stack in the cluster.
 */
function hbmFillMaterial(mat: MeshPhysicalMaterial, u: HbmFillUniforms): void {
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, u);
    shader.vertexShader = 'attribute float aLevel;\nvarying float vLbLevel;\n' + shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vLbLevel = aLevel;');
    shader.fragmentShader =
      'uniform float uLbFill;\nuniform float uLbOver;\nuniform vec3 uLbFillColor;\nuniform vec3 uLbOverColor;\nvarying float vLbLevel;\n' +
      shader.fragmentShader.replace(
        '#include <color_fragment>',
        '#include <color_fragment>\n  float lbFilled = 1.0 - smoothstep(uLbFill - 0.015, uLbFill + 0.015, vLbLevel);\n  diffuseColor.rgb = mix(diffuseColor.rgb, mix(uLbFillColor, uLbOverColor, uLbOver), lbFilled);',
      );
  };
  mat.customProgramCacheKey = () => 'lb-hbm-fill';
  mat.userData.hbmFill = u;
}

/** Cooling-loop band speed ∝ heat carried: liquid flow rises with the device's electrical draw. */
export function coolantSpeed(watts: number): number {
  return 0.12 + 0.45 * Math.min(2.2, Math.max(0, watts) / 1000);
}

/** Lift wave with a duty cycle: high for `duty` of each period (sin above cos(π·duty)), 0 otherwise. */
function dutyWave(x: number, c: number): number {
  const w = (Math.sin(x) - c) / Math.max(1e-3, 1 - c);
  return w > 0 ? (w < 1 ? w : 1) : 0;
}

/**
 * Cluster view as a Soft 3D diorama. A bone ground plinth carries one stepped platform per
 * pipeline stage (pale clay tinted with the stage colour, each a step higher than the last), and on
 * them every visible node from clusterLayout, drawn from the accelerator's node recipe (see
 * nodeRecipes): HGX trays, NVL72 racks, OAM trays and TPU trays, each with its own dies, HBM,
 * scale-up fabric and cooling class (fin-stack towers ∝ TDP on air parts, cold plates on manifold
 * rails on liquid ones). Unpopulated device slots stay as dark sockets. Busy dies lift with their
 * heatsink or cold plate (racks slide out like drawers) in a wave that follows the training phase, staggered device by device
 * inside a tensor-parallel group, up for the share of the phase the tensor cores are busy (HFU over
 * the compute phases; in sync they mostly wait on DP comm). HBM stacks are fill gauges: used ÷
 * capacity, activations filling through forward and draining through backward, coral past capacity
 * (OOM). The scale-up switches pulse at a rate set by NVLink / IF / ICI bandwidth and as strongly as
 * the phase's scale-up traffic; liquid loops carry bands at a speed ∝ the device's power draw.
 * All of it is driven by shader uniforms and the existing instance matrices (no per-device objects),
 * so even a 72-GPU rack × 32 nodes is a few draw calls.
 */
export function buildCluster(params: Params, theme: Theme, ctx: VisualBuildContext, spec: AcceleratorSpec): VisualHandle {
  const kit = createKit(theme, ctx, `cluster-${spec.id}`);
  const gpuCount = Math.round(num(params, 'gpuCount', ctx.sim?.context.cluster.gpuCount ?? 64, 1, 1e7));
  const physDpn = Math.max(1, Math.round(spec.devicesPerNode));
  const L = clusterLayout(gpuCount, physDpn, kit.low ? 16 : 32, 7, spec.scaleUpDomain);
  const st: FamilyStyle = familyStyle(spec, theme);
  const recipe = nodeRecipe(spec);
  const active = activeDevicesPerNode(L, gpuCount, physDpn);
  const stages = clusterStages(L, clusterPP(ctx));
  const nodes: NodePos[] = L.nodePositions.map((p, i) => [p[0], p[1] + stages.nodeLift[i], p[2]] as const);

  // Ground plinth: its top is the cluster's y = 0, its base the stage floor (VIEW_ORIGIN.cluster.y below).
  const PLINTH_H = 1.2;
  const margin = 1.4;
  const gw = Math.max(1, L.cols) * L.spacing + margin * 2 - L.spacing * 0.2;
  const gd = Math.max(1, L.rows) * L.spacing + margin * 2 - L.spacing * 0.2;
  const ground = new Mesh(kit.bag.add(new RoundedBoxGeometry(gw, PLINTH_H, gd, kit.seg(4, 2), 0.55)), clayMat(kit, CLAY.bone));
  ground.position.y = -PLINTH_H / 2;
  ground.name = 'ground-plinth';
  kit.root.add(ground);

  // Stage platforms: one rounded slab per stage, each a step higher, tinted with the stage colour.
  const palette = stagePalette(theme);
  for (const p of stages.platforms) {
    const tint = stages.count > 1 ? new Color(CLAY.boneLight).lerp(new Color(palette[p.stage % palette.length]), 0.42) : CLAY.boneLight;
    const w = p.x1 - p.x0, d = p.z1 - p.z0;
    const plat = new Mesh(kit.bag.add(new RoundedBoxGeometry(w, p.top, d, kit.seg(3, 1), Math.min(0.32, p.top * 0.45))), clayMat(kit, tint, { roughness: 0.85 }));
    plat.position.set((p.x0 + p.x1) / 2, p.top / 2, (p.z0 + p.z1) / 2);
    plat.name = `stage-platform-${p.stage}`;
    kit.root.add(plat);
  }

  // Simulation drive (fallback when ctx.sim is null or partial: the module library).
  const tp = ctx.sim?.context.parallel?.tp ?? num(ctx.config?.slots?.parallelism?.params, 'tp', 1);
  const drive = deviceDrive(ctx.sim, spec.tdpWatts, tp);
  const hbmU: HbmFillUniforms = {
    uLbFill: { value: hbmFillAt(drive, 'loss', 1) },
    uLbOver: { value: 0 },
    uLbFillColor: { value: new Color(theme.bottleneck.memory) },
    uLbOverColor: { value: new Color(theme.bottleneck.oom) },
  };

  const looks = partLook(st);
  const placed = new Map<string, Placed[]>();
  for (const [name, list] of Object.entries(recipe.boxes)) {
    const look = looks[name] ?? { color: st.trim, round: 0.3 };
    const mat = clayMat(kit, look.color, { roughness: look.rough ?? 0.7, ...(look.coat ? { clearcoat: look.coat } : {}) });
    if (name === 'hbm-stacks') hbmFillMaterial(mat, hbmU);
    placed.set(name, rboxes(kit, list, nodes, active, mat, name, look.round, name === 'empty-sockets'));
  }
  for (const p of placed.get('hbm-stacks') ?? []) addLevelAttribute(p.mesh.geometry);

  if (recipe.rings.length) {
    const tg = kit.bag.add(new TorusGeometry(1, 0.07, kit.seg(10, 6), kit.seg(40, 20)));
    const rings = instanced(kit, tg, clayMat(kit, st.trim), recipe.rings.length * nodes.length, 'ici-rings');
    let i = 0;
    for (const p of nodes)
      for (const r of recipe.rings)
        setTRS(rings, i++, p[0] + r.at[0], p[1] + r.at[1], p[2] + r.at[2], r.upright ? 0 : Math.PI / 2, r.ry, 0, r.s);
    commit(rings);
    kit.root.add(rings);
  }
  const coolClock = { value: 0 };
  for (const tone of ['glow', 'supply', 'return'] as const) {
    const list = recipe.pipes.filter((p) => p.tone === tone);
    if (!list.length) continue;
    const curves: Curve<Vector3>[] = [];
    const radii: number[] = [];
    for (const p of nodes)
      for (const pipe of list) {
        curves.push(new CatmullRomCurve3(pipe.pts.map((q) => new Vector3(p[0] + q[0], p[1] + q[1], p[2] + q[2])), false, 'catmullrom', 0.1));
        radii.push(pipe.r);
      }
    const color = tone === 'supply' ? theme.accent.cyan : tone === 'return' ? theme.accent.coral : st.glow;
    // Liquid loops as clay pipes with painted bands: the band speed is the coolant flow (∝ heat
    // load); the warm return header flows back down. Own clock, so reduced motion can hold it.
    const flow = coolantSpeed(drive.watts) * (tone === 'return' ? -1 : 1);
    const mesh = beamBundle(kit, curves, { radius: (i) => radii[i], tubular: 40, radial: 8 }, { color, intensity: 0.9, dash: tone === 'glow' ? 4 : 3, speed: flow, phaseMix: 0 });
    mesh.name = PIPE_NAME[tone];
    const mat = mesh.material as ShaderMaterial;
    mat.uniforms.uTime = coolClock;
    mesh.userData.flowSpeed = flow;
    kit.root.add(mesh);
  }
  let linkLift: { pos: BufferAttribute; baseY: Float32Array; ends: Int32Array; per: number; ring: number; rings: number } | null = null;
  if (recipe.links.length) {
    // Switchless full mesh, only between populated slots: raised arcs (quadratic, apex `h` above the
    // higher end) so the family's strongest tell stays visible over the heatsinks.
    const curves: Curve<Vector3>[] = [];
    const ends: number[] = [];
    nodes.forEach((p, n) => {
      for (const l of recipe.links) {
        if (l.slots[0] >= active[n] || l.slots[1] >= active[n]) continue;
        ends.push(n, l.slots[0], l.slots[1]);
        const a = new Vector3(p[0] + l.a[0], p[1] + l.a[1], p[2] + l.a[2]);
        const b = new Vector3(p[0] + l.b[0], p[1] + l.b[1], p[2] + l.b[2]);
        // A quadratic Bézier's midpoint sits halfway to its control point.
        const c = a.clone().add(b).multiplyScalar(0.5);
        c.y = 2 * (Math.max(a.y, b.y) + l.h) - c.y;
        curves.push(new QuadraticBezierCurve3(a, c, b));
      }
    });
    if (curves.length) {
      const mesh = new Mesh(tubeBundle(kit, curves, { radius: recipe.linkR, tubular: 12, radial: 6 }), clayMat(kit, st.trim, { roughness: 0.6 }));
      mesh.name = 'if-mesh';
      mesh.frustumCulled = false;
      kit.root.add(mesh);
      // The arcs end on heatsink / plate tops, which lift with their device, so each arc's vertices
      // follow its two ends: a vertex a fraction u along the tube rises (1 − u)·lift_a + u·lift_b.
      const pos = mesh.geometry.attributes.position as BufferAttribute;
      const ring = kit.seg(6, 4) + 1;
      const per = (kit.seg(12) + 1) * ring;
      if (pos.count === per * curves.length) {
        linkLift = { pos, baseY: Float32Array.from({ length: pos.count }, (_, i) => pos.getY(i)), ends: Int32Array.from(ends), per, ring, rings: kit.seg(12) };
      }
    }
  }

  // Busy devices lift (racks: slide out like drawers). Only one matrix element per instance changes.
  const moving = recipe.moving.flatMap((n) => placed.get(n) ?? []);
  const axis = recipe.axis === 'z' ? 14 : 13;
  const amp = recipe.form === 'rack' ? 0.22 : recipe.form === 'tpu' ? 0.16 : 0.12;
  const baseVal = moving.map((m) => Float32Array.from({ length: m.mesh.count }, (_, i) => m.mesh.instanceMatrix.array[i * 16 + axis]));
  const half = ((L.cols - 1) / 2) * L.spacing || 1;
  const nodeX = nodes.map((p) => p[0] / half);
  // Tensor-parallel shimmer: devices of a TP group fire slightly out of step instead of as one block.
  const stagger = tp > 1 ? 0.22 : 0;
  // Duty cycle of the lift = how much of the phase the tensor cores are busy (HFU over the compute
  // phases); in sync the dies mostly wait on gradient comm, with a short memory-bound optimizer step.
  const cCompute = Math.cos(Math.PI * drive.dutyCompute);
  const cSync = Math.cos(Math.PI * Math.max(0.02, drive.dutySync));
  // Scale-up switches / bridges breathe at a rate ∝ NVLink / IF / ICI bandwidth (H800 0.44× H100, Rubin 2× Blackwell),
  // as strongly as TP / EP / CP (and in-domain DP / PP) traffic keeps the scale-up link busy in the phase.
  const bus = [...(placed.get('scale-up-bus') ?? []), ...(placed.get('nvlink-traces') ?? [])];
  const pulseRate = Math.min(12.8, Math.max(0.6, (3.2 * spec.scaleUpBandwidthGBs) / 900));
  for (const b of bus) b.mesh.userData.pulseRate = pulseRate;
  let busLevel = drive.scaleUp.forward;
  let coolT = 0;
  let lastT = 0;
  return finishKit(kit, {
    radius: Math.max(4, Math.hypot(L.cols, L.rows) * L.spacing * 0.5 + 3),
    halo: false,
    update(a) {
      const still = reducedMotion();
      const dt = a.t - lastT;
      lastT = a.t;
      // HBM gauge: activations fill it through forward and drain through backward; coral past capacity.
      const fill = still ? hbmFillAt(drive, 'loss', 1) : hbmFillAt(drive, a.phase, a.phaseT);
      hbmU.uLbFill.value = Math.min(1, fill);
      hbmU.uLbOver.value = fill > 1 ? (still ? 1 : 0.75 + 0.25 * Math.sin(a.t * 7)) : 0;
      if (!still) coolT += dt;
      coolClock.value = coolT;
      const sync = a.phase === 'sync';
      const c = sync ? cSync : cCompute;
      const syncAmp = sync ? 0.45 : 1;
      // Lift of device `slot` on node n. Reduced motion: a frozen lift ∝ utilisation (not eased by
      // activity, so the pose holds exactly).
      const lift = (n: number, slot: number) => {
        const ph = slot * stagger;
        return amp * (still ? drive.dutyCompute : dutyWave(sync ? a.t * 6 - ph : a.t * 3 - nodeX[n] * 2 * a.dir - ph, c) * syncAmp * a.activity);
      };
      for (let d = 0; d < moving.length; d++) {
        const { mesh, node, slot } = moving[d];
        const arr = mesh.instanceMatrix.array as Float32Array;
        const base = baseVal[d];
        for (let i = 0; i < mesh.count; i++) arr[i * 16 + axis] = base[i] + lift(node[i], slot[i]);
        mesh.instanceMatrix.needsUpdate = true;
      }
      if (linkLift && axis === 13) {
        const { pos, baseY, ends, per, ring, rings } = linkLift;
        const arr = pos.array as Float32Array;
        for (let k = 0; k < ends.length / 3; k++) {
          const la = lift(ends[k * 3], ends[k * 3 + 1]);
          const lb = lift(ends[k * 3], ends[k * 3 + 2]);
          for (let v = k * per, end = v + per; v < end; v++) {
            const u = Math.floor((v - k * per) / ring) / rings;
            arr[v * 3 + 1] = baseY[v] + la + (lb - la) * u;
          }
        }
        pos.needsUpdate = true;
      }
      const target = drive.scaleUp[a.phase];
      busLevel += (target - busLevel) * Math.min(1, Math.max(0, a.dt) * 6);
      const busAmp = 0.1 * a.activity * (0.12 + 0.88 * Math.sqrt(busLevel));
      for (const { mesh, node } of bus) {
        const arr = mesh.instanceMatrix.array as Float32Array;
        for (let i = 0; i < mesh.count; i++) arr[i * 16 + 5] = 1 + busAmp * (still ? 0.5 : 0.5 + 0.5 * Math.sin(a.t * pulseRate - nodeX[node[i]] * 1.5));
        mesh.instanceMatrix.needsUpdate = true;
      }
    },
  });
}
