import { Color, type Curve, type InstancedMesh, Mesh, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { isBlackwellClass, supportsFp8Attention } from '@/engine/hardware';
import { CLAY } from '../theme';
import { createKit, finishKit, type Anim, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { arcCurve, lineCurve } from '../lib/geo';
import { tubeBundle } from '../lib/beams';
import { mesh } from '../lib/meshes';
import { bool, clamp, clamp01, num, str } from '../lib/params';
import { reducedMotion } from '@/ui/motion';
import { ballGeo, bentCurve, CLAY_IDLE, CREAM, fract, phasePaint, roundBoxGeo, instanceClay, stepEase } from '../lib/clay';

/**
 * Attention kernels as a pegboard: the causal L×L score matrix is a bone board with one clay tile
 * per (query block, key block); the number of tiles follows seqLen / tileSize. How much of the
 * board is raised says what is materialised: Flash keeps every tile flat and lifts only the
 * tile resident in SRAM, eager raises every tile (the masked upper triangle too) and feeds them
 * through HBM pipes whose girth grows with the sequence.
 */

/** Tiles per board side: log₂ of the tile count along L, kept in a readable range. */
function boardSide(seqLen: number, tileSize: number, micro: boolean, low: boolean): number {
  const raw = Math.round(Math.log2(Math.max(2, seqLen / tileSize)) + (micro ? 3 : 1));
  return clamp(raw, micro ? 6 : 4, low ? 8 : micro ? 14 : 10);
}

export interface Cursor {
  row: number;
  col: number;
  /** 0..1 progress through the current tile. */
  u: number;
  /** Linear index of the tile in the causal walk. */
  idx: number;
  /** Whole walks of the board completed (signed with the phase flow). */
  cycle: number;
}

/** Causal tile walk: progress → (row, col) with col ≤ row, row-major. */
function cursorAt(n: number, progress: number, out: Cursor): Cursor {
  const total = (n * (n + 1)) / 2;
  const cycle = Math.floor(progress);
  const f = fract(progress) * total;
  let idx = Math.min(total - 1, Math.floor(f));
  out.idx = idx;
  out.u = f - idx;
  out.cycle = cycle;
  let row = 0;
  while (idx > row) {
    idx -= row + 1;
    row++;
  }
  out.row = row;
  out.col = idx;
  return out;
}

/**
 * FlashAttention-2 backward walk: progress → (row, col), column-major over the causal tiles (outer
 * loop over K/V blocks j, inner over the query blocks i ≥ j that see them).
 */
export function cursorAtCol(n: number, progress: number, out: Cursor): Cursor {
  const total = (n * (n + 1)) / 2;
  const cycle = Math.floor(progress);
  const f = fract(progress) * total;
  let idx = Math.min(total - 1, Math.floor(f));
  out.idx = idx;
  out.u = f - idx;
  out.cycle = cycle;
  let col = 0;
  while (idx >= n - col) {
    idx -= n - col;
    col++;
  }
  out.col = col;
  out.row = col + idx;
  return out;
}

/** Deterministic 0..1 hash of a tile (stand-in data for the online-softmax gauges). */
const tileHash = (r: number, c: number, k: number) => fract(Math.sin(r * 12.9898 + c * 78.233 + k * 37.719) * 43758.5453);

export interface SoftmaxState {
  m: number;
  l: number;
  o: number;
}

/**
 * Online softmax over the key blocks of query block `row` (FlashAttention, Dao et al. 2022 §3.1):
 * m_c = max(m_{c−1}, m̃_c), ℓ_c = e^{m_{c−1}−m_c}·ℓ_{c−1} + e^{m̃_c−m_c}·ℓ̃_c and the same rescale
 * for O. Each tile's row-max m̃, mass ℓ̃ and value v are hashed from (row, col). Writes the state
 * after block `col` into `out` and returns whether block `col` raised the running max (a rescale).
 */
export function onlineSoftmax(row: number, col: number, out: SoftmaxState): boolean {
  let m = -Infinity, l = 0, o = 0, rescaled = false;
  for (let c = 0; c <= col; c++) {
    const mt = 0.3 + 2.7 * Math.pow(tileHash(row, c, 0), 1.6);
    const lt = 0.6 + tileHash(row, c, 1);
    const v = 0.3 + 0.7 * tileHash(row, c, 2);
    const mNew = Math.max(m, mt);
    const alpha = Number.isFinite(m) ? Math.exp(m - mNew) : 0;
    const beta = Math.exp(mt - mNew);
    rescaled = c > 0 && mt > m;
    l = alpha * l + beta * lt;
    o = alpha * o + beta * lt * v;
    m = mNew;
  }
  out.m = m;
  out.l = l;
  out.o = o;
  return rescaled;
}

interface TileBoard {
  tiles: InstancedMesh;
  /** (row, col) of each tile instance. */
  cells: [number, number][];
  /** Index of (row, col) in `cells`, −1 if absent. */
  at(r: number, c: number): number;
  /** Writes tile k at protrusion `depth` (local +z off the board face). */
  place(k: number, depth: number): void;
  /** Centre of tile (r, c) on the board face. */
  centre(r: number, c: number, out: Vector3): Vector3;
  /** Tile pitch. */
  t: number;
}

/**
 * Bone board facing +z with n×n tile slots (lower triangle only unless `full`). With `foot` it
 * stands on a low block, as it does behind the attention diorama in the layer view.
 */
function tileBoard(kit: Kit, n: number, S: number, cx: number, cy: number, cz: number, full: boolean, name: string, foot = false): TileBoard {
  const board = mesh(kit, roundBoxGeo(kit, S + 0.5, S + 0.5, 0.25, 0.16), clayMat(kit, CLAY.bone, { roughness: 0.85 }), `${name}-board`);
  board.position.set(cx, cy, cz);
  kit.root.add(board);
  if (foot) {
    // Tucked half under the board so the stand stays inside the ±2.6 layer envelope.
    const f = mesh(kit, roundBoxGeo(kit, S * 0.7, 0.16, 0.8, 0.06), clayMat(kit, CLAY.bone, { roughness: 0.85 }), `${name}-foot`);
    f.position.set(cx, cy - (S + 0.5) / 2 - 0.02, cz);
    kit.root.add(f);
  }
  const cells: [number, number][] = [];
  const index = new Int32Array(n * n).fill(-1);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++)
      if (full || c <= r) {
        index[r * n + c] = cells.length;
        cells.push([r, c]);
      }
  const t = S / n;
  const tiles = instanced(kit, roundBoxGeo(kit, 1, 1, 1, 0.18), instanceClay(kit, { roughness: 0.75 }), cells.length, `${name}-tiles`);
  kit.root.add(tiles);
  const centre = (r: number, c: number, out: Vector3) => out.set(cx - S / 2 + (c + 0.5) * t, cy + S / 2 - (r + 0.5) * t, cz + 0.125);
  const p = new Vector3();
  const place = (k: number, depth: number) => {
    const [r, c] = cells[k];
    centre(r, c, p);
    setTRS(tiles, k, p.x, p.y, p.z + depth / 2, 0, 0, 0, t * 0.82, t * 0.82, depth);
  };
  const at = (r: number, c: number) => (r >= 0 && c >= 0 && r < n && c < n ? index[r * n + c] : -1);
  return { tiles, cells, at, place, centre, t };
}

/** Navy chip with a row of small clay cubes on its face (SRAM banks / HBM stacks), one colour each. */
function chip(kit: Kit, w: number, h: number, x: number, y: number, z: number, colors: Color[], name: string): { cubes: InstancedMesh; place(i: number, proud: number): void } {
  const body = mesh(kit, roundBoxGeo(kit, w, h, 0.4, 0.1), clayMat(kit, CLAY.navy, { roughness: 0.7 }), name);
  body.position.set(x, y, z);
  kit.root.add(body);
  const n = colors.length;
  const vertical = h >= w;
  const cs = Math.min(vertical ? w * 0.55 : h * 0.55, ((vertical ? h : w) * 0.7) / n);
  const cubes = instanced(kit, roundBoxGeo(kit, 1, 1, 1, 0.2), instanceClay(kit, { roughness: 0.7 }), n, `${name}-cubes`);
  const place = (i: number, proud: number) => {
    const o = ((i + 0.5) / n - 0.5) * (vertical ? h : w) * 0.8;
    setTRS(cubes, i, x + (vertical ? 0 : o), y + (vertical ? -o : 0), z + 0.3 + proud, 0, 0, 0, cs, cs, 0.2);
  };
  for (let i = 0; i < n; i++) {
    place(i, 0);
    setColor(cubes, i, colors[i]);
  }
  commit(cubes, true);
  kit.root.add(cubes);
  return { cubes, place };
}

/** One clay tube mesh for a set of curves. */
function pipes(kit: Kit, curves: Curve<Vector3>[], radius: number, color: Color | string, name: string): Mesh {
  const m = new Mesh(tubeBundle(kit, curves, { radius, tubular: 48, radial: 8 }), clayMat(kit, color, { roughness: 0.75 }));
  m.name = name;
  kit.root.add(m);
  return m;
}

/** Balls riding along curves: `perPipe[c]` balls on curve c, placed from a per-curve clock. */
function riders(kit: Kit, curves: Curve<Vector3>[], perPipe: number[], colors: Color[], radius: number[], name: string) {
  const offsets: number[] = [];
  let n = 0;
  for (const k of perPipe) {
    offsets.push(n);
    n += k;
  }
  const balls = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), Math.max(1, n), name);
  for (let c = 0; c < curves.length; c++) for (let k = 0; k < perPipe[c]; k++) setColor(balls, offsets[c] + k, colors[c % colors.length]);
  commit(balls, true);
  kit.root.add(balls);
  const p = new Vector3();
  /** `clock(c)` is in "ball slots": +1 moves every ball on curve c to its neighbour's place. */
  return (clock: (c: number) => number) => {
    for (let c = 0; c < curves.length; c++) {
      const k0 = perPipe[c];
      const cl = clock(c);
      for (let k = 0; k < k0; k++) {
        curves[c].getPoint(fract((cl + k) / k0), p);
        setTRS(balls, offsets[c] + k, p.x, p.y, p.z, 0, 0, 0, radius[c]);
      }
    }
    commit(balls);
  };
}

/** Upright SRAM-occupancy gauge: a bone track sized to one SM's 228 KB, filled teal (fits) or coral (spills). */
function occupancyBar(kit: Kit, theme: Theme, occ: number, x: number, y0: number, h: number, z: number): void {
  const track = mesh(kit, roundBoxGeo(kit, 0.24, h, 0.24, 0.08), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), 'sram-occupancy-track');
  track.position.set(x, y0 + h / 2, z);
  kit.root.add(track);
  const fh = Math.max(0.06, Math.min(1.15, occ) * h);
  const fill = mesh(kit, roundBoxGeo(kit, 0.17, fh, 0.3, 0.06), clayMat(kit, occ <= 1 ? theme.accent.teal : theme.accent.coral, { roughness: 0.65 }), 'sram-occupancy');
  fill.position.set(x, y0 + fh / 2, z + 0.02);
  kit.root.add(fill);
}

type Gen = 'fa2' | 'fa3' | 'fa4';

/** Kernel generation the visual shows, whether the device actually runs it, and whether FP8 is live. */
export function flashInputs(params: Params, ctx: VisualBuildContext): { gen: Gen; fallback: boolean; fp8: boolean; tileSize: number } {
  const rawVer = str(params, 'version', 'auto');
  const acc = ctx.sim?.context.cluster.accelerator;
  const fam = acc?.family;
  const computeDtype = ctx.sim?.context.numerics?.computeDtype ?? 'bf16';
  let gen: Gen;
  let fallback = false;
  if (rawVer === 'fa2' || rawVer === 'fa3' || rawVer === 'fa4') {
    gen = rawVer;
    if (fam && rawVer === 'fa3' && fam !== 'hopper') fallback = true;
    if (fam && rawVer === 'fa4' && !isBlackwellClass(fam)) fallback = true;
  } else gen = fam && isBlackwellClass(fam) ? 'fa4' : fam === 'hopper' ? 'fa3' : 'fa2';
  const low = computeDtype === 'fp8' || computeDtype === 'fp4';
  const fp8 = bool(params, 'fp8Attention', false) && low && (acc ? supportsFp8Attention(acc, rawVer) : true);
  return { gen, fallback, fp8, tileSize: num(params, 'tileSize', 128, 32, 256) };
}

/**
 * FlashAttention (placed at the attention anchor; the board stands behind the attention diorama):
 * a causal tile board where the tile resident in SRAM pops out and walks the board block by block
 * with the phase flow (forward →, backward ←). Every other tile lies flat: the L×L score matrix is
 * never materialised, so a tile sinks back as soon as the walk leaves it (visited tiles keep only a
 * faint cyan tint to show how far the pass has got). A navy SRAM chip stands beside the board with an
 * occupancy gauge (Q/K/V/O tiles vs 228 KB). Each kernel generation has its own signature:
 * FA2 one cursor and four cyan banks; FA3 ping-pong teal/cyan bank pairs and a see-through TMA
 * prefetch tile, 1.4× faster; FA4 a violet TMEM bar and two query rows in flight, 1.75× faster.
 * FP8 halves the tile lift and the K/V packets (twice as many), with gold trim on the SRAM chip.
 * A generation the device cannot run is shown dimmed. Micro: a bigger board between a navy HBM
 * tower and the SRAM chip; K/V ride the load pipes one step per tile, the output tile rides the
 * store pipe only when a query row completes, and three gauges show the online softmax of the
 * current query row (running max m, running sum ℓ, unnormalised output O): when a tile brings a new
 * row maximum the gauges flash and ℓ and O first shrink by e^{m_old − m_new}, then take the tile's
 * contribution. Backward (FA2 order): the walk turns column-major (one K/V block at a time, every
 * query block below it) and each tile is recomputed from Q and K with the saved per-row statistics,
 * since no score matrix was stored: the gauges hold the row's final m and ℓ (all that forward kept)
 * and the store pipe writes dK, dV once per finished column.
 */
export function buildFlash(params: Params, theme: Theme, ctx: VisualBuildContext, micro = false): VisualHandle {
  const kit = createKit(theme, ctx, micro ? 'flash-micro' : 'flash-attention');
  const { gen, fallback, fp8, tileSize } = flashInputs(params, ctx);
  const headDim = ctx.config.model.headDim || 128;
  const seqLen = ctx.config.training.seqLen || 4096;
  const n = boardSide(seqLen, tileSize, micro, kit.low);
  const S = micro ? 6.4 : 4.4;
  const cx = 0, cy = micro ? -0.5 : 0, cz = micro ? 0 : -3.85;
  const b = tileBoard(kit, n, S, cx, cy, cz, false, 'flash', !micro);
  const rate = gen === 'fa4' ? 1.75 : gen === 'fa3' ? 1.4 : 1;
  const idle = new Color(CLAY_IDLE);
  const dim = (c: string | Color) => (fallback ? new Color(c).lerp(idle, 0.3) : new Color(c));
  const cyan = dim(theme.accent.cyan), teal = dim(theme.accent.teal), gold = new Color(theme.accent.gold);
  const bankBase = fp8 ? cyan.clone().lerp(gold, 0.3) : cyan;
  const bankColors = gen === 'fa2' ? [0, 1, 2, 3].map(() => bankBase.clone()) : [teal, teal, bankBase, bankBase].map((c) => c.clone());

  // SRAM chip (+ fp8 collar, TMEM bar, occupancy) beside the board.
  const chipW = micro ? 1.4 : 0.75, chipH = micro ? 1.6 : 1.9;
  const chipX = micro ? 4.85 : S / 2 + 0.75, chipY = micro ? 2.1 : S / 2 - 1.0;
  const sram = chip(kit, chipW, chipH, chipX, chipY, cz, bankColors, 'sram');
  if (fp8) {
    const collar = mesh(kit, roundBoxGeo(kit, chipW + 0.1, 0.14, 0.48, 0.05), clayMat(kit, theme.accent.gold, { roughness: 0.55 }), 'fp8-collar');
    collar.position.set(chipX, chipY - chipH / 2 + 0.16, cz);
    kit.root.add(collar);
  }
  if (gen === 'fa4') {
    const tm = mesh(kit, roundBoxGeo(kit, micro ? 0.3 : 0.75, micro ? 1.6 : 0.5, 0.36, 0.08), clayMat(kit, dim(theme.accent.violet).lerp(new Color(theme.accent.cobalt), 0.35), { roughness: 0.65 }), 'tmem');
    if (micro) tm.position.set(3.85, chipY, cz);
    else tm.position.set(chipX, chipY - chipH / 2 - 0.45, cz);
    kit.root.add(tm);
  }
  const occ = (4 * tileSize * headDim * (fp8 ? 1 : 2)) / 228e3;
  if (micro) occupancyBar(kit, theme, occ, 5.85, chipY - chipH / 2, chipH, cz);
  else occupancyBar(kit, theme, occ, S / 2 + 1.3, chipY - chipH / 2, chipH, cz);

  // FA3 / FA4: the next tile already streaming in over TMA.
  let prefetch: Mesh | null = null;
  if (gen !== 'fa2') {
    prefetch = mesh(kit, roundBoxGeo(kit, 1, 1, 1, 0.18), clayMat(kit, teal, { opacity: 0.45, roughness: 0.7 }), 'tma-prefetch');
    kit.root.add(prefetch);
  }

  let traffic: ((cur: Cursor, bwd: boolean) => void) | null = null;
  let gauges: InstancedMesh | null = null;
  const G_BASE = -0.9, G_MAX = 1.9, G_X = [3.85, 4.2, 4.55];
  if (micro) {
    chip(kit, 1.3, 4.6, -5.3, -0.4, 0, new Array(6).fill(0).map(() => new Color('#c9cdd6')), 'hbm');
    const z = -0.35;
    const load = [arcCurve(new Vector3(-5.3, 1.95, z), new Vector3(chipX, chipY + chipH / 2 + 0.05, z), 2.4), arcCurve(new Vector3(-5.0, 1.95, z - 0.25), new Vector3(chipX - 0.3, chipY + chipH / 2 + 0.05, z - 0.25), 2.0)];
    // Extra points either side of each corner keep the spline from bowing below the micro floor.
    const store = bentCurve([
      new Vector3(chipX, chipY - chipH / 2 - 0.05, z), new Vector3(chipX, -3.8, z), new Vector3(chipX - 0.5, -4.3, z),
      new Vector3(-4.8, -4.3, z), new Vector3(-5.3, -3.8, z), new Vector3(-5.3, -2.75, z),
    ]);
    pipes(kit, [...load, store], 0.06, CLAY.boneLight, 'hbm-sram-pipes');
    const kvR = fp8 ? 0.065 : 0.13;
    const perLoad = fp8 ? 6 : 3;
    const ride = riders(kit, [...load, store], [perLoad, perLoad, 3], [new Color(CREAM), new Color(CREAM), new Color(theme.accent.coral)], [kvR, kvR, 0.13], 'hbm-sram-balls');
    const total = (n * (n + 1)) / 2;
    traffic = (cur, bwd) => {
      const tileClock = cur.cycle * total + cur.idx + stepEase(cur.u, 0.5);
      // Forward: the output tile only leaves once its query row has seen every key block.
      // Backward (progress runs down): dK, dV leave once their column's last tile (row = col) is done.
      // Both clocks are negated in backward so loads still flow HBM → SRAM and stores SRAM → HBM.
      const storeClock = bwd
        ? -(cur.cycle * n + cur.col + (cur.row === cur.col ? stepEase(cur.u, 0.5) : 1))
        : cur.cycle * n + cur.row + (cur.col === cur.row ? stepEase(cur.u, 0.5) : 0);
      const loadClock = (bwd ? -tileClock : tileClock) * (fp8 ? 2 : 1);
      ride((c) => (c < 2 ? loadClock : storeClock));
    };
    gauges = instanced(kit, roundBoxGeo(kit, 1, 1, 1, 0.2), instanceClay(kit, { roughness: 0.65 }), 3, 'softmax-gauges');
    [theme.accent.gold, theme.accent.teal, theme.accent.cyan].forEach((c, i) => setColor(gauges!, i, dim(c)));
    commit(gauges, true);
    kit.root.add(gauges);
    const track = instanced(kit, roundBoxGeo(kit, 1, 1, 1, 0.2), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), 3, 'softmax-gauge-tracks');
    G_X.forEach((x, i) => setTRS(track, i, x, G_BASE + G_MAX / 2, cz - 0.08, 0, 0, 0, 0.26, G_MAX, 0.14));
    commit(track);
    kit.root.add(track);
  }

  const total = b.cells.length;
  const lift = fp8 ? 0.5 : 1;
  const depth = new Float32Array(total).fill(0.1);
  // Walk position of every tile in the forward (row-major) and backward (column-major) orders.
  const rowIdx = new Int32Array(total), colIdx = new Int32Array(total);
  for (let k = 0; k < total; k++) {
    const [r, c] = b.cells[k];
    rowIdx[k] = (r * (r + 1)) / 2 + c;
    colIdx[k] = c * n - (c * (c - 1)) / 2 + (r - c);
  }
  const sPrev: SoftmaxState = { m: 0, l: 0, o: 0 }, sNow: SoftmaxState = { m: 0, l: 0, o: 0 }, sEnd: SoftmaxState = { m: 0, l: 0, o: 0 };
  const gaugeBase = [theme.accent.gold, theme.accent.teal, theme.accent.cyan].map((c) => dim(c));
  const flashTint = new Color(CREAM), rescaleTint = new Color(theme.accent.coral);
  const ice = new Color(theme.accent.ice), hot = cyan, seen = new Color(theme.accent.ice).lerp(hot, 0.3), paint = new Color(), tmp = new Color();
  const cur: Cursor = { row: 0, col: 0, u: 0, idx: 0, cycle: 0 };
  const nxt: Cursor = { row: 0, col: 0, u: 0, idx: 0, cycle: 0 };
  const pv = new Vector3();
  // Reduced motion holds one tile per phase: forward, a tile mid-board that raises its row's max,
  // caught after the rescale while its contribution is half added; backward, mid-way down a column.
  const boardTotal = (n * (n + 1)) / 2;
  const rmRow = Math.max(1, Math.floor(n * 0.6));
  let rmCol = 1;
  while (rmCol < rmRow && !onlineSoftmax(rmRow, rmCol, sNow)) rmCol++;
  if (rmCol > rmRow) rmCol = rmRow;
  const RM_FWD = ((rmRow * (rmRow + 1)) / 2 + rmCol + 0.87) / boardTotal;
  const RM_BWD = 0.45 + 0.5 / boardTotal;
  const update = (a: Anim) => {
    const bwd = a.phase === 'backward';
    const prog = reducedMotion() ? (bwd ? RM_BWD : RM_FWD) : a.flow * 0.25 * rate;
    if (bwd) cursorAtCol(n, prog, cur);
    else cursorAt(n, prog, cur);
    const { row, col } = cur;
    // FA4 keeps two query tiles in flight (ping-pong softmax warpgroups) in the forward pass.
    const row2 = !bwd && gen === 'fa4' && row + 1 < n ? row + 1 : -1;
    phasePaint(paint, a);
    const ease = a.dt > 0 ? Math.min(1, a.dt * 10) : 1;
    for (let k = 0; k < total; k++) {
      const [r, c] = b.cells[k];
      const active = c === col && (r === row || r === row2);
      // Already walked this pass: earlier in row-major order forward, later in column-major order
      // backward (the backward progress runs down).
      const visited = bwd ? colIdx[k] > cur.idx : rowIdx[k] < cur.idx || (r === row2 && c < col);
      // Only the resident tile stands; visited tiles return flat (their scores were never stored).
      const target = 0.1 + (active ? 0.45 * lift : 0);
      depth[k] += (target - depth[k]) * ease;
      b.place(k, depth[k]);
      if (active) setColor(b.tiles, k, tmp.copy(hot).lerp(paint, 0.25 * a.activity));
      else setColor(b.tiles, k, (bwd ? c === col : r === row) ? tmp.copy(visited ? seen : ice).lerp(hot, 0.2) : visited ? seen : ice);
    }
    commit(b.tiles, true);
    if (prefetch) {
      if (bwd) cursorAtCol(n, prog - 1 / ((n * (n + 1)) / 2), nxt);
      else cursorAt(n, prog + 1 / ((n * (n + 1)) / 2), nxt);
      b.centre(nxt.row, nxt.col, pv);
      const d = 0.32 * lift;
      prefetch.position.set(pv.x, pv.y, pv.z + d / 2 + 0.02);
      prefetch.scale.set(b.t * 0.9, b.t * 0.9, d);
    }
    // The bank holding the current tile sits proud; FA3/FA4 alternate between the two bank pairs.
    const hotBank = gen === 'fa2' ? col % 4 : (cur.idx % 2) * 2 + (col % 2);
    for (let i = 0; i < 4; i++) sram.place(i, i === hotBank ? 0.12 : 0);
    commit(sram.cubes);
    if (traffic) traffic(cur, bwd);
    if (gauges) {
      // ℓ and O are shown against the row's final values; m on a fixed 0..3 score scale.
      onlineSoftmax(row, row, sEnd);
      let m = sEnd.m, l = sEnd.l, o = sEnd.o, flash = 0;
      if (!bwd) {
        // Forward: the tile's first half rescales the running state to the new max, the second adds it.
        const rescaled = onlineSoftmax(row, col, sNow);
        if (col > 0) onlineSoftmax(row, col - 1, sPrev);
        else {
          sPrev.m = sNow.m;
          sPrev.l = 0;
          sPrev.o = 0;
        }
        const e = stepEase(cur.u, 0.5);
        const k1 = Math.min(1, e * 2), k2 = Math.max(0, e * 2 - 1);
        const alpha = Math.exp(sPrev.m - sNow.m);
        m = sPrev.m + (sNow.m - sPrev.m) * k1;
        const sc = 1 + (alpha - 1) * k1;
        l = sPrev.l * sc + (sNow.l - sPrev.l * alpha) * k2;
        o = sPrev.o * sc + (sNow.o - sPrev.o * alpha) * k2;
        flash = rescaled ? Math.sin(Math.PI * k1) * a.activity : 0;
      }
      setGauge(gauges, 0, G_MAX * (0.1 + 0.9 * Math.min(1, m / 3)), tmp.copy(gaugeBase[0]).lerp(flashTint, 0.6 * flash));
      setGauge(gauges, 1, G_MAX * (0.06 + 0.94 * Math.min(1.2, l / sEnd.l)), tmp.copy(gaugeBase[1]).lerp(rescaleTint, 0.6 * flash));
      setGauge(gauges, 2, G_MAX * (0.06 + 0.94 * Math.min(1.2, o / sEnd.o)), tmp.copy(gaugeBase[2]).lerp(rescaleTint, 0.6 * flash));
      commit(gauges, true);
    }
  };
  function setGauge(g: InstancedMesh, i: number, h: number, c: Color) {
    setTRS(g, i, G_X[i], G_BASE + h / 2, cz, 0, 0, 0, 0.2, h, 0.2);
    setColor(g, i, c);
  }
  update(kit.anim);
  return finishKit(kit, {
    radius: micro ? 6 : 4.9,
    halo: micro ? false : { radius: 3.5, y: -2.62, color: theme.accent.ice },
    update,
  });
}

/**
 * Eager attention: every tile of the L×L matrix is raised (the masked upper triangle too, as low
 * grey tiles: they are stored even though softmax zeroes them), and clay pipes run between the
 * board and a navy HBM block; pipes thicken and warm toward coral as seqLen grows (≥ 16K is
 * fully coral). The row being softmaxed lifts and turns gold as the phase flow walks the board.
 * Micro: S = QKᵀ (amber) and P = softmax(S) (coral) boards over an HBM bar, with the three-pass
 * round trip per query row: S row down to HBM, back up for the softmax into P, P down to HBM,
 * and P read back up for P·V. Both boards stay fully raised through loss and backward: P is kept
 * in HBM for the backward pass. Backward, row by row: the saved P row rides back up out of HBM
 * (coral) and the gradient dS = P ∘ (dP − rowsum(dO ∘ O)) is written down as a second L×L matrix
 * (phase-coloured, its row lit on the amber board), from which dQ = dS·K and dK = dSᵀ·Q.
 */
export function buildEager(_params: Params, theme: Theme, ctx: VisualBuildContext, micro = false): VisualHandle {
  const kit = createKit(theme, ctx, micro ? 'eager-micro' : 'eager-attention');
  const seqLen = ctx.config.training.seqLen || 4096;
  const n = boardSide(seqLen, 128, micro, kit.low);
  const S = micro ? 6.4 : 4.4;
  const heat = clamp01((Math.log2(Math.max(2, seqLen)) - 10) / 4);
  const pipeColor = new Color(CLAY.boneLight).lerp(new Color(theme.accent.coral), 0.6 * heat);
  const girth = 0.75 + 0.6 * heat;
  const boards: { b: TileBoard; color: Color; y: number }[] = [];
  const add = (x: number, y: number, z: number, color: string, name: string) => boards.push({ b: tileBoard(kit, n, S, x, y, z, true, name, !micro), color: new Color(color), y });
  const amber = new Color(theme.accent.amber), coral = new Color(theme.accent.coral);
  let traffic: (a: Anim, flow: number, rowY: (bi: number) => number, legOut: { leg: number }, bwd: boolean) => void;
  if (micro) {
    add(0, 0.6, 0, theme.accent.amber, 's');
    add(0.5, 1.1, -0.9, theme.accent.coral, 'p');
    const bar = mesh(kit, roundBoxGeo(kit, S, 0.5, 1.0, 0.14), clayMat(kit, CLAY.navy, { roughness: 0.7 }), 'hbm');
    bar.position.set(0, -4.3, 0);
    kit.root.add(bar);
    const lanes = kit.low ? 6 : 10;
    const zL = 0.95;
    const laneX = (i: number) => -S / 2 + 0.3 + ((S - 0.6) * i) / (lanes - 1);
    const curves: Curve<Vector3>[] = [];
    for (let i = 0; i < lanes; i++) curves.push(lineCurve(new Vector3(laneX(i), -4.05, zL), new Vector3(laneX(i), 0.6 - S / 2 - 0.25, zL)));
    pipes(kit, curves, 0.08 * girth, pipeColor, 'hbm-pipes');
    const balls = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), lanes, 'hbm-balls');
    kit.root.add(balls);
    const r = 0.14 * Math.min(1.2, girth);
    const paint = new Color();
    traffic = (a, flow, rowY, out, bwd) => {
      if (bwd) {
        // Two legs per row while the progress runs down: P read up (leg 0), then dS written down (leg 1).
        const sub = fract(flow * 0.2) * n * 2;
        const leg = 1 - (Math.floor(sub) % 2);
        const u = stepEase(1 - fract(sub), 0.35);
        out.leg = leg;
        const yTop = rowY(leg === 0 ? 1 : 0);
        const y = leg === 0 ? -4.05 + (yTop - -4.05) * u : yTop + (-4.05 - yTop) * u;
        phasePaint(paint, a);
        for (let i = 0; i < lanes; i++) {
          const mine = leg === 0 ? i % 2 === 1 : i % 2 === 0;
          setTRS(balls, i, laneX(i), y, zL + 0.05, 0, 0, 0, mine ? r : 0);
          setColor(balls, i, leg === 0 ? coral : paint);
        }
        commit(balls, true);
        return;
      }
      const sub = fract(flow * 0.2) * n * 4;
      const leg = Math.floor(sub) % 4;
      const u = stepEase(fract(sub), 0.35);
      out.leg = leg;
      // Legs 0–1 carry S (amber, even lanes), legs 2–3 carry P (coral, odd lanes); even legs go down.
      const yTop = rowY(leg === 1 || leg === 2 || leg === 3 ? 1 : 0);
      const down = leg % 2 === 0;
      const y = down ? yTop + (-4.05 - yTop) * u : -4.05 + (yTop - -4.05) * u;
      for (let i = 0; i < lanes; i++) {
        const mine = leg < 2 ? i % 2 === 0 : i % 2 === 1;
        setTRS(balls, i, laneX(i), y, zL + 0.05, 0, 0, 0, mine ? r : 0);
        setColor(balls, i, leg < 2 ? amber : coral);
      }
      commit(balls, true);
    };
  } else {
    const z = -3.85;
    add(0, 0, z, theme.accent.amber, 's');
    const hx = -S / 2 - 2.0;
    const tower = mesh(kit, roundBoxGeo(kit, 0.9, S * 0.8, 0.9, 0.14), clayMat(kit, CLAY.navy, { roughness: 0.7 }), 'hbm');
    tower.position.set(hx, 0, z);
    kit.root.add(tower);
    const lanes = 5;
    const curves: Curve<Vector3>[] = [];
    for (let i = 0; i < lanes; i++) {
      const y = (i / (lanes - 1) - 0.5) * S * 0.65;
      curves.push(lineCurve(new Vector3(hx + 0.45, y, z), new Vector3(-S / 2 - 0.25, y, z)));
    }
    pipes(kit, curves, 0.07 * girth, pipeColor, 'hbm-pipes');
    const dirs = curves.map((_, i) => (i % 2 === 0 ? 1 : -1));
    const ride = riders(kit, curves, curves.map(() => 2), dirs.map((d) => (d > 0 ? amber : coral)), curves.map(() => 0.12 * Math.min(1.2, girth)), 'hbm-balls');
    traffic = (_a, flow) => ride((c) => flow * 0.8 * 2 * dirs[c]);
  }
  const masked = new Color(CLAY.slate), gold = new Color(theme.accent.gold), tmp = new Color();
  const lift = boards.map(({ b }) => new Float32Array(b.cells.length));
  const legOut = { leg: 0 };
  let row = 0;
  const rowY = (bi: number) => {
    const bd = boards[Math.min(bi, boards.length - 1)];
    return bd.y + S / 2 - (row + 0.5) * bd.b.t;
  };
  // Reduced motion holds one row mid-board: forward on the S row coming back up for the softmax
  // (both boards live), backward on the dS row being written down.
  const rmRow = Math.floor(n * 0.6);
  const RM_FWD = ((rmRow * 4 + 1.5) / (4 * n)) / 0.2, RM_BWD = ((rmRow * 2 + 0.5) / (2 * n)) / 0.2;
  const update = (a: Anim) => {
    const bwd = micro && a.phase === 'backward';
    const flow = reducedMotion() ? (bwd ? RM_BWD : RM_FWD) : a.flow;
    row = Math.min(n - 1, Math.floor(fract(flow * 0.2) * n));
    traffic(a, flow, rowY, legOut, bwd);
    const ease = a.dt > 0 ? Math.min(1, a.dt * 8) : 1;
    boards.forEach(({ b, color }, bi) => {
      const L = lift[bi];
      // Micro: S is hot while its row is written/read (legs 0–1), P from the softmax on (legs 1–3).
      // Backward: the P row is live throughout (read back), the amber board's row holds dS (leg 1).
      const live = !micro || (bwd ? bi === 1 || legOut.leg === 1 : bi === 0 ? legOut.leg <= 1 : legOut.leg >= 1);
      for (let k = 0; k < b.cells.length; k++) {
        const [r, c] = b.cells[k];
        const causal = c <= r;
        const active = live && r === row && causal;
        L[k] += ((active ? 0.14 * Math.max(0.4, a.activity) : 0) - L[k]) * ease;
        b.place(k, (causal ? 0.42 : 0.08) + L[k]);
        setColor(b.tiles, k, causal ? tmp.copy(color).lerp(gold, L[k] / 0.14) : masked);
      }
      commit(b.tiles, true);
    });
  };
  update(kit.anim);
  return finishKit(kit, {
    radius: micro ? 6 : 5.6,
    halo: micro ? false : { radius: 3.5, y: -2.62, color: theme.accent.amber },
    update,
  });
}
