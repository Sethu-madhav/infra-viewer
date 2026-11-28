import { Color, type Curve, type InstancedMesh, Matrix4, Mesh, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { CLAY } from '../theme';
import { createKit, finishKit, type Anim, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { arcCurve, lineCurve } from '../lib/geo';
import { tubeBundle } from '../lib/beams';
import { mesh } from '../lib/meshes';
import { ballGeo, bentCurve, CREAM, fract, phasePaint, roundBoxGeo } from './clay-attn';

/**
 * Attention kernels as a pegboard: the causal L×L score matrix is a bone board with one clay tile
 * per (query block, key block). How much of the board is raised says what is materialised: Flash
 * keeps tiles nearly flat and lifts only the tile resident in SRAM, eager raises every tile (the
 * masked upper triangle too) and feeds them through thick HBM pipes.
 */

/** Causal tile walk: progress → (row, col) with col ≤ row, row-major. */
function cursorAt(n: number, progress: number): { row: number; col: number } {
  const total = (n * (n + 1)) / 2;
  let idx = Math.min(total - 1, Math.floor(fract(progress) * total));
  let row = 0;
  while (idx > row) {
    idx -= row + 1;
    row++;
  }
  return { row, col: idx };
}

interface TileBoard {
  tiles: InstancedMesh;
  /** (row, col) of each tile instance. */
  cells: [number, number][];
  /** Writes tile k at protrusion `depth` (local +z off the board face). */
  place(k: number, depth: number): void;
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
    const f = mesh(kit, roundBoxGeo(kit, S * 0.7, 0.2, 0.8, 0.08), clayMat(kit, CLAY.bone, { roughness: 0.85 }), `${name}-foot`);
    f.position.set(cx, cy - (S + 0.5) / 2 - 0.1, cz);
    kit.root.add(f);
  }
  const cells: [number, number][] = [];
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) if (full || c <= r) cells.push([r, c]);
  const t = S / n;
  const tiles = instanced(kit, roundBoxGeo(kit, 1, 1, 1, 0.18), clayMat(kit, '#ffffff', { roughness: 0.75 }), cells.length, `${name}-tiles`);
  kit.root.add(tiles);
  const place = (k: number, depth: number) => {
    const [r, c] = cells[k];
    setTRS(tiles, k, cx - S / 2 + (c + 0.5) * t, cy + S / 2 - (r + 0.5) * t, cz + 0.125 + depth / 2, 0, 0, 0, t * 0.82, t * 0.82, depth);
  };
  return { tiles, cells, place };
}

/** Navy chip with a row of small coloured cubes on its face (SRAM banks / HBM stacks). */
function chip(kit: Kit, w: number, h: number, x: number, y: number, z: number, cubes: number, cubeColor: string, name: string): InstancedMesh {
  const body = mesh(kit, roundBoxGeo(kit, w, h, 0.4, 0.1), clayMat(kit, CLAY.navy, { roughness: 0.7 }), name);
  body.position.set(x, y, z);
  kit.root.add(body);
  const vertical = h >= w;
  const cs = Math.min(vertical ? w * 0.55 : h * 0.55, ((vertical ? h : w) * 0.7) / cubes);
  const im = instanced(kit, roundBoxGeo(kit, 1, 1, 1, 0.2), clayMat(kit, cubeColor, { roughness: 0.7 }), cubes, `${name}-cubes`);
  for (let i = 0; i < cubes; i++) {
    const o = ((i + 0.5) / cubes - 0.5) * (vertical ? h : w) * 0.8;
    setTRS(im, i, x + (vertical ? 0 : o), y + (vertical ? -o : 0), z + 0.2 + 0.1, 0, 0, 0, cs, cs, 0.2);
  }
  commit(im);
  kit.root.add(im);
  return im;
}

/** Clay pipes with balls riding along them; `dirs[i]` = +1 rides start → end, −1 the other way. */
function pipeTraffic(kit: Kit, curves: Curve<Vector3>[], radius: number, ballR: number, perPipe: number, colors: string[], name: string) {
  const pipes = new Mesh(tubeBundle(kit, curves, { radius, tubular: 48, radial: 8 }), clayMat(kit, CLAY.boneLight, { roughness: 0.75 }));
  pipes.name = `${name}-pipes`;
  kit.root.add(pipes);
  const n = curves.length * perPipe;
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, '#ffffff', { roughness: 0.55 }), n, `${name}-balls`);
  for (let i = 0; i < n; i++) setColor(balls, i, colors[Math.floor(i / perPipe) % colors.length]);
  commit(balls, true);
  kit.root.add(balls);
  const p = new Vector3();
  return (clock: number, dirs: number[]) => {
    for (let c = 0; c < curves.length; c++)
      for (let k = 0; k < perPipe; k++) {
        const t = fract(clock * (dirs[c] ?? 1) + k / perPipe + c * 0.137);
        curves[c].getPoint(t, p);
        setTRS(balls, c * perPipe + k, p.x, p.y, p.z, 0, 0, 0, ballR);
      }
    commit(balls);
  };
}

/**
 * FlashAttention (placed at the attention anchor; the board stands behind the attention diorama):
 * a causal tile board where the tile resident in SRAM pops out in cyan and walks the board block
 * by block (forward →, backward ←). Visited tiles stay a little raised and tinted; the rest are
 * nearly flat because they are never written to HBM. A navy SRAM chip stands beside the board.
 * Micro: a bigger board between a navy HBM tower (left) and the SRAM chip (right), with K/V tiles
 * riding the load pipes over the top and the output tile riding the store pipe underneath.
 */
export function buildFlash(_params: Params, theme: Theme, ctx: VisualBuildContext, micro = false): VisualHandle {
  const kit = createKit(theme, ctx, micro ? 'flash-micro' : 'flash-attention');
  const n = micro ? (kit.low ? 8 : 12) : kit.low ? 6 : 8;
  const S = micro ? 6.4 : 4.4;
  const cx = 0, cy = micro ? -0.5 : 0, cz = micro ? 0 : -3.85;
  const b = tileBoard(kit, n, S, cx, cy, cz, false, 'flash', !micro);
  let traffic: ReturnType<typeof pipeTraffic> | null = null;
  let banks: InstancedMesh;
  if (micro) {
    chip(kit, 1.3, 4.6, -5.3, -0.4, 0, 6, '#c9cdd6', 'hbm');
    banks = chip(kit, 1.6, 1.6, 5.1, 2.1, 0, 4, theme.accent.cyan, 'sram');
    const z = -0.35;
    const load = [arcCurve(new Vector3(-5.3, 1.95, z), new Vector3(5.1, 2.95, z), 2.4), arcCurve(new Vector3(-5.0, 1.95, z - 0.25), new Vector3(4.8, 2.95, z - 0.25), 2.0)];
    // Extra points either side of each corner keep the spline from bowing below the micro floor.
    const store = bentCurve([
      new Vector3(5.1, 1.25, z), new Vector3(5.1, -3.8, z), new Vector3(4.6, -4.3, z),
      new Vector3(-4.8, -4.3, z), new Vector3(-5.3, -3.8, z), new Vector3(-5.3, -2.75, z),
    ]);
    traffic = pipeTraffic(kit, [...load, store], 0.06, 0.13, 3, [CREAM, CREAM, theme.accent.coral], 'hbm-sram');
  } else {
    banks = chip(kit, 0.75, 1.9, S / 2 + 0.75, S / 2 - 1.0, cz, 4, theme.accent.cyan, 'sram');
  }
  const total = b.cells.length;
  const depth = new Float32Array(total).fill(0.1);
  const m4 = new Matrix4();
  const ice = new Color(theme.accent.ice), hot = new Color(theme.accent.cyan), seen = new Color(theme.accent.ice).lerp(hot, 0.45), paint = new Color(), tmp = new Color();
  const update = (a: Anim) => {
    const { row, col } = cursorAt(n, a.flow * 0.25);
    phasePaint(paint, a);
    const ease = Math.min(1, a.dt * 10);
    for (let k = 0; k < total; k++) {
      const [r, c] = b.cells[k];
      const active = r === row && c === col;
      const visited = r < row || (r === row && c < col);
      const target = active ? 0.55 : visited ? 0.2 : 0.1;
      depth[k] += (target - depth[k]) * (a.dt > 0 ? ease : 1);
      b.place(k, depth[k]);
      if (active) setColor(b.tiles, k, tmp.copy(hot).lerp(paint, 0.25 * a.activity));
      else setColor(b.tiles, k, r === row ? tmp.copy(visited ? seen : ice).lerp(hot, 0.2) : visited ? seen : ice);
    }
    commit(b.tiles, true);
    // The SRAM bank holding the current tile sits proud of the chip.
    for (let i = 0; i < 4; i++) {
      banks.getMatrixAt(i, m4);
      m4.elements[14] = (micro ? 0 : cz) + 0.3 + (i === col % 4 ? 0.12 : 0);
      banks.setMatrixAt(i, m4);
    }
    commit(banks);
    traffic?.(a.flow * 0.6, [1, 1, 1]);
  };
  update(kit.anim);
  return finishKit(kit, {
    radius: micro ? 6 : 4.9,
    halo: micro ? false : { radius: 3.5, y: -2.62, color: theme.accent.ice },
    update,
  });
}

/**
 * Eager attention: every tile of the L×L matrix is raised (the masked upper triangle too, as low
 * grey tiles: they are stored even though softmax zeroes them), and thick clay pipes run between
 * the board and a navy HBM block, amber balls reading and coral balls writing. The row being
 * softmaxed lifts and turns gold. Micro: both S = QKᵀ (amber) and P = softmax(S) (coral) boards,
 * HBM bar underneath.
 */
export function buildEager(_params: Params, theme: Theme, ctx: VisualBuildContext, micro = false): VisualHandle {
  const kit = createKit(theme, ctx, micro ? 'eager-micro' : 'eager-attention');
  const n = micro ? (kit.low ? 8 : 12) : kit.low ? 6 : 8;
  const S = micro ? 6.4 : 4.4;
  const boards: { b: TileBoard; color: Color }[] = [];
  const add = (x: number, y: number, z: number, color: string, name: string) => boards.push({ b: tileBoard(kit, n, S, x, y, z, true, name, !micro), color: new Color(color) });
  const curves: Curve<Vector3>[] = [];
  const dirs: number[] = [];
  const lanes = micro ? 10 : 5;
  if (micro) {
    add(0, 0.6, 0, theme.accent.amber, 's');
    add(0.5, 1.1, -0.9, theme.accent.coral, 'p');
    const bar = mesh(kit, roundBoxGeo(kit, S, 0.5, 1.0, 0.14), clayMat(kit, CLAY.navy, { roughness: 0.7 }), 'hbm');
    bar.position.set(0, -4.3, 0);
    kit.root.add(bar);
    for (let i = 0; i < lanes; i++) {
      const x = -S / 2 + 0.3 + ((S - 0.6) * i) / (lanes - 1);
      curves.push(lineCurve(new Vector3(x, -4.05, 0.3), new Vector3(x, 0.6 - S / 2 - 0.25, 0.3)));
      dirs.push(i % 2 === 0 ? 1 : -1);
    }
  } else {
    const z = -3.85;
    add(0, 0, z, theme.accent.amber, 's');
    const hx = -S / 2 - 2.0;
    const tower = mesh(kit, roundBoxGeo(kit, 0.9, S * 0.8, 0.9, 0.14), clayMat(kit, CLAY.navy, { roughness: 0.7 }), 'hbm');
    tower.position.set(hx, 0, z);
    kit.root.add(tower);
    for (let i = 0; i < lanes; i++) {
      const y = (i / (lanes - 1) - 0.5) * S * 0.65;
      curves.push(lineCurve(new Vector3(hx + 0.45, y, z), new Vector3(-S / 2 - 0.25, y, z)));
      dirs.push(i % 2 === 0 ? 1 : -1);
    }
  }
  const colors = dirs.map((d) => (d > 0 ? theme.accent.amber : theme.accent.coral));
  const traffic = pipeTraffic(kit, curves, micro ? 0.08 : 0.07, micro ? 0.14 : 0.12, 2, colors, 'hbm');
  const masked = new Color(CLAY.slate), gold = new Color(theme.accent.gold), tmp = new Color();
  const lift = boards.map(({ b }) => new Float32Array(b.cells.length));
  const update = (a: Anim) => {
    const row = Math.floor(fract(a.t * 0.25) * n);
    const ease = a.dt > 0 ? Math.min(1, a.dt * 8) : 1;
    boards.forEach(({ b, color }, bi) => {
      const L = lift[bi];
      for (let k = 0; k < b.cells.length; k++) {
        const [r, c] = b.cells[k];
        const causal = c <= r;
        const active = r === row && causal;
        L[k] += ((active ? 0.14 * Math.max(0.4, a.activity) : 0) - L[k]) * ease;
        b.place(k, (causal ? 0.42 : 0.08) + L[k]);
        setColor(b.tiles, k, causal ? tmp.copy(color).lerp(gold, L[k] / 0.14) : masked);
      }
      commit(b.tiles, true);
    });
    traffic(a.t * 0.8, dirs);
  };
  update(kit.anim);
  return finishKit(kit, {
    radius: micro ? 6 : 5.6,
    halo: micro ? false : { radius: 3.5, y: -2.62, color: theme.accent.amber },
    update,
  });
}
