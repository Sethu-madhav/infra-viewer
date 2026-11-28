import { BoxGeometry, Color, type Curve, Mesh, TorusGeometry, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { CLAY } from '../theme';
import { createKit, finishKit, type Anim, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { arcCurve, FnCurve, lineCurve } from '../lib/geo';
import { tubeBundle } from '../lib/beams';
import { mesh } from '../lib/meshes';
import { num } from '../lib/params';
import { ballGeo, CREAM, clayPipe, fract, phasePaint, puckGeo, roundBoxGeo } from './clay-attn';

/** Vertical S-bend from a (top) to b (bottom): leaves and arrives vertically, like a hanging pipe. */
function sBend(a: Vector3, b: Vector3): FnCurve {
  const c1 = new Vector3(a.x, a.y + (b.y - a.y) * 0.45, a.z);
  const c2 = new Vector3(b.x, a.y + (b.y - a.y) * 0.55, b.z);
  const p0 = a.clone(), p3 = b.clone();
  return new FnCurve((t, out) => {
    const it = 1 - t;
    const w0 = it * it * it, w1 = 3 * it * it * t, w2 = 3 * it * t * t, w3 = t * t * t;
    return out.set(
      p0.x * w0 + c1.x * w1 + c2.x * w2 + p3.x * w3,
      p0.y * w0 + c1.y * w1 + c2.y * w2 + p3.y * w3,
      p0.z * w0 + c1.z * w1 + c2.z * w2 + p3.z * w3,
    );
  });
}

/**
 * Head → KV mapping close-up (MHA / GQA / MQA / SWA), facing the camera. Query heads are cream
 * balls on a bone rail (top); KV heads are drums in the variant's KV colour on a teal tray below;
 * each query hangs on a pipe down to its KV drum, with a small ball sliding along it with the phase
 * flow. Under the tray, a pegboard spells out the assignment (rows = Q heads, cols = KV heads: a
 * raised peg where head h reads group g). SWA adds a second pegboard on the right: the causal band
 * of the sliding window, with the current query row lifting and taking the phase colour.
 */
export function buildHeadMapping(theme: Theme, ctx: VisualBuildContext, kvHeads: number, accent: string, windowFrac = 0): VisualHandle {
  const kit = createKit(theme, ctx, 'head-mapping');
  const H = Math.max(1, Math.min(ctx.config.model.nHeads || 16, 32));
  const G = Math.max(1, Math.min(kvHeads, H));
  const groupOf = (h: number) => Math.min(G - 1, Math.floor((h * G) / H));
  const qx = (h: number) => -5.4 + (10.8 * (h + 0.5)) / H;
  const kx = (g: number) => -5.4 + (10.8 * (g + 0.5)) / G;
  const RAIL_Y = 2.6;
  const TRAY_Y = -1.95;

  // Rail and query balls.
  const rail = mesh(kit, roundBoxGeo(kit, 11.6, 0.3, 0.9, 0.12), clayMat(kit, CLAY.bone), 'q-rail');
  rail.position.y = RAIL_Y;
  const qR = Math.min(0.24, (0.42 * 10.8) / H);
  const q = instanced(kit, ballGeo(kit), clayMat(kit, CREAM, { roughness: 0.55 }), H, 'q-heads');
  const qY = RAIL_Y + 0.15 + qR * 0.9;
  kit.root.add(rail, q);

  // Tray and KV drums.
  const tray = mesh(kit, roundBoxGeo(kit, 11.6, 0.3, 1.6, 0.12), clayMat(kit, theme.accent.teal), 'kv-tray');
  tray.position.y = TRAY_Y - 0.15;
  const kvR = Math.min(0.6, (0.36 * 10.8) / G);
  const kvH = 1.15;
  const kv = instanced(kit, puckGeo(kit, kvR, kvH, Math.min(0.09, kvR * 0.3)), clayMat(kit, accent, { roughness: 0.7 }), G, 'kv-heads');
  for (let g = 0; g < G; g++) setTRS(kv, g, kx(g), TRAY_Y + kvH / 2, 0);
  commit(kv);
  kit.root.add(tray, kv);

  // Pipes: one per query head, hanging from under the rail to the top of its KV drum.
  const curves: Curve<Vector3>[] = [];
  for (let h = 0; h < H; h++) curves.push(sBend(new Vector3(qx(h), RAIL_Y - 0.15, 0), new Vector3(kx(groupOf(h)), TRAY_Y + kvH, 0)));
  const pipes = new Mesh(tubeBundle(kit, curves, { radius: Math.min(0.045, 1.2 / H), tubular: 32, radial: 6 }), clayMat(kit, theme.accent.ice, { roughness: 0.7 }));
  pipes.name = 'q-pipes';
  kit.root.add(pipes);
  const riders = instanced(kit, ballGeo(kit), clayMat(kit, '#ffffff', { roughness: 0.55 }), H, 'q-riders');
  const riderR = Math.min(0.1, (0.28 * 10.8) / H);
  kit.root.add(riders);

  // Assignment pegboard (rows = Q heads, cols = KV heads).
  const gridCx = windowFrac > 0 ? -2.3 : 0;
  const cell = Math.min(0.4, (windowFrac > 0 ? 5.6 : 10) / G, 4.6 / H);
  const gridTop = TRAY_Y - 0.5;
  // The micro view's shadow floor sits at local y ≈ −5 and hides anything below it.
  const pitchY = Math.min(cell * 0.55, 1.9 / H);
  const boardW = G * cell + 0.4, boardH = H * pitchY + 0.4;
  const board = mesh(kit, roundBoxGeo(kit, boardW, boardH, 0.2, 0.1), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), 'assign-board');
  board.position.set(gridCx, gridTop - boardH / 2, -0.1);
  kit.root.add(board);
  const pegGeo = H * G > 256 ? kit.bag.add(new BoxGeometry(1, 1, 1)) : roundBoxGeo(kit, 1, 1, 1, 0.2);
  const grid = instanced(kit, pegGeo, clayMat(kit, '#ffffff', { roughness: 0.75 }), H * G, 'assign-grid');
  const pegOn = new Color(accent), pegOff = new Color(CLAY.bone);
  for (let h = 0; h < H; h++)
    for (let g = 0; g < G; g++) {
      const on = groupOf(h) === g;
      const i = h * G + g;
      const d = on ? 0.28 : 0.06;
      setTRS(grid, i, gridCx + (g - (G - 1) / 2) * cell, gridTop - 0.2 - (h + 0.5) * pitchY, d / 2, 0, 0, 0, cell * 0.84, pitchY * 0.8, d);
      setColor(grid, i, on ? pegOn : pegOff);
    }
  commit(grid, true);
  kit.root.add(grid);

  // SWA: the sliding-window band of the causal attention matrix.
  const L = 14;
  const w = Math.max(1, Math.round(L * windowFrac));
  const cells: [number, number][] = [];
  let band: ReturnType<typeof instanced> | null = null;
  const c = 2.2 / L;
  const bandX0 = 2.2, bandY0 = gridTop - 0.25;
  if (windowFrac > 0) {
    for (let i = 0; i < L; i++) for (let j = 0; j <= i; j++) cells.push([i, j]);
    const bandBoard = mesh(kit, roundBoxGeo(kit, L * c + 0.4, L * c * 0.9 + 0.4, 0.2, 0.1), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), 'window-board');
    bandBoard.position.set(bandX0 + (L * c) / 2, bandY0 - (L * c * 0.9) / 2, -0.1);
    kit.root.add(bandBoard);
    band = instanced(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), clayMat(kit, '#ffffff', { roughness: 0.75 }), cells.length, 'window-band');
    kit.root.add(band);
  }
  const bandOn = new Color(theme.accent.teal), bandOff = new Color(CLAY.bone);
  const placeBand = (row: number, paint: Color | null) => {
    if (!band) return;
    cells.forEach(([i, j], k) => {
      const inWin = i - j < w;
      const active = i === row;
      const d = (inWin ? 0.22 : 0.05) + (active ? 0.14 : 0);
      setTRS(band!, k, bandX0 + (j + 0.5) * c, bandY0 - (i + 0.5) * c * 0.9, d / 2, 0, 0, 0, c * 0.84, c * 0.76, d);
      setColor(band!, k, active && inWin && paint ? paint : inWin ? bandOn : bandOff);
    });
    commit(band, true);
  };
  placeBand(-1, null);

  const cream = new Color(CREAM), paint = new Color(), tmp = new Color(), p = new Vector3();
  const update = (a: Anim) => {
    phasePaint(paint, a);
    for (let h = 0; h < H; h++) {
      setTRS(q, h, qx(h), qY + 0.03 * Math.sin(a.t * 2.2 + h * 0.7), 0, 0, 0, 0, qR);
      const t = fract(a.flow * 0.45 + h * 0.137);
      curves[h].getPoint(t, p);
      setTRS(riders, h, p.x, p.y, p.z + 0.02, 0, 0, 0, riderR);
      setColor(riders, h, tmp.copy(cream).lerp(paint, 0.6 * a.activity));
    }
    commit(q);
    commit(riders, true);
    placeBand(Math.floor(a.t * 2) % L, paint);
  };
  update(kit.anim);
  return finishKit(kit, { radius: 6, update });
}

/** Rounded clay block standing on the micro baseline (a matrix in the MLA pipeline). */
function block(kit: Kit, w: number, h: number, d: number, color: string, x: number, y: number, name?: string): Mesh {
  const m = mesh(kit, roundBoxGeo(kit, w, h, d, Math.min(0.14, w * 0.3, d * 0.3)), clayMat(kit, color, { roughness: 0.75 }), name);
  m.position.set(x, y, 0);
  kit.root.add(m);
  return m;
}

/**
 * MLA micro, left to right: x (tall skinny) → W_DKV (width ∝ √(rank/d)) → the latent c_KV (height ∝
 * √(rank/d)) standing on a gold cache tray (the only thing cached) → W_UK (coral) / W_UV (violet) →
 * per-head K and V columns on two rails. Clay pipes join the stages with gold balls riding the
 * phase flow; a pink pipe with a pink ring is the decoupled RoPE key path that skips the latent.
 */
export function buildMlaMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mla-micro');
  const rank = num(params, 'kvLoraRank', 512, 8, 8192);
  const d = Math.max(256, ctx.config.model.dModel || 4096);
  const ratio = Math.sqrt(rank / d);
  const latentH = Math.min(4.2, Math.max(0.5, 4.2 * ratio));
  const upH = Math.min(latentH, 2.6);
  const wDkv = Math.max(0.3, 1.6 * ratio);
  block(kit, 0.4, 4.2, 0.4, theme.accent.cyan, -5.4, 0, 'x');
  block(kit, wDkv, 4.2, 1.0, theme.accent.cyan, -3.7, 0, 'w-dkv');
  const cache = mesh(kit, roundBoxGeo(kit, 1.0, 0.24, 1.0, 0.08), clayMat(kit, theme.accent.gold, { roughness: 0.7 }), 'kv-cache');
  cache.position.set(-1.7, -latentH / 2 - 0.12, 0);
  kit.root.add(cache);
  block(kit, 0.5, latentH, 0.5, theme.accent.ultraviolet, -1.7, 0, 'latent');
  const token = new Mesh(ballGeo(kit), clayMat(kit, CREAM, { roughness: 0.55 }));
  token.name = 'cached-token';
  token.scale.setScalar(0.18);
  kit.root.add(token);
  block(kit, 1.5, upH, 0.8, theme.accent.magenta, 0.6, 1.6, 'w-uk');
  block(kit, 1.5, upH, 0.8, theme.accent.violet, 0.6, -1.6, 'w-uv');
  const H = Math.max(1, Math.min(ctx.config.model.nHeads || 16, 16));
  // Rails under the per-head columns.
  for (const y of [1.6, -1.6]) block(kit, 3.3, 0.18, 0.7, CLAY.bone, 4.1, y - 0.64);
  const colR = Math.min(0.1, 1.2 / H);
  const heads = instanced(kit, puckGeo(kit, colR, 1.1, colR * 0.4), clayMat(kit, '#ffffff', { roughness: 0.7 }), H * 2, 'kv-heads');
  for (let h = 0; h < H; h++) {
    const x = 2.6 + (3 * (h + 0.5)) / H;
    setTRS(heads, h, x, 1.6, 0);
    setColor(heads, h, theme.accent.magenta);
    setTRS(heads, H + h, x, -1.6, 0);
    setColor(heads, H + h, theme.accent.violet);
  }
  commit(heads, true);
  kit.root.add(heads);

  const P = (x: number, y: number, z = 0) => new Vector3(x, y, z);
  const flowCurves: Curve<Vector3>[] = [
    lineCurve(P(-5.2, 0), P(-3.7 - wDkv / 2, 0)),
    lineCurve(P(-3.7 + wDkv / 2, 0), P(-1.95, 0)),
    arcCurve(P(-1.45, 0.2), P(-0.15, 1.6), 0.5),
    arcCurve(P(-1.45, -0.2), P(-0.15, -1.6), -0.5),
    lineCurve(P(1.35, 1.6), P(2.5, 1.6)),
    lineCurve(P(1.35, -1.6), P(2.5, -1.6)),
  ];
  const pipeMesh = new Mesh(tubeBundle(kit, flowCurves, { radius: 0.06, tubular: 24, radial: 8 }), clayMat(kit, theme.accent.ice, { roughness: 0.7 }));
  pipeMesh.name = 'flow-pipes';
  kit.root.add(pipeMesh);
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, theme.accent.gold, { roughness: 0.55 }), flowCurves.length, 'flow-balls');
  kit.root.add(balls);
  // Decoupled RoPE key path (pink pipe around the bypass, pink ring where it meets the keys).
  const ropePath = arcCurve(P(-5.2, -2.2, 0.3), P(4.2, 3.1, 0.3), 2.2, new Vector3(0, -1, 0.4));
  kit.root.add(clayPipe(kit, ropePath, 0.05, theme.accent.rose, 64));
  const ropeBall = new Mesh(ballGeo(kit), clayMat(kit, theme.accent.rose, { roughness: 0.55 }));
  ropeBall.scale.setScalar(0.13);
  kit.root.add(ropeBall);
  const ringGeo = kit.bag.add(new TorusGeometry(0.35, 0.1, kit.seg(12, 6), kit.seg(40, 20)));
  const ropeRing = new Mesh(ringGeo, clayMat(kit, theme.accent.rose, { roughness: 0.65 }));
  ropeRing.name = 'rope-ring';
  ropeRing.position.set(-0.4, -3.6, 0.5);
  kit.root.add(ropeRing);

  const p = new Vector3();
  const update = (a: Anim) => {
    flowCurves.forEach((cv, i) => {
      cv.getPoint(fract(a.flow * 0.5 + i * 0.21), p);
      setTRS(balls, i, p.x, p.y, p.z, 0, 0, 0, 0.11);
    });
    commit(balls);
    ropePath.getPoint(fract(a.flow * 0.25), p);
    ropeBall.position.copy(p);
    token.position.set(-1.7, latentH / 2 + 0.16 + 0.04 * Math.sin(a.t * 2), 0);
    ropeRing.rotation.y = a.t * 0.6;
  };
  update(kit.anim);
  return finishKit(kit, { radius: 6, update });
}

/**
 * KV drum colour per attention kind in the micro mapping. KV is the attention cyan on every variant,
 * as in the layer view, so the drum count and the grouping, not the hue, tell the variants apart.
 */
export const kvAccent = (theme: Theme, _kind: 'mha' | 'gqa' | 'mqa' | 'swa'): string => theme.accent.cyan;
