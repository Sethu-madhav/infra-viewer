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
import { ballGeo, CREAM, clayPipe, fract, phasePaint, puckGeo, roundBoxGeo, instanceClay, wrap01 } from '../lib/clay';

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

/** K puck colour (attention cyan pulled toward cobalt), as in the layer drums. */
const kTone = (theme: Theme) => new Color(theme.accent.cyan).lerp(new Color(theme.accent.cobalt), 0.42);

/**
 * Head → KV mapping close-up (MHA / GQA / MQA / SWA), facing the camera. Query heads are cream
 * balls on a bone rail; above them a violet W_O rail collects every head's output. KV heads are
 * two-tone drums (cyan V under cyan-cobalt K) on a teal tray below; each query hangs on a pipe down
 * to its KV drum, with a small ball sliding along it with the phase flow. Under the tray a pegboard
 * spells out the assignment (rows = Q heads, cols = KV heads: a raised peg where head h reads group
 * g); a group sweep driven by the phase flow lifts one KV group's column at a time, along with its
 * drum and the riders of the heads that share it. SWA adds a second pegboard on the right: the
 * causal band of the sliding window, its query row sweeping with the flow, backed by two stepped
 * plates for the 2W and 3W receptive field of the next layers.
 */
export function buildHeadMapping(theme: Theme, ctx: VisualBuildContext, kvHeads: number, accent: string, windowFrac = 0): VisualHandle {
  const kit = createKit(theme, ctx, 'head-mapping');
  const H = Math.max(1, Math.min(ctx.config.model.nHeads || 16, 32));
  const G = Math.max(1, Math.min(Number.isFinite(kvHeads) ? Math.round(kvHeads) : 1, H));
  const groupOf = (h: number) => Math.min(G - 1, Math.floor((h * G) / H));
  const qx = (h: number) => -5.4 + (10.8 * (h + 0.5)) / H;
  const kx = (g: number) => -5.4 + (10.8 * (g + 0.5)) / G;
  const RAIL_Y = 2.6;
  const TRAY_Y = -1.95;
  const WO_Y = 3.55;

  // Rail and query balls.
  const rail = mesh(kit, roundBoxGeo(kit, 11.6, 0.3, 0.9, 0.12), clayMat(kit, CLAY.bone), 'q-rail');
  rail.position.y = RAIL_Y;
  const qR = Math.min(0.24, (0.42 * 10.8) / H);
  const q = instanced(kit, ballGeo(kit), clayMat(kit, CREAM, { roughness: 0.55 }), H, 'q-heads');
  const qY = RAIL_Y + 0.15 + qR * 0.9;
  kit.root.add(rail, q);

  // W_O: the output projection rail every head's output is gathered into.
  const wo = mesh(kit, roundBoxGeo(kit, 11.6, 0.26, 0.6, 0.1), clayMat(kit, new Color(theme.accent.violet).lerp(new Color(CLAY.boneLight), 0.35), { roughness: 0.75 }), 'w-o');
  wo.position.y = WO_Y;
  kit.root.add(wo);
  const stubs: Curve<Vector3>[] = [];
  for (let h = 0; h < H; h++) stubs.push(lineCurve(new Vector3(qx(h), qY + qR * 0.6, 0), new Vector3(qx(h), WO_Y - 0.13, 0)));
  const stubMesh = new Mesh(tubeBundle(kit, stubs, { radius: Math.min(0.03, 0.8 / H), tubular: 2, radial: 6 }), clayMat(kit, CLAY.boneLight, { roughness: 0.75 }));
  stubMesh.name = 'w-o-stubs';
  kit.root.add(stubMesh);
  const woRider = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), 1, 'w-o-rider');
  kit.root.add(woRider);

  // Tray and two-tone KV drums.
  const tray = mesh(kit, roundBoxGeo(kit, 11.6, 0.3, 1.6, 0.12), clayMat(kit, theme.accent.teal), 'kv-tray');
  tray.position.y = TRAY_Y - 0.15;
  const kvR = Math.min(0.6, (0.36 * 10.8) / G);
  const kvH = 1.15;
  const half = kvH / 2;
  const kvV = instanced(kit, puckGeo(kit, kvR, half, Math.min(0.07, kvR * 0.3)), clayMat(kit, accent, { roughness: 0.7 }), G, 'kv-heads');
  const kvK = instanced(kit, puckGeo(kit, kvR, half, Math.min(0.07, kvR * 0.3)), clayMat(kit, kTone(theme), { roughness: 0.7 }), G, 'kv-heads-k');
  kit.root.add(tray, kvV, kvK);
  const placeDrums = (active: number) => {
    for (let g = 0; g < G; g++) {
      const lift = g === active && G > 1 ? 0.12 : 0;
      setTRS(kvV, g, kx(g), TRAY_Y + half / 2 + lift, 0);
      setTRS(kvK, g, kx(g), TRAY_Y + half * 1.5 + lift, 0);
    }
    commit(kvV);
    commit(kvK);
  };

  // Pipes: one per query head, hanging from under the rail to the top of its KV drum.
  const curves: Curve<Vector3>[] = [];
  for (let h = 0; h < H; h++) curves.push(sBend(new Vector3(qx(h), RAIL_Y - 0.15, 0), new Vector3(kx(groupOf(h)), TRAY_Y + kvH, 0)));
  const pipes = new Mesh(tubeBundle(kit, curves, { radius: Math.min(0.045, 1.2 / H), tubular: 32, radial: 6 }), clayMat(kit, theme.accent.ice, { roughness: 0.7 }));
  pipes.name = 'q-pipes';
  kit.root.add(pipes);
  const riders = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), H, 'q-riders');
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
  const grid = instanced(kit, pegGeo, instanceClay(kit, { roughness: 0.75 }), H * G, 'assign-grid');
  kit.root.add(grid);
  const pegOn = new Color(accent), pegOff = new Color(CLAY.bone), pegCol = new Color(CLAY.bone).lerp(new Color(accent), 0.25), gtmp = new Color();
  const placeGrid = (active: number, paint: Color | null) => {
    for (let h = 0; h < H; h++)
      for (let g = 0; g < G; g++) {
        const on = groupOf(h) === g;
        const hot = g === active && G > 1;
        const i = h * G + g;
        const d = (on ? 0.28 : 0.06) + (hot && on ? 0.16 : 0);
        setTRS(grid, i, gridCx + (g - (G - 1) / 2) * cell, gridTop - 0.2 - (h + 0.5) * pitchY, d / 2, 0, 0, 0, cell * 0.84, pitchY * 0.8, d);
        setColor(grid, i, on ? (hot && paint ? gtmp.copy(pegOn).lerp(paint, 0.55) : pegOn) : hot ? pegCol : pegOff);
      }
    commit(grid, true);
  };
  placeGrid(-1, null);
  placeDrums(-1);

  // SWA: the sliding-window band of the causal attention matrix.
  const L = 14;
  const w = Math.max(1, Math.round(L * windowFrac));
  const cells: [number, number][] = [];
  let band: ReturnType<typeof instanced> | null = null;
  const c = 2.2 / L;
  const bandX0 = 2.2, bandY0 = gridTop - 0.25;
  if (windowFrac > 0) {
    for (let i = 0; i < L; i++) for (let j = 0; j <= i; j++) cells.push([i, j]);
    const bw = L * c + 0.4, bh = L * c * 0.9 + 0.4;
    const bandBoard = mesh(kit, roundBoxGeo(kit, bw, bh, 0.2, 0.1), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), 'window-board');
    bandBoard.position.set(bandX0 + (L * c) / 2, bandY0 - (L * c * 0.9) / 2, -0.1);
    kit.root.add(bandBoard);
    // Stepped backing plates: what a query sees through 2 and 3 stacked SWA layers (2W, 3W).
    const right = bandBoard.position.x + bw / 2, topEdge = bandBoard.position.y + bh / 2;
    [2, 3].forEach((k, n) => {
      const reach = Math.min(L, k * w);
      const pw = reach * c + 0.4;
      const step = 0.14 * (n + 1);
      const plate = mesh(kit, roundBoxGeo(kit, pw, bh, 0.08, 0.04), clayMat(kit, new Color(CREAM).lerp(new Color(CLAY.boneLight), 0.5 * n), { roughness: 0.85 }), `window-reach-${k}w`);
      plate.position.set(right + step - pw / 2, topEdge + step - bh / 2, -0.25 - 0.1 * n);
      kit.root.add(plate);
    });
    band = instanced(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), instanceClay(kit, { roughness: 0.75 }), cells.length, 'window-band');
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
  const lastPaint = new Color(-1, -1, -1);
  let lastRow = -2, lastGroup = -2;
  const update = (a: Anim) => {
    phasePaint(paint, a);
    const paintChanged = !paint.equals(lastPaint);
    if (paintChanged) lastPaint.copy(paint);
    const active = Math.min(G - 1, Math.floor(wrap01(a.flow * 0.2) * G));
    if (active !== lastGroup || (paintChanged && G > 1)) {
      lastGroup = active;
      placeGrid(active, paint);
      placeDrums(active);
    }
    for (let h = 0; h < H; h++) {
      setTRS(q, h, qx(h), qY + 0.03 * Math.sin(a.t * 2.2 + h * 0.7), 0, 0, 0, 0, qR);
      const t = fract(a.flow * 0.45 + h * 0.137);
      curves[h].getPoint(t, p);
      const hot = G > 1 && groupOf(h) === active;
      setTRS(riders, h, p.x, p.y, p.z + 0.02, 0, 0, 0, riderR * (hot ? 1.25 : 1));
      setColor(riders, h, tmp.copy(cream).lerp(paint, (hot ? 0.85 : 0.5) * a.activity));
    }
    commit(q);
    commit(riders, true);
    setTRS(woRider, 0, -5.6 + 11.2 * fract(a.flow * 0.3), WO_Y + 0.13 + 0.1, 0.12, 0, 0, 0, 0.12);
    setColor(woRider, 0, tmp.copy(cream).lerp(paint, 0.7 * a.activity));
    commit(woRider, true);
    if (band) {
      const row = Math.min(L - 1, Math.floor(wrap01(a.flow * 0.25) * L));
      if (row !== lastRow || paintChanged) {
        lastRow = row;
        placeBand(row, paint);
      }
    }
  };
  update(kit.anim);
  return finishKit(kit, { radius: 6, update });
}

/** Rounded clay block centred at (x, y) (a matrix in the MLA pipeline). */
function block(kit: Kit, w: number, h: number, d: number, color: string | Color, x: number, y: number, name?: string): Mesh {
  const m = mesh(kit, roundBoxGeo(kit, w, h, d, Math.min(0.14, w * 0.3, d * 0.3, h * 0.3)), clayMat(kit, color, { roughness: 0.75 }), name);
  m.position.set(x, y, 0);
  kit.root.add(m);
  return m;
}

/**
 * MLA micro, left to right. Lower path (keys and values): x (tall skinny) → W_DKV (width ∝
 * √(rank/d)) → the latent c_KV (height ∝ √(rank/d)) on a gold cache tray (the only thing cached) →
 * W_UK (magenta) / W_UV (violet) → per-head K columns (height ∝ √nope head dim, topped by a rose
 * k_R cap ∝ the RoPE share of the key) and V columns (∝ √v head dim). Upper path (queries, y ≈ 3.5):
 * x → W_DQ → c_Q (height ∝ √(qLoraRank/d)) → W_UQ (+ a rose W_QR cap) → query heads, or a single
 * W_Q block when qLoraRank = 0. A gold arched bridge from c_Q (or W_Q) down to c_KV is the
 * absorption shortcut (W_UK folded into the query side), a bead gliding along it. Clay pipes join the
 * stages with gold balls riding the phase flow; a pink pipe with a pink ring is the decoupled RoPE
 * key path that skips the latent (absent when ropeHeadDim = 0).
 */
export function buildMlaMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mla-micro');
  const rank = num(params, 'kvLoraRank', 512, 8, 8192);
  const qRank = num(params, 'qLoraRank', 1536, 0, 65536);
  const ropeDim = num(params, 'ropeHeadDim', 64, 0, 1024);
  const nopeDim = num(params, 'nopeHeadDim', 128, 1, 2048);
  const vDim = num(params, 'vHeadDim', 128, 1, 2048);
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
  // Rails under the per-head columns; columns stand on the rail tops.
  for (const y of [1.6, -1.6]) block(kit, 3.3, 0.18, 0.7, CLAY.bone, 4.1, y - 0.64);
  const kBase = 1.6 - 0.55, vBase = -1.6 - 0.55;
  const colH = (dim: number) => 1.1 * Math.min(1.4, Math.max(0.55, Math.sqrt(dim / 128)));
  const kH = colH(nopeDim), vH = colH(vDim);
  const ropeShare = ropeDim > 0 ? ropeDim / (nopeDim + ropeDim) : 0;
  const capH = 1.1 * ropeShare;
  const colR = Math.min(0.1, 1.2 / H);
  const colGeo = puckGeo(kit, colR, 1, colR * 0.4);
  const heads = instanced(kit, colGeo, instanceClay(kit, { roughness: 0.7 }), H * 2, 'kv-heads');
  const colX = (h: number) => 2.6 + (3 * (h + 0.5)) / H;
  for (let h = 0; h < H; h++) {
    setTRS(heads, h, colX(h), kBase + kH / 2, 0, 0, 0, 0, 1, kH, 1);
    setColor(heads, h, theme.accent.magenta);
    setTRS(heads, H + h, colX(h), vBase + vH / 2, 0, 0, 0, 0, 1, vH, 1);
    setColor(heads, H + h, theme.accent.violet);
  }
  commit(heads, true);
  kit.root.add(heads);
  if (capH > 0) {
    // k_R: the decoupled RoPE part of each key, a rose cap on its K column.
    const caps = instanced(kit, colGeo, clayMat(kit, theme.accent.rose, { roughness: 0.7 }), H, 'k-rope-caps');
    for (let h = 0; h < H; h++) setTRS(caps, h, colX(h), kBase + kH + capH / 2, 0, 0, 0, 0, 1.04, capH, 1.04);
    commit(caps);
    kit.root.add(caps);
  }

  const P = (x: number, y: number, z = 0) => new Vector3(x, y, z);
  const flowCurves: Curve<Vector3>[] = [
    lineCurve(P(-5.2, 0), P(-3.7 - wDkv / 2, 0)),
    lineCurve(P(-3.7 + wDkv / 2, 0), P(-1.95, 0)),
    arcCurve(P(-1.45, 0.2), P(-0.15, 1.6), 0.5),
    arcCurve(P(-1.45, -0.2), P(-0.15, -1.6), -0.5),
    lineCurve(P(1.35, 1.6), P(2.5, 1.6)),
    lineCurve(P(1.35, -1.6), P(2.5, -1.6)),
  ];

  // Upper query path.
  const QY = 3.5;
  const qBlockH = 0.8;
  const wq = new Color(theme.accent.cyan).lerp(new Color(theme.accent.cobalt), 0.35);
  let bridgeFrom: Vector3;
  if (qRank > 0) {
    const qRatio = Math.sqrt(qRank / d);
    const wDq = Math.min(1.6, Math.max(0.3, 1.6 * qRatio));
    const cqH = Math.min(1.0, Math.max(0.3, 1.25 * qRatio));
    block(kit, wDq, qBlockH, 0.8, theme.accent.cyan, -3.7, QY, 'w-dq');
    block(kit, 0.5, cqH, 0.5, theme.accent.teal, -1.7, QY, 'c-q');
    block(kit, 1.5, qBlockH, 0.8, wq, 0.6, QY, 'w-uq');
    flowCurves.push(
      arcCurve(P(-5.4, 2.15), P(-3.7 - wDq / 2, QY), 0.45),
      lineCurve(P(-3.7 + wDq / 2, QY), P(-1.95, QY)),
      lineCurve(P(-1.45, QY), P(-0.15, QY)),
    );
    bridgeFrom = P(-1.7, QY - cqH / 2, 0.3);
  } else {
    block(kit, 1.5, qBlockH, 0.8, wq, 0.6, QY, 'w-q');
    flowCurves.push(arcCurve(P(-5.4, 2.15), P(-0.15, QY), 0.6));
    bridgeFrom = P(-0.15, QY - qBlockH / 2 + 0.1, 0.45);
  }
  if (ropeShare > 0) {
    // W_QR: the query's RoPE projection, a rose cap on the query up-projection.
    const capQ = 0.1 + 0.3 * ropeShare;
    block(kit, 1.5, capQ, 0.7, theme.accent.rose, 0.6, QY + qBlockH / 2 + capQ / 2, 'w-qr');
  }
  flowCurves.push(lineCurve(P(1.35, QY), P(2.45, QY)));
  const qHeads = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), H, 'q-heads');
  const qBallR = Math.min(0.14, 1.3 / H);
  kit.root.add(qHeads);

  // Absorption shortcut: c_Q (or W_Q) reads the latent directly (W_UK absorbed into the query side).
  const bridge = arcCurve(bridgeFrom, P(-1.7, latentH / 2 - 0.15, 0.3), 0.6, new Vector3(0.6, 0, 1).normalize());
  const bridgeMesh = clayPipe(kit, bridge, 0.035, new Color(theme.accent.gold).lerp(new Color(CREAM), 0.4), 40);
  bridgeMesh.name = 'absorb-bridge';
  kit.root.add(bridgeMesh);
  const bead = new Mesh(ballGeo(kit), clayMat(kit, theme.accent.gold, { roughness: 0.55 }));
  bead.name = 'absorb-bead';
  bead.scale.setScalar(0.09);
  kit.root.add(bead);

  const pipeMesh = new Mesh(tubeBundle(kit, flowCurves, { radius: 0.06, tubular: 24, radial: 8 }), clayMat(kit, theme.accent.ice, { roughness: 0.7 }));
  pipeMesh.name = 'flow-pipes';
  kit.root.add(pipeMesh);
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, theme.accent.gold, { roughness: 0.55 }), flowCurves.length, 'flow-balls');
  kit.root.add(balls);

  // Decoupled RoPE key path (pink pipe around the bypass to the k_R caps, a pink ring riding on it).
  let ropePath: Curve<Vector3> | null = null;
  let ropeBall: Mesh | null = null;
  let ropeRing: Mesh | null = null;
  if (ropeShare > 0) {
    ropePath = arcCurve(P(-5.2, -2.2, 0.3), P(2.45, kBase + kH + capH * 0.5, 0.3), 2.2, new Vector3(0, -1, 0.4));
    const pipe = clayPipe(kit, ropePath, 0.05, theme.accent.rose, 64);
    pipe.name = 'rope-key';
    kit.root.add(pipe);
    ropeBall = new Mesh(ballGeo(kit), clayMat(kit, theme.accent.rose, { roughness: 0.55 }));
    ropeBall.name = 'rope-ball';
    ropeBall.scale.setScalar(0.13);
    kit.root.add(ropeBall);
    const ringGeo = kit.bag.add(new TorusGeometry(0.3, 0.08, kit.seg(12, 6), kit.seg(40, 20)));
    ropeRing = new Mesh(ringGeo, clayMat(kit, theme.accent.rose, { roughness: 0.65 }));
    ropeRing.name = 'rope-ring';
    ropePath.getPoint(0.45, ropeRing.position);
    kit.root.add(ropeRing);
  }

  const cream = new Color(CREAM), paint = new Color(), tmp = new Color(), p = new Vector3();
  const update = (a: Anim) => {
    flowCurves.forEach((cv, i) => {
      cv.getPoint(fract(a.flow * 0.5 + i * 0.21), p);
      setTRS(balls, i, p.x, p.y, p.z, 0, 0, 0, 0.11);
    });
    commit(balls);
    phasePaint(paint, a);
    for (let h = 0; h < H; h++) {
      const pulse = Math.exp(-((fract(a.flow * 0.5 + 0.21 * (flowCurves.length - 1)) * H - h) ** 2) * 0.5);
      setTRS(qHeads, h, colX(h), QY + 0.03 * Math.sin(a.t * 2 + h), 0, 0, 0, 0, qBallR);
      setColor(qHeads, h, tmp.copy(cream).lerp(paint, 0.55 * pulse * a.activity));
    }
    commit(qHeads, true);
    bridge.getPoint(fract(a.flow * 0.3), p);
    bead.position.copy(p);
    if (ropePath && ropeBall && ropeRing) {
      ropePath.getPoint(fract(a.flow * 0.25), p);
      ropeBall.position.copy(p);
      ropeRing.rotation.y = a.t * 0.6;
    }
    token.position.set(-1.7, latentH / 2 + 0.16 + 0.04 * Math.sin(a.t * 2), 0);
  };
  update(kit.anim);
  return finishKit(kit, { radius: 6, update });
}

/**
 * KV drum colour per attention kind in the micro mapping. KV is the attention cyan on every variant,
 * as in the layer view, so the drum count and the grouping, not the hue, tell the variants apart.
 */
export const kvAccent = (theme: Theme, _kind: 'mha' | 'gqa' | 'mqa' | 'swa'): string => theme.accent.cyan;
