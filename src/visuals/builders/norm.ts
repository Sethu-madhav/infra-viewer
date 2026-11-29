import { Color, Mesh, TorusGeometry, TubeGeometry, type InstancedMesh } from 'three';
import type { LayerAnchors, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat, glassMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { NORM_SPINE_X, normSites, qkNormRings, type NormSite } from '../lib/normSites';
import { FnCurve } from '../lib/geo';
import { mesh } from '../lib/meshes';
import { num } from '../lib/params';
import { hash01 } from '../lib/rng';
import { CLAY } from '../theme';
import { ballGeo, beanGeo, CLAY_IDLE, clayMesh, CREAM, gaussBump, instanceClay, plinth, puckGeo, roundedBoxGeo, roundPlinth, washerGeo, wrap01 } from '../lib/clay';

/** Inner radius of a block collar (just outside the attention / FFN plinths). */
const RING_IN = 3.05;

/** Sites that share one collar size, so they can share one geometry. */
function groupSites(sites: NormSite[]): NormSite[][] {
  const groups = new Map<string, NormSite[]>();
  for (const s of sites) {
    const key = `${s.rIn}|${s.rOutScale}|${s.name ?? ''}`;
    const g = groups.get(key);
    if (g) g.push(s);
    else groups.set(key, [s]);
  }
  return [...groups.values()];
}

/** Moves the kit's selection halo onto the first site (post-norm collars sit on the residual spine, not at x = 0). */
function placeHalo(kit: Kit, site: NormSite, scale: number): void {
  const halo = kit.root.getObjectByName('selection-halo');
  if (!halo) return;
  halo.position.x = site.x;
  halo.scale.setScalar(scale);
}

/**
 * Standalone context for the collars (module library, `ctx.standalone`): a slim neutral residual
 * spine through them, faint frosted ghosts of the attention and FFN sub-blocks they wrap, small
 * beads where each sub-block adds back into the stream (the ⊕ at `residual1Y` / `residual2Y`), all
 * on a low plinth. Everything is unpainted or translucent so the coloured collars stay the subject.
 * Pre / sandwich collars ring the blocks, so the spine runs up their common axis; post collars hug
 * the layer's residual spine (x = NORM_SPINE_X), so the spine stands there and the ghosts beside it.
 */
function normContext(kit: Kit, sites: NormSite[], A: LayerAnchors): void {
  const { theme } = kit;
  const post = sites.some((s) => s.x !== 0);
  const spineX = post ? NORM_SPINE_X : 0;
  const bh = A.blockHalfHeight;
  const ghostR = post ? 2.4 : 2.75;
  const ghostX = post ? NORM_SPINE_X + 0.95 + ghostR : 0;
  const ghostH = 2 * (bh - 0.2);
  const bone = new Color(CLAY.boneLight);
  for (const [by, color, name] of [
    [A.attentionY, theme.slot.attention, 'ghost-attention'],
    [A.ffnY, theme.slot.ffn, 'ghost-ffn'],
  ] as const) {
    const ghost = mesh(kit, puckGeo(kit, ghostR, ghostH, 0.35), glassMat(kit, bone.clone().lerp(new Color(color), 0.14), { opacity: 0.17, emissiveIntensity: 0.1 }), name);
    ghost.position.set(ghostX, by, 0);
    kit.root.add(ghost);
  }
  let lo = A.attentionY - ghostH / 2, hi = -Infinity;
  for (const s of sites) {
    lo = Math.min(lo, s.y - 0.25);
    hi = Math.max(hi, s.y);
  }
  const floorTop = lo - 0.25;
  const PH = 0.3;
  if (post) {
    const x0 = spineX - 0.8, x1 = ghostX + ghostR + 0.3;
    const base = plinth(kit, x1 - x0, PH, 2 * ghostR + 0.6, floorTop - PH, CLAY.bone, 0.14, 'norm-plinth');
    base.position.x = (x0 + x1) / 2;
    kit.root.add(base);
  } else kit.root.add(roundPlinth(kit, RING_IN + 0.9, PH, floorTop - PH, CLAY.bone, 'norm-plinth'));
  const spine = clayMesh(kit, beanGeo(kit, 0.09, hi + 0.7 - floorTop), CLAY_IDLE, { roughness: 0.8 }, 'norm-residual-spine');
  spine.position.set(spineX, floorTop, 0);
  kit.root.add(spine);
  const adds = instanced(kit, ballGeo(kit, 0.2), clayMat(kit, CLAY_IDLE, { roughness: 0.8 }), 2, 'norm-residual-adds');
  setTRS(adds, 0, spineX, A.residual1Y, 0);
  setTRS(adds, 1, spineX, A.residual2Y, 0);
  commit(adds);
  kit.root.add(adds);
}

/**
 * Normalisation collars: flat clay washers, one per site from `normSites` (pre: under attention and
 * the FFN plus the final norm before the LM head; sandwich: both sides of each sub-block plus the
 * final norm; post: small collars hugging the residual spine just above each ⊕ add), plus two small
 * Q/K rings over the attention diorama when `qkNorm`. The cream balls riding a collar count its
 * reductions: RMSNorm is one cobalt washer with one ball (the RMS); LayerNorm is a stepped pair (ice
 * under teal) with a ball on each step (the mean, then the variance), counter-orbiting.
 */
export function buildNorm(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'rms' | 'layer'): VisualHandle {
  const kit = createKit(theme, ctx, kind === 'rms' ? 'rmsnorm' : 'layernorm');
  const A = ctx.anchors;
  const sites = normSites(params, A);
  const color = kind === 'rms' ? theme.accent.cobalt : theme.accent.ice;
  // [outer radius on a block collar, height, y offset, colour, ball radius] per step of the collar.
  const steps: [number, number, number, string, number][] =
    kind === 'rms'
      ? [[3.55, 0.2, 0, theme.accent.cobalt, 0.17]]
      : [
          [3.75, 0.16, -0.08, theme.accent.ice, 0.14],
          [3.4, 0.16, 0.08, theme.accent.teal, 0.13],
        ];
  const nS = sites.length;
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, CREAM, { roughness: 0.55 }), nS * steps.length, 'norm-balls');
  // Per site: ledge radius and ball radius per step, and a height factor for the small collars.
  const ledge = new Float32Array(nS * steps.length), ballR = new Float32Array(nS * steps.length), hk = new Float32Array(nS);
  const index = new Map<NormSite, number>();
  sites.forEach((s, i) => index.set(s, i));
  const mats = steps.map(([, , , c]) => clayMat(kit, c, { roughness: 0.75 }));
  for (const group of groupSites(sites)) {
    const s0 = group[0];
    const k0 = Math.max(0.45, s0.rOutScale);
    const rOut = steps.map(([ro]) => s0.rIn + (ro - RING_IN) * s0.rOutScale);
    steps.forEach(([, h, dy], k) => {
      const base = s0.name ?? 'norm-rings';
      const rings = instanced(kit, washerGeo(kit, s0.rIn, rOut[k], h * k0), mats[k], group.length, k === 0 ? base : `${base}-upper`);
      group.forEach((s, j) => setTRS(rings, j, s.x, s.y + dy * k0, 0));
      commit(rings);
      kit.root.add(rings);
    });
    for (const s of group) {
      const i = index.get(s)!;
      hk[i] = k0;
      steps.forEach(([, , , , r], k) => {
        // Each ball rides the exposed ledge of its step: on LayerNorm the lower washer sticks out
        // past the upper one, so both balls stay visible.
        ledge[i * steps.length + k] = k + 1 < steps.length ? (rOut[k] + rOut[k + 1]) / 2 : (s.rIn + rOut[k]) / 2;
        ballR[i * steps.length + k] = r * k0;
      });
    }
  }
  kit.root.add(balls);
  const qkRings = qkNormRings(kit, params, A, kind === 'rms' ? color : theme.accent.teal, kind);
  if (ctx.standalone) normContext(kit, sites, A);
  const place = (t: number, flow: number) => {
    sites.forEach((site, s) => {
      steps.forEach(([, h, dy], k) => {
        // Mean and variance circle in opposite directions so the two passes read as two.
        const a = flow * 0.6 * (k === 0 ? 1 : -1) + s * Math.PI * 0.75 + k * Math.PI;
        const bob = 0.015 * Math.sin(t * 2.4 + s + k);
        const j = s * steps.length + k, r = ballR[j];
        setTRS(balls, j, site.x + Math.cos(a) * ledge[j], site.y + (dy + h / 2) * hk[s] + r * 0.85 + bob, Math.sin(a) * ledge[j], 0, 0, 0, r);
      });
    });
    commit(balls);
  };
  place(0, 0);
  const s0 = sites[0];
  const haloR = RING_IN + 0.85;
  const handle = finishKit(kit, {
    radius: 3.9,
    halo: { radius: haloR, y: s0.y - 0.12, color },
    update(a) {
      place(a.t, a.flow);
      qkRings?.update(a.t, a.flow);
    },
  });
  placeHalo(kit, s0, (s0.rIn + 0.55) / haloR);
  return handle;
}

/**
 * DyT: y = γ·tanh(α·x) + β. A rose clay donut per norm site (same `normSites` as RMSNorm, so a
 * hot-swap keeps the collars in place) and no ball on it, because DyT has no mean / variance
 * reduction to carry. The donuts squash flat and spring back along tanh(α·…): a larger α saturates
 * sooner, so the squash turns into a hard clamp.
 */
export function buildDyt(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'dyt');
  const A = ctx.anchors;
  const sites = normSites(params, A);
  const alpha = num(params, 'alpha', 0.5, 0.1, 4);
  const rose = theme.accent.rose;
  const mat = clayMat(kit, rose, { roughness: 0.7 });
  const rings: Mesh[] = [];
  for (const group of groupSites(sites)) {
    const s0 = group[0];
    const k0 = Math.max(0.45, s0.rOutScale);
    const geo = kit.bag.add(new TorusGeometry(s0.rIn + 0.3 * s0.rOutScale, 0.14 * k0, kit.seg(16, 8), kit.seg(128, 48)));
    geo.rotateX(Math.PI / 2);
    for (const s of group) {
      const m = new Mesh(geo, mat);
      m.name = s.name ?? 'dyt-collar';
      m.position.set(s.x, s.y, 0);
      kit.root.add(m);
      rings.push(m);
    }
  }
  const qk = qkNormRings(kit, params, A, rose, 'dyt', alpha); // only when qkNorm is on
  if (ctx.standalone) normContext(kit, sites, A);
  const s0 = sites[0];
  const haloR = 3.85;
  const handle = finishKit(kit, {
    radius: 3.7,
    halo: { radius: haloR, y: s0.y - 0.1, color: rose },
    update(a) {
      rings.forEach((m, i) => {
        const k = Math.tanh(alpha * 4 * Math.sin(a.flow * 2.2 + i)) * (0.35 + 0.65 * a.activity);
        m.scale.set(1 + 0.012 * k, 1 - 0.22 * k, 1 + 0.012 * k);
      });
      qk?.update(a.t, a.flow);
    },
  });
  placeHalo(kit, s0, (s0.rIn + 0.55) / (RING_IN + 0.8));
  return handle;
}

/* ───────────────────────────── micro view ───────────────────────────── */

interface Shelf {
  mesh: InstancedMesh;
  n: number;
  x0: number;
  dx: number;
  y: number;
}

/** A row of clay bars on a bone shelf: positive values stand up, negative ones hang below. */
function shelfRow(kit: Kit, n: number, width: number, shelfW: number, y: number, name: string): Shelf {
  const board = clayMesh(kit, roundedBoxGeo(kit, shelfW, 0.1, 0.6, 0.05), CLAY.bone, { roughness: 0.85 }, `${name}-shelf`);
  board.position.set(0, y, 0);
  kit.root.add(board);
  const mesh = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.18), instanceClay(kit, { roughness: 0.72 }), n, name);
  kit.root.add(mesh);
  const dx = width / n;
  return { mesh, n, x0: -width / 2 + dx / 2, dx, y };
}

/** Lays out bar heights `v·scale` (clamped to ±lim) and writes the far end of each bar into `ends`. */
function layBars(r: Shelf, vals: Float32Array, scale: number, lim: number, ends: Float32Array, base = 0): void {
  for (let i = 0; i < r.n; i++) {
    const v = Math.max(-lim, Math.min(lim, vals[i] * scale));
    const h = Math.max(0.06, Math.abs(v));
    const b = r.y + 0.05 + base;
    const y = v >= 0 ? b + h / 2 : b - h / 2 - 0.1;
    setTRS(r.mesh, i, r.x0 + i * r.dx, y, 0, 0, 0, 0, r.dx * 0.66, h, 0.32);
    ends[i] = v >= 0 ? b + h : b - h - 0.1;
  }
}

/**
 * Norm micro: one token's channels before and after the norm, each a shelf of clay bars, with the
 * reduction (or its absence) as an instrument on the stage between them.
 * - `raw-x` (bottom): signed activations with a positive mean and 2–3 outlier spikes, re-sampled each step;
 * - stage: RMSNorm has a cobalt caliper whose jaws measure RMS(x) with one cream ball sweeping the
 *   sum of squares; LayerNorm has an ice mean bar at μ (one ball) and a teal variance caliper
 *   spanning μ ± σ (a second ball, counter-moving); DyT has twin rose plates at ±1 that tanh clamps
 *   to, no ball, and a side plot of tanh(α·x) that steepens with α;
 * - `norm-y` (top): the true outputs (x / RMS · γ, (x − μ) / σ · γ + β, or γ·tanh(α·x) + β), with gold
 *   γ caps and, where there is a β, teal shims under the bars.
 */
export function buildNormMicro(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'rms' | 'layer' | 'dyt'): VisualHandle {
  const kit = createKit(theme, ctx, `${kind}-norm-micro`);
  const C = kit.low ? 12 : 16;
  const alpha = num(params, 'alpha', 0.5, 0.1, 4);
  const dyt = kind === 'dyt';
  const hasBeta = kind !== 'rms';
  const FLOOR = -4.8, TOP = FLOOR + 0.4;
  const RAW_Y = -2.6, MID_Y = -0.35, OUT_Y = 3.2;
  const SW = 8.6, BW = 7.6, S_RAW = 0.42, S_OUT = 0.55;
  const color = kind === 'rms' ? theme.accent.cobalt : kind === 'layer' ? theme.accent.teal : theme.accent.rose;
  const base = plinth(kit, dyt ? 13.6 : 10.0, 0.4, 2.4, FLOOR, CLAY.bone, 0.16, 'micro-plinth');
  base.position.x = dyt ? 1.8 : 0;
  kit.root.add(base);
  const postH = OUT_Y - TOP;
  const posts = instanced(kit, roundedBoxGeo(kit, 0.3, postH, 0.3, 0.08), clayMat(kit, CLAY.bone, { roughness: 0.85 }), 2, 'shelf-posts');
  setTRS(posts, 0, -SW / 2 - 0.15, TOP + postH / 2, 0);
  setTRS(posts, 1, SW / 2 + 0.15, TOP + postH / 2, 0);
  commit(posts);
  kit.root.add(posts);
  const raw = shelfRow(kit, C, BW, SW, RAW_Y, 'raw-x');
  const out = shelfRow(kit, C, BW, SW, OUT_Y, 'norm-y');
  const stage = clayMesh(kit, roundedBoxGeo(kit, SW, 0.08, 0.5, 0.04), CLAY.boneLight, { roughness: 0.85 }, 'stage-rail');
  stage.position.set(0, MID_Y, 0);
  kit.root.add(stage);

  const gamma = new Float32Array(C), beta = new Float32Array(C);
  for (let i = 0; i < C; i++) {
    gamma[i] = 0.75 + 0.5 * hash01(3, i);
    beta[i] = hasBeta ? (hash01(5, i) - 0.5) * 0.5 : 0;
  }
  const caps = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.3), clayMat(kit, theme.accent.gold, { roughness: 0.65 }), C, 'gamma-caps');
  kit.root.add(caps);
  const shims = hasBeta ? instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.3), clayMat(kit, theme.accent.teal, { roughness: 0.7 }), C, 'beta-shims') : null;
  if (shims) kit.root.add(shims);

  // Stage instruments, all unit cubes scaled per frame.
  const unit = roundedBoxGeo(kit, 1, 1, 1, 0.2);
  const ballMat = clayMat(kit, CREAM, { roughness: 0.55 });
  let caliper: InstancedMesh | null = null, meanBar: Mesh | null = null, varCal: InstancedMesh | null = null, plates: InstancedMesh | null = null;
  const balls: Mesh[] = [];
  if (kind === 'rms') {
    caliper = instanced(kit, unit, clayMat(kit, theme.accent.cobalt, { roughness: 0.7 }), 3, 'rms-caliper');
    kit.root.add(caliper);
    balls.push(clayMesh(kit, ballGeo(kit, 0.13), CREAM, { roughness: 0.55 }, 'rms-ball'));
  } else if (kind === 'layer') {
    meanBar = new Mesh(unit, clayMat(kit, theme.accent.ice, { roughness: 0.7 }));
    meanBar.name = 'mean-bar';
    varCal = instanced(kit, unit, clayMat(kit, theme.accent.teal, { roughness: 0.7 }), 4, 'var-caliper');
    kit.root.add(meanBar, varCal);
    balls.push(new Mesh(ballGeo(kit, 0.13), ballMat), new Mesh(ballGeo(kit, 0.13), ballMat));
    balls[0].name = 'mean-ball';
    balls[1].name = 'var-ball';
  } else {
    plates = instanced(kit, unit, clayMat(kit, theme.accent.rose, { roughness: 0.7 }), 2, 'tanh-plates');
    kit.root.add(plates);
    // Side plot: tanh(α·x) as a clay tube on a little standing board.
    const PX = 6.6, PY = 0.6;
    const board = clayMesh(kit, roundedBoxGeo(kit, 2.2, 2.0, 0.16, 0.07), CLAY.boneLight, { roughness: 0.85 }, 'plot-board');
    board.position.set(PX, PY, -0.2);
    const standH = PY - 1.0 - TOP;
    const stand = clayMesh(kit, roundedBoxGeo(kit, 0.3, standH, 0.3, 0.08), CLAY.bone, { roughness: 0.85 }, 'plot-stand');
    stand.position.set(PX, TOP + standH / 2, -0.2);
    const curve = new FnCurve((t, o) => {
      const x = -3 + 6 * t;
      o.set(PX + x * 0.3, PY + Math.tanh(alpha * x) * 0.7, 0);
      return o;
    });
    const tube = clayMesh(kit, kit.bag.add(new TubeGeometry(curve, kit.seg(64, 32), 0.05, kit.seg(8, 5), false)), theme.accent.rose, { roughness: 0.65 }, 'tanh-curve');
    const axis = clayMesh(kit, roundedBoxGeo(kit, 1.9, 0.04, 0.04, 0.015), CLAY.ink, { roughness: 0.8 }, 'tanh-axis');
    axis.position.set(PX, PY, -0.05);
    kit.root.add(board, stand, tube, axis);
  }
  for (const b of balls) kit.root.add(b);

  const xv = new Float32Array(C), yv = new Float32Array(C), rawEnds = new Float32Array(C), outEnds = new Float32Array(C);
  let rms = 1, mu = 0, sigma = 1;
  const resample = (seed: number) => {
    for (let i = 0; i < C; i++) xv[i] = 0.5 + (hash01(seed, i) - 0.5) * 1.6;
    const nO = 2 + (hash01(seed, 99) > 0.5 ? 1 : 0);
    for (let k = 0; k < nO; k++) {
      const idx = Math.floor(hash01(seed, 50 + k) * C) % C;
      xv[idx] = (hash01(seed, 70 + k) > 0.3 ? 1 : -1) * (2.4 + hash01(seed, 80 + k));
    }
    let s = 0, s2 = 0;
    for (let i = 0; i < C; i++) {
      s += xv[i];
      s2 += xv[i] * xv[i];
    }
    mu = s / C;
    rms = Math.sqrt(s2 / C + 1e-6);
    sigma = Math.sqrt(Math.max(1e-6, s2 / C - mu * mu));
    for (let i = 0; i < C; i++)
      yv[i] = kind === 'rms' ? (xv[i] / rms) * gamma[i] : kind === 'layer' ? ((xv[i] - mu) / sigma) * gamma[i] + beta[i] : gamma[i] * Math.tanh(alpha * xv[i]) + beta[i];
    layBars(raw, xv, S_RAW, 1.6, rawEnds);
  };
  const rawCol = new Color(theme.accent.violet), spike = new Color(theme.accent.coral), hot = new Color(CREAM), outCol = new Color(color), tmp = new Color();
  const paintRaw = (u: number) => {
    for (let i = 0; i < C; i++) {
      const d = Math.abs((i + 0.5) / C - u);
      tmp.copy(Math.abs(xv[i]) > 2 ? spike : rawCol).lerp(hot, balls.length ? gaussBump(d, 90) * 0.55 : 0);
      setColor(raw.mesh, i, tmp);
    }
    commit(raw.mesh, true);
  };
  /** Outputs grow in from zero after each re-sample; γ caps sit on the bar ends and β shims under them. */
  const layOut = (grow: number) => {
    const g = grow * grow * (3 - 2 * grow);
    for (let i = 0; i < C; i++) outEnds[i] = yv[i] * g;
    for (let i = 0; i < C; i++) {
      const sh = shims ? 0.05 + Math.abs(beta[i]) * 0.5 : 0;
      const v = Math.max(-1.5, Math.min(1.5, outEnds[i] * S_OUT));
      const h = Math.max(0.06, Math.abs(v));
      const b = out.y + 0.05 + sh;
      const x = out.x0 + i * out.dx;
      setTRS(out.mesh, i, x, v >= 0 ? b + h / 2 : out.y - h / 2 - 0.05, 0, 0, 0, 0, out.dx * 0.66, h, 0.32);
      setColor(out.mesh, i, outCol);
      const capY = v >= 0 ? b + h + 0.04 : out.y - h - 0.09;
      setTRS(caps, i, x, capY, 0, 0, 0, 0, out.dx * 0.72, 0.08 * (0.6 + 0.4 * gamma[i]), 0.36);
      if (shims) setTRS(shims, i, x, out.y + 0.05 + sh / 2, 0.02, 0, 0, 0, out.dx * 0.7, sh, 0.34);
    }
    commit(out.mesh, true);
    commit(caps);
    if (shims) commit(shims);
  };
  let last = -1;
  let grow = 1;
  resample(1);
  layOut(1);
  paintRaw(0);
  const xL = -BW / 2, jawX = BW / 2 + 0.35;
  return finishKit(kit, {
    radius: dyt ? 7 : 5.6,
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 3) : a.stepIndex;
      if (s !== last) {
        last = s;
        resample(s + 1);
        grow = 0;
      }
      grow = Math.min(1, grow + a.dt * 1.6);
      layOut(grow);
      const u = wrap01(a.flow * 0.3);
      paintRaw(u);
      if (caliper) {
        // Jaws measure RMS(x) against the raw bars' scale; the ball sweeps the crossbar (Σx²).
        const h = Math.min(2.4, rms * S_RAW);
        setTRS(caliper, 0, -jawX, MID_Y + h / 2, 0, 0, 0, 0, 0.14, h, 0.3);
        setTRS(caliper, 1, jawX, MID_Y + h / 2, 0, 0, 0, 0, 0.14, h, 0.3);
        setTRS(caliper, 2, 0, MID_Y + h, 0, 0, 0, 0, 2 * jawX + 0.14, 0.1, 0.3);
        commit(caliper);
        balls[0].position.set(xL + BW * u, MID_Y + h + 0.18, 0);
      } else if (meanBar && varCal) {
        const ym = MID_Y + 0.9 + mu * S_RAW;
        const hs = Math.min(0.75, sigma * S_RAW);
        meanBar.position.set(0, ym, 0.05);
        meanBar.scale.set(BW + 0.3, 0.09, 0.3);
        setTRS(varCal, 0, -jawX, ym, 0, 0, 0, 0, 0.14, 2 * hs, 0.28);
        setTRS(varCal, 1, jawX, ym, 0, 0, 0, 0, 0.14, 2 * hs, 0.28);
        setTRS(varCal, 2, 0, ym + hs, -0.05, 0, 0, 0, 2 * jawX, 0.07, 0.24);
        setTRS(varCal, 3, 0, ym - hs, -0.05, 0, 0, 0, 2 * jawX, 0.07, 0.24);
        commit(varCal);
        balls[0].position.set(xL + BW * u, ym + 0.17, 0.1);
        balls[1].position.set(xL + BW * (1 - u), ym + hs + 0.15, -0.05);
      } else if (plates) {
        const sq = Math.tanh(alpha * 4 * Math.sin(a.flow * 2.2)) * (0.35 + 0.65 * a.activity);
        const gap = 0.7 * (1 - 0.06 * sq);
        setTRS(plates, 0, 0, MID_Y + 0.9 + gap, 0, 0, 0, 0, BW + 0.3, 0.1, 0.42);
        setTRS(plates, 1, 0, MID_Y + 0.9 - gap, 0, 0, 0, 0, BW + 0.3, 0.1, 0.42);
        commit(plates);
      }
    },
  });
}
