import { Color, LatheGeometry, Mesh, TorusGeometry, TubeGeometry, Vector2, type InstancedMesh, type MeshPhysicalMaterial } from 'three';
import { reducedMotion } from '@/ui/motion';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat, glassMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { normSites, qkNormRings, type NormSite } from '../lib/normSites';
import { FnCurve } from '../lib/geo';
import { mesh } from '../lib/meshes';
import { num } from '../lib/params';
import { hash01 } from '../lib/rng';
import { CLAY } from '../theme';
import { ballGeo, beanGeo, CLAY_IDLE, clayMesh, CREAM, gaussBump, instanceClay, plinth, puckGeo, roundedBoxGeo, roundPlinth, wrap01 } from '../lib/clay';

/** Inner radius of a block collar (just outside the attention / FFN plinths). */
const RING_IN = 3.05;

/** How far the collars' clay leans toward the backward phase colour while their weights receive gradients. */
const GRAD_TINT = 0.4;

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
 * Standalone (module library, `ctx.standalone`) hero collar: one collar, large, with an exaggerated
 * profile (taller and wider than a layer collar, so the taper, LayerNorm's centring plate and DyT's
 * tanh bell read as silhouettes from the library camera, which looks slightly down from the front).
 * `k` overrides the height factor (layer collars use max(0.45, rOutScale)).
 */
interface CollarSite extends NormSite {
  k?: number;
}
/** The hero collar: inner radius, radial and height factors. It spans y ∈ [−1.04, 0.64], up to r ≈ 3.04 (LayerNorm's plate). */
export const NORM_HERO = { rIn: 1.2, s: 1.6, k: 4 } as const;
const heroSite = (): CollarSite => ({ x: 0, y: 0, rIn: NORM_HERO.rIn, rOutScale: NORM_HERO.s, k: NORM_HERO.k });
/** Height factor of a collar site. */
const kOf = (s: CollarSite): number => s.k ?? Math.max(0.45, s.rOutScale);
/** Ball scale on a collar site (the hero's balls follow its radial factor, not its stretched height). */
const ballK = (s: CollarSite): number => (s.k ? Math.min(s.k, s.rOutScale) : kOf(s));
/** Standalone plinth: top and radius (just wider than LayerNorm's hero plate). */
const HERO_FLOOR = -2.3, HERO_PLINTH_R = 3.15;

/**
 * Standalone context around the hero collar: a small plinth, a short neutral residual spine stub
 * through the collar, and a short frosted slice of the sub-block the collar feeds (above it: the
 * flow runs up). Placement variants are not drawn here (the legend names them).
 */
function heroContext(kit: Kit): void {
  const PH = 0.3;
  kit.root.add(roundPlinth(kit, HERO_PLINTH_R, PH, HERO_FLOOR - PH, CLAY.bone, 'norm-plinth'));
  const spine = clayMesh(kit, beanGeo(kit, 0.09, 2.0 - HERO_FLOOR), CLAY_IDLE, { roughness: 0.8 }, 'norm-residual-spine');
  spine.position.set(0, HERO_FLOOR, 0);
  kit.root.add(spine);
  const bone = new Color(CLAY.boneLight);
  const ghost = mesh(kit, puckGeo(kit, 1.95, 0.8, 0.3), glassMat(kit, bone.lerp(new Color(kit.theme.slot.attention), 0.14), { opacity: 0.17, emissiveIntensity: 0.1 }), 'ghost-attention');
  ghost.position.set(0, 1.29, 0);
  kit.root.add(ghost);
}

/** Flow-cue beads: number, path ends, bead radius, and the standard spread the norm rescales to. */
const FLOW = { n: 9, y0: HERO_FLOOR + 0.15, y1: 2.0, r: 0.11, unit: 0.5 } as const;
/**
 * Flow cue through the hero collar: beads climb the spine stub, each carrying one channel's value as
 * an offset in the floor plane. Below the collar the offsets are uneven, off-centre and breathe with
 * an input gain (`NORM_MICRO_GAIN`); through the collar they ease onto the norm's output:
 * RMSNorm p · u / RMS(p) (unit spread, the offset survives), LayerNorm (p − μ) · u / σ (re-centred on
 * the axis, unit spread), DyT p̂ · 0.95 · tanh(1.6 α |p|) per bead (no shared statistics, so it
 * still follows the gain). Above the collar RMSNorm / LayerNorm beads hold still while the input
 * breathes. Reduced motion holds the clock, so the beads hold one pose.
 */
function flowCue(kit: Kit, kind: 'rms' | 'layer' | 'dyt', alpha: number, color: string): { update(t: number, flow: number): void } {
  const N = kit.low ? 6 : FLOW.n;
  const beads = instanced(kit, ballGeo(kit, FLOW.r), instanceClay(kit, { roughness: 0.55 }), N, 'norm-flow');
  kit.root.add(beads);
  const px = new Float32Array(N), pz = new Float32Array(N), qx = new Float32Array(N), qz = new Float32Array(N);
  const bx = new Float32Array(N), bz = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const a = 0.1 + 0.35 * hash01(11, i), th = i * 2.39996;
    bx[i] = 0.35 + a * Math.cos(th); // a shared off-axis offset (+x, toward the camera's right) and uneven spread
    bz[i] = a * Math.sin(th);
  }
  const inCol = new Color(kit.theme.accent.violet), outCol = new Color(color), tmp = new Color();
  const yIn = HERO_COLLAR[0], yOut = HERO_COLLAR[1];
  const G = NORM_MICRO_GAIN;
  const update = (t: number, flow: number) => {
    const g = G.lo + (G.hi - G.lo) * (0.5 - 0.5 * Math.cos((2 * Math.PI * t) / G.period));
    let mx = 0, mz = 0, s2 = 0;
    for (let i = 0; i < N; i++) {
      px[i] = bx[i] * g;
      pz[i] = bz[i] * g;
      mx += px[i];
      mz += pz[i];
      s2 += px[i] * px[i] + pz[i] * pz[i];
    }
    mx /= N;
    mz /= N;
    const rms = Math.sqrt(s2 / N + NORM_EPS), sigma = Math.sqrt(Math.max(0, s2 / N - mx * mx - mz * mz) + NORM_EPS);
    for (let i = 0; i < N; i++) {
      if (kind === 'rms') {
        qx[i] = (px[i] * FLOW.unit) / rms;
        qz[i] = (pz[i] * FLOW.unit) / rms;
      } else if (kind === 'layer') {
        qx[i] = ((px[i] - mx) * FLOW.unit) / sigma;
        qz[i] = ((pz[i] - mz) * FLOW.unit) / sigma;
      } else {
        const r = Math.hypot(px[i], pz[i]) + 1e-9, k = (0.95 * Math.tanh(1.6 * alpha * r)) / r;
        qx[i] = px[i] * k;
        qz[i] = pz[i] * k;
      }
      const y = FLOW.y0 + wrap01(flow * 0.25 + i / N) * (FLOW.y1 - FLOW.y0);
      const w = smooth01((y - yIn) / (yOut - yIn));
      setTRS(beads, i, px[i] + (qx[i] - px[i]) * w, y, pz[i] + (qz[i] - pz[i]) * w);
      setColor(beads, i, tmp.copy(inCol).lerp(outCol, w));
    }
    commit(beads, true);
  };
  update(0, 0);
  return { update };
}

/**
 * A lathe-profile corner in collar units: `d` is the radial offset from the collar's inner radius
 * (× the site's rOutScale), `y` the height about the collar centre (× its height factor), `fillet`
 * the corner's rounding (0: a plain sample point).
 */
type Corner = readonly [d: number, y: number, fillet: number];

/**
 * Closed lathe loop through `corners` (counter-clockwise in (r, y), so LatheGeometry's normals face
 * out), each corner rounded by a quadratic fillet; it starts and ends mid first edge (the bottom),
 * so the seam sits on a flat face.
 */
function roundedLoop(corners: readonly Corner[], rIn: number, s: number, k: number, steps: number): Vector2[] {
  const n = corners.length;
  const P = (i: number) => {
    const c = corners[((i % n) + n) % n];
    return new Vector2(rIn + c[0] * s, c[1] * k);
  };
  const pts: Vector2[] = [P(0).lerp(P(1), 0.5)];
  for (let j = 1; j <= n; j++) {
    const c = P(j), prev = P(j - 1), next = P(j + 1);
    const la = c.distanceTo(prev), lb = c.distanceTo(next);
    const t = Math.min(corners[j % n][2] * Math.min(s, k), 0.45 * la, 0.45 * lb);
    if (t <= 1e-4) {
      pts.push(c);
      continue;
    }
    const a = c.clone().lerp(prev, t / la), b = c.clone().lerp(next, t / lb);
    for (let q = 0; q <= steps; q++) {
      const u = q / steps, w0 = (1 - u) * (1 - u), w1 = 2 * (1 - u) * u, w2 = u * u;
      pts.push(new Vector2(w0 * a.x + w1 * c.x + w2 * b.x, w0 * a.y + w1 * c.y + w2 * b.y));
    }
  }
  pts.push(pts[0].clone());
  return pts;
}

/**
 * Collar profiles, all shallow funnels along the flow (it runs up the layer): wide on the input
 * side (bottom), narrow on the output side (top), spanning y ∈ [−0.26, 0.16] about the site, so
 * every collar reads as "squeeze to a standard size" and still fits the gap under / over its block.
 * - RMSNorm: one plain taper (a trapezoid in silhouette), x / RMS(x).
 * - LayerNorm: a slimmer taper standing on a flat ice centring plate that sticks out past it on both
 *   sides, outward as a base step (silhouette: a step under a trapezoid) and inward toward the axis
 *   as a lip: first re-centre (− μ), then rescale (/ σ).
 * - DyT: an S-curved bell whose outer wall follows tanh (a flat hem, a steep waist, a flat top), with
 *   the squashing donut sitting on its narrow top.
 */
const RMS_TAPER: Corner[] = [[0.15, -0.26, 0.07], [0.95, -0.26, 0.07], [0.45, 0.16, 0.08], [-0.05, 0.16, 0.06]];
const LN_TAPER: Corner[] = [[0.12, -0.15, 0.04], [0.82, -0.15, 0.05], [0.42, 0.16, 0.08], [-0.05, 0.16, 0.06]];
const LN_CENTRE: Corner[] = [[-0.55, -0.26, 0.05], [1.15, -0.26, 0.05], [1.15, -0.14, 0.05], [-0.55, -0.14, 0.05]];
/** The hero's plate reaches in less far, so the flow-cue beads clear its inner lip. */
const LN_CENTRE_HERO: Corner[] = [[-0.1, -0.26, 0.05], [1.15, -0.26, 0.05], [1.15, -0.14, 0.05], [-0.1, -0.14, 0.05]];
/** DyT lip outer wall: d(y) = 0.58 − 0.36·tanh((y + 0.12) / 0.05), hem at y = −0.26, top tucked into the donut at y = 0.02. */
const DYT_LIP: Corner[] = (() => {
  const pts: Corner[] = [[0.2, -0.26, 0.03]];
  const N = 14;
  for (let i = 0; i <= N; i++) {
    const y = -0.26 + (0.28 * i) / N;
    pts.push([0.58 - 0.36 * Math.tanh((y + 0.12) / 0.05), y, i === 0 || i === N ? 0.03 : 0]);
  }
  pts.push([0.2, 0.02, 0.03]);
  return pts;
})();
/** Collar extent below / above its site (×k0): the halo and standalone plinth clear it. */
const COLLAR_LO = -0.26;
/** Collar extent above its site (×k0). */
const COLLAR_HI = 0.16;
/** The hero collar's input (bottom) and output (top) heights. */
const HERO_COLLAR = [COLLAR_LO * NORM_HERO.k, COLLAR_HI * NORM_HERO.k] as const;
/** Selection-halo radius for a block collar: just outside the widest rim (LayerNorm's plate at 4.2). */
const HALO_R = RING_IN + 1.25;

/** One cream ball riding a collar ledge at radial offset `d`, height `y`, circling in `dir`. */
interface CollarBall {
  d: number;
  y: number;
  r: number;
  dir: number;
}

/**
 * Normalisation collars: one shallow clay funnel per site from `normSites` (pre: under attention
 * and the FFN plus the final norm before the LM head; sandwich: both sides of each sub-block plus
 * the final norm; post: small collars hugging the residual spine just above each ⊕ add), plus two
 * small Q/K rings over the attention diorama when `qkNorm`. Wide at the input side, narrow at the
 * output side: the norm rescales whatever comes in to a standard size. The cream balls count its
 * reductions: RMSNorm is one cobalt taper with one ball on its rim (the RMS); LayerNorm is a teal
 * taper on an ice centring plate, one ball on the plate's inner lip near the axis (the mean, taken out
 * first) and one on the taper rim (the variance), counter-orbiting. In backward the collars lean
 * toward the phase colour: γ (and β) are the norm's only weights and get gradients.
 */
export function buildNorm(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'rms' | 'layer'): VisualHandle {
  const kit = createKit(theme, ctx, kind === 'rms' ? 'rmsnorm' : 'layernorm');
  const A = ctx.anchors;
  const hero = !!ctx.standalone;
  const sites: CollarSite[] = hero ? [heroSite()] : normSites(params, A);
  const color = kind === 'rms' ? theme.accent.cobalt : theme.accent.ice;
  // Parts per collar: [profile, colour, name suffix]; the first is the main taper (`norm-rings` / `final-norm`).
  const parts: [Corner[], string, string][] =
    kind === 'rms'
      ? [[RMS_TAPER, theme.accent.cobalt, '']]
      : [
          [LN_TAPER, theme.accent.teal, ''],
          [hero ? LN_CENTRE_HERO : LN_CENTRE, theme.accent.ice, '-centre'],
        ];
  const ballsDef: CollarBall[] =
    kind === 'rms'
      ? [{ d: 0.2, y: 0.16, r: 0.17, dir: 1 }]
      : [
          { d: hero ? -0.03 : -0.22, y: -0.14, r: 0.14, dir: 1 },
          { d: 0.18, y: 0.16, r: 0.13, dir: -1 },
        ];
  const nS = sites.length, nK = ballsDef.length;
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, CREAM, { roughness: 0.55 }), nS * nK, 'norm-balls');
  // Per site and ball: ledge radius, ledge height and ball radius (the small collars scale them down).
  const ledge = new Float32Array(nS * nK), ledgeY = new Float32Array(nS * nK), ballR = new Float32Array(nS * nK);
  const index = new Map<NormSite, number>();
  sites.forEach((s, i) => index.set(s, i));
  const mats = parts.map(([, c]) => clayMat(kit, c, { roughness: 0.75 }));
  const steps = kit.low ? 2 : 4;
  for (const group of groupSites(sites)) {
    const s0 = group[0];
    const k0 = kOf(s0);
    const base = s0.name ?? 'norm-rings';
    parts.forEach(([corners, , suffix], p) => {
      const geo = kit.bag.add(new LatheGeometry(roundedLoop(corners, s0.rIn, s0.rOutScale, k0, steps), kit.seg(96, 48)));
      const rings = instanced(kit, geo, mats[p], group.length, `${base}${suffix}`);
      group.forEach((s, j) => setTRS(rings, j, s.x, s.y, 0));
      commit(rings);
      kit.root.add(rings);
    });
    for (const s of group) {
      const i = index.get(s)!;
      ballsDef.forEach((b, k) => {
        const r = b.r * ballK(s);
        ledge[i * nK + k] = s.rIn + b.d * s.rOutScale;
        ballR[i * nK + k] = r;
        ledgeY[i * nK + k] = b.y * k0 + r * 0.85;
      });
    }
  }
  kit.root.add(balls);
  // Standalone: one hero collar with its context and flow cue; QK-Norm rings belong to the layer view.
  const qkRings = hero ? null : qkNormRings(kit, params, A, kind === 'rms' ? color : theme.accent.teal, kind);
  const cue = hero ? (heroContext(kit), flowCue(kit, kind, 0.5, kind === 'rms' ? theme.accent.cobalt : theme.accent.teal)) : null;
  const dirs = new Float32Array(nK);
  for (let k = 0; k < nK; k++) dirs[k] = ballsDef[k].dir;
  const place = (t: number, flow: number) => {
    for (let s = 0; s < nS; s++) {
      const site = sites[s];
      for (let k = 0; k < nK; k++) {
        // Mean and variance circle in opposite directions so the two passes read as two.
        const a = flow * 0.6 * dirs[k] + s * Math.PI * 0.75 + k * Math.PI;
        const bob = 0.015 * Math.sin(t * 2.4 + s + k);
        const j = s * nK + k, r = ballR[j];
        setTRS(balls, j, site.x + Math.cos(a) * ledge[j], site.y + ledgeY[j] + bob, Math.sin(a) * ledge[j], 0, 0, 0, r);
      }
    }
    commit(balls);
  };
  place(0, 0);
  const baseCols = mats.map((m) => m.color.clone());
  let glow = 0;
  const s0 = sites[0];
  const handle = finishKit(kit, {
    radius: HALO_R,
    halo: { radius: HALO_R, y: hero ? HERO_FLOOR + 0.02 : s0.y + (COLLAR_LO - 0.04) * kOf(s0), color },
    update(a) {
      place(a.t, a.flow);
      qkRings?.update(a.t, a.flow);
      cue?.update(a.t, a.flow);
      // Backward: the collars hold the norm's only weights (γ, and β on LayerNorm), which receive gradients.
      glow += ((a.phase === 'backward' ? 1 : 0) - glow) * Math.min(1, a.dt * 4);
      for (let k = 0; k < mats.length; k++) mats[k].color.copy(baseCols[k]).lerp(a.phaseColor, glow * GRAD_TINT);
    },
  });
  placeHalo(kit, s0, hero ? (HERO_PLINTH_R + 0.15) / HALO_R : (s0.rIn + 1.25 * s0.rOutScale) / HALO_R);
  return handle;
}

/**
 * DyT: y = γ·tanh(α·x) + β. A rose clay donut per norm site (same `normSites` as RMSNorm, so a
 * hot-swap keeps the collars in place) on an S-curved bell whose outer wall follows tanh: wide
 * hem on the input side, narrow top on the output side, with flat (saturated) ends. No ball rides
 * it, because DyT has no mean / variance reduction to carry. The donuts squash flat and spring back
 * along tanh(α·…): a larger α saturates sooner, so the squash turns into a hard clamp. In backward the
 * collars lean toward the phase colour: γ, β and the per-site scalar α all receive gradients.
 */
export function buildDyt(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'dyt');
  const A = ctx.anchors;
  const hero = !!ctx.standalone;
  const sites: CollarSite[] = hero ? [heroSite()] : normSites(params, A);
  const alpha = num(params, 'alpha', 0.5, 0.1, 4);
  const rose = theme.accent.rose;
  const mat = clayMat(kit, rose, { roughness: 0.7 });
  const rings: Mesh[] = [];
  for (const group of groupSites(sites)) {
    const s0 = group[0];
    const k0 = kOf(s0);
    const geo = kit.bag.add(new TorusGeometry(s0.rIn + 0.3 * s0.rOutScale, 0.14 * ballK(s0) * (hero ? 1.6 : 1), kit.seg(16, 8), kit.seg(128, 48)));
    geo.rotateX(Math.PI / 2);
    const lipGeo = kit.bag.add(new LatheGeometry(roundedLoop(DYT_LIP, s0.rIn, s0.rOutScale, k0, kit.low ? 2 : 3), kit.seg(96, 48)));
    const lips = instanced(kit, lipGeo, mat, group.length, s0.name ? `${s0.name}-lip` : 'dyt-lip');
    group.forEach((s, j) => setTRS(lips, j, s.x, s.y, 0));
    commit(lips);
    kit.root.add(lips);
    for (const s of group) {
      const m = new Mesh(geo, mat);
      m.name = s.name ?? 'dyt-collar';
      m.position.set(s.x, s.y + 0.02 * k0, 0);
      kit.root.add(m);
      rings.push(m);
    }
  }
  const qk = hero ? null : qkNormRings(kit, params, A, rose, 'dyt', alpha); // only when qkNorm is on (layer view)
  const cue = hero ? (heroContext(kit), flowCue(kit, 'dyt', alpha, rose)) : null;
  const baseCol = mat.color.clone();
  let glow = 0;
  const s0 = sites[0];
  const handle = finishKit(kit, {
    radius: HALO_R,
    halo: { radius: HALO_R, y: hero ? HERO_FLOOR + 0.02 : s0.y + (COLLAR_LO - 0.04) * kOf(s0), color: rose },
    update(a) {
      for (let i = 0; i < rings.length; i++) {
        const k = Math.tanh(alpha * 4 * Math.sin(a.flow * 2.2 + i)) * (0.35 + 0.65 * a.activity);
        rings[i].scale.set(1 + 0.012 * k, 1 - 0.22 * k, 1 + 0.012 * k);
      }
      qk?.update(a.t, a.flow);
      cue?.update(a.t, a.flow);
      // Backward: γ, β and the scalar α of every DyT site receive gradients.
      glow += ((a.phase === 'backward' ? 1 : 0) - glow) * Math.min(1, a.dt * 4);
      mat.color.copy(baseCol).lerp(a.phaseColor, glow * GRAD_TINT);
    },
  });
  placeHalo(kit, s0, hero ? (HERO_PLINTH_R + 0.15) / HALO_R : (s0.rIn + 1.25 * s0.rOutScale) / HALO_R);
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

/** Signed value → world y on a shelf: positive values stand on the board, negative ones hang under it. */
function shelfY(r: Shelf, v: number, scale: number): number {
  return v >= 0 ? r.y + 0.05 + v * scale : r.y - 0.05 + v * scale;
}

/** Instance `i` as a bar from the board to value `v` (at least `minH` tall). */
function barAt(r: Shelf, m: InstancedMesh, i: number, v: number, scale: number, minH: number, w: number, d: number): void {
  const b = v >= 0 ? r.y + 0.05 : r.y - 0.05;
  const h = Math.max(minH, Math.abs(v * scale));
  setTRS(m, i, r.x0 + i * r.dx, v >= 0 ? b + h / 2 : b - h / 2, 0, 0, 0, 0, w, h, d);
}

/** Instance `i` as a clay segment spanning value a → b on a shelf (at least `minH` tall). */
function segAt(r: Shelf, m: InstancedMesh, i: number, a: number, b: number, scale: number, minH: number, w: number, d: number): void {
  const ya = shelfY(r, a, scale), yb = shelfY(r, b, scale);
  setTRS(m, i, r.x0 + i * r.dx, (ya + yb) / 2, 0, 0, 0, 0, w, Math.max(minH, Math.abs(yb - ya)), d);
}

/**
 * The close-up's input gain: one global factor on the raw channels that breathes slowly between
 * `lo` and `hi` over `period` visual seconds (held at `hi` under reduced motion). It is what makes
 * the three norms differ: RMSNorm and LayerNorm divide it back out, DyT does not.
 */
export const NORM_MICRO_GAIN = { lo: 0.35, hi: 1.15, period: 8 } as const;
/**
 * The work shelf's cycle (fractions of `period` visual seconds): a copy of the raw channels first
 * slides by −μ (LayerNorm only; RMSNorm holds) during `slide`, then rescales to unit spread during
 * `squeeze`, then holds the result. Reduced motion holds the finished pose.
 */
export const NORM_MICRO_STEPS = { period: 5, slide: [0.12, 0.38], squeeze: [0.5, 0.78] } as const;
/** ε inside the square root (PyTorch's LayerNorm / RMSNorm default order of magnitude). */
const NORM_EPS = 1e-5;
/** Mean of the sampled raw channels before the gain: a clear positive offset, so RMSNorm's output stays lopsided. */
const RAW_MEAN = 1.1;

const smooth01 = (x: number): number => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

/**
 * Norm micro: one token's channels before and after the norm, each a shelf of clay bars, with what
 * the norm does in between. A global input gain (`NORM_MICRO_GAIN`) breathes the raw channels every
 * frame and the outputs are recomputed from the drawn inputs, so the shelves show what normalisation
 * does, not only its parts:
 * - `raw-x` (bottom): signed activations with a clear positive mean (`RAW_MEAN`) and 2–3 outlier
 *   spikes (coral), re-sampled each step and scaled by the gain; a cream highlight sweeps them (the
 *   reduction reading every channel; DyT has none);
 * - `work-x` (middle, RMSNorm / LayerNorm): the same channels going through the norm's steps on a
 *   cycle (`NORM_MICRO_STEPS`). LayerNorm slides the whole row by −μ first (the ice `mean-bar` rides
 *   down onto the zero line), then squeezes it about zero to unit σ; RMSNorm only squeezes about zero
 *   to unit RMS, and its ice `kept-mean` tick never reaches zero (the offset survives). The bars turn
 *   from the input colour to the norm's colour as they are rescaled. A gauge at the right end
 *   (`rms-caliper` / `var-caliper`: ink stem, ink notch at 1, coloured slider) measures the row's
 *   spread (RMS about zero, σ about the mean, so LayerNorm's slider rides down with the mean) and
 *   lands on the notch when the squeeze finishes. Cream balls ride the measured levels (one for
 *   RMSNorm; mean and σ for LayerNorm, counter-moving);
 * - DyT has no work row (no statistics): a side plot of tanh(α·x) whose slope is α, one bead per
 *   channel riding it, each bent on its own;
 * - `norm-y` (top): x̂ per channel (x / RMS(x), (x − μ) / σ, or tanh(α·x)). RMSNorm / LayerNorm carry a
 *   `spread-gauge` with a single "RMS = 1" / "σ = 1" notch (a level, not a wall: outliers rightly
 *   cross 1); DyT has hard ink `tanh-plates` at ±1, its true bounds. An ice `out-mean` tick at mean(x̂)
 *   (above zero for RMSNorm, on zero for LayerNorm), gold `gamma-caps` spanning x̂ → γ·x̂ and, where
 *   there is a β, teal `beta-shims` spanning γ·x̂ → γ·x̂ + β, so the shim end (cap end for RMSNorm) is
 *   the true output y. RMSNorm / LayerNorm bars hold still while the input breathes; DyT bars grow and
 *   shrink with it and the outliers flatten against the ±1 plates.
 * - backward: the γ caps glow in the phase colour in proportion to |x̂| (∂L/∂γ = ∂L/∂y · x̂), the β shims
 *   uniformly (∂L/∂β = ∂L/∂y) and, on DyT, the tanh curve (the one scalar α also gets a gradient).
 */
export function buildNormMicro(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'rms' | 'layer' | 'dyt'): VisualHandle {
  const kit = createKit(theme, ctx, `${kind}-norm-micro`);
  const C = kit.low ? 12 : 16;
  const alpha = num(params, 'alpha', 0.5, 0.1, 4);
  const dyt = kind === 'dyt';
  const hasBeta = kind !== 'rms';
  const FLOOR = -4.8, TOP = FLOOR + 0.4;
  const RAW_Y = -2.85, WORK_Y = 0.35, OUT_Y = 4.3;
  // Raw and work values are drawn at S_RAW world units per unit (|x| ≤ RAW_MAX), outputs at S_OUT (|y| ≤ OUT_MAX).
  const SW = 8.6, BW = 7.6, S_RAW = 0.36, RAW_MAX = 4, S_OUT = 0.42, OUT_MAX = 4.6;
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
  const work = dyt ? null : shelfRow(kit, C, BW, SW, WORK_Y, 'work-x');
  if (dyt) {
    const stage = clayMesh(kit, roundedBoxGeo(kit, SW, 0.08, 0.5, 0.04), CLAY.boneLight, { roughness: 0.85 }, 'stage-rail');
    stage.position.set(0, WORK_Y, 0);
    kit.root.add(stage);
  }

  const gamma = new Float32Array(C), beta = new Float32Array(C);
  for (let i = 0; i < C; i++) {
    gamma[i] = 0.75 + 0.5 * hash01(3, i);
    beta[i] = hasBeta ? (hash01(5, i) - 0.5) * 0.5 : 0;
  }
  const unit = roundedBoxGeo(kit, 1, 1, 1, 0.2);
  const softUnit = roundedBoxGeo(kit, 1, 1, 1, 0.3);
  const caps = instanced(kit, softUnit, instanceClay(kit, { roughness: 0.65 }), C, 'gamma-caps');
  kit.root.add(caps);
  const shims = hasBeta ? instanced(kit, softUnit, instanceClay(kit, { roughness: 0.7 }), C, 'beta-shims') : null;
  if (shims) kit.root.add(shims);
  const ink = new Color(CLAY.ink), accent = new Color(color);
  // Spread gauges (RMSNorm / LayerNorm): [0] ink stem, [1] ink notch at spread 1, [2] the measured spread as a coloured slider.
  const GX = BW / 2 + 0.38, GZ = 0.26;
  const gauge = (r: Shelf, scale: number, stemTop: number, name: string) => {
    const g = instanced(kit, unit, instanceClay(kit, { roughness: 0.75 }), 3, name);
    const y0 = shelfY(r, 0, scale), y1 = shelfY(r, stemTop, scale);
    setTRS(g, 0, GX, (y0 + y1) / 2, GZ - 0.06, 0, 0, 0, 0.05, y1 - y0, 0.05);
    setTRS(g, 1, GX, shelfY(r, 1, scale), GZ - 0.06, 0, 0, 0, 0.42, 0.05, 0.12);
    setColor(g, 0, ink);
    setColor(g, 1, ink);
    setColor(g, 2, accent);
    commit(g, true);
    kit.root.add(g);
    return g;
  };
  /** Slider [2] of a gauge spanning values a → b. */
  const slide = (g: InstancedMesh, r: Shelf, a: number, b: number, scale: number) => {
    const ya = shelfY(r, a, scale), yb = shelfY(r, b, scale);
    setTRS(g, 2, GX, (ya + yb) / 2, GZ, 0, 0, 0, 0.15, Math.max(0.03, Math.abs(yb - ya)), 0.1);
    commit(g);
  };
  const outGauge = dyt ? null : gauge(out, S_OUT, 1.6, 'spread-gauge');
  if (dyt) {
    // DyT's true bounds: tanh never leaves ±1, so these are walls.
    const plates = instanced(kit, unit, clayMat(kit, CLAY.ink, { roughness: 0.8 }), 2, 'tanh-plates');
    setTRS(plates, 0, 0, shelfY(out, 1, S_OUT), -0.24, 0, 0, 0, BW + 0.3, 0.045, 0.06);
    setTRS(plates, 1, 0, shelfY(out, -1, S_OUT), -0.24, 0, 0, 0, BW + 0.3, 0.045, 0.06);
    commit(plates);
    kit.root.add(plates);
  }
  const outMean = clayMesh(kit, roundedBoxGeo(kit, BW + 0.2, 0.05, 0.05, 0.02), theme.accent.ice, { roughness: 0.7 }, 'out-mean');
  outMean.position.set(0, OUT_Y + 0.05, 0.22);
  kit.root.add(outMean);

  // Stage instruments.
  const ballMat = clayMat(kit, CREAM, { roughness: 0.55 });
  let workGauge: InstancedMesh | null = null, meanTick: Mesh | null = null, beads: InstancedMesh | null = null;
  let curveMat: MeshPhysicalMaterial | null = null;
  const balls: Mesh[] = [];
  const PX = 6.6, PY = WORK_Y + 0.5, XS = 1 / RAW_MAX, YS = 0.7;
  if (work) {
    workGauge = gauge(work, S_RAW, 2.8, kind === 'rms' ? 'rms-caliper' : 'var-caliper');
    meanTick = new Mesh(unit, clayMat(kit, theme.accent.ice, { roughness: 0.7 }));
    meanTick.name = kind === 'rms' ? 'kept-mean' : 'mean-bar';
    meanTick.scale.set(BW + 0.3, 0.07, 0.06);
    kit.root.add(meanTick);
    if (kind === 'rms') balls.push(new Mesh(ballGeo(kit, 0.13), ballMat));
    else balls.push(new Mesh(ballGeo(kit, 0.13), ballMat), new Mesh(ballGeo(kit, 0.13), ballMat));
    balls[0].name = kind === 'rms' ? 'rms-ball' : 'mean-ball';
    if (balls[1]) balls[1].name = 'var-ball';
  } else {
    // Side plot: tanh(α·x) over the drawn input range as a clay tube on a little standing board.
    const board = clayMesh(kit, roundedBoxGeo(kit, 2.2, 2.0, 0.16, 0.07), CLAY.boneLight, { roughness: 0.85 }, 'plot-board');
    board.position.set(PX, PY, -0.2);
    const standH = PY - 1.0 - TOP;
    const stand = clayMesh(kit, roundedBoxGeo(kit, 0.3, standH, 0.3, 0.08), CLAY.bone, { roughness: 0.85 }, 'plot-stand');
    stand.position.set(PX, TOP + standH / 2, -0.2);
    const curve = new FnCurve((t, o) => {
      const x = RAW_MAX * (2 * t - 1);
      o.set(PX + x * XS, PY + Math.tanh(alpha * x) * YS, 0);
      return o;
    });
    const tube = clayMesh(kit, kit.bag.add(new TubeGeometry(curve, kit.seg(64, 32), 0.05, kit.seg(8, 5), false)), theme.accent.rose, { roughness: 0.65 }, 'tanh-curve');
    curveMat = tube.material as MeshPhysicalMaterial;
    const axis = clayMesh(kit, roundedBoxGeo(kit, 2.0, 0.04, 0.04, 0.015), CLAY.ink, { roughness: 0.8 }, 'tanh-axis');
    axis.position.set(PX, PY, -0.05);
    // One bead per channel at (x, tanh(α·x)): outliers slide out onto the flat arms as the gain grows.
    beads = instanced(kit, ballGeo(kit, 0.075), instanceClay(kit, { roughness: 0.55 }), C, 'tanh-beads');
    kit.root.add(board, stand, tube, axis, beads);
  }
  for (const b of balls) kit.root.add(b);

  // xv: the step's sample; xd: the drawn (gain-scaled) inputs; zv: the normalised x̂ computed from xd.
  const xv = new Float32Array(C), xd = new Float32Array(C), zv = new Float32Array(C), spikeAt = new Uint8Array(C);
  let rms = 1, mu = 0, sigma = 1, zMean = 0, zMax = 1, zSpread = 1;
  const rawCol = new Color(theme.accent.violet), spike = new Color(theme.accent.coral), hot = new Color(CREAM), outCol = accent, tmp = new Color();
  const gold = new Color(theme.accent.gold), teal = new Color(theme.accent.teal), rose = new Color(theme.accent.rose);
  const resample = (seed: number) => {
    for (let i = 0; i < C; i++) {
      xv[i] = RAW_MEAN + (hash01(seed, i) - 0.5) * 1.2;
      spikeAt[i] = 0;
    }
    const nO = 2 + (hash01(seed, 99) > 0.5 ? 1 : 0);
    for (let k = 0; k < nO; k++) {
      const idx = Math.floor(hash01(seed, 50 + k) * C) % C;
      xv[idx] = (hash01(seed, 70 + k) > 0.3 ? 1 : -1) * (2.4 + hash01(seed, 80 + k));
      spikeAt[idx] = 1;
    }
    if (beads) {
      for (let i = 0; i < C; i++) setColor(beads, i, spikeAt[i] ? spike : rawCol);
      commit(beads, true);
    }
  };
  /** Scales the sample by the gain, then computes the norm's statistics and x̂ from the drawn inputs. */
  const compute = (g: number) => {
    let s = 0, s2 = 0;
    for (let i = 0; i < C; i++) {
      const v = Math.max(-RAW_MAX, Math.min(RAW_MAX, g * xv[i]));
      xd[i] = v;
      s += v;
      s2 += v * v;
    }
    mu = s / C;
    rms = Math.sqrt(s2 / C + NORM_EPS);
    sigma = Math.sqrt(Math.max(0, s2 / C - mu * mu) + NORM_EPS);
    zMean = 0;
    zMax = 1e-6;
    let z2 = 0;
    for (let i = 0; i < C; i++) {
      const z = kind === 'rms' ? xd[i] / rms : kind === 'layer' ? (xd[i] - mu) / sigma : Math.tanh(alpha * xd[i]);
      zv[i] = z;
      zMean += z;
      z2 += z * z;
      zMax = Math.max(zMax, Math.abs(z));
    }
    zMean /= C;
    // The output gauge reads the same statistic the norm fixed: RMS(x̂) for RMSNorm, σ(x̂) for LayerNorm.
    zSpread = kind === 'layer' ? Math.sqrt(Math.max(0, z2 / C - zMean * zMean)) : Math.sqrt(z2 / C);
    for (let i = 0; i < C; i++) barAt(raw, raw.mesh, i, xd[i], S_RAW, 0.06, raw.dx * 0.66, 0.32);
    commit(raw.mesh);
    if (beads) {
      for (let i = 0; i < C; i++) setTRS(beads, i, PX + xd[i] * XS, PY + zv[i] * YS, 0.08);
      commit(beads);
    }
  };
  const paintRaw = (u: number) => {
    for (let i = 0; i < C; i++) {
      const d = Math.abs((i + 0.5) / C - u);
      tmp.copy(spikeAt[i] ? spike : rawCol).lerp(hot, balls.length ? gaussBump(d, 90) * 0.55 : 0);
      setColor(raw.mesh, i, tmp);
    }
    commit(raw.mesh, true);
  };
  const clampOut = (v: number) => Math.max(-OUT_MAX, Math.min(OUT_MAX, v));
  const clampRaw = (v: number) => Math.max(-RAW_MAX, Math.min(RAW_MAX, v));
  /** x̂ bars, γ segments x̂ → γ·x̂, β segments γ·x̂ → γ·x̂ + β, the mean tick; `glow` tints the parameters that get gradients. */
  const layOut = (glow: number, phaseCol: Color) => {
    for (let i = 0; i < C; i++) {
      const z = clampOut(zv[i]), gz = clampOut(gamma[i] * zv[i]);
      barAt(out, out.mesh, i, z, S_OUT, 0.06, out.dx * 0.66, 0.32);
      setColor(out.mesh, i, outCol);
      segAt(out, caps, i, z, gz, S_OUT, 0.07, out.dx * 0.74, 0.36);
      setColor(caps, i, tmp.copy(gold).lerp(phaseCol, glow * (0.2 + 0.7 * Math.abs(zv[i]) / zMax)));
      if (shims) {
        segAt(out, shims, i, gz, clampOut(gamma[i] * zv[i] + beta[i]), S_OUT, 0.045, out.dx * 0.7, 0.4);
        setColor(shims, i, tmp.copy(teal).lerp(phaseCol, glow * 0.7));
      }
    }
    commit(out.mesh, true);
    commit(caps, true);
    if (shims) commit(shims, true);
    const m0 = Math.abs(zMean) < 1e-6 ? 0 : clampOut(zMean);
    outMean.position.y = shelfY(out, m0, S_OUT);
    if (outGauge) slide(outGauge, out, kind === 'layer' ? m0 : 0, m0 * (kind === 'layer' ? 1 : 0) + zSpread, S_OUT);
    if (curveMat) curveMat.color.copy(rose).lerp(phaseCol, glow * 0.55);
  };
  /**
   * The work shelf at slide progress `sh` and squeeze progress `sq` (0..1 each): w = (x − sh·μ) · (1/s)^sq
   * with s = σ (LayerNorm) or RMS (RMSNorm), so it starts as a copy of x and ends on x̂.
   */
  const layWork = (sh: number, sq: number, u: number) => {
    if (!work || !workGauge || !meanTick) return;
    const shift = kind === 'layer' ? sh * mu : 0;
    const sc = Math.pow(kind === 'layer' ? sigma : rms, -sq);
    tmp.copy(rawCol).lerp(outCol, sq);
    for (let i = 0; i < C; i++) {
      barAt(work, work.mesh, i, clampRaw((xd[i] - shift) * sc), S_RAW, 0.06, work.dx * 0.66, 0.32);
      setColor(work.mesh, i, tmp);
    }
    commit(work.mesh, true);
    const wMean = clampRaw((mu - shift) * sc);
    const ym = shelfY(work, Math.abs(wMean) < 1e-6 ? 0 : wMean, S_RAW);
    meanTick.position.set(0, ym, 0.22);
    const lo = kind === 'layer' ? wMean : 0;
    const hi = clampRaw(lo + (kind === 'layer' ? sigma : rms) * sc);
    slide(workGauge, work, lo, hi, S_RAW);
    const yh = shelfY(work, hi, S_RAW);
    if (kind === 'rms') balls[0].position.set(-BW / 2 + BW * u, yh + 0.14, 0.3);
    else {
      balls[0].position.set(-BW / 2 + BW * u, ym + 0.14, 0.3);
      balls[1].position.set(-BW / 2 + BW * (1 - u), yh + 0.14, 0.3);
    }
  };
  const G = NORM_MICRO_GAIN, P = NORM_MICRO_STEPS;
  let last = -1;
  let glow = 0;
  // Static pose (also the reduced-motion pose): the gain at its peak, where DyT saturates hardest, and the steps finished.
  resample(1);
  compute(G.hi);
  layOut(0, outCol);
  paintRaw(0);
  layWork(1, 1, 0);
  return finishKit(kit, {
    radius: dyt ? 7.4 : 6.8,
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 3) : a.stepIndex;
      if (s !== last) {
        last = s;
        resample(s + 1);
      }
      const still = reducedMotion();
      const g = still ? G.hi : G.lo + (G.hi - G.lo) * (0.5 - 0.5 * Math.cos((2 * Math.PI * a.t) / G.period));
      compute(g);
      glow += ((a.phase === 'backward' ? 1 : 0) - glow) * Math.min(1, a.dt * 5);
      layOut(glow, a.phaseColor);
      const u = wrap01(a.flow * 0.3);
      paintRaw(u);
      const c = wrap01(a.t / P.period);
      const sh = still ? 1 : smooth01((c - P.slide[0]) / (P.slide[1] - P.slide[0]));
      const sq = still ? 1 : smooth01((c - P.squeeze[0]) / (P.squeeze[1] - P.squeeze[0]));
      layWork(sh, sq, u);
    },
  });
}
