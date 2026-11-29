import { type BufferGeometry, Color, type InstancedMesh, Mesh, TorusGeometry, TubeGeometry, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { reducedMotion } from '@/ui/motion';
import { CLAY } from '../theme';
import { createKit, finishKit, type Anim, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { arcCurve } from '../lib/geo';
import { mesh } from '../lib/meshes';
import { bool, num } from '../lib/params';
import { angDiff, ballGeo, ballLayout, cosBump, CREAM, diorama, fract, PLINTH_TOP, phasePaint, puckGeo, roundedBoxGeo, sectorGeo, washerGeo, instanceClay } from '../lib/clay';

/**
 * Attention dioramas (layer view). Every variant shares one vocabulary so they compare at a glance:
 * a bone plinth and a teal tray, two-tone KV drums (one per KV head: a cyan V puck under a
 * cyan-cobalt K puck, a phase-tinted collar at the seam, drum height ∝ √headDim) and cream balls
 * (one per query head) sitting on the drum whose K/V they read. MHA, GQA and MQA differ in how many
 * drums carry the balls and how big they are (every drum holds one KV head's cache, so total drum
 * volume ∝ the KV-head count and the KV-cache saving reads as clay); MLA swaps the drums for its
 * latent bottleneck. Round every tray runs the same causal token track: one query token, its whole
 * causal past lit in the phase colour, the tokens after it masked slate; SWA narrows the lit part
 * to a gold window of the last W tokens. Motion is a phase-coloured sweep that lifts the part it
 * passes.
 */

const BLOCK_R = 3.1;
const HALO = (theme: Theme) => ({ radius: 3.2, y: -2.57, color: theme.accent.cyan });
/** Height of the gold QKV-bias trim puck under each drum. */
const BIAS_H = 0.07;
const TAU = Math.PI * 2;
/** Token track radius on the teal tray (just inside its 2.75 rim, outside the drums). */
const TRACK_R = 2.42;
/** Drum rings are scaled by this so the widest layout stays inside the token track. */
const DRUM_SCALE = 0.84;
/** Shortest drum (before the √d_h scale): fewer KV heads shorten drums down to this, never wafers. */
const MIN_DRUM_H = 0.42;
/** Masked tokens (after the query, or outside the SWA window): cream pulled halfway to slate. */
const MASK_MIX = 0.5;

/** The colour of a masked token on the track (exported for the behaviour tests). */
export function maskedTokenColor(out = new Color()): Color {
  return out.set(CREAM).lerp(new Color(CLAY.slate), MASK_MIX);
}

function headCount(kit: Kit): number {
  return Math.max(1, Math.min(kit.ctx.config.model.nHeads || 16, kit.low ? 16 : 32));
}

/** Drum height scale from the per-head dim (K and V are each `headDim` wide). */
function headDimScale(ctx: VisualBuildContext): number {
  return Math.min(1.25, Math.max(0.75, Math.sqrt((ctx.config.model.headDim || 128) / 128)));
}

/** K puck colour: the attention cyan pulled toward cobalt, so K and V read as two halves of one drum. */
function kColor(theme: Theme): Color {
  return new Color(theme.accent.cyan).lerp(new Color(theme.accent.cobalt), 0.42);
}

interface DrumLayout {
  pos: [number, number][];
  r: number;
  h: number;
}

/** G drums: one centred drum, one ring, or two rings once a single ring gets too crowded. */
function drumLayout(G: number, scale = 1): DrumLayout {
  if (G <= 1) return { pos: [[0, 0]], r: 1.45 * scale, h: 1.35 };
  const rings: [number, number][] = G <= 12 ? [[G, 1.85 * scale]] : [[Math.round(G * 0.6), 2.2 * scale], [G - Math.round(G * 0.6), 1.3 * scale]];
  let r = 0.72 * scale;
  const pos: [number, number][] = [];
  rings.forEach(([n, R], ri) => {
    r = Math.min(r, (0.6 * Math.PI * R) / n);
    for (let i = 0; i < n; i++) {
      const a = ((i + ri * 0.5) / n) * Math.PI * 2;
      pos.push([Math.cos(a) * R, Math.sin(a) * R]);
    }
  });
  return { pos, r, h: G > 12 ? 2.0 : 1.6 };
}

/**
 * Layout for G of H heads where every drum holds one KV head's cache. The radius is set by seating
 * the group of balls: (H/G)^⅓ off the one-drum-per-head size, capped by the ring spacing. The height
 * then shrinks so each drum keeps the volume of one MHA drum (h = h_H·(r_H/r)²), so the total drum
 * volume tracks G like the KV cache does (32 → 8 KV heads reads 4× smaller). Heights are clamped
 * to [MIN_DRUM_H, h_H] so a heavily grouped drum stays a drum, not a wafer; once the floor binds the
 * radius shrinks instead (r = r_H·√(h_H / MIN_DRUM_H)), so the volume keeps tracking G.
 */
function kvLayout(H: number, G: number, scale: number, ctx: VisualBuildContext, h?: number): DrumLayout {
  const lay = drumLayout(G, scale);
  const ref = drumLayout(H, scale);
  const hRef = h ?? ref.h;
  lay.r = Math.min(lay.r, ref.r * Math.cbrt(H / Math.max(1, G)));
  const hMin = Math.min(MIN_DRUM_H, hRef);
  const hVol = hRef * (ref.r / lay.r) ** 2;
  if (hVol < hMin) lay.r = ref.r * Math.sqrt(hRef / hMin);
  lay.h = Math.min(hRef, Math.max(hMin, hVol)) * headDimScale(ctx);
  return lay;
}

interface TokenTrack {
  /** Tokens on the track. */
  T: number;
  /** Angle between neighbouring token slots (T tokens plus a one-slot gap marking the sequence start). */
  step: number;
  /** Angle of token t: a token at φ sits at (cos φ, −sin φ)·R, running round from the gap at the back. */
  phi(t: number): number;
  /** The query token this frame: walks the sequence with the phase flow, held mid-sequence under reduced motion. */
  query(a: Anim): number;
  /** Lights the query and the `reach` tokens ending at it (reach ≥ T: the whole causal past); the rest stay masked. */
  update(a: Anim, q: number, reach: number): void;
}

/**
 * The causal token track every attention tray shares: T cream beads on a bone washer, in sequence
 * order from a one-slot gap at the back. One bead is the current query (raised, in the phase colour);
 * the beads before it in reach are its causal past, lifted a little and tinted with the phase colour
 * (forward colour on the forward pass, backward colour on the backward pass), with a soft glint
 * running past → query on forward (values gathered into the query) and query → past on backward
 * (gradients returned to K and V). The beads after it, and for SWA everything outside the window,
 * stay masked slate at rest height: masked, never moved. The lit tint (query included) scales with
 * the activity, so the track stays quiet while paused; the query keeps its lift so it still reads.
 */
function tokenTrack(kit: Kit, R: number, base: number, halfW = 0.11): TokenTrack {
  const T = kit.low ? 24 : 36;
  const step = TAU / (T + 1);
  const PHI0 = Math.PI / 2; // the gap sits at the back (−z), away from the layer camera
  const trackY = base + 0.09;
  const track = mesh(kit, washerGeo(kit, R - halfW, R + halfW, 0.16, 0.06), clayMat(kit, CLAY.bone), 'token-track');
  track.position.y = trackY;
  kit.root.add(track);
  const ballR = Math.min(0.13, 0.42 * R * step);
  const tokens = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), T, 'tokens');
  kit.root.add(tokens);
  const restY = trackY + 0.08 + ballR * 0.9;
  const REST_Q = Math.round(0.68 * (T - 1));
  const cream = new Color(CREAM), masked = maskedTokenColor(), paint = new Color(), tmp = new Color();
  const phi = (t: number) => PHI0 + (t + 1) * step;
  return {
    T,
    step,
    phi,
    query: (a) => (reducedMotion() ? REST_Q : Math.min(T - 1, Math.floor(fract(a.flow * 0.08) * T))),
    update(a, q, reach) {
      const still = reducedMotion();
      phasePaint(paint, a);
      const lo = Math.max(0, q - Math.max(1, Math.round(reach)) + 1);
      const glint = still ? -1e3 : lo - 0.5 + fract(a.flow * 0.7) * (q - lo + 1);
      const lit = 0.2 + 0.45 * a.activity;
      const litQ = 0.45 + 0.55 * a.activity;
      for (let t = 0; t < T; t++) {
        const p = phi(t);
        let lift = 0;
        if (t === q) {
          lift = 0.1;
          tmp.copy(cream).lerp(paint, litQ);
        } else if (t >= lo && t < q) {
          const g = cosBump(t - glint, 1.6) * a.activity;
          lift = 0.04 + 0.04 * g;
          tmp.copy(cream).lerp(paint, Math.min(1, lit + 0.35 * g));
        } else tmp.copy(masked);
        setTRS(tokens, t, Math.cos(p) * R, restY + lift, -Math.sin(p) * R, 0, 0, 0, ballR);
        setColor(tokens, t, tmp);
      }
      commit(tokens, true);
    },
  };
}

interface TwoTone {
  /** Places drum g with its bottom (bias trim included) at y0; returns the drum's top. */
  place(g: number, x: number, y0: number, z: number, bandColor: Color): number;
  commit(): void;
}

/** Instanced two-tone K/V drums: V (cyan) below, K (cyan-cobalt) above, a collar at the seam. */
function twoToneDrums(kit: Kit, G: number, r: number, h: number, bias: boolean, names = 'kv'): TwoTone {
  const { theme } = kit;
  const half = h / 2;
  const bevel = Math.min(0.07, r * 0.3, half * 0.4);
  const v = instanced(kit, puckGeo(kit, r, half, bevel), clayMat(kit, theme.accent.cyan, { roughness: 0.7 }), G, `${names}-v`);
  const k = instanced(kit, puckGeo(kit, r, half, bevel), clayMat(kit, kColor(theme), { roughness: 0.7 }), G, `${names}-k`);
  const bandH = Math.min(0.12, h * 0.09);
  const bands = instanced(kit, puckGeo(kit, r * 1.07, bandH, bandH * 0.45), instanceClay(kit, { roughness: 0.6 }), G, `${names}-bands`);
  kit.root.add(v, k, bands);
  let trim: InstancedMesh | null = null;
  if (bias) {
    // QKV bias: an amber-gold trim puck under each drum (the bias vectors added to Q, K and V).
    trim = instanced(kit, puckGeo(kit, r * 1.12, BIAS_H, BIAS_H * 0.4), clayMat(kit, theme.accent.gold, { roughness: 0.6 }), G, 'qkv-bias');
    kit.root.add(trim);
  }
  const bh = bias ? BIAS_H : 0;
  return {
    place(g, x, y0, z, bandColor) {
      if (trim) setTRS(trim, g, x, y0 + BIAS_H / 2, z);
      setTRS(v, g, x, y0 + bh + half / 2, z);
      setTRS(k, g, x, y0 + bh + half * 1.5, z);
      setTRS(bands, g, x, y0 + bh + half, z);
      setColor(bands, g, bandColor);
      return y0 + bh + h;
    },
    commit() {
      commit(v);
      commit(k);
      commit(bands, true);
      if (trim) commit(trim);
    },
  };
}

interface DrumSet {
  update(a: Anim): void;
}

/**
 * KV drums carrying their query heads. Head h reads KV group ⌊h·G/H⌋ (the same rule as the micro
 * mapping), so the number of balls per drum is the group size. A sweep driven by the phase flow
 * lifts each drum, paints its collar in the phase colour and ripples a pulse across the balls it
 * carries one after another: the K/V broadcast to every query head of the group.
 */
function kvDrums(kit: Kit, base: number, H: number, G: number, layout: DrumLayout, bias: boolean): DrumSet {
  const { pos, r, h } = layout;
  const drums = twoToneDrums(kit, G, r, h, bias);
  const groups: number[][] = Array.from({ length: G }, () => []);
  for (let q = 0; q < H; q++) groups[Math.min(G - 1, Math.floor((q * G) / H))].push(q);
  const maxK = Math.max(...groups.map((g) => g.length));
  const ballR = ballLayout(maxK, r).r;
  const balls = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), H, 'q-heads');
  // Per-ball world (x, z), group, ripple peak (sweep offset) and angle around the diorama.
  const bx = new Float32Array(H), bz = new Float32Array(H), bg = new Int32Array(H), bPeak = new Float32Array(H), bAng = new Float32Array(H);
  groups.forEach((members, g) => {
    const { pts } = ballLayout(members.length, r);
    members.forEach((q, k) => {
      bx[q] = pos[g][0] + pts[k][0];
      bz[q] = pos[g][1] + pts[k][1];
      bg[q] = g;
      // The pulse reaches the group's balls in turn while the sweep crosses the drum.
      bPeak[q] = members.length > 1 ? -0.55 + (1.1 * (k + 0.5)) / members.length : 0;
      bAng[q] = Math.atan2(bz[q], bx[q]);
    });
  });
  const dAng = pos.map(([x, z]) => Math.atan2(z, x));
  const cream = new Color(CREAM), band = new Color(CLAY.boneLight), paint = new Color(), tmp = new Color();
  const lift = new Float32Array(G), sweep = new Float32Array(G), top = new Float32Array(G);
  kit.root.add(balls);
  const update = (a: Anim) => {
    const cursor = a.flow * 0.9;
    phasePaint(paint, a);
    for (let g = 0; g < G; g++) {
      sweep[g] = angDiff(cursor, dAng[g]);
      const w = G === 1 ? 0 : cosBump(sweep[g], 0.9) * a.activity;
      lift[g] = 0.16 * w;
      top[g] = drums.place(g, pos[g][0], base + lift[g], pos[g][1], tmp.copy(band).lerp(paint, Math.max(w, G === 1 ? 0.35 * a.activity : 0)));
    }
    for (let q = 0; q < H; q++) {
      const g = bg[q];
      const pulse = (G === 1 ? cosBump(angDiff(bAng[q], cursor), 0.7) : cosBump(sweep[g] - bPeak[q], 0.32)) * a.activity;
      const y = top[g] + ballR * 0.85 + 0.12 * pulse + 0.025 * Math.sin(a.t * 2.2 + q * 0.9);
      setTRS(balls, q, bx[q], y, bz[q], 0, 0, 0, ballR * (1 + 0.12 * pulse));
      setColor(balls, q, tmp.copy(cream).lerp(paint, Math.min(1, 0.25 * (lift[g] / 0.16) + 0.45 * pulse)));
    }
    drums.commit();
    commit(balls, true);
  };
  return { update };
}

function headsOnKv(params: Params, theme: Theme, ctx: VisualBuildContext, name: string, kvHeads: (H: number) => number): VisualHandle {
  const kit = createKit(theme, ctx, name);
  const H = headCount(kit);
  const G = Math.max(1, Math.min(kvHeads(H), H));
  const base = diorama(kit, theme.accent.teal);
  const set = kvDrums(kit, base, H, G, kvLayout(H, G, DRUM_SCALE, ctx), bool(params, 'qkvBias', false));
  const track = tokenTrack(kit, TRACK_R, base);
  const update = (a: Anim) => {
    set.update(a);
    track.update(a, track.query(a), track.T);
  };
  update(kit.anim);
  return finishKit(kit, { radius: BLOCK_R, halo: HALO(theme), update });
}

/** MHA: one slim two-tone KV drum per query head (a forest of H drums, each topped by its own ball). */
export function buildMha(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return headsOnKv(params, theme, ctx, 'mha', (H) => H);
}

/**
 * GQA: `numKvHeads` two-tone KV drums in one or two rings, each carrying the cluster of query heads
 * that shares it. Fewer KV heads → fewer, wider but shorter drums of one KV head's volume each: the
 * total drum volume, like the KV cache, falls ∝ numKvHeads.
 */
export function buildGqa(params: Params, theme: Theme, ctx: VisualBuildContext, forceKv?: number): VisualHandle {
  return headsOnKv(params, theme, ctx, forceKv === 1 ? 'mqa' : 'gqa', (H) => Math.min(forceKv ?? num(params, 'numKvHeads', 8, 1, 1024), H));
}

/** MQA crown: the canopy ring the query heads sit on (inner / outer radius), wide like the MHA / GQA drum rings. */
const MQA_CROWN_IN = 1.3;
const MQA_CROWN_OUT = 2.05;

/**
 * MQA: one shared two-tone K/V core in the middle under a wide bone canopy ring held on spokes.
 * Every query head sits on the canopy's rim and reads the same core; phase-coloured ripples expand
 * outward from the core to the heads on the forward pass (the one K/V broadcast to every head) and
 * run back inward on the backward pass (every head's gradient summed into the shared K/V), and the
 * sweep lifts the heads one by one. The core takes the MHA / GQA drum radius (`kvLayout`), so the one
 * shared cache still reads smallest of the three, while the crown spans the tray inside the token
 * track like their rings.
 */
export function buildMqa(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mqa');
  const H = headCount(kit);
  const bias = bool(params, 'qkvBias', false);
  const base = diorama(kit, theme.accent.teal);
  const coreR = Math.min(0.75, Math.max(0.5, kvLayout(H, 1, 1, ctx).r));
  const h = 1.75 * headDimScale(ctx);
  const core = twoToneDrums(kit, 1, coreR, h, bias, 'kv-core');
  const R = MQA_CROWN_OUT, rIn = MQA_CROWN_IN;
  const canopyH = 0.12;
  const coreTop = base + h + (bias ? BIAS_H : 0);
  const canopyY = coreTop - canopyH / 2 - 0.04;
  const canopy = mesh(kit, washerGeo(kit, rIn, R, canopyH, 0.05), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), 'kv-canopy');
  canopy.position.y = canopyY;
  kit.root.add(canopy);
  // Spokes from the core's K puck out under the canopy ring (tucked a little into both ends).
  const SPOKES = kit.low ? 4 : 6;
  const s0 = coreR - 0.04, s1 = rIn + 0.14;
  const spokeLen = s1 - s0;
  const spokes = instanced(kit, roundedBoxGeo(kit, spokeLen, 0.08, 0.11, 0.03), clayMat(kit, CLAY.bone, { roughness: 0.85 }), SPOKES, 'canopy-spokes');
  for (let i = 0; i < SPOKES; i++) {
    const ang = (i / SPOKES) * Math.PI * 2 + Math.PI / SPOKES;
    const rm = (s0 + s1) / 2;
    setTRS(spokes, i, Math.cos(ang) * rm, canopyY - 0.03, Math.sin(ang) * rm, 0, -ang, 0);
  }
  commit(spokes);
  kit.root.add(spokes);
  // Query heads on the canopy rim.
  const ringR = (R + rIn) / 2;
  const ballR = Math.min(0.17, (0.42 * 2 * Math.PI * ringR) / H, (R - rIn) * 0.45);
  const balls = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), H, 'q-heads');
  kit.root.add(balls);
  // Ripples: flat rings between the core and the query ring. t runs 0 → 1 with the flow, so they
  // expand core → heads on the forward pass and, as the flow runs backward, contract heads → core.
  const RIPPLES = 3;
  const ripGeo = kit.bag.add(new TorusGeometry(1, 0.022, kit.seg(8, 6), kit.seg(64, 32)));
  const ripples = instanced(kit, ripGeo, instanceClay(kit, { roughness: 0.6 }), RIPPLES, 'kv-ripples');
  kit.root.add(ripples);
  const cream = new Color(CREAM), idle = new Color(CLAY.boneLight), paint = new Color(), tmp = new Color();
  const canopyTop = canopyY + canopyH / 2;
  const track = tokenTrack(kit, TRACK_R, base);
  const update = (a: Anim) => {
    const cursor = a.flow * 0.9;
    phasePaint(paint, a);
    let atCore = 0;
    for (let i = 0; i < RIPPLES; i++) {
      const t = fract(a.flow * 0.45 + i / RIPPLES);
      const rr = coreR + 0.04 + (ringR - coreR - 0.04) * t;
      setTRS(ripples, i, 0, canopyTop + 0.025, 0, Math.PI / 2, 0, 0, rr, rr, 1);
      // Brightest at the core end: leaving it on forward, arriving into it on backward.
      setColor(ripples, i, tmp.copy(idle).lerp(paint, (0.9 - 0.55 * t) * a.activity));
      atCore = Math.max(atCore, Math.exp(-(t * t) * 60));
    }
    commit(ripples, true);
    track.update(a, track.query(a), track.T);
    core.place(0, 0, base, 0, tmp.copy(idle).lerp(paint, (0.3 + 0.5 * atCore) * a.activity));
    core.commit();
    for (let q = 0; q < H; q++) {
      const ang = (q / H) * Math.PI * 2;
      const w = cosBump(angDiff(ang, cursor), 0.7) * a.activity;
      const y = canopyTop + ballR * 0.85 + 0.12 * w + 0.02 * Math.sin(a.t * 2 + q);
      setTRS(balls, q, Math.cos(ang) * ringR, y, Math.sin(ang) * ringR, 0, 0, 0, ballR);
      setColor(balls, q, tmp.copy(cream).lerp(paint, 0.45 * w));
    }
    commit(balls, true);
  };
  update(kit.anim);
  return finishKit(kit, { radius: BLOCK_R, halo: HALO(theme), update });
}

/**
 * MLA: an hourglass of stacked clay slabs. Wide cyan slabs narrow (down-projection W_DKV) to a
 * small ultraviolet latent puck on a gold cache tray (radius ∝ log kvLoraRank, the narrowest part of
 * the stack), then a violet slab and two half discs widen back out: W_UK (magenta, radius ∝ √nope
 * head dim) and W_UV (violet, ∝ √v head dim). With a query latent (`qLoraRank` > 0) a teal c_Q waist
 * (same log scale as the latent) and a pale W_UQ platter carry the query heads. A rose rod
 * (thickness ∝ √ropeHeadDim) rises in one gentle outward arc up the outside of the hourglass from
 * the input slab to the top, a gold rider threaded on it: the decoupled RoPE key, bypassing the
 * latent (absent when ropeHeadDim = 0). The cache tray holds exactly what DeepSeek-V2 caches per
 * token: the latent c_KV and, as a small rose stub beside it (height ∝ √(d_R/d_c)), the shared RoPE
 * key k_R; the up-projections above it are recomputed every step. The shared causal token track
 * runs round the plinth rim outside the input slab.
 */
/**
 * Waist radius for a low-rank latent of `rank` dims: 0.1 + 0.055·log₂(rank/16), floored at 0.15.
 * d_c = 512 gives 0.38 against the 1.25 / 1.15 slabs either side, so the latent is clearly the waist.
 */
function latentR(rank: number, max: number): number {
  return Math.min(max, Math.max(0.15, 0.1 + 0.055 * Math.log2(Math.max(1, rank) / 16)));
}

export function buildMla(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mla');
  const rank = num(params, 'kvLoraRank', 512, 8, 8192);
  const qRank = num(params, 'qLoraRank', 1536, 0, 65536);
  const ropeDim = num(params, 'ropeHeadDim', 64, 0, 1024);
  const nopeDim = num(params, 'nopeHeadDim', 128, 1, 2048);
  const vDim = num(params, 'vHeadDim', 128, 1, 2048);
  const rc = latentR(rank, 0.5);
  const rUk = Math.min(2.25, Math.max(1.1, 1.8 * Math.sqrt(nopeDim / 128)));
  const rUv = Math.min(2.25, Math.max(1.1, 1.8 * Math.sqrt(vDim / 128)));
  let y = diorama(kit, null);
  // Each tier is one or more meshes sharing a height; the lift wave moves a tier as a unit.
  const tiers: { parts: Mesh[]; y: number }[] = [];
  const tier = (h: number, parts: [BufferGeometry, string | Color, string?][]) => {
    const cy = y + h / 2;
    const meshes = parts.map(([geo, color, name]) => {
      const m = mesh(kit, geo, clayMat(kit, color, { roughness: 0.75 }), name);
      m.position.y = cy;
      kit.root.add(m);
      return m;
    });
    tiers.push({ parts: meshes, y: cy });
    y += h;
  };
  for (const r of [2.45, 1.85, 1.25]) tier(0.26, [[puckGeo(kit, r, 0.26, 0.08), theme.accent.cyan]]);
  // With a decoupled RoPE key the tray widens to seat the cached k_R stub beside the latent.
  const stubR = 0.12;
  tier(0.12, [[puckGeo(kit, rc + 0.24 + (ropeDim > 0 ? 2 * stubR : 0), 0.12, 0.05), theme.accent.gold, 'kv-cache']]);
  tier(0.5, [[puckGeo(kit, rc, 0.5, Math.min(0.12, rc * 0.3)), theme.accent.ultraviolet, 'latent']]);
  if (ropeDim > 0) {
    // k_R: one d_R-wide RoPE key per token, shared by every head and cached next to c_KV.
    const hR = Math.min(0.5, Math.max(0.12, 0.5 * Math.sqrt(ropeDim / rank)));
    const geo = puckGeo(kit, stubR, hR, 0.04);
    geo.translate(0, -(0.5 - hR) / 2, 0); // bottom flush with the latent's, on the tray
    const stub = mesh(kit, geo, clayMat(kit, theme.accent.rose, { roughness: 0.7 }), 'k-rope-cache');
    const lt = tiers[tiers.length - 1];
    // Toward the layer camera (front right), on the tray rim beside the latent.
    const sr = rc + 0.08 + stubR;
    stub.position.set(sr * 0.5, lt.y, sr * 0.866);
    kit.root.add(stub);
    lt.parts.push(stub);
  }
  tier(0.26, [[puckGeo(kit, 1.15, 0.26, 0.08), theme.accent.violet]]);
  // The two up-projections share a tier as half discs, each sized by the head dim it produces.
  tier(0.3, [
    [sectorGeo(kit, rUk, 0.3, Math.PI, 0), theme.accent.magenta, 'w-uk'],
    [sectorGeo(kit, rUv, 0.3, Math.PI, Math.PI), theme.accent.violet, 'w-uv'],
  ]);
  let ringR = 1.55;
  if (qRank > 0) {
    // Query low-rank path: a teal c_Q waist (radius ∝ log₂ qLoraRank, the latent's scale) under the W_UQ platter.
    const rq = latentR(qRank, 0.62);
    tier(0.2, [[puckGeo(kit, rq, 0.2, 0.06), new Color(theme.accent.teal).lerp(new Color(theme.accent.cyan), 0.3), 'c-q']]);
    tier(0.1, [[puckGeo(kit, 1.75, 0.1, 0.04), new Color(theme.accent.cyan).lerp(new Color(CLAY.boneLight), 0.55), 'w-uq']]);
    ringR = 1.45;
  }
  const topY = y;
  // Query heads in a ring over the top tier: every head reads K from one half and V from the other.
  const H = headCount(kit);
  const ring = ballLayout(H, ringR, 0.15);
  const balls = instanced(kit, ballGeo(kit), instanceClay(kit, { roughness: 0.55 }), H, 'q-heads');
  kit.root.add(balls);
  // Decoupled RoPE key: a rose rod in one gentle outward arc up the outside of the hourglass, from
  // the wide input slab's top to above the up-projections, bypassing the latent waist.
  let rod: ReturnType<typeof arcCurve> | null = null;
  let rider: Mesh | null = null;
  if (ropeDim > 0) {
    const ang = 0.5; // right of the stack as the layer camera sees it, clear of the k_R stub
    const out = new Vector3(Math.cos(ang), 0, Math.sin(ang));
    const rEnd = Math.min(2.45, Math.max(rUk, rUv, qRank > 0 ? 1.75 : 1.15) + 0.2);
    const a0 = out.clone().multiplyScalar(2.15).setY(tiers[0].y + 0.13);
    const a1 = out.clone().multiplyScalar(rEnd).setY(topY + 0.05);
    rod = arcCurve(a0, a1, 0.22, out);
    const tubeR = Math.min(0.095, Math.max(0.04, 0.07 * Math.sqrt(ropeDim / 64)));
    const pipe = mesh(kit, new TubeGeometry(rod, kit.seg(40, 16), tubeR, kit.seg(10, 6), false), clayMat(kit, theme.accent.rose, { roughness: 0.7 }), 'rope-key');
    kit.root.add(pipe);
    rider = new Mesh(ballGeo(kit), clayMat(kit, theme.accent.gold, { roughness: 0.55 }));
    rider.name = 'rope-rider';
    rider.scale.setScalar(Math.max(0.1, tubeR * 2.1)); // a bead threaded on the rod
    kit.root.add(rider);
  }
  const track = tokenTrack(kit, 2.74, PLINTH_TOP, 0.1);
  const cream = new Color(CREAM), paint = new Color(), tmp = new Color(), p = new Vector3();
  const n = tiers.length;
  const update = (a: Anim) => {
    // A lift wave runs up the stack on the forward pass and down it on the backward pass.
    const wave = fract(a.flow * 0.35) * (n + 2) - 1;
    let topW = 0;
    tiers.forEach((t, i) => {
      const w = cosBump(i - wave, 1.4) * a.activity;
      for (const m of t.parts) m.position.y = t.y + 0.07 * w;
      if (i === n - 1) topW = w;
    });
    phasePaint(paint, a);
    for (let q = 0; q < H; q++) {
      const [x, z] = ring.pts[q];
      setTRS(balls, q, x, topY + 0.07 * topW + ring.r * 0.85 + 0.02 * Math.sin(a.t * 2 + q), z, 0, 0, 0, ring.r);
      setColor(balls, q, tmp.copy(cream).lerp(paint, 0.5 * topW));
    }
    commit(balls, true);
    if (rod && rider) rider.position.copy(rod.getPoint(fract(a.flow * 0.22), p));
    track.update(a, track.query(a), track.T);
  };
  update(kit.anim);
  return finishKit(kit, { radius: BLOCK_R, halo: HALO(theme), update });
}

/**
 * Interleaved local/global stacks: whether layer ℓ (0-based) is a global (full-causal) layer when a
 * fraction `localFraction` of the layers use the sliding window. Global layers are spread evenly
 * (ℓ is global when ⌊(ℓ+1)·g⌋ > ⌊ℓ·g⌋, g = 1 − f), so f = 5/6 gives Gemma-3's 5 local : 1 global
 * and f = 1/2 Gemma-2's alternation; f = 1 is plain SWA (never global).
 */
export function swaLayerIsGlobal(layer: number, localFraction: number): boolean {
  const g = 1 - Math.min(1, Math.max(0, localFraction));
  if (g <= 1e-6) return false;
  return Math.floor((layer + 1) * g + 1e-9) > Math.floor(layer * g + 1e-9);
}

/** Layer-pattern pips the SWA diorama shows (one block of consecutive layers). */
const SWA_PIPS = 8;

/**
 * SWA: the shared causal token track, with a gold cradle under the window. The query token walks the
 * sequence with the phase flow exactly as on the MHA / GQA / MQA trays, but only the last W tokens up
 * to and including it (W = window / seqLen of the track) light in the phase colour; every other token
 * stays masked grey at rest height. In training nothing is evicted: the tokens before the window
 * are simply masked for this query, the same way the tokens after it are. The cradle spans exactly
 * the lit tokens (clipped at the start of the sequence) and slides with the query. The `numKvHeads`
 * two-tone KV drums stand small in the middle carrying their query heads, so the family reads the
 * same while the window and track dominate. With interleaved local/global layers
 * (`localLayerFraction` < 1) each training step shows the next layer of the pattern: on a global
 * layer the cradle (built from arc segments) widens to the whole track and the whole causal past
 * lights; on a local one it narrows back to the window. A row of pips at the front of the tray spells
 * out the pattern of the current block of layers (gold = global, teal = local), the layer on show
 * raised and phase-tinted.
 */
export function buildSwa(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'swa');
  const seqLen = Math.max(1, ctx.config.training.seqLen || 8192);
  const window = num(params, 'window', 4096, 1, 1e8);
  const frac = Math.min(1, Math.max(0.04, window / seqLen));
  const f = num(params, 'localLayerFraction', 1, 0, 1);
  const interleaved = f < 1 && frac < 1;
  const nLayers = Math.max(1, ctx.config.model.nLayers || 32);
  const base = diorama(kit, theme.accent.teal);
  const track = tokenTrack(kit, TRACK_R, base);
  const { T, step } = track;
  // Window in tokens (the query included); W ≥ L is plain causal attention over the whole track.
  const wTok = frac >= 1 ? T : Math.max(1, Math.min(T, Math.round(frac * T)));
  const trackY = base + 0.09;
  // TorusGeometry arcs start on +x and run toward −z once laid flat, so a piece rotated by ψ covers
  // φ ∈ [ψ, ψ + piece], matching the track's tokens at (cos φ, −sin φ). The cradle is NP equal arc
  // pieces fanned (overlapping where needed) across the current span, so it can widen smoothly.
  const NP = kit.low ? 24 : 48;
  const piece = TAU / NP;
  const cradleGeo = kit.bag.add(new TorusGeometry(TRACK_R, 0.17, kit.seg(12, 6), Math.max(2, Math.ceil(kit.seg(96, 32) / NP) + 1), piece));
  cradleGeo.rotateX(-Math.PI / 2);
  const cradle = instanced(kit, cradleGeo, clayMat(kit, theme.accent.gold, { roughness: 0.7 }), NP, 'window-cradle');
  kit.root.add(cradle);
  // KV drums with their query heads, scaled to stand small inside the track.
  const H = headCount(kit);
  const G = Math.max(1, Math.min(num(params, 'numKvHeads', 8, 1, 1024), H, 16));
  const set = kvDrums(kit, base, H, G, kvLayout(H, G, 0.62, ctx, 1.3), false);
  // Layer pattern pips on an arc at the front of the tray, between the drums and the track.
  let pips: InstancedMesh | null = null;
  const PIP_R = 1.92, PIP_ARC = 1.0;
  const pipAng = (k: number) => -Math.PI / 2 - PIP_ARC / 2 + (PIP_ARC * (k + 0.5)) / SWA_PIPS;
  if (interleaved) {
    pips = instanced(kit, puckGeo(kit, 0.075, 1, 0.03), instanceClay(kit, { roughness: 0.65 }), SWA_PIPS, 'layer-pattern');
    kit.root.add(pips);
  }
  const paint = new Color(), tmp = new Color();
  const pipLocal = new Color(theme.accent.teal), pipGlobal = new Color(theme.accent.gold);
  let span = -1;
  const update = (a: Anim) => {
    const still = reducedMotion();
    // Interleaved stacks: one layer of the pattern per training step (reduced motion holds layer 0, local).
    const layer = interleaved && !still ? ((a.stepIndex % nLayers) + nLayers) % nLayers : 0;
    const global = interleaved && swaLayerIsGlobal(layer, f);
    const q = track.query(a);
    const reach = global ? T : wTok;
    // The cradle covers exactly the lit tokens: the window ending at the query, clipped at the start
    // of the sequence. A global layer (or W ≥ L) spans the whole causal past, never the masked future.
    const goal = Math.min(reach, q + 1) * step;
    const ease = still || a.dt <= 0 || span < 0 ? 1 : Math.min(1, a.dt * 5);
    span += (goal - span) * ease;
    if (Math.abs(goal - span) < 1e-3) span = goal;
    const head = track.phi(q) + step / 2 - span; // trailing edge; the query sits at the leading edge
    const n = Math.min(NP, Math.max(1, Math.ceil(span / piece - 1e-6)));
    for (let k = 0; k < NP; k++) {
      if (k < n) {
        const start = n === 1 ? head + Math.max(0, (span - piece) / 2) : head + ((span - piece) * k) / (n - 1);
        setTRS(cradle, k, 0, trackY + 0.02, 0, 0, start, 0);
      } else setTRS(cradle, k, 0, trackY + 0.02, 0, 0, 0, 0, 0);
    }
    commit(cradle);
    track.update(a, q, reach);
    phasePaint(paint, a);
    if (pips) {
      const l0 = layer - (layer % SWA_PIPS);
      for (let k = 0; k < SWA_PIPS; k++) {
        const g = swaLayerIsGlobal(l0 + k, f);
        const cur = l0 + k === layer;
        const ph = (g ? 0.2 : 0.11) + (cur ? 0.08 : 0);
        const ang = pipAng(k);
        setTRS(pips, k, Math.cos(ang) * PIP_R, base + ph / 2 + (cur ? 0.04 : 0), -Math.sin(ang) * PIP_R, 0, 0, 0, 1, ph, 1);
        setColor(pips, k, cur ? tmp.copy(g ? pipGlobal : pipLocal).lerp(paint, 0.45 * a.activity) : g ? pipGlobal : pipLocal);
      }
      commit(pips, true);
    }
    set.update(a);
  };
  update(kit.anim);
  return finishKit(kit, { radius: BLOCK_R, halo: HALO(theme), update });
}
