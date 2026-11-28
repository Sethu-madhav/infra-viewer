import { type BufferGeometry, Color, Mesh, TorusGeometry, TubeGeometry, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { CLAY } from '../theme';
import { createKit, finishKit, type Anim, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { helixCurve } from '../lib/geo';
import { mesh } from '../lib/meshes';
import { num } from '../lib/params';
import { angDiff, ballGeo, ballLayout, bump, CREAM, diorama, fract, phasePaint, puckGeo, sectorGeo, washerGeo } from './clay-attn';

/**
 * Attention dioramas (layer view). Every variant shares one vocabulary so they compare at a glance:
 * a bone plinth and a teal tray, cyan KV drums (one per KV head) and cream balls (one per query
 * head) sitting on the drum whose K/V they read. MHA, GQA and MQA differ only in how many drums
 * carry the balls; MLA and SWA swap the drums for their own mechanism (a latent bottleneck, a
 * sliding window on a token track). Motion is a phase-coloured sweep that lifts the part it passes.
 */

const BLOCK_R = 3.1;
const HALO = (theme: Theme) => ({ radius: 3.2, y: -2.57, color: theme.accent.cyan });

function headCount(kit: Kit): number {
  return Math.max(1, Math.min(kit.ctx.config.model.nHeads || 16, kit.low ? 16 : 32));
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

interface DrumSet {
  update(a: Anim): void;
}

/**
 * KV drums carrying their query heads. Head h reads KV group ⌊h·G/H⌋ (the same rule as the micro
 * mapping), so the number of balls per drum is the group size. A sweep driven by the phase flow
 * lifts each drum and its balls in turn and paints the drum's band in the phase colour.
 */
function kvDrums(kit: Kit, base: number, H: number, G: number, layout: DrumLayout, drumColor: string): DrumSet {
  const { pos, r, h } = layout;
  const drums = instanced(kit, puckGeo(kit, r, h, Math.min(0.09, r * 0.3)), clayMat(kit, drumColor, { roughness: 0.7 }), G, 'kv-drums');
  const bandH = Math.min(0.14, h * 0.1);
  const bands = instanced(kit, puckGeo(kit, r * 1.06, bandH, bandH * 0.45), clayMat(kit, '#ffffff', { roughness: 0.6 }), G, 'kv-bands');
  const groups: number[][] = Array.from({ length: G }, () => []);
  for (let q = 0; q < H; q++) groups[Math.min(G - 1, Math.floor((q * G) / H))].push(q);
  const maxK = Math.max(...groups.map((g) => g.length));
  const lay = ballLayout(maxK, r);
  const ballR = lay.r;
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, '#ffffff', { roughness: 0.55 }), H, 'q-heads');
  // Per-ball world (x, z), group and angle around the diorama (for the MQA sweep over one drum).
  const bx = new Float32Array(H), bz = new Float32Array(H), bg = new Int32Array(H), bAng = new Float32Array(H);
  groups.forEach((members, g) => {
    const { pts } = ballLayout(members.length, r);
    members.forEach((q, k) => {
      bx[q] = pos[g][0] + pts[k][0];
      bz[q] = pos[g][1] + pts[k][1];
      bg[q] = g;
      bAng[q] = Math.atan2(bz[q], bx[q]);
    });
  });
  const dAng = pos.map(([x, z]) => Math.atan2(z, x));
  const cream = new Color(CREAM), band = new Color(CLAY.boneLight), paint = new Color(), tmp = new Color();
  const lift = new Float32Array(G);
  kit.root.add(drums, bands, balls);
  const update = (a: Anim) => {
    const cursor = a.flow * 0.9;
    phasePaint(paint, a);
    for (let g = 0; g < G; g++) {
      const w = G === 1 ? 0 : bump(angDiff(dAng[g], cursor), 0.9) * a.activity;
      lift[g] = 0.16 * w;
      const y = base + h / 2 + lift[g];
      setTRS(drums, g, pos[g][0], y, pos[g][1]);
      setTRS(bands, g, pos[g][0], y + h * 0.22, pos[g][1]);
      setColor(bands, g, tmp.copy(band).lerp(paint, Math.max(w, G === 1 ? 0.35 * a.activity : 0)));
    }
    for (let q = 0; q < H; q++) {
      const g = bg[q];
      const w = G === 1 ? bump(angDiff(bAng[q], cursor), 0.7) * a.activity : lift[g] / 0.16;
      const y = base + h + lift[g] + ballR * 0.85 + 0.12 * (G === 1 ? w : 0) + 0.025 * Math.sin(a.t * 2.2 + q * 0.9);
      setTRS(balls, q, bx[q], y, bz[q], 0, 0, 0, ballR);
      setColor(balls, q, tmp.copy(cream).lerp(paint, 0.45 * w));
    }
    commit(drums);
    commit(bands, true);
    commit(balls, true);
  };
  return { update };
}

function headsOnKv(theme: Theme, ctx: VisualBuildContext, name: string, kvHeads: (H: number) => number): VisualHandle {
  const kit = createKit(theme, ctx, name);
  const H = headCount(kit);
  const G = Math.max(1, Math.min(kvHeads(H), H));
  const base = diorama(kit, theme.accent.teal);
  const set = kvDrums(kit, base, H, G, drumLayout(G), theme.accent.cyan);
  set.update(kit.anim);
  return finishKit(kit, { radius: BLOCK_R, halo: HALO(theme), update: (a) => set.update(a) });
}

/** MHA: one slim KV column per query head (a forest of H columns, each topped by its own ball). */
export function buildMha(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return headsOnKv(theme, ctx, 'mha', (H) => H);
}

/** GQA: `numKvHeads` KV drums in a ring, each carrying the cluster of query heads that shares it. */
export function buildGqa(params: Params, theme: Theme, ctx: VisualBuildContext, forceKv?: number): VisualHandle {
  return headsOnKv(theme, ctx, forceKv === 1 ? 'mqa' : 'gqa', (H) => Math.min(forceKv ?? num(params, 'numKvHeads', 8, 1, 1024), H, 16));
}

/** MQA: a single wide KV drum carrying every query head; the sweep lifts the heads one by one. */
export function buildMqa(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return headsOnKv(theme, ctx, 'mqa', () => 1);
}

/**
 * MLA: an hourglass of stacked clay slabs. Wide cyan slabs narrow (down-projection W_DKV) to a
 * small ultraviolet latent puck on a gold cache tray (radius ∝ log kvLoraRank: the only thing
 * cached), then a violet slab and two half discs (W_UK coral, W_UV violet) widen back out to the
 * query heads on top. A pink pipe spirals past the latent: the decoupled RoPE key, with a ball on it.
 */
export function buildMla(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mla');
  const rank = num(params, 'kvLoraRank', 512, 8, 8192);
  const rc = Math.min(0.75, Math.max(0.25, 0.1 + 0.1 * Math.log2(rank / 16)));
  let y = diorama(kit, null);
  // Each tier is one or more meshes sharing a height; the lift wave moves a tier as a unit.
  const tiers: { parts: Mesh[]; y: number }[] = [];
  const tier = (h: number, parts: [BufferGeometry, string, string?][]) => {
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
  tier(0.12, [[puckGeo(kit, rc + 0.24, 0.12, 0.05), theme.accent.gold, 'kv-cache']]);
  tier(0.5, [[puckGeo(kit, rc, 0.5, Math.min(0.12, rc * 0.3)), theme.accent.ultraviolet, 'latent']]);
  tier(0.26, [[puckGeo(kit, 1.15, 0.26, 0.08), theme.accent.violet]]);
  // The two up-projections share the top tier as half discs, each in its own colour.
  tier(0.3, [
    [sectorGeo(kit, 1.8, 0.3, Math.PI, 0), theme.accent.magenta, 'w-uk'],
    [sectorGeo(kit, 1.8, 0.3, Math.PI, Math.PI), theme.accent.violet, 'w-uv'],
  ]);
  const topY = y;
  // Query heads in a ring over both halves: every head reads K from one half and V from the other.
  const H = headCount(kit);
  const ring = ballLayout(H, 1.55, 0.15);
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, '#ffffff', { roughness: 0.55 }), H, 'q-heads');
  kit.root.add(balls);
  // Decoupled RoPE key: a pink pipe from the wide input slab up to the top tier, bypassing the latent.
  const y0 = tiers[0].y + 0.13 + 0.07;
  const helix = helixCurve(2.05, y0, topY + 0.05, 1.25, 0.3);
  const pipe = mesh(kit, new TubeGeometry(helix, kit.seg(140, 60), 0.07, kit.seg(10, 6), false), clayMat(kit, theme.accent.rose, { roughness: 0.7 }), 'rope-key');
  kit.root.add(pipe);
  const rider = new Mesh(ballGeo(kit), clayMat(kit, theme.accent.gold, { roughness: 0.55 }));
  rider.name = 'rope-rider';
  rider.scale.setScalar(0.15);
  kit.root.add(rider);
  const cream = new Color(CREAM), paint = new Color(), tmp = new Color(), p = new Vector3();
  const n = tiers.length;
  const update = (a: Anim) => {
    // A lift wave runs up the stack on the forward pass and down it on the backward pass.
    const wave = fract(a.flow * 0.35) * (n + 2) - 1;
    let topW = 0;
    tiers.forEach((t, i) => {
      const w = bump(i - wave, 1.4) * a.activity;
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
    helix.getPoint(fract(a.flow * 0.22), p);
    rider.position.set(p.x, p.y + 0.18, p.z);
  };
  update(kit.anim);
  return finishKit(kit, { radius: BLOCK_R, halo: HALO(theme), update });
}

/**
 * SWA: token balls riding a clay track around the tray. A gold cradle spans window / seqLen of the
 * track and slides along it with the phase flow; tokens inside it sit higher and turn cyan (they are
 * in the KV window), and the newest token at its leading edge carries the phase colour (the query).
 * The `numKvHeads` KV drums stand in the middle.
 */
export function buildSwa(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'swa');
  const seqLen = Math.max(1, ctx.config.training.seqLen || 8192);
  const window = num(params, 'window', 4096, 1, 1e8);
  const frac = Math.min(1, Math.max(0.04, window / seqLen));
  const span = frac * Math.PI * 2;
  const base = diorama(kit, theme.accent.teal);
  const R = 2.3;
  const trackY = base + 0.09;
  const track = mesh(kit, washerGeo(kit, R - 0.11, R + 0.11, 0.16, 0.06), clayMat(kit, CLAY.bone), 'token-track');
  track.position.y = trackY;
  kit.root.add(track);
  // TorusGeometry arcs start on +x and run toward −z once laid flat, so a token at angle φ sits at
  // (cos φ, −sin φ) and the cradle rotated by ψ covers φ ∈ [ψ, ψ + span].
  const cradleGeo = kit.bag.add(new TorusGeometry(R, 0.17, kit.seg(12, 6), kit.seg(96, 32), span));
  cradleGeo.rotateX(-Math.PI / 2);
  const cradle = new Mesh(cradleGeo, clayMat(kit, theme.accent.gold, { roughness: 0.7 }));
  cradle.name = 'window-cradle';
  cradle.position.y = trackY + 0.02;
  kit.root.add(cradle);
  const T = kit.low ? 24 : 36;
  const ballR = Math.min(0.15, (0.42 * 2 * Math.PI * R) / T);
  const tokens = instanced(kit, ballGeo(kit), clayMat(kit, '#ffffff', { roughness: 0.55 }), T, 'tokens');
  kit.root.add(tokens);
  const G = Math.max(1, Math.min(num(params, 'numKvHeads', 8, 1, 128), 12));
  const lay = drumLayout(G, 0.45);
  lay.h = 1.3;
  if (G === 1) lay.r = 0.6;
  const drums = instanced(kit, puckGeo(kit, lay.r, lay.h, Math.min(0.08, lay.r * 0.3)), clayMat(kit, theme.accent.cyan, { roughness: 0.7 }), G, 'kv-drums');
  lay.pos.forEach(([x, z], g) => setTRS(drums, g, x, base + lay.h / 2, z));
  commit(drums);
  kit.root.add(drums);
  const cream = new Color(CREAM), inWin = new Color(theme.accent.cyan), paint = new Color(), tmp = new Color();
  const update = (a: Anim) => {
    const head = a.flow * 0.5;
    cradle.rotation.y = head;
    phasePaint(paint, a);
    const step = (Math.PI * 2) / T;
    for (let t = 0; t < T; t++) {
      const phi = t * step;
      let d = (phi - head) % (Math.PI * 2);
      if (d < 0) d += Math.PI * 2;
      // Soft edges so tokens roll up onto the cradle instead of popping.
      const w = d > span ? 0 : Math.min(1, d / 0.12, (span - d) / 0.12);
      const lead = span - d < step && d <= span;
      setTRS(tokens, t, Math.cos(phi) * R, trackY + 0.08 + ballR * 0.9 + 0.11 * w, -Math.sin(phi) * R, 0, 0, 0, ballR);
      setColor(tokens, t, lead ? paint : tmp.copy(cream).lerp(inWin, w));
    }
    commit(tokens, true);
  };
  update(kit.anim);
  return finishKit(kit, { radius: BLOCK_R, halo: HALO(theme), update });
}
