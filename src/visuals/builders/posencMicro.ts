import { Color, CylinderGeometry, DoubleSide, TorusGeometry, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { num } from '../lib/params';
import { seeded } from '../lib/rng';
import { CLAY } from '../theme';
import { CLAY_IDLE, ballGeo, bump, clayMesh, instanceClay, plinth, roundedBoxGeo, stepEase, wrap01 } from './clay-forms';

/** Floor every positional-encoding micro diorama stands on. */
const FLOOR = -2.2;

/**
 * RoPE / YaRN micro: a row of upright clay rings on a bone plinth, one per frequency pair. Each
 * ring carries two hands: q (cyan) turned by θ_i·m and k (magenta) by θ_i·n with n = m − Δ, so the
 * angle between them never changes — relative position. YaRN adds a translucent violet hand at the
 * original (un-interpolated) frequency for the low-frequency rings, which visibly runs ahead.
 */
export function buildRotaryMicro(params: Params, theme: Theme, ctx: VisualBuildContext, yarnScale = 1): VisualHandle {
  const kit = createKit(theme, ctx, 'rotary-micro');
  const theta = num(params, 'theta', 10000, 2, 1e9);
  const isYarn = yarnScale > 1;
  const K = 6;
  const lnB = Math.log(theta);
  const ghostFreqs: number[] = [];
  const freqs: number[] = [];
  for (let i = 0; i < K; i++) {
    const f = 2.2 * Math.exp(-(i / (K - 1)) * (lnB / 4));
    const x = i / (K - 1);
    const ramp = isYarn ? Math.min(1, Math.max(0, (x - 0.3) / 0.45)) : 0;
    ghostFreqs.push(f);
    freqs.push(f * (1 - ramp + ramp / yarnScale));
  }

  const PH = 0.3;
  const top = FLOOR + PH;
  const R = 0.72;
  const cx = (i: number) => -5 + (10 * i) / (K - 1);
  const cy = top + 0.22 + R;
  kit.root.add(plinth(kit, 12.2, PH, 2.6, FLOOR, CLAY.bone, 0.14, 'rotary-plinth'));

  // Rings run pink (fast) → violet (slow), each sitting in a little bone cradle.
  const pink = new Color(theme.slot.posenc), violet = new Color(theme.accent.violet), tmp = new Color();
  const ringGeo = kit.bag.add(new TorusGeometry(R, 0.075, kit.seg(14, 8), kit.seg(72, 36)));
  const rings = instanced(kit, ringGeo, instanceClay(kit, { roughness: 0.65 }), K, 'unit-circles');
  const cradles = instanced(kit, roundedBoxGeo(kit, 0.62, 0.2, 0.5, 0.07), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), K, 'ring-cradles');
  for (let i = 0; i < K; i++) {
    setTRS(rings, i, cx(i), cy, 0);
    setColor(rings, i, tmp.copy(pink).lerp(violet, i / (K - 1)));
    setTRS(cradles, i, cx(i), top + 0.08, 0);
  }
  commit(rings, true);
  commit(cradles);
  kit.root.add(rings, cradles);

  // Hands: a rounded bar from the hub (+Y in local space) with a ball at the tip, per q, k, ghost.
  const nArrows = 2 * K;
  const armGeo = roundedBoxGeo(kit, 0.07, 1, 0.07, 0.03);
  armGeo.translate(0, 0.5, 0);
  const arms = instanced(kit, armGeo, instanceClay(kit, { roughness: 0.7 }), nArrows, 'arrows');
  const tips = instanced(kit, ballGeo(kit, 0.1), instanceClay(kit, { roughness: 0.6 }), nArrows, 'arrow-heads');
  const cq = new Color(theme.accent.cyan), ck = new Color(theme.accent.magenta);
  for (let j = 0; j < nArrows; j++) {
    const c = j < K ? cq : ck;
    setColor(arms, j, c);
    setColor(tips, j, c);
  }
  commit(arms, true);
  commit(tips, true);
  kit.root.add(arms, tips);
  let ghostArms: InstancedMesh | null = null;
  let ghostTips: InstancedMesh | null = null;
  if (isYarn) {
    // The original-frequency hands are a lighter, half-see-through violet so they read as "would have been".
    ghostArms = instanced(kit, armGeo, clayMat(kit, theme.accent.violet, { opacity: 0.5, roughness: 0.7 }), K, 'ghost-arrows');
    ghostTips = instanced(kit, ballGeo(kit, 0.08), clayMat(kit, theme.accent.violet, { opacity: 0.5, roughness: 0.6 }), K, 'ghost-heads');
    kit.root.add(ghostArms, ghostTips);
  }
  const hubs = instanced(kit, ballGeo(kit, 0.11), clayMat(kit, CLAY.navy, { roughness: 0.7 }), K, 'ring-hubs');
  for (let i = 0; i < K; i++) setTRS(hubs, i, cx(i), cy, 0.1);
  commit(hubs);
  kit.root.add(hubs);

  const delta = 3;
  const place = (arm: InstancedMesh, tip: InstancedMesh, j: number, x: number, ang: number, len: number, z: number) => {
    const L = R * len;
    setTRS(arm, j, x, cy, z, 0, 0, ang, 1, L, 1);
    setTRS(tip, j, x - Math.sin(ang) * L, cy + Math.cos(ang) * L, z);
  };
  return finishKit(kit, {
    radius: 6,
    update(a) {
      // Positions hop token by token rather than glide, so the per-token rotation θ_i is visible.
      const pos = stepEase(a.t * 1.4, 0.5);
      for (let i = 0; i < K; i++) {
        const x = cx(i);
        place(arms, tips, i, x, -freqs[i] * pos, 0.95, 0.08);
        place(arms, tips, K + i, x, -freqs[i] * (pos - delta), 0.78, 0.13);
        if (ghostArms && ghostTips) place(ghostArms, ghostTips, i, x, -ghostFreqs[i] * pos, 0.62, 0.18);
      }
      commit(arms);
      commit(tips);
      if (ghostArms && ghostTips) {
        commit(ghostArms);
        commit(ghostTips);
      }
    },
  });
}

/**
 * ALiBi micro: three clay bar-fields (one per head, steep → shallow slope) on a shared plinth. Bar
 * height is the causal bias for (query i, key j); the current query row rises and lightens as it
 * sweeps down the triangle.
 */
export function buildAlibiMicro(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'alibi-micro');
  const L = kit.low ? 8 : 12;
  const heads = [0, 1, 2];
  const cells: { h: number; i: number; j: number; hgt: number; x: number; z: number }[] = [];
  const cell = 2.8 / L;
  for (const h of heads)
    for (let i = 0; i < L; i++)
      for (let j = 0; j <= i; j++) {
        const slope = [0.9, 0.45, 0.12][h];
        const d = (i - j) / (L - 1);
        const ox = -3.8 + h * 3.8;
        cells.push({ h, i, j, hgt: 0.08 + 2.0 * Math.max(0, 1 - slope * d * 1.05), x: ox - 1.4 + (j + 0.5) * cell, z: -1.4 + (i + 0.5) * cell });
      }

  const PH = 0.3;
  const base = FLOOR + PH;
  kit.root.add(plinth(kit, 11.8, PH, 3.6, FLOOR, CLAY.bone, 0.14, 'alibi-plinth'));
  for (const h of heads) {
    const tray = clayMesh(kit, roundedBoxGeo(kit, 3.1, 0.08, 3.1, 0.04), CLAY.boneLight, { roughness: 0.85 }, `alibi-tray-${h}`);
    tray.position.set(-3.8 + h * 3.8, base + 0.04, 0);
    kit.root.add(tray);
  }
  const floor = base + 0.08;
  const geo = roundedBoxGeo(kit, 1, 1, 1, 0.12);
  geo.translate(0, 0.5, 0);
  const bars = instanced(kit, geo, instanceClay(kit, { roughness: 0.72 }), cells.length, 'bias-bars');
  kit.root.add(bars);
  const amber = new Color(theme.accent.amber), coral = new Color(theme.accent.coral), cream = new Color(CLAY.cream), tmp = new Color();
  const layout = (row: number) => {
    cells.forEach((c, k) => {
      const on = c.i === row;
      setTRS(bars, k, c.x, floor, c.z, 0, 0, 0, cell * 0.78, c.hgt + (on ? 0.25 : 0), cell * 0.78);
      tmp.copy(amber).lerp(coral, (c.i - c.j) / (L - 1));
      if (on) tmp.lerp(cream, 0.45);
      setColor(bars, k, tmp);
    });
    commit(bars, true);
  };
  layout(0);
  let last = 0;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const row = Math.floor(a.t * 2) % L;
      if (row === last) return;
      last = row;
      layout(row);
    },
  });
}

/**
 * NoPE micro: tokens ride straight down an open bone trough — no positional signal is injected, so
 * every token leaves exactly as it entered.
 */
export function buildNopeMicro(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'nope-micro');
  const PH = 0.3;
  kit.root.add(plinth(kit, 11.6, PH, 2.6, FLOOR, CLAY.bone, 0.14, 'nope-plinth'));
  // Half-pipe trough, open side up, on two cradles.
  const TR = 0.85;
  const troughY = FLOOR + PH + 0.25 + TR;
  const trough = clayMesh(kit, kit.bag.add(new CylinderGeometry(TR, TR, 10.4, kit.seg(40, 20), 1, true, Math.PI / 2, Math.PI)), CLAY.boneLight, { roughness: 0.8, side: DoubleSide }, 'nope-trough');
  trough.rotation.z = Math.PI / 2;
  trough.position.y = troughY;
  kit.root.add(trough);
  for (const x of [-3.6, 3.6]) {
    const cr = clayMesh(kit, roundedBoxGeo(kit, 0.5, 0.42, 1.9, 0.08), CLAY.bone, { roughness: 0.85 }, 'nope-cradle');
    cr.position.set(x, FLOOR + PH + 0.21, 0);
    kit.root.add(cr);
  }
  // Rim lips so the trough reads as a thick clay channel.
  for (const z of [-TR, TR]) {
    const lip = clayMesh(kit, roundedBoxGeo(kit, 10.4, 0.12, 0.16, 0.05), CLAY.bone, { roughness: 0.85 }, 'nope-lip');
    lip.position.set(0, troughY, z);
    kit.root.add(lip);
  }

  const T = 8;
  const S = 0.42;
  const toks = instanced(kit, roundedBoxGeo(kit, S, S, S, 0.1), clayMat(kit, theme.slot.embedding, { roughness: 0.7 }), T, 'tokens');
  kit.root.add(toks);
  const bottom = troughY - TR + S / 2 + 0.06;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      for (let i = 0; i < T; i++) {
        const u = wrap01(i / T + a.flow * 0.15);
        const x = -5 + u * 10;
        // A little bounce as they enter and leave; otherwise untouched.
        const hop = bump(u - 0.02, 900) * 0.4 + bump(u - 0.98, 900) * 0.4;
        setTRS(toks, i, x, bottom + hop, 0);
      }
      commit(toks);
    },
  });
}

/**
 * Learned absolute micro: the position-embedding table as a pegboard — one clay peg per (position,
 * dim), length = value. The current position's row pulls forward and lightens.
 */
export function buildLearnedMicro(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'learned-micro');
  const P = kit.low ? 10 : 16, D = kit.low ? 16 : 24;
  const rand = seeded('learned-micro');
  const GH = 5.6; // peg grid height
  const w = 10 / D, h = GH / P;
  const top = FLOOR + 0.3 + 0.35 + GH; // top edge of the peg grid
  const boardH = GH + 0.6;
  // Upright board on a foot plinth; pegs stick out toward the viewer (+Z).
  kit.root.add(plinth(kit, 11.4, 0.3, 2.4, FLOOR, CLAY.bone, 0.14, 'learned-plinth'));
  const board = clayMesh(kit, roundedBoxGeo(kit, 10.6, boardH, 0.3, 0.1), CLAY.boneLight, { roughness: 0.85 }, 'pos-board');
  board.position.set(0, top - boardH / 2 + 0.25, -0.3);
  kit.root.add(board);

  const pegs = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.14), instanceClay(kit, { roughness: 0.72 }), P * D, 'pos-table');
  kit.root.add(pegs);
  const c0 = new Color(theme.accent.violet), c1 = new Color(theme.accent.rose), c2 = new Color(theme.accent.cyan), cream = new Color(CLAY.cream), idle = new Color(CLAY_IDLE);
  const vals: number[] = [];
  const base: Color[] = [];
  for (let p = 0; p < P; p++)
    for (let d = 0; d < D; d++) {
      const v = Math.sin(p * 0.45 + d * 0.9) * 0.6 + (rand() - 0.5) * 0.8;
      vals.push(v);
      base.push(new Color().copy(idle).lerp(c0, 0.5).lerp(v > 0 ? c1 : c2, Math.min(1, Math.abs(v))));
    }
  const tmp = new Color();
  const layout = (row: number) => {
    for (let p = 0; p < P; p++)
      for (let d = 0; d < D; d++) {
        const i = p * D + d;
        const on = p === row;
        const len = 0.14 + Math.abs(vals[i]) * 0.28 + (on ? 0.45 : 0);
        setTRS(pegs, i, -5 + w * (d + 0.5), top - h * (p + 0.5), -0.15 + len / 2, 0, 0, 0, w * 0.8, h * 0.78, len);
        setColor(pegs, i, on ? tmp.copy(base[i]).lerp(cream, 0.4) : base[i]);
      }
    commit(pegs, true);
  };
  layout(0);
  let last = 0;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const row = Math.floor(a.t * 1.2) % P;
      if (row !== last) {
        last = row;
        layout(row);
      }
    },
  });
}
