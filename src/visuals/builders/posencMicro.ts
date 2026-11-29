import { Color, CylinderGeometry, DoubleSide, Mesh, TorusGeometry, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { num, numAny } from '../lib/params';
import { hash01, seeded } from '../lib/rng';
import { CLAY } from '../theme';
import { CLAY_IDLE, ballGeo, gaussBump, clayMesh, instanceClay, plinth, roundedBoxGeo, sectorGeo, stepEase, wrap01 } from '../lib/clay';
import { contextSweep, usedPositions, yarnGamma, yarnTint, yarnTurns } from './posenc';
import { reducedMotion } from '@/ui/motion';

/** Floor every positional-encoding micro diorama stands on (the micro stage floor is at −5). */
const FLOOR = -4.5;
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/**
 * RoPE / YaRN micro: a row of upright clay rings on a bone plinth, one per frequency pair (fastest
 * on the left). Each ring carries two hands: q (cyan) turned by θ_i·m and k (magenta) by θ_i·n with
 * n = m − Δ, and a clay pie wedge between them that turns rigidly with both: the angle θ_i·Δ never
 * changes, which is all attention sees (relative position). With `rotaryPct` < 1 the trailing pairs
 * are idle pass-through rings. YaRN tints each ring by its NTK-by-parts ramp and adds a translucent
 * violet hand at the original (un-interpolated) frequency on the interpolated rings, which visibly
 * runs ahead.
 *
 * Beside each rotated ring a `dot-gauge` bar reads cos(θ_i·Δ), that pair's share of q·k: it never
 * moves while the hands slide along absolute position, because only Δ matters. Along the front a
 * `v-passthrough` lane of teal V cubes slides past without turning: RoPE rotates q and k, never v.
 *
 * YaRN paints each ring's training range inside it (`seen-arc-i`, teal: the arc 2π·r the pair swept
 * over `originalContext`, the whole ring when r ≥ 1) and, on the slow rings (r < 1), the coral range
 * (`ood-arc-i`) its unscaled hand would reach at s × the context. Those rings follow one sweep
 * through the extended sequence: q stops at the end of the teal arc (interpolated by 1/s) while the
 * ghost hand runs on into the coral.
 */
export function buildRotaryMicro(params: Params, theme: Theme, ctx: VisualBuildContext, yarnScale: number | null = null): VisualHandle {
  const kit = createKit(theme, ctx, 'rotary-micro');
  const theta = num(params, 'theta', 10000, 2, 1e9);
  const isYarn = yarnScale !== null;
  const s = Math.max(1, yarnScale ?? 1);
  const K = 6;
  const active = Math.max(1, Math.round(K * num(params, 'rotaryPct', 1, 0.05, 1)));
  const lnB = Math.log(theta);
  const gamma = isYarn && s > 1 ? yarnGamma(K, theta, num(params, 'originalContext', 4096, 64, 1e7), ctx.config.model.headDim || 128) : new Array<number>(K).fill(1);
  const ghostFreqs: number[] = [];
  const freqs: number[] = [];
  for (let i = 0; i < K; i++) {
    const f = i < active ? 2.2 * Math.exp(-(i / (K - 1)) * (lnB / 4)) : 0;
    ghostFreqs.push(f);
    freqs.push(f * (gamma[i] + (1 - gamma[i]) / s));
  }
  // YaRN: turns over the original context; slow rings (r < 1) follow a sweep of SWEEP tokens that
  // spans the extended context, so their hands are position-faithful (interpolated 2π·r·m/SWEEP).
  const SWEEP = 12;
  const rTurns = isYarn ? yarnTurns(K, theta, num(params, 'originalContext', 4096, 64, 1e7), ctx.config.model.headDim || 128) : new Array<number>(K).fill(Infinity);
  const sweepRing = rTurns.map((r, i) => isYarn && i < active && r < 1);
  /** Radians per sweep token: interpolated (real) and unscaled (ghost). */
  const sweepRad = rTurns.map((r, i) => (sweepRing[i] ? (2 * Math.PI * r * (s * gamma[i] + 1 - gamma[i])) / SWEEP : 0));
  const sweepGhost = rTurns.map((r, i) => (sweepRing[i] ? (2 * Math.PI * r * s) / SWEEP : 0));

  const PH = 0.3;
  const top = FLOOR + PH;
  const R = 0.72;
  const cx = (i: number) => -5 + (10 * i) / (K - 1);
  const cy = top + 0.22 + R;
  kit.root.add(plinth(kit, 12.2, PH, 2.6, FLOOR, CLAY.bone, 0.14, 'rotary-plinth'));

  // RoPE rings are all one pink (their speed shows only in how far the hands turn per token): violet
  // means "interpolated" in YaRN, which tints by its ramp. Idle grey when not rotated.
  const pink = new Color(theme.slot.posenc), idle = new Color(CLAY_IDLE), tmp = new Color();
  const ringColor = (i: number, out: Color) => (i >= active ? out.copy(idle) : isYarn ? yarnTint(theme, gamma[i], out) : out.copy(pink));
  const ringGeo = kit.bag.add(new TorusGeometry(R, 0.075, kit.seg(14, 8), kit.seg(72, 36)));
  const rings = instanced(kit, ringGeo, instanceClay(kit, { roughness: 0.65 }), K, 'unit-circles');
  const cradles = instanced(kit, roundedBoxGeo(kit, 0.62, 0.2, 0.5, 0.07), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), K, 'ring-cradles');
  for (let i = 0; i < K; i++) {
    setTRS(rings, i, cx(i), cy, 0);
    setColor(rings, i, ringColor(i, tmp));
    setTRS(cradles, i, cx(i), top + 0.08, 0);
  }
  commit(rings, true);
  commit(cradles);
  kit.root.add(rings, cradles);

  // Relative-angle wedges (θ_i·Δ, a sector in the dial plane just behind the hands).
  const delta = 3;
  const wedges: (Mesh | null)[] = [];
  /** θ_i·Δ per ring (radians, before wrapping). */
  const relAngle = (i: number) => (sweepRing[i] ? sweepRad[i] : freqs[i]) * delta;
  for (let i = 0; i < K; i++) {
    const arc = relAngle(i) % (Math.PI * 2);
    if (i >= active || arc < 0.04) {
      wedges.push(null);
      continue;
    }
    const geo = sectorGeo(kit, R * 0.74, 0.03, arc, Math.PI / 2);
    geo.rotateX(Math.PI / 2);
    const m = clayMesh(kit, geo, ringColor(i, tmp).lerp(new Color(CLAY.cream), 0.55), { roughness: 0.75 }, `rel-wedge-${i}`);
    m.position.set(cx(i), cy, 0.035);
    kit.root.add(m);
    wedges.push(m);
  }

  // Hands: a rounded bar from the hub (+Y in local space) with a ball at the tip, per q, k, ghost.
  const nArrows = 2 * K;
  const armGeo = roundedBoxGeo(kit, 0.07, 1, 0.07, 0.03);
  armGeo.translate(0, 0.5, 0);
  const arms = instanced(kit, armGeo, instanceClay(kit, { roughness: 0.7 }), nArrows, 'arrows');
  const tips = instanced(kit, ballGeo(kit, 0.1), instanceClay(kit, { roughness: 0.6 }), nArrows, 'arrow-heads');
  const cq = new Color(theme.accent.cyan), ck = new Color(theme.accent.magenta);
  for (let j = 0; j < nArrows; j++) {
    const c = (j % K) >= active ? idle : j < K ? cq : ck;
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

  // Dot-product gauges: a bone track with a navy zero tick; the bar runs up (cos > 0) or down from
  // the tick by GAUGE·cos(θ_i·Δ). Static by construction: the relative angle never changes.
  const GAUGE = 0.6, gx = (i: number) => cx(i) + 0.99;
  const tracks = instanced(kit, roundedBoxGeo(kit, 0.16, 2 * GAUGE + 0.12, 0.1, 0.04), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), active, 'dot-gauge-track');
  const zeros = instanced(kit, roundedBoxGeo(kit, 0.22, 0.03, 0.06, 0.01), clayMat(kit, CLAY.navy, { roughness: 0.7 }), active, 'dot-gauge-zero');
  const gauges = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.03), instanceClay(kit, { roughness: 0.7 }), active, 'dot-gauge');
  for (let i = 0; i < active; i++) {
    const c = Math.cos(relAngle(i));
    const h = Math.max(0.02, GAUGE * Math.abs(c));
    setTRS(tracks, i, gx(i), cy, -0.02);
    setTRS(zeros, i, gx(i), cy, 0.05);
    setTRS(gauges, i, gx(i), cy + (c >= 0 ? h / 2 : -h / 2), 0.04, 0, 0, 0, 0.1, h, 0.08);
    setColor(gauges, i, ringColor(i, tmp).lerp(new Color(CLAY.navy), 0.25));
  }
  commit(tracks);
  commit(zeros);
  commit(gauges, true);
  kit.root.add(tracks, zeros, gauges);

  // V lane: v vectors ride straight past the rotors, never turned.
  const NV = kit.low ? 4 : 6;
  const vRail = clayMesh(kit, roundedBoxGeo(kit, 11.6, 0.08, 0.3, 0.03), CLAY.boneLight, { roughness: 0.85 }, 'v-rail');
  vRail.position.set(0, top + 0.04, 0.98);
  const vCubes = instanced(kit, roundedBoxGeo(kit, 0.24, 0.24, 0.24, 0.06), clayMat(kit, theme.accent.teal, { roughness: 0.7 }), NV, 'v-passthrough');
  kit.root.add(vRail, vCubes);
  const placeV = (pos: number) => {
    for (let j = 0; j < NV; j++) {
      const u = wrap01(j / NV + pos / (NV * 2.5));
      const sc = Math.min(1, u * 10, (1 - u) * 10);
      setTRS(vCubes, j, -5.6 + 11.2 * u, top + 0.08 + 0.12 * sc, 0.98, 0, 0, 0, sc);
    }
    commit(vCubes);
  };
  placeV(0);

  if (isYarn) {
    const seenMat = clayMat(kit, theme.accent.teal, { roughness: 0.7 });
    const oodMat = clayMat(kit, theme.accent.coral, { roughness: 0.7 });
    const rr = R - 0.17;
    for (let i = 0; i < active; i++) {
      const a0 = Math.PI * 2 * Math.min(1, rTurns[i]);
      const m = new Mesh(kit.bag.add(new TorusGeometry(rr, 0.04, kit.seg(8, 6), kit.seg(64, 32), a0)), seenMat);
      m.name = `seen-arc-${i}`;
      m.position.set(cx(i), cy, 0.02);
      m.rotation.z = Math.PI / 2 - a0;
      kit.root.add(m);
      const a1 = Math.PI * 2 * Math.min(1, rTurns[i] * s);
      if (sweepRing[i] && a1 - a0 > 0.02) {
        const o = new Mesh(kit.bag.add(new TorusGeometry(rr, 0.04, kit.seg(8, 6), kit.seg(64, 32), a1 - a0)), oodMat);
        o.name = `ood-arc-${i}`;
        o.position.set(cx(i), cy, 0.02);
        o.rotation.z = Math.PI / 2 - a1;
        kit.root.add(o);
      }
    }
  }

  const place = (arm: InstancedMesh, tip: InstancedMesh, j: number, x: number, ang: number, len: number, z: number, show = 1) => {
    const L = R * len;
    setTRS(arm, j, x, cy, z, 0, 0, ang, show, L * show, show);
    setTRS(tip, j, x - Math.sin(ang) * L, cy + Math.cos(ang) * L, z, 0, 0, 0, show);
  };
  return finishKit(kit, {
    radius: 6,
    update(a) {
      // Positions hop token by token rather than glide, so the per-token rotation θ_i is visible.
      // Reduced motion: hands hold one pose (swept YaRN rings at the end of the extended context).
      const still = reducedMotion();
      const pos = still ? delta + 2 : stepEase(a.flow * 1.4, 0.5);
      // Swept rings: q at token m ∈ [Δ, SWEEP], k at m − Δ, so both stay inside the sequence.
      const m = delta + (SWEEP - delta) * (still ? 1 : contextSweep(pos, SWEEP - delta));
      for (let i = 0; i < K; i++) {
        const x = cx(i);
        const sw = sweepRing[i];
        const angQ = sw ? -sweepRad[i] * m : -freqs[i] * pos;
        place(arms, tips, i, x, angQ, 0.95, 0.08);
        place(arms, tips, K + i, x, sw ? -sweepRad[i] * (m - delta) : -freqs[i] * (pos - delta), 0.78, 0.13);
        const w = wedges[i];
        if (w) w.rotation.z = angQ;
        // Only interpolated rings (γ < 1) show the ghost hand; elsewhere it would sit on the real one.
        if (ghostArms && ghostTips) place(ghostArms, ghostTips, i, x, sw ? -sweepGhost[i] * m : -ghostFreqs[i] * pos, 0.62, 0.18, i < active && gamma[i] < 0.999 ? 1 : 0);
      }
      placeV(pos);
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
 * ALiBi micro: three clay score-fields (heads 1, ⌈H/2⌉ and H, steep → shallow slope) on a shared
 * plinth, one bar per causal (query i, key j) score. Each step the raw scores qᵢ·kⱼ rise on
 * forward, then the fixed bias −m_h·(i − j) is added before the softmax and the bars sink: the
 * farther from the diagonal the deeper, at the head's own slope m_h = 2^(−slopeBase·h/H)
 * (normalised to the steepest of the three). Keys past the head's horizon (bias too negative to
 * matter) fade to slate and a coral trim marks where that horizon starts. The current query row
 * rises and lightens as it sweeps down the triangle. ALiBi has no parameters: nothing takes a
 * gradient tint on backward, and sync clears the transient scores for the next step.
 * Reduced motion holds the biased pose.
 */
export function buildAlibiMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'alibi-micro');
  const L = kit.low ? 8 : 12;
  const slopeBase = num(params, 'slopeBase', 8, 1, 16);
  const nH = Math.max(2, ctx.config.model.nHeads || 16);
  const sampled = [1, Math.ceil(nH / 2), nH];
  const m = sampled.map((h) => Math.pow(2, (-slopeBase * h) / nH));
  const slopes = m.map((v) => (0.9 * v) / m[0]);
  const heads = [0, 1, 2];
  const cell = 2.8 / L;
  const trayX = (h: number) => -3.8 + h * 3.8;
  /** Bias drop at full distance for slope 1 (clay units): bias = −SINK·slope·(i − j)/(L − 1). */
  const SINK = 2.1;
  const RAW = 1.7, FLOOR_H = 0.06;
  // Horizon: the distance (in rows) beyond which the biased bar is down near its floor.
  const horizon = slopes.map((sl) => Math.ceil((0.75 / Math.max(1e-6, sl * 1.05)) * (L - 1)));
  // Flat per-cell arrays (head, query, key, bias, x, z, far).
  const n = heads.length * ((L * (L + 1)) / 2);
  const cH = new Uint8Array(n), cI = new Uint8Array(n), cJ = new Uint8Array(n), cFar = new Uint8Array(n);
  const cBias = new Float32Array(n), cX = new Float32Array(n), cZ = new Float32Array(n), cRaw = new Float32Array(n);
  let q = 0;
  for (const h of heads)
    for (let i = 0; i < L; i++)
      for (let j = 0; j <= i; j++, q++) {
        const d = (i - j) / (L - 1);
        cH[q] = h;
        cI[q] = i;
        cJ[q] = j;
        cBias[q] = SINK * slopes[h] * d;
        cX[q] = trayX(h) - 1.4 + (j + 0.5) * cell;
        cZ[q] = -1.4 + (i + 0.5) * cell;
        cFar[q] = i - j >= horizon[h] ? 1 : 0;
      }
  /** This step's raw scores qᵢ·kⱼ (same for every head here, so only the bias differs). */
  const pickScores = (step: number) => {
    for (let k = 0; k < n; k++) cRaw[k] = RAW + 0.35 * (hash01(step * 131 + cI[k] * 17, cJ[k]) - 0.5);
  };
  pickScores(0);

  const PH = 0.3;
  const base = FLOOR + PH;
  kit.root.add(plinth(kit, 11.8, PH, 3.6, FLOOR, CLAY.bone, 0.14, 'alibi-plinth'));
  for (const h of heads) {
    const tray = clayMesh(kit, roundedBoxGeo(kit, 3.1, 0.08, 3.1, 0.04), CLAY.boneLight, { roughness: 0.85 }, `alibi-tray-${h}`);
    tray.position.set(trayX(h), base + 0.04, 0);
    kit.root.add(tray);
  }
  const floor = base + 0.08;
  // Horizon trims: a coral-slate strip along the far-key (j = 0) edge of each tray from the horizon row on.
  const trimHeads = heads.filter((h) => horizon[h] <= L - 1);
  if (trimHeads.length) {
    const trims = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.02), clayMat(kit, new Color(theme.accent.coral).lerp(new Color(CLAY.slate), 0.5), { roughness: 0.8 }), trimHeads.length, 'alibi-horizon');
    trimHeads.forEach((h, k) => {
      const i0 = horizon[h];
      const len = (L - i0) * cell;
      setTRS(trims, k, trayX(h) - 1.4 - 0.07, floor + 0.03, -1.4 + i0 * cell + len / 2, 0, 0, 0, 0.08, 0.06, len);
    });
    commit(trims);
    kit.root.add(trims);
  }
  const geo = roundedBoxGeo(kit, 1, 1, 1, 0.12);
  geo.translate(0, 0.5, 0);
  const bars = instanced(kit, geo, instanceClay(kit, { roughness: 0.72 }), n, 'bias-bars');
  kit.root.add(bars);
  const amber = new Color(theme.accent.amber), coral = new Color(theme.accent.coral), cream = new Color(CLAY.cream), slate = new Color(CLAY.slate), tmp = new Color();
  /** grow: raw scores in (0..1); sink: share of the bias added (0..1); row: highlighted query row. */
  const layout = (grow: number, sink: number, row: number) => {
    for (let k = 0; k < n; k++) {
      const on = cI[k] === row;
      const hg = Math.max(FLOOR_H, cRaw[k] * grow - cBias[k] * sink) + (on ? 0.25 : 0);
      setTRS(bars, k, cX[k], floor, cZ[k], 0, 0, 0, cell * 0.78, hg, cell * 0.78);
      tmp.copy(amber).lerp(coral, ((cI[k] - cJ[k]) / (L - 1)) * sink);
      if (cFar[k]) tmp.lerp(slate, 0.45 * sink);
      if (on) tmp.lerp(cream, 0.45);
      setColor(bars, k, tmp);
    }
    commit(bars, true);
  };
  layout(1, 1, 0);
  let lastRow = 0, lastGrow = 1, lastSink = 1, lastStep = 0;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      if (a.stepIndex !== lastStep && a.phase === 'forward') {
        lastStep = a.stepIndex;
        pickScores(a.stepIndex);
      }
      const still = reducedMotion();
      const t = a.phaseT;
      // Forward: scores rise, then the bias is added and they sink. Loss / backward: held (no
      // parameters, no gradient tint). Sync: the scores are cleared for the next step.
      let grow = 1, sink = 1;
      if (!still && a.phase === 'forward') {
        grow = smooth(0, 0.35, t);
        sink = smooth(0.45, 0.85, t);
      } else if (!still && a.phase === 'sync') grow = sink = 1 - smooth(0.6, 1, t);
      const row = still ? L - 1 : Math.min(L - 1, Math.floor(wrap01(a.flow * 0.25) * L));
      if (row === lastRow && Math.abs(grow - lastGrow) < 1e-3 && Math.abs(sink - lastSink) < 1e-3) return;
      lastRow = row;
      lastGrow = grow;
      lastSink = sink;
      layout(grow, sink, row);
    },
  });
}

/**
 * NoPE micro: tokens ride straight down an open bone trough — no positional signal is injected, so
 * every token leaves exactly as it entered. The only order the model gets is the causal mask, set
 * as a recessed lower-triangular grate in the plinth under the trough (ice tiles where a query may
 * attend, bone where it may not); its current query row lights up as the tokens stream past.
 */
export function buildNopeMicro(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'nope-micro');
  const PH = 0.3;
  kit.root.add(plinth(kit, 11.6, PH, 3.4, FLOOR, CLAY.bone, 0.14, 'nope-plinth'));
  const plinthTop = FLOOR + PH;
  // Causal-mask grate: a sunken frame with L×L tiles, lower triangle raised in ice.
  const L = kit.low ? 6 : 8;
  const cell = 0.3;
  const gw = L * cell;
  const frameH = 0.1;
  const frame = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.03), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), 4, 'causal-grate-frame');
  setTRS(frame, 0, 0, plinthTop + frameH / 2, -gw / 2 - 0.06, 0, 0, 0, gw + 0.24, frameH, 0.12);
  setTRS(frame, 1, 0, plinthTop + frameH / 2, gw / 2 + 0.06, 0, 0, 0, gw + 0.24, frameH, 0.12);
  setTRS(frame, 2, -gw / 2 - 0.06, plinthTop + frameH / 2, 0, 0, 0, 0, 0.12, frameH, gw);
  setTRS(frame, 3, gw / 2 + 0.06, plinthTop + frameH / 2, 0, 0, 0, 0, 0.12, frameH, gw);
  commit(frame);
  kit.root.add(frame);
  const grate = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.08), instanceClay(kit, { roughness: 0.8 }), L * L, 'causal-grate');
  kit.root.add(grate);
  const ice = new Color(theme.accent.ice), bone = new Color(CLAY.bone), cream = new Color(CLAY.cream), tmp = new Color();
  const placeGrate = (row: number) => {
    for (let i = 0; i < L; i++)
      for (let j = 0; j < L; j++) {
        const open = j <= i;
        const h = open ? 0.06 + (i === row ? 0.03 : 0) : 0.025;
        setTRS(grate, i * L + j, -gw / 2 + (j + 0.5) * cell, plinthTop + h / 2, -gw / 2 + (i + 0.5) * cell, 0, 0, 0, cell * 0.82, h, cell * 0.82);
        setColor(grate, i * L + j, open ? (i === row ? tmp.copy(ice).lerp(cream, 0.5) : ice) : bone);
      }
    commit(grate, true);
  };
  placeGrate(-1);
  // Half-pipe trough, open side up, on two cradles, raised clear of the grate.
  const TR = 0.85;
  const lift = 0.45;
  const troughY = plinthTop + 0.25 + lift + TR;
  const trough = clayMesh(kit, kit.bag.add(new CylinderGeometry(TR, TR, 10.4, kit.seg(40, 20), 1, true, Math.PI / 2, Math.PI)), CLAY.boneLight, { roughness: 0.8, side: DoubleSide }, 'nope-trough');
  trough.rotation.z = Math.PI / 2;
  trough.position.y = troughY;
  kit.root.add(trough);
  for (const x of [-3.6, 3.6]) {
    const ch = 0.42 + lift;
    const cr = clayMesh(kit, roundedBoxGeo(kit, 0.5, ch, 1.9, 0.08), CLAY.bone, { roughness: 0.85 }, 'nope-cradle');
    cr.position.set(x, plinthTop + ch / 2, 0);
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
  let lastRow = -1;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      for (let i = 0; i < T; i++) {
        const u = wrap01(i / T + a.flow * 0.15);
        const x = -5 + u * 10;
        // A little bounce as they enter and leave; otherwise untouched.
        const hop = gaussBump(u - 0.02, 900) * 0.4 + gaussBump(u - 0.98, 900) * 0.4;
        setTRS(toks, i, x, bottom + hop, 0);
      }
      commit(toks);
      const row = Math.min(L - 1, Math.floor(wrap01(a.flow * 0.15 * T) * L));
      if (row !== lastRow) {
        lastRow = row;
        placeGrate(row);
      }
    },
  });
}

/**
 * Learned absolute micro: the position-embedding table as a pegboard — one clay peg per (position,
 * dim), length = value, rows ∝ log₂ maxPositions and columns ∝ log₂ dModel. A chunky navy L_max
 * stop closes the table under its last row. The current position's row pulls forward and lightens
 * as the cursor sweeps down with the phase flow; when the training sequence is longer than the
 * table the stop turns coral, ghost rows stand past it and the cursor slams into it. When it is
 * shorter, the rows past seqLen are never looked up and never get a gradient: they stay idle grey,
 * the cursor skips them, and on backward only the used rows take the gradient tint.
 */
export function buildLearnedMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'learned-micro');
  const seqLen = ctx.config.training.seqLen || 0;
  const maxPos = numAny(params, ['maxPositions', 'maxPos', 'maxSeqLen'], seqLen || 4096, 16, 1e7);
  const overflow = seqLen > maxPos;
  const ghosts = overflow ? (seqLen >= 2 * maxPos ? 2 : 1) : 0;
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const P = Math.min(kit.low ? 10 : 16, Math.max(6, Math.round(Math.log2(maxPos)) - 1));
  const U = usedPositions(P, seqLen, maxPos);
  const D = Math.min(kit.low ? 16 : 24, Math.max(8, Math.round(2 * Math.log2(dModel) - 8)));
  const rand = seeded('learned-micro');
  const GH = 5.6; // peg grid height (table rows + the stop + ghost rows)
  const STOP_ROWS = 0.8;
  const w = 10 / D, h = GH / (P + STOP_ROWS + ghosts);
  const top = FLOOR + 0.3 + 0.35 + GH; // top edge of the peg grid
  const boardH = GH + 0.6;
  // Upright board on a foot plinth; pegs stick out toward the viewer (+Z).
  kit.root.add(plinth(kit, 11.4, 0.3, 2.4, FLOOR, CLAY.bone, 0.14, 'learned-plinth'));
  const board = clayMesh(kit, roundedBoxGeo(kit, 10.6, boardH, 0.3, 0.1), CLAY.boneLight, { roughness: 0.85 }, 'pos-board');
  board.position.set(0, top - boardH / 2 + 0.25, -0.3);
  kit.root.add(board);
  // L_max stop: a chunky bar across the board just under the last learned row.
  const stopY = top - h * (P + STOP_ROWS / 2);
  const stopZ = 0.12;
  const stop = clayMesh(kit, roundedBoxGeo(kit, 10.4, h * STOP_ROWS * 0.8, 0.55, 0.08), overflow ? theme.accent.coral : CLAY.navy, { roughness: 0.7 }, 'lmax-stop');
  stop.position.set(0, stopY, stopZ);
  kit.root.add(stop);

  const pegs = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.14), instanceClay(kit, { roughness: 0.72 }), P * D, 'pos-table');
  kit.root.add(pegs);
  const c0 = new Color(theme.accent.violet), c1 = new Color(theme.accent.rose), c2 = new Color(theme.accent.cyan), cream = new Color(CLAY.cream), idle = new Color(CLAY_IDLE);
  const coral = new Color(theme.accent.coral);
  const vals: number[] = [];
  const base: Color[] = [];
  for (let p = 0; p < P; p++)
    for (let d = 0; d < D; d++) {
      const v = Math.sin(p * 0.45 + d * 0.9) * 0.6 + (rand() - 0.5) * 0.8;
      vals.push(v);
      const c = new Color().copy(idle).lerp(c0, 0.5).lerp(v > 0 ? c1 : c2, Math.min(1, Math.abs(v)));
      // Rows past seqLen: never trained at this sequence length.
      base.push(p >= U ? c.lerp(idle, 0.75) : c);
    }
  if (ghosts > 0) {
    // Positions past L_max: flat see-through pegs, no learned value.
    const g = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.14), clayMat(kit, new Color(theme.accent.coral).lerp(new Color(CLAY.bone), 0.45), { opacity: 0.4, roughness: 0.8 }), ghosts * D, 'overflow-ghosts');
    for (let k = 0; k < ghosts; k++)
      for (let d = 0; d < D; d++) setTRS(g, k * D + d, -5 + w * (d + 0.5), top - h * (P + STOP_ROWS + k + 0.5), -0.07, 0, 0, 0, w * 0.8, h * 0.7, 0.16);
    commit(g);
    kit.root.add(g);
  }
  const tmp = new Color(), backCol = new Color(theme.phase.backward);
  const layout = (row: number, hit: boolean, grad: number) => {
    for (let p = 0; p < P; p++)
      for (let d = 0; d < D; d++) {
        const i = p * D + d;
        const on = p === row;
        const len = 0.14 + Math.abs(vals[i]) * 0.28 + (on ? 0.45 : 0);
        setTRS(pegs, i, -5 + w * (d + 0.5), top - h * (p + 0.5), -0.15 + len / 2, 0, 0, 0, w * 0.8, h * 0.78, len);
        tmp.copy(base[i]);
        // Every position < seqLen is in every sequence, so all used rows get a gradient; none past it.
        if (p < U) tmp.lerp(backCol, 0.45 * grad);
        if (on) tmp.lerp(hit ? coral : cream, hit ? 0.5 : 0.4);
        setColor(pegs, i, tmp);
      }
    commit(pegs, true);
    stop.position.z = stopZ + (hit ? 0.12 : 0);
  };
  layout(0, false, 0);
  let last = 0, grad = 0, laidGrad = 0;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const still = reducedMotion();
      grad += ((a.phase === 'backward' ? 1 : a.phase === 'sync' ? 1 - a.phaseT : 0) - grad) * (still ? 1 : Math.min(1, a.dt * 6));
      // The cursor walks the used rows only; with an overflow it tries one row past the table and hits the stop.
      const slots = U + (overflow ? 1 : 0);
      const slot = still ? 0 : Math.min(slots - 1, Math.floor(wrap01(a.flow * 0.18) * slots));
      if (slot !== last || Math.abs(grad - laidGrad) > 0.02 || (grad < 0.01 && laidGrad > 0)) {
        last = slot;
        laidGrad = grad < 0.01 ? 0 : grad;
        layout(Math.min(P - 1, slot), slot >= P, laidGrad);
      }
    },
  });
}
