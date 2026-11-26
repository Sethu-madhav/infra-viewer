import { BoxGeometry, Color, CylinderGeometry, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { crystalMat, glassMat, glowMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setColor, setTRS } from '../lib/instancing';
import { polyCurve } from '../lib/geo';
import { mesh, rimShell } from '../lib/meshes';
import { beamBundle } from '../lib/beams';
import { bool, num } from '../lib/params';
import { pickK, seeded } from '../lib/rng';

function lattice(kit: Kit, cols: number, rows: number, y: number, scaleH: number, c0: string, c1: string, name: string) {
  const rand = seeded(name);
  const geo = kit.bag.add(new BoxGeometry(1, 1, 1));
  geo.translate(0, 0.5, 0);
  const n = cols * rows;
  const tiles = instanced(kit, geo, crystalMat(kit, { body: 0.7, rim: 1.6, opacity: 0.6, glowAttr: true, glowGain: 3, base: 0, height: 1 }), n, name);
  const w = 4.8 / cols, d = 1.8 / rows;
  const a = new Color(c0), b = new Color(c1), tmp = new Color();
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      // Zipf-ish token frequency → tile height.
      const z = Math.pow(1 / (1 + rand() * 40), 0.45);
      const h = (0.06 + 0.6 * z) * scaleH;
      setTRS(tiles, i, -2.4 + w * (c + 0.5), y, -0.9 + d * (r + 0.5), 0, 0, 0, w * 0.82, h, d * 0.8);
      tmp.copy(a).lerp(b, z);
      setColor(tiles, i, tmp, 1 + z * 1.5);
    }
  commit(tiles, true);
  return { tiles, glow: instanceFloat(tiles, 'aGlow', 0), n, w, d };
}

/** Embedding: glowing token-tile lattice gate (vocab slab); a tied-weights loop ribbon to the LM head at the top. */
export function buildEmbedding(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'embedding');
  const vocab = num(params, 'vocabSize', 128000, 256, 1e7);
  const tied = bool(params, 'tied', false);
  const cols = Math.round(Math.min(30, Math.max(14, Math.log2(vocab) * 1.6))) * (kit.low ? 0.6 : 1) | 0;
  const rows = kit.low ? 5 : 8;
  const slab = lattice(kit, cols, rows, -0.7, 1, theme.accent.violet, theme.accent.ice, 'vocab');
  kit.root.add(slab.tiles);
  // Gate: two glass pillars and a luminous lintel.
  for (const x of [-2.75, 2.75]) {
    const p = mesh(kit, new CylinderGeometry(0.14, 0.18, 1.8, 6), glassMat(kit, theme.slot.embedding, { opacity: 0.35, emissiveIntensity: 0.7 }));
    p.position.set(x, 0.1, 0);
    rimShell(kit, p, theme.slot.embedding, 2, 2, 1.02);
    kit.root.add(p);
  }
  const lintel = mesh(kit, new BoxGeometry(5.7, 0.08, 0.08), glowMat(kit, theme.slot.embedding, 2.8));
  lintel.position.y = 1.0;
  kit.root.add(lintel);
  const base = mesh(kit, new BoxGeometry(5.3, 0.06, 2.1), glassMat(kit, theme.accent.violet, { opacity: 0.25 }));
  base.position.y = -0.74;
  kit.root.add(base);
  // Token beams rising from the looked-up rows.
  const B = 8;
  const beams = instanced(kit, kit.bag.add(new CylinderGeometry(0.035, 0.035, 1, 6).translate(0, 0.5, 0)), glowMat(kit, theme.accent.ice, 2.8), B, 'token-beams');
  kit.root.add(beams);
  // Tied loop ribbon to the LM head at the top of the layer, or an untied separate LM head.
  const topY = ctx.anchors.layerTopY - ctx.anchors.embeddingY - 1.2;
  const head = lattice(kit, cols, 3, topY, 0.4, tied ? theme.accent.violet : theme.accent.gold, tied ? theme.accent.ice : theme.accent.amber, 'lm-head');
  kit.root.add(head.tiles);
  if (tied) {
    const P = (x: number, y: number, z = 0) => new Vector3(x, y, z);
    const curve = polyCurve([P(2.75, 1.0), P(4.6, 1.8), P(5.4, 4), P(5.4, topY - 3), P(4.6, topY - 0.6), P(2.6, topY + 0.2)]);
    kit.root.add(beamBundle(kit, [curve], { radius: 0.06, tubular: 160, radial: 6 }, { color: theme.slot.embedding, intensity: 2.6, dash: 10, speed: 0.4, useFlow: true }));
  }
  const garr = slab.glow.array as Float32Array;
  const scratch = new Int32Array(slab.n), picked = new Int32Array(B);
  let last = -2;
  return finishKit(kit, {
    radius: 3,
    halo: { radius: 3.1, y: -0.78, color: theme.slot.embedding },
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 2) : a.stepIndex;
      if (s !== last) {
        last = s;
        garr.fill(0);
        const n = pickK(slab.n, B, s * 977 + 3, scratch, picked);
        for (let i = 0; i < n; i++) garr[picked[i]] = 1;
        slab.glow.needsUpdate = true;
      }
      const rise = a.phase === 'forward' ? a.phaseT : a.phase === 'backward' ? 1 - a.phaseT : 0.15;
      for (let i = 0; i < B; i++) {
        const k = picked[i];
        const r = Math.floor(k / cols), c = k % cols;
        setTRS(beams, i, -2.4 + slab.w * (c + 0.5), -0.1, -0.9 + slab.d * (r + 0.5), 0, 0, 0, 1, 0.05 + 1.0 * rise * a.activity, 1);
      }
      commit(beams);
    },
  });
}
