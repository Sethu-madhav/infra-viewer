import { BoxGeometry, EdgesGeometry, LineSegments, Mesh, PlaneGeometry, Vector3, type ShaderMaterial } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { crystalMat, glassMat, glowMat, lineMat, metalMat, tileGridMat } from '../lib/materials';
import { commit, instanced, setTRS } from '../lib/instancing';
import { arcCurve, lineCurve } from '../lib/geo';
import { mesh, rimShell } from '../lib/meshes';
import { beamBundle } from '../lib/beams';

/** Causal tile cursor walk: idx → (row, col) for col ≤ row. Writes into the tile-grid uniforms. */
function setCursor(mat: ShaderMaterial, n: number, progress: number): { row: number; col: number } {
  const total = (n * (n + 1)) / 2;
  let idx = Math.floor((((progress % 1) + 1) % 1) * total);
  let row = 0;
  while (idx > row) {
    idx -= row + 1;
    row++;
  }
  const cur = mat.uniforms.uCursor.value as { x: number; y: number };
  cur.x = idx;
  cur.y = row;
  return { row, col: idx };
}

function frame(kit: Kit, w: number, h: number, d: number, color: string): LineSegments {
  const box = kit.bag.add(new BoxGeometry(w, h, d));
  const edges = kit.bag.add(new EdgesGeometry(box));
  return new LineSegments(edges, lineMat(kit, color, 2.2, 0.9));
}

/**
 * FlashAttention overlay (placed at the attention anchor): a translucent causal attention matrix
 * behind the attention sculpture with an SRAM shimmer block sweeping tile-by-tile (forward →, backward ←).
 */
export function buildFlash(_params: Params, theme: Theme, ctx: VisualBuildContext, micro = false): VisualHandle {
  const kit = createKit(theme, ctx, micro ? 'flash-micro' : 'flash-attention');
  const n = micro ? (kit.low ? 8 : 12) : kit.low ? 6 : 8;
  const S = micro ? 7 : 4.4;
  const z = micro ? 0 : -3.85;
  const mat = tileGridMat(kit, { tilesX: n, tilesY: n, color: theme.accent.ice, hot: theme.accent.cyan, causal: true, opacity: 0.1 });
  const plane = new Mesh(kit.bag.add(new PlaneGeometry(S, S)), mat);
  plane.position.z = z;
  kit.root.add(plane);
  const fr = frame(kit, S + 0.1, S + 0.1, 0.12, theme.accent.ice);
  fr.position.z = z;
  kit.root.add(fr);
  // SRAM block hovering over the active tile.
  const t = S / n;
  const sram = mesh(kit, new BoxGeometry(t * 0.92, t * 0.92, 0.22), crystalMat(kit, { color: theme.accent.cyan, intensity: 2.4, body: 0.9, rim: 2.5, opacity: 0.85, base: -t / 2, height: t }));
  rimShell(kit, sram, theme.accent.ice, 2.4, 2, 1.04);
  kit.root.add(sram);
  let hbm: Mesh | null = null;
  if (micro) {
    // SRAM chip (right) and HBM banks (left) with load/store beams.
    const chip = mesh(kit, new BoxGeometry(1.4, 1.4, 0.4), crystalMat(kit, { color: theme.accent.cyan, intensity: 2, body: 0.8, opacity: 0.8, base: -0.7, height: 1.4 }));
    chip.position.set(4.9, 1.6, 0);
    kit.root.add(chip);
    hbm = mesh(kit, new BoxGeometry(1.2, 4.2, 1.0, 1, 6, 1), metalMat(kit, '#1a1440', { emissive: theme.accent.violet, emissiveIntensity: 0.6 }));
    hbm.position.set(-5.0, 0, 0);
    kit.root.add(hbm);
    kit.root.add(
      beamBundle(
        kit,
        [arcCurve(new Vector3(-4.4, 1.5, 0), new Vector3(4.2, 1.8, 0), 3.0), arcCurve(new Vector3(-4.4, 0.8, 0.2), new Vector3(4.2, 1.4, 0.2), 2.4)],
        { radius: 0.04, tubular: 64 },
        { color: theme.accent.cyan, intensity: 2.2, dash: 6, speed: 0.6 },
      ),
    );
    kit.root.add(beamBundle(kit, [arcCurve(new Vector3(4.2, 1.0, -0.2), new Vector3(-4.4, -1.4, -0.2), -2.6)], { radius: 0.03, tubular: 64 }, { color: theme.accent.magenta, intensity: 2, dash: 4, speed: 0.3 }));
  } else {
    const sramChips = instanced(kit, kit.bag.add(new BoxGeometry(0.28, 0.28, 0.28)), glowMat(kit, theme.accent.cyan, 2.6), 4, 'sram-chips');
    for (let i = 0; i < 4; i++) setTRS(sramChips, i, S / 2 + 0.35, S / 2 - 0.3 - i * 0.42, z, 0, 0, 0, 1);
    commit(sramChips);
    kit.root.add(sramChips);
  }
  return finishKit(kit, {
    radius: micro ? 6 : 4.6,
    halo: micro ? false : { radius: 3.5, y: -2.62, color: theme.accent.ice },
    update(a) {
      const { row, col } = setCursor(mat, n, a.flow * 0.25);
      sram.position.set(-S / 2 + (col + 0.5) * t, S / 2 - (row + 0.5) * t, z + 0.18);
      if (hbm) hbm.rotation.y = Math.sin(a.t * 0.3) * 0.1;
    },
  });
}

/** Eager attention: a heavy materialised L×L score slab with thick HBM read/write traffic. */
export function buildEager(_params: Params, theme: Theme, ctx: VisualBuildContext, micro = false): VisualHandle {
  const kit = createKit(theme, ctx, micro ? 'eager-micro' : 'eager-attention');
  const n = micro ? 12 : 8;
  const S = micro ? 6.4 : 4.4;
  const z = micro ? 0 : -3.85;
  const slabs = micro ? 2 : 1;
  const mats: ShaderMaterial[] = [];
  for (let s = 0; s < slabs; s++) {
    const slab = mesh(kit, new BoxGeometry(S, S, 0.32), glassMat(kit, s === 0 ? theme.accent.amber : theme.accent.coral, { opacity: 0.32, emissiveIntensity: 0.5 }));
    slab.position.set(s * 0.5, s * 0.5, z - s * 0.9);
    kit.root.add(slab);
    const m = tileGridMat(kit, { tilesX: n, tilesY: n, color: s === 0 ? theme.accent.amber : theme.accent.coral, hot: theme.accent.gold, causal: true, fill: 1, opacity: 0.2 });
    mats.push(m);
    const face = new Mesh(kit.bag.add(new PlaneGeometry(S * 0.98, S * 0.98)), m);
    face.position.set(s * 0.5, s * 0.5, z - s * 0.9 + 0.17);
    kit.root.add(face);
  }
  const hbmY = micro ? -4.6 : -2.95;
  const hbm = mesh(kit, new BoxGeometry(S, 0.45, 0.9, 8, 1, 1), metalMat(kit, '#24120e', { emissive: theme.accent.coral, emissiveIntensity: 0.7 }));
  hbm.position.set(0, hbmY, z);
  kit.root.add(hbm);
  const up: ReturnType<typeof lineCurve>[] = [];
  const down: ReturnType<typeof lineCurve>[] = [];
  const lanes = micro ? 10 : 7;
  for (let i = 0; i < lanes; i++) {
    const x = -S / 2 + 0.3 + ((S - 0.6) * i) / (lanes - 1);
    const top = new Vector3(x, -S / 2 + 0.1, z + 0.3);
    const bot = new Vector3(x, hbmY + 0.25, z + 0.3);
    (i % 2 === 0 ? up : down).push(i % 2 === 0 ? lineCurve(bot, top) : lineCurve(top, bot));
  }
  const thick = micro ? 0.07 : 0.05;
  kit.root.add(beamBundle(kit, up, { radius: thick, tubular: 6 }, { color: theme.accent.amber, intensity: 2.6, dash: 3, speed: 1.2 }));
  kit.root.add(beamBundle(kit, down, { radius: thick, tubular: 6 }, { color: theme.accent.coral, intensity: 2.6, dash: 3, speed: 1.2 }));
  return finishKit(kit, {
    radius: micro ? 6 : 4.6,
    halo: micro ? false : { radius: 3.5, y: -2.62, color: theme.accent.amber },
    update(a) {
      for (const m of mats) setCursor(m, n, a.t * 0.4);
    },
  });
}
