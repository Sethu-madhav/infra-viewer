# Extending LatentBlocks

Every architectural choice in LatentBlocks is an **atomic module**: one file that tells the
simulation engine what the choice costs and tells the scene what it looks like. Modules are
discovered automatically. You don't need to touch the core, the engine, the UI or a registry list.

```
src/modules/<slot>/<id>.module.ts   ← drop a file here, run `pnpm dev`, it appears in the UI
```

`src/core/registry.ts` globs `src/modules/**/*.module.ts`. The default export may be one module or
an array of modules; the hardware and fabric slots use arrays built from data registries.

## A complete module in 47 lines

[`src/modules/norm/dyt.module.ts`](src/modules/norm/dyt.module.ts) ships in the app as a worked
example. It adds **Dynamic Tanh** (Zhu et al. 2025, *Transformers without Normalization*) to the
Normalization slot: engine metrics, compatibility warnings, the inspect card, a cited paper and a
custom animated 3D visual.

```ts
import { Mesh, TorusGeometry } from 'three';
import { defineModule } from '@/core/defineModule';
import { clayMat, createKit, finishKit, normSiteYs, qkNormRings } from '@/visuals/lib';
import { NORM_SCHEMA, normInspect, normIssues, normMetrics } from '../_shared/norm';

/** DyT: y = γ·tanh(α·x) + β — an element-wise, reduction-free drop-in for LayerNorm. */
export default defineModule({
  meta: {
    id: 'dyt',                       // stable: stored in share URLs
    name: 'Dynamic Tanh',
    shortName: 'DyT',                // label on the swap pill
    slot: 'norm',
    category: 'Normalization',
    tags: ['norm-free', 'elementwise', '2025'],
    description: 'Replaces normalisation with a learnable scaled tanh: …',
    paperCitation: { label: 'Zhu et al. 2025 — Transformers without Normalization (arXiv:2503.10622)', url: 'https://arxiv.org/abs/2503.10622' },
    color: '#f472b6',                // must be unique within the slot (tested)
    order: 2,                        // position among siblings
  },
  schema: NORM_SCHEMA, // same keys as RMSNorm/LayerNorm → placement & QK-Norm carry over on hot-swap
  computeMetrics: (ctx, p) => normMetrics(ctx, p, 2), // γ and β per channel (α is one scalar)
  compatibility: (ctx, p) => normIssues(ctx, p),
  inspect: (p, ctx, r) => normInspect('DyT', 'y = γ ⊙ tanh(α·x) + β', p, ctx, r),
  createGeometry: (p, theme, ctx) => {
    const kit = createKit(theme, ctx, 'dyt');
    const ys = normSiteYs(p, ctx.anchors); // pre / post / sandwich, same sites as RMSNorm
    const geo = kit.bag.add(new TorusGeometry(3.4, 0.06, 8, kit.seg(128, 64)));
    geo.rotateX(Math.PI / 2);
    const mat = clayMat(kit, theme.accent.magenta, { roughness: 0.7 });
    const rings = ys.map((y) => {
      const m = new Mesh(geo, mat);
      m.position.y = y;
      kit.root.add(m);
      return m;
    });
    const qk = qkNormRings(kit, p, ctx.anchors, theme.accent.magenta); // only when qkNorm is on
    return finishKit(kit, {
      radius: 3.7,
      halo: { radius: 3.85, y: ys[0] - 0.05, color: theme.accent.magenta },
      // Rings squash with a tanh-shaped pulse: saturating, never normalising.
      update: (a) => {
        rings.forEach((m, i) => m.scale.setScalar(1 + 0.06 * Math.tanh(3 * Math.sin(a.t * 2 + i))));
        qk?.update(a.t);
      },
    });
  },
});
```

Save the file and Vite hot-reloads. DyT appears as a third pill next to RMS / LN in the sidebar and
inspect card, the telemetry updates, A/B diff and share links work, and `pnpm test` adds it to the
"hot-swap every module into every slot of every preset" sweep.

## The contract (`src/core/types.ts`)

| Field | Required | What it does |
|---|---|---|
| `meta` | ✓ | id, names, slot, citation, colour (used by the stack tower, heatmap legend and UI accents) |
| `schema` | ✓ | Typed params. `int`/`float` (with `min`/`max`/`step`, optional `scale: 'log'`, `unit`, `advanced`), `bool`, `enum`. The UI generates the controls, and `normalizeParams` clamps values from URLs and imports. |
| `computeMetrics(ctx, params)` | ✓ | Returns a `MetricContribution`: what this module adds to the model. It must be pure and fast (< 0.1 ms). |
| `createGeometry(params, theme, ctx)` | ✓ | Returns a `VisualHandle {object, update(frame), dispose(), radius}` for the Layer/Cluster views. |
| `createMicroGeometry` | | Close-up kernel visual for the Micro-Kernel view (posenc / attention / kernel / ffn slots). |
| `compatibility(ctx, params)` | | `Issue[]` (`error` / `warning` / `info`). Shown in the sidebar and in `sim.issues`. |
| `inspect(params, ctx, result)` | | Click-to-inspect card: tensor I/O shapes, equations, notes, stats. |

### Structure slots vs policy slots

**Structure** slots (`embedding`, `posenc`, `norm`, `attention`, `ffn`) contribute *additive*
per-layer quantities, which the engine sums across slots:

| `MetricContribution` field | Meaning |
|---|---|
| `paramsPerLayer` / `activeParamsPerLayer` | weights per layer (active ≠ total for MoE) |
| `globalParams` / `globalActiveParams` | outside the stack (embeddings, LM head, final norm) |
| `matmulFlopsPerTokenPerLayer` | forward weight-matmul FLOPs, ≈ 2 × active matmul params |
| `attnFlopsPerTokenPerLayer` | context-dependent FLOPs (QKᵀ, AV), already causal-halved |
| `kvCacheElemsPerTokenPerLayer` | inference KV cache (elements; the precision slot sets bytes) |
| `activationElemsPerTokenPerLayer` | saved-for-backward activations (Korthikanti et al. accounting) |
| `quadraticActivationElemsPerTokenPerLayer` | activations ∝ seqLen (eager softmax probabilities) |
| `a2aElemsPerTokenPerLayer`, `expertParamsPerLayer` | MoE dispatch volume and EP-sharded weights |

**Policy** slots (`hardware`, `fabric`, `precision`, `optimizer`, `recompute`, `kernel`,
`parallelism`) return one policy object instead (`cluster`, `fabric`, `numerics`, `optimizer`,
`recompute`, `kernel`, `parallel`). They resolve first, in slot order. A policy module may read the
policies of *earlier* slots from `ctx` (e.g. precision reads `ctx.cluster.accelerator` to pick a supported dtype).

`ctx` gives you `model` (`nLayers`, `dModel`, `nHeads`, `headDim`), `training` (`seqLen`, batch
sizes, `totalTokens`), `derived` (tokens per step, micro-batches per step, total steps, node count), the resolved policies,
and the raw `config` for cross-slot checks.

## Visuals

`src/visuals/lib` is the shared procedural toolkit:

- `createKit(theme, ctx, name)` returns `{ root, bag, fx, u, anim, seg }`. Add every geometry, material and texture to `kit.bag` and it is freed on dispose.
- `finishKit(kit, { radius, halo, update })` returns a `VisualHandle` with the shared animation clock, heatmap tint, hover/selection halo and disposal. `update(anim, frame)` runs every frame. Mutate objects there; don't allocate or set React state.
- Materials: `clayMat` (matte clay, the default), `glassMat` (frosted translucent clay), `lineMat`, `beamMat` (clay pipes with travelling bands) and `particleMat` (flow balls). Use `instanceClay` for an `InstancedMesh` coloured per instance, and `makeClayMaterial` for scene-built parts outside a kit. Custom shaders read the kit uniforms (`uTime`, `uFlow`, `uDir`, `uPhaseColor`, `uHeat`, `uNight`) so they follow the training-phase animation, heatmap and stage tone automatically.
- Clay primitives (`src/visuals/lib/clay.ts`): `puckGeo`, `washerGeo`, `sectorGeo`, `roundedBoxGeo`, `beanGeo`, `ballGeo`, `slabFromShape`, `clayMesh`, `clayPipe`, `plinth`, `diorama`, plus animation helpers (`gaussBump`, `cosBump`, `wrap01`, `stepEase`, `phaseClay`).
- `ClockIntegrator` (`lib/kit.ts`) applies the shared clock rules (playback speed × step rate while playing, flow held while paused) for animated parts built outside `finishKit`.
- `instanced(kit, geo, mat, count, name)`, `setTRS`, `commit` draw repeated parts in one call.
- `normSiteYs(params, anchors)` and `qkNormRings(kit, params, anchors, color)` place norm collars from the shared `placement` / `qkNorm` params, so every Normalization module follows the user's choice after a hot-swap.
- `ctx.anchors` (`LAYER_ANCHORS`) gives the y positions of the layer block (embedding −8, posenc −3.6, attention 0, FFN 7.4, …). `ctx.sim` holds the live `SimulationResult` if the geometry should reflect numbers.

Larger modules split their visuals into a sibling `<id>.visual.ts` that delegates to
`src/visuals/builders/*` (see `mla.visual.ts`). That keeps the engine file free of three.js code.

## Other extension points

| Add… | Where |
|---|---|
| An accelerator | One entry in `src/data/registries/accelerators.ts` (HBM, bandwidth, peak TFLOPs per dtype, NVLink domain, TDP, price, `sources`). `accelerators.module.ts` turns each entry into a module. |
| A network fabric | `src/data/registries/fabrics.ts` |
| A preset | `src/data/presets.ts`: `makeConfig(name, model, training, { slot: id \| [id, params] })`. Omitted slots use the slot default. Set `abPartner` to auto-load a B side in A/B mode. |
| Shared math for siblings | `src/modules/_shared/<slot>.ts`. Siblings that share **param keys** (`numKvHeads`, `ffnDim`, `gpuCount`, `tp`, …) keep the user's values when hot-swapped (`carryOverParams`). |

## Checklist

1. `pnpm typecheck && pnpm test`. The sweep checks every module in every preset for finite metrics, no throws and a working `inspect()`, and checks that each slot's colours are unique and every module cites its source with an https link.
2. Cite the paper or vendor datasheet behind every number in `meta.paperCitation` (or `sources` for registries).
3. Never rename an `id`, because share links store it. Add a new module instead.
