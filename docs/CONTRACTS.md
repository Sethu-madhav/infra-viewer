# LatentBlocks — Build Contracts & Ownership

Source of truth for interfaces: `src/core/types.ts`. **Do not change it without the lead's approval** —
if you need an extra field, add it as an *optional* field and mention it in your final report.

## Stack
Vite 6 · React 19 · TypeScript 5.8 (strict, `noUnusedLocals`) · three 0.178 · @react-three/fiber 9 · drei 10 ·
@react-three/postprocessing 3 · zustand 5 · Tailwind 4 (`@import 'tailwindcss'` in `src/index.css`) · Vitest 3.
Path alias `@/` → `src/`. Package manager: pnpm. All deps already installed — **do not add dependencies**
without strong need (if you must, `pnpm add <pkg>` and report it).

## Core (lead-owned, read-only for subagents)
| File | Purpose |
|---|---|
| `src/core/types.ts` | All contracts: `AtomicModule`, `MetricContribution`, `SimContext`, `SimulationResult`, `VisualHandle`, `FrameState`, `Theme`… |
| `src/core/slots.ts` | `SLOTS` table (phase, resolution order, views, layer anchors), `LAYER_ANCHORS` |
| `src/core/defineModule.ts` | `defineModule`, `defaultsOf`, `normalizeParams`, `carryOverParams` |
| `src/core/registry.ts` | Auto-discovers `src/modules/**/*.module.ts` via `import.meta.glob` (default export = module or array) |
| `src/core/layout.ts` | `clusterLayout()` shared by accelerator + fabric visuals |
| `src/visuals/theme.ts` | `THEME` palette |

## Module file convention
Each module lives in `src/modules/<slot>/`:
- `<id>.module.ts` — **engine agent**. `export default defineModule({ meta, schema, computeMetrics, createGeometry, createMicroGeometry?, compatibility?, inspect? })`.
  `createGeometry` / `createMicroGeometry` delegate to the sibling visual file:
  ```ts
  import { createVisual, createMicroVisual } from './mla.visual';
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
  ```
- `<id>.visual.ts` — **visuals agent**. Exports `createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle`
  and, for slots `posenc`, `attention`, `kernel`, `ffn`, also `createMicroVisual(...)` with the same signature.
  Small modules may build their geometry inline instead (see `norm/dyt.module.ts` and `EXTENDING.md`).
- Hardware: `src/modules/hardware/accelerators.module.ts` default-exports an **array** of modules built from
  `src/data/registries/accelerators.ts`; visual `accelerator.visual.ts` exports
  `createVisual(params, theme, ctx, spec: AcceleratorSpec)`.
- Fabric: `src/modules/fabric/fabrics.module.ts` (array) from `src/data/registries/fabrics.ts`; visual `fabric.visual.ts` exports
  `createVisual(params, theme, ctx, spec: FabricSpec)`.

### Module ids (stable — stored in URLs)
| Slot | ids |
|---|---|
| embedding | `embedding` (params: `vocabSize`, `tied`) |
| posenc | `rope`, `yarn`, `alibi`, `nope`, `learned-absolute` |
| norm | `rmsnorm`, `layernorm`, `dyt` (params: `placement` = `pre`\|`post`\|`sandwich`, `qkNorm`) |
| attention | `mha`, `gqa` (`numKvHeads`), `mqa`, `mla` (`kvLoraRank`, `qLoraRank`, `ropeHeadDim`, `nopeHeadDim`, `vHeadDim`), `swa` (`numKvHeads`, `window`) |
| kernel | `flash-attention`, `eager-attention` |
| ffn | `swiglu`, `geglu`, `relu-mlp` (`ffnDim`), `moe` (`numExperts`, `topK`, `numShared`, `expertDim`, `capacityFactor`, `denseLayers`, `denseFfnDim`) |
| precision | `fp32`, `bf16`, `fp8`, `nvfp4` |
| optimizer | `adamw`, `adam8bit`, `muon`, `adafactor` |
| recompute | `recompute-none`, `recompute-selective`, `recompute-full` |
| parallelism | `ddp`, `zero1`, `zero2`, `zero3` (shared params: `tp`, `pp`, `cp`, `ep`, `virtualStages`) |
| hardware | `h100`, `h200`, `b200`, `b300`, `gb300-nvl72`, `mi300x`, `tpu-v5p`, `tpu-v6e` (shared params: `gpuCount`, `pricePerHour` (0 = registry default)) |
| fabric | `ib-ndr`, `ib-xdr`, `roce-400`, `tpu-ici` |

Swapping modules inside a slot carries over params with the same key & type (`carryOverParams`), so keep shared
param keys identical across siblings (`numKvHeads`, `ffnDim`, `gpuCount`, `tp`…).

## Ownership (disjoint — never edit another agent's files)
| Agent | Owns |
|---|---|
| **Engine (A+C)** | `src/data/**`, `src/engine/**`, `src/modules/**/*.module.ts`, `tests/**`, `src/**/*.test.ts` for those |
| **Visuals (B)** | `src/visuals/**` (except `theme.ts` — may extend with optional additions), `src/modules/**/*.visual.ts` |
| **Scene/UI (D)** | `src/app/**`, `src/scene/**`, `src/ui/**`, `src/state/**`, `src/index.css`, `src/main.tsx`, `index.html` |
| Lead | `src/core/**`, docs, configs, integration |

## Runtime flow
1. UI holds `ArchConfig` A (and B in diff mode) in zustand.
2. `simulate(config)` (`src/engine/simulate.ts`) → `SimulationResult` (pure, < 1 ms, memoised per config).
3. Scene: for each slot whose `SlotDef.views` includes the current zoom level, call
   `module.createGeometry(params, THEME, ctx)` (or `createMicroGeometry` in micro view), place the handle's
   `object` at `SlotDef.layerAnchor` (layer view: `layerPlacement(slot, moduleId)`, which docks `posenc` per
   family via `posencDock`), and **rebuild only that slot** when its module id or params change
   (dispose the old handle). Stack view (tower of N layers) is built by the scene itself, coloured by `meta.color`.
4. Each frame: the scene mutates ONE `FrameState`, sets `severity`/`heatColor`/`hovered`/`selected` per handle,
   calls `handle.update(frame)`. No React state updates inside `useFrame`.
5. Animation clock: one training step lasts a visual duration proportional to `sim.timing.stepTimeS`
   (normalised so A/B keep their real ratio); phases follow `sim.timing.phases`.
