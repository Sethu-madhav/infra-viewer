# LatentBlocks

**A real-time 3D visualizer for LLM architectures and distributed training.** Swap any building
block of a transformer or its training setup (RoPE → NoPE, MHA → MLA, dense → MoE, BF16 → NVFP4,
H200 → B300) and the 3D scene and the training telemetry update instantly: tokens/s, step time,
MFU, VRAM breakdown, KV cache, communication bottleneck, training days, power and cost.

Built with Vite · React 19 · TypeScript (strict) · three.js · @react-three/fiber · zustand · Tailwind 4.

```bash
pnpm install
pnpm dev          # http://localhost:5173
pnpm test         # Vitest: engine math, calibration against published runs, visual disposal
pnpm build        # typecheck + production bundle
```

## What you can do

- **Hot-swap 53 atomic modules across 12 slots.** The sidebar (collapsible tiers with a one-line summary each, a search filter and a mini KPI strip) and the click-to-inspect card list every option in each slot:

  | Slot | Modules |
  |---|---|
  | Embedding | token embedding + LM head |
  | Positional encoding | RoPE, YaRN, ALiBi, NoPE, learned absolute |
  | Normalization | RMSNorm, LayerNorm, DyT |
  | Attention | MHA, GQA, MQA, MLA, SWA |
  | Attention kernel | FlashAttention (FA2 / FA3 / FA4, optional FP8 attention), eager |
  | FFN | SwiGLU, GeGLU, ReLU/GeLU MLP, MoE |
  | Precision | FP32, BF16, FP8, NVFP4 |
  | Optimizer | AdamW, 8-bit Adam, Muon, Adafactor |
  | Activation checkpointing | none, selective, full |
  | Parallelism | DDP, ZeRO-1/2/3 × TP / PP / CP / EP |
  | Accelerators | NVIDIA H100, H800, H200, B200, B300, GB300 NVL72, Vera Rubin NVL72 · AMD MI300X, MI325X, MI355X · Google TPU v5p, v6e, v7 (Ironwood) |
  | Fabrics | InfiniBand NDR / XDR, RoCE 400G / 800G (Spectrum-X800), TPU ICI + DCN |

  Shared parameters (`numKvHeads`, `ffnDim`, `tp`, …) carry over when you swap.
- **Four zoom levels** (keys `1`–`4`):
  - **Cluster**: nodes, GPUs and animated PP / DP / EP traffic. Double-click a node to drop into the model stack.
  - **Model stack**: the layer tower.
  - **Layer**: one transformer block with every module's geometry.
  - **Micro-kernel**: close-ups of the attention, positional-encoding, kernel and FFN modules.
- **Animated training loop.** Forward, loss, backward and gradient-sync phases play at a speed proportional to the simulated step time.
- **Bottleneck heatmap** (`H`). Tints each module by its share of step time, coloured by kind: compute, HBM, communication or pipeline bubble.
- **A/B diff** (`B`). Split-screen or a ghost overlay tinted in side B's colour, with delta badges for throughput, KV cache, $/hr, run cost, training days, MFU and VRAM. When the two sides train in different precisions the banner also compares achieved TFLOP/s per GPU, because each side's MFU is measured against its own dtype's peak. On windows narrower than 1500 px, split mode folds the side panels away. The **A/B demo** button loads *Classic Baseline* (H200 · MHA · RoPE · dense · BF16) against *Frontier Showcase* (B300 · MLA · NoPE · MoE · NVFP4 · Muon).
- **Click to inspect** any module. The card shows tensor shapes, equations, live stats, the source paper and the swap controls; attention, positional-encoding, kernel and FFN cards have a button that zooms into their micro-kernel view.
- **Share and save.** The A/B state lives in a compact URL hash (default params stripped, B only while A/B is on; older links still open), with JSON export/import. **Reset** in the sidebar header reverts edits to the loaded preset.

## How the numbers are computed

`src/engine/simulate.ts` is a pure function `ArchConfig → SimulationResult` that runs in under 1 ms.
Each module contributes either additive per-layer quantities (params, FLOPs, KV cache, activations)
or a policy (accelerator, numerics, optimizer state, recompute, kernel, parallel layout). The engine
then derives:

- **Memory per GPU**: weights, gradients, optimizer state and master weights sharded by ZeRO stage and TP/PP/EP (×2 parameters under DualPipe). Activations follow the Korthikanti et al. 2022 accounting, adjusted for recompute and FlashAttention. Sizes are shown in binary units (GiB); vendor capacities are decimal GB, so an "80 GB" H100 reads 74.5 GiB.
- **Step time**: a roofline of compute vs HBM time per GPU at a calibrated achievable fraction of peak (low-precision recipes apply their relative efficiency once; MoE capacity-factor padding costs time but is excluded from MFU). Collectives (TP all-reduce, PP p2p, DP reduce-scatter/all-gather, EP all-to-all, CP ring) are timed with α–β models over NVLink, TPU ICI (per torus axis; DCN between pods) or the scale-out fabric, with overlap, plus the 1F1B / interleaved / DualPipe pipeline bubble.
- **Outputs**: throughput, MFU / HFU, training days, GPU-hours, energy and cost from the accelerator TDP and $/hr.

Formulas follow the Hugging Face *Ultra-Scale Playbook* and the JAX *How to Scale Your Model* book.
Each module cites its paper, and every accelerator spec cites a vendor datasheet.

**Calibration against published runs** (`tests/simulate.test.ts`; `REPORT=1 pnpm vitest run tests/report.test.ts` prints the full table):

| Preset | Simulated | Published |
|---|---|---|
| Llama-3.1 405B, 16K H100, TP8·PP16 | 41.0 % MFU | 38–43 % (Llama 3 paper §3.3) |
| DeepSeek-V3 671B, 2,048 H800, FP8, EP64, DualPipe | 1.53 M GPU-hours | 2.664 M (DeepSeek-V3 report) |
| Llama-3 70B, 4K H100 | 49 % MFU, 39 days | — (illustrative layout) |

The DeepSeek-V3 estimate is about 0.57× the published figure. With near-perfect DualPipe overlap of the
expert all-to-all, FP8 GEMMs and no fudge factor, the model has no term for the remaining real-world
losses (routing imbalance, MTP head, the batch-size ramp, restarts), so it is optimistic for that run.
The test band is 0.4–2.5×.

These figures are first-order estimates for comparing designs, not a replacement for profiling.

## Project layout

```
src/core/       contracts (types.ts), slot table, module registry, defineModule
src/engine/     simulate() + collectives, hardware, memoisation
src/data/       accelerator & fabric registries (with sources), presets
src/modules/    one folder per slot; every *.module.ts is auto-registered
src/visuals/    procedural geometry toolkit, shaders, per-module builders
src/scene/      R3F scene: zoom views, stack tower, cluster traffic, labels, popovers
src/ui/         HUD: top bar, module swapper, telemetry drawer, timeline
src/state/      zustand store, URL hash, sanitising imports
tests/          engine math, calibration, robustness sweep
```

## Adding a module

Drop one `*.module.ts` file into `src/modules/<slot>/`. You don't need any core, engine or UI changes.
[EXTENDING.md](EXTENDING.md) walks through a complete 47-line module (Dynamic Tanh normalization,
which ships in the app) and documents the contract.

## Keyboard

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Cluster / Model stack / Layer / Micro-kernel |
| `Space` | play / pause the training loop |
| `H` | bottleneck heatmap |
| `B` | cycle A/B mode (single → split → ghost) |
| `Esc` | deselect and reframe |
