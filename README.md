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

- **Hot-swap 47 atomic modules across 12 slots.** The sidebar and the click-to-inspect card list every option in each slot:

  | Slot | Modules |
  |---|---|
  | Embedding | token embedding + LM head |
  | Positional encoding | RoPE, YaRN, ALiBi, NoPE, learned absolute |
  | Normalization | RMSNorm, LayerNorm, DyT |
  | Attention | MHA, GQA, MQA, MLA, SWA |
  | Attention kernel | FlashAttention, eager |
  | FFN | SwiGLU, GeGLU, ReLU/GeLU MLP, MoE |
  | Precision | FP32, BF16, FP8, NVFP4 |
  | Optimizer | AdamW, 8-bit Adam, Muon, Adafactor |
  | Activation checkpointing | none, selective, full |
  | Parallelism | DDP, ZeRO-1/2/3 × TP / PP / CP / EP |
  | Accelerators | H100, H200, B200, B300, GB300 NVL72, MI300X, TPU v5p, TPU v6e |
  | Fabrics | InfiniBand NDR / XDR, RoCE, TPU ICI |

  Shared parameters (`numKvHeads`, `ffnDim`, `tp`, …) carry over when you swap.
- **Four zoom levels** (keys `1`–`4`):
  - **Cluster**: nodes, GPUs and animated PP / DP / EP traffic.
  - **Model Stack**: the layer tower.
  - **Layer**: one transformer block with every module's geometry.
  - **Micro-Kernel**: close-ups of the attention, positional-encoding, kernel and FFN modules.
- **Animated training loop.** Forward, loss, backward and gradient-sync phases play at a speed proportional to the simulated step time.
- **Bottleneck heatmap** (`H`). Tints each module by its share of step time, coloured by kind: compute, HBM, communication or pipeline bubble.
- **A/B diff** (`B`). Split-screen or ghost overlay, with delta badges for throughput, KV cache, $/hr, run cost, training days, MFU and VRAM. The **A/B demo** button loads *Classic Baseline* (H200 · MHA · RoPE · dense · BF16) against *Frontier Showcase* (B300 · MLA · NoPE · MoE · NVFP4 · Muon).
- **Click to inspect** any module. The card shows tensor shapes, equations, live stats, the source paper and the swap controls.
- **Share and save.** The full A/B state lives in the URL hash, with JSON export/import.

## How the numbers are computed

`src/engine/simulate.ts` is a pure function `ArchConfig → SimulationResult` that runs in under 1 ms.
Each module contributes either additive per-layer quantities (params, FLOPs, KV cache, activations)
or a policy (accelerator, numerics, optimizer state, recompute, kernel, parallel layout). The engine
then derives:

- **Memory per GPU**: weights, gradients, optimizer state and master weights sharded by ZeRO stage and TP/PP/EP. Activations follow the Korthikanti et al. 2022 accounting, adjusted for recompute and FlashAttention.
- **Step time**: a roofline of compute vs HBM time per GPU at a calibrated achievable fraction of peak. Collectives (TP all-reduce, PP p2p, DP reduce-scatter/all-gather, EP all-to-all, CP ring) are timed with α–β models over NVLink or the scale-out fabric, with overlap, plus the 1F1B / interleaved pipeline bubble.
- **Outputs**: throughput, MFU / HFU, training days, GPU-hours, energy and cost from the accelerator TDP and $/hr.

Formulas follow the Hugging Face *Ultra-Scale Playbook* and the JAX *How to Scale Your Model* book.
Each module cites its paper, and every accelerator spec cites a vendor datasheet.

**Calibration against published runs** (`tests/simulate.test.ts`; `REPORT=1 pnpm vitest run tests/report.test.ts` prints the full table):

| Preset | Simulated | Published |
|---|---|---|
| Llama-3.1 405B, 16K H100, TP8·PP16 | 41.1 % MFU | 38–43 % (Llama 3 paper §3.3) |
| DeepSeek-V3 671B, 2,048 GPUs, FP8, EP64 | 2.74 M GPU-hours | 2.664 M (DeepSeek-V3 report) |
| Llama-3 70B, 4K H100 | 48 % MFU, 40 days | — (illustrative layout) |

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
[EXTENDING.md](EXTENDING.md) walks through a complete 44-line module (Dynamic Tanh normalization,
which ships in the app) and documents the contract.

## Keyboard

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Cluster / Model Stack / Layer / Micro-Kernel |
| `Space` | play / pause the training loop |
| `H` | bottleneck heatmap |
| `B` | cycle A/B mode (single → split → ghost) |
| `Esc` | deselect and reframe |
