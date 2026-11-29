# LatentBlocks

**A real-time 3D visualizer and analytical simulator for LLM architectures and distributed training.** Swap any building block of a transformer or its training setup (RoPE → NoPE, MHA → MLA, dense → MoE, BF16 → NVFP4, H200 → B300) or import a model directly from Hugging Face, and both the 3D diorama and the training telemetry update instantly: tokens/s, step time, MFU/HFU, VRAM breakdown, roofline, KV cache, communication bottleneck, training days, power and cost.

Built with Vite · React 19 · TypeScript (strict) · three.js · @react-three/fiber · zustand · Tailwind 4.

```bash
pnpm install
pnpm dev          # http://localhost:5173
pnpm test         # Vitest: engine math, calibration, HF import, visual disposal
pnpm typecheck    # TypeScript check
pnpm build        # typecheck + production bundle
```

## Features

### 53 atomic modules across 12 slots

Hot-swap any architectural or runtime block from the left sidebar (collapsible taxonomy tiers with live summaries, a search filter and a mini KPI strip) or directly from a module's inspect card. Shared parameters (`numKvHeads`, `ffnDim`, `tp`, `gpuCount`, …) carry over across swaps, and switching accelerators automatically follows their native scale-out fabric.

| Slot | Modules |
|---|---|
| **Embedding & LM head** | Token embedding + LM head (tied or untied) |
| **Positional encoding** | RoPE, YaRN, ALiBi, NoPE, Learned absolute |
| **Normalization** | RMSNorm, LayerNorm, DyT (pre, post, or sandwich norm; optional QK-Norm) |
| **Attention** | MHA, GQA, MQA, MLA, SWA (sliding-window & interleaved local/global) |
| **Attention kernel** | FlashAttention (auto / FA2 / FA3 / FA4, optional FP8 attention core), Eager |
| **FFN / MLP** | SwiGLU, GeGLU, ReLU/GeLU MLP, MoE (routed + shared experts, dense layers, node-limited routing) |
| **Precision** | FP32, BF16, FP8 (tensor-wise / block-wise), NVFP4 |
| **Optimizer** | AdamW, 8-bit Adam, Muon, Adafactor |
| **Activation checkpointing** | None, Selective, Full (configurable checkpointed %) |
| **Parallelism** | DDP, ZeRO-1 / ZeRO-2 / ZeRO-3 × TP / PP / CP / EP (1F1B, interleaved 1F1B, DualPipe) |
| **Accelerators** | NVIDIA H100, H800, H200, B200, B300, GB300 NVL72, Vera Rubin NVL72 · AMD MI300X, MI325X, MI355X · Google TPU v5p, v6e (Trillium), v7 (Ironwood) |
| **Scale-out fabrics** | InfiniBand NDR 400G / XDR 800G, RoCEv2 400G / 800G (Spectrum-X800), Google TPU ICI pod + DCN |

The **Model & training** tier controls layer count, `d_model` (with an optional lock that trades off head count and head dim), context length (up to 1M), batch sizes, token budget, and **looped / recurrent-depth** parameters (loop passes, core layer span, shared vs per-pass KV cache).

### Four zoom levels (`1`–`4`)

- **`1` Cluster** — Nodes, accelerators and animated TP / PP / DP / EP collective traffic over the scale-up domain and scale-out fabric. Double-click a node to drop into the model stack.
- **`2` Model stack** — The full layer tower colored by pipeline stage, with attention and dense/MoE inlays and an animated forward/backward pulse rail. Click the tower to drop into a layer.
- **`3` Layer** — A single dissected Transformer block on a plinth (Embedding → repeated `[Attention bay, ⊕, FFN bay, ⊕]` × N with an animated residual highway and context-docked positional encoding → Final norm → LM head) fronted by a low **runtime bench** holding the four policy instruments (Precision, Checkpointing, Optimizer, Parallelism) and their live service lanes.
- **`4` Micro-kernel** — Close-up procedural visuals for six slots: **Embedding**, **Positional encoding**, **Normalization**, **Attention**, **Attention kernel**, and **FFN**. Pressing `4` while one of those slots is selected opens its close-up directly, or switch subjects from the timeline bar.

### Inspection, telemetry and playback

- **Click to inspect** any 3D block for a visual reading key, tensor I/O shapes, equations, live stats, bottleneck notes, source paper/datasheet links, inline swap/parameter controls, and a micro-kernel jump button.
- **Animated training loop & timeline** — Forward, loss, backward and gradient-sync phases play at a configurable speed (`0.5×`–`16×`) with a scrubbable phase bar, live step counter, and context-aware phase narration describing what the current config is doing at the active zoom level.
- **Bottleneck heatmap (`H`)** — Tints each module by its share of step time, colored by bottleneck kind (compute, HBM memory, interconnect, or OOM).
- **Telemetry drawer** — Live throughput (cluster and per-GPU), MFU (against compute dtype peak, plus BF16-equivalent for FP8/FP4) and HFU, step time, VRAM breakdown vs HBM capacity, step-time breakdown, interactive **roofline plot** (click any kernel point to focus its slot), exposed vs overlapped communication breakdown, inference KV cache sizing (per token, per sequence, and reduction vs MHA), and full run estimates (days, GPU-hours, cost, MW/MWh, total/active/effective parameters).
- **Presets & Hugging Face Hub import** — Ships with 7 reference presets (*Llama-3 70B*, *Llama-3.1 405B*, *DeepSeek-V3 671B*, *GPT-3 175B*, *Minimal 1B*, *Frontier Showcase*, *Classic Baseline*). Click **`+ HF`** in the top bar to import any Hugging Face decoder model by `org/model` or URL (with optional read token for gated repos, or by pasting `config.json` directly); LatentBlocks maps its architecture (including MLA, MoE, interleaved sliding-window attention and looped/recurrent-depth configs) onto the slots, sizes a fitting H100 mesh, notes any approximations, and saves it as a local preset.
- **Share, export & appearance** — State syncs to a compact URL hash (default parameters stripped; older links remain readable), with JSON export/import and one-click **Reset** to the active preset. The timeline bar includes a light/dark HUD toggle and 3D stage tone swatches (`Auto`, `Sky`, `Sage`, `Grey`, `Night`).

## How the numbers are computed

`src/engine/simulate.ts` is a pure function `ArchConfig → SimulationResult` that runs in under 1 ms. Policy slots resolve first (hardware → fabric → precision → optimizer → recompute → kernel → parallelism), followed by additive structure slots (embedding, positional encoding, normalization, attention, FFN) and cross-slot compatibility checks. The engine then derives:

- **Parameters & FLOPs**: Total and active parameters (distinguishing MoE and looped/recurrent-depth stacks with unique vs effective unrolled layers and truncated BPTT), plus `6·N·D` + causal attention FLOPs and hardware FLOPs including capacity-factor padding, activation recomputation, and fused-attention on-chip backward recompute.
- **Memory per GPU**: Weights, gradients, optimizer state and FP32 master weights sharded by ZeRO stage and TP/PP/EP (×2 parameter copies under DualPipe), plus worst-stage activations following Korthikanti et al. (2022) adjusted for selective/full recomputation, interleaved PP and FlashAttention. Displayed in binary units (GiB) against decimal-GB vendor HBM capacities (e.g. an "80 GB" H100 reads 74.5 GiB).
- **Roofline & step time**: Per-component compute vs HBM roofline at calibrated achievable peak fractions (incorporating low-precision recipe efficiency, grouped-GEMM efficiency, Blackwell Ultra / Rubin attention speedup, and pipeline stage imbalance). Collectives (TP all-reduce, PP p2p, DP reduce-scatter/all-gather, EP all-to-all, CP ring) use α–β models over NVLink / Infinity Fabric, TPU ICI (per torus axis, falling back to DCN across pods) or scale-out fabrics with overlap, plus 1F1B / interleaved / DualPipe pipeline bubbles.
- **Run economics**: Throughput, MFU / HFU, training days, GPU-hours, cluster power (with PUE and node overhead), energy and cost from accelerator TDP and $/hr.

Formulas follow the Hugging Face *Ultra-Scale Playbook* and the JAX *How to Scale Your Model* book. Every module cites its paper and every accelerator/fabric entry cites vendor datasheets or technical reports.

### Calibration against published runs

Checked in [`tests/simulate.test.ts`](tests/simulate.test.ts); run `REPORT=1 pnpm vitest run tests/report.test.ts` to print full numbers for every preset.

| Preset | Simulated | Published |
|---|---|---|
| Llama-3.1 405B · 16,384× H100 · TP8 · PP16 · BF16 | **39.6% MFU** | 38–43% (Llama 3 paper §3.3) |
| DeepSeek-V3 671B · 2,048× H800 · FP8 · PP16 DualPipe · EP64 | **2.14M GPU-hours** | 2.664M (DeepSeek-V3 report) |
| Llama-3 70B · 4,096× H100 · TP8 · PP4 · BF16 | **48.8% MFU · 39.4 days** | — (illustrative layout) |

The DeepSeek-V3 estimate is ~0.80× the published figure; the remaining gap comes from real-world factors the analytical model omits (expert routing imbalance, the 14B MTP head, batch-size ramp, checkpointing and restarts). The automated test band is 0.4–2.5×.

These figures are first-order analytical estimates for comparing architectures and cluster tradeoffs, not a replacement for profiling.

## Project layout

```text
src/app/        root App shell and global keyboard shortcuts
src/core/       contracts (types.ts), slot & layout tables, auto-registry, defineModule
src/engine/     simulate() + collectives, hardware helpers, constants, memoisation
src/data/       accelerator & fabric registries (with citations), built-in presets, HF importer
src/modules/    one folder per slot; every *.module.ts is auto-discovered via Vite glob
src/visuals/    procedural Soft 3D clay toolkit, shaders, visual keys, per-module builders
src/scene/      R3F viewport: 4 zoom views, layer plinth/bench, stack tower, traffic, popovers
src/ui/         HUD: top bar, HF/JSON dialogs, sidebar, telemetry drawer, charts, timeline
src/state/      zustand store, training clock, URL hash codec, user presets, sanitisation
tests/          engine math, calibration, HF import, KV cache, URL codec, visual & UX checks
```

## Adding a module

Drop one `*.module.ts` file into `src/modules/<slot>/` — no core, engine, registry or UI edits are required. [EXTENDING.md](EXTENDING.md) walks through a complete module (Dynamic Tanh normalization, which ships in the app) and documents the module contract, shared visual toolkit and verification checklist.

## Keyboard shortcuts

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Cluster / Model stack / Layer / Micro-kernel |
| `Space` | Play / pause the training loop |
| `H` | Toggle bottleneck heatmap |
| `C` | Compact / full labels |
| `L` | Open / close the module library |
| `←` `→` | Library: previous / next module (from a group: its first / last member) |
| `V` | Library: sculpture / close-up kernel |
| `R` | Library: turntable on / off |
| `?` | Toggle field guide |
| `Esc` | Deselect and reframe (or close field guide) |
