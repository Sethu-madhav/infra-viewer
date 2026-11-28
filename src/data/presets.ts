import type { ArchConfig, ModelDims, ModuleSelection, Params, SlotId, TrainingConfig } from '@/core/types';
import { SLOTS } from '@/core/slots';
import { registry } from '@/core/registry';
import { defaultsOf, normalizeParams } from '@/core/defineModule';

export interface Preset {
  id: string;
  name: string;
  description: string;
  config: ArchConfig;
  /** Preset loaded as config B when this preset is A in A/B diff mode. */
  abPartner?: string;
}

/** Slot → module id, or [module id, param overrides]. Omitted slots use the slot default. */
export type SlotSpec = Partial<Record<SlotId, string | [string, Params]>>;

/**
 * Build a complete `ArchConfig`: every one of the 12 slots is filled, params are the module's
 * schema defaults overlaid with the overrides and normalised (clamped) against the schema.
 */
export function makeConfig(name: string, model: ModelDims, training: TrainingConfig, spec: SlotSpec): ArchConfig {
  const slots = {} as Record<SlotId, ModuleSelection>;
  for (const s of SLOTS) {
    const entry = spec[s.id] ?? s.defaultModuleId;
    const [moduleId, overrides] = typeof entry === 'string' ? [entry, {}] : entry;
    const mod = registry.get(moduleId);
    slots[s.id] = { moduleId, params: mod ? normalizeParams(mod.schema, { ...defaultsOf(mod.schema), ...overrides }) : { ...overrides } };
  }
  return { version: 1, name, model: { ...model }, training: { ...training }, slots };
}

/** Deep copy (configs are plain JSON). */
export function cloneConfig(config: ArchConfig): ArchConfig {
  return JSON.parse(JSON.stringify(config)) as ArchConfig;
}

const preset = (id: string, name: string, description: string, config: ArchConfig, abPartner?: string): Preset => ({ id, name, description, config, ...(abPartner ? { abPartner } : {}) });

/* Shared dims for the A/B showcase pair at 8K context: ~17B dense (Classic) / ~13–14B-active MoE (Frontier) class. */
const SHOWCASE_MODEL: ModelDims = { nLayers: 48, dModel: 5120, nHeads: 40, headDim: 128 };
const SHOWCASE_TRAINING: TrainingConfig = { seqLen: 8192, globalBatchSeqs: 1024, microBatchSeqs: 1, totalTokens: 5e12 };

export const PRESETS: Preset[] = [
  preset(
    'llama3-70b',
    'Llama-3 70B',
    'Dense GQA-8 decoder, 15T tokens (Grattafiori et al. 2024, arXiv:2407.21783). Cluster layout is illustrative: 4,096 H100s, TP8 × PP4 interleaved, ZeRO-1.',
    makeConfig(
      'Llama-3 70B',
      { nLayers: 80, dModel: 8192, nHeads: 64, headDim: 128 },
      { seqLen: 8192, globalBatchSeqs: 2048, microBatchSeqs: 1, totalTokens: 15e12 },
      {
        hardware: ['h100', { gpuCount: 4096 }],
        fabric: 'ib-ndr',
        precision: 'bf16',
        optimizer: 'adamw',
        recompute: 'recompute-selective',
        kernel: 'flash-attention',
        parallelism: ['zero1', { tp: 8, pp: 4, virtualStages: 5 }],
        embedding: ['embedding', { vocabSize: 128256, tied: false }],
        posenc: ['rope', { theta: 500000 }],
        norm: ['rmsnorm', { placement: 'pre' }],
        attention: ['gqa', { numKvHeads: 8 }],
        ffn: ['swiglu', { ffnDim: 28672 }],
      },
    ),
  ),
  preset(
    'llama3-405b',
    'Llama-3.1 405B',
    '126-layer dense GQA model on 16,384 H100s with TP8 × PP16 × DP128 at 8K context, BF16 — the setup reported at 38–43% MFU (arXiv:2407.21783 §3.3). The paper balances 126 layers over PP=16 as 14 stages × 8 layers + 2 stages × 7 (first and last stages hold one layer fewer to offset the embedding and loss). 50% of layers checkpointed to fit 80 GB with SwiGLU activations (input + gate + up + act + product).',
    makeConfig(
      'Llama-3.1 405B',
      { nLayers: 126, dModel: 16384, nHeads: 128, headDim: 128 },
      { seqLen: 8192, globalBatchSeqs: 2048, microBatchSeqs: 1, totalTokens: 15.6e12 },
      {
        hardware: ['h100', { gpuCount: 16384 }],
        fabric: 'ib-ndr',
        precision: 'bf16',
        optimizer: 'adamw',
        recompute: ['recompute-full', { checkpointedPct: 50 }],
        kernel: 'flash-attention',
        parallelism: ['zero1', { tp: 8, pp: 16, virtualStages: 4 }],
        embedding: ['embedding', { vocabSize: 128256, tied: false }],
        posenc: ['rope', { theta: 500000 }],
        norm: ['rmsnorm', { placement: 'pre' }],
        attention: ['gqa', { numKvHeads: 8 }],
        ffn: ['swiglu', { ffnDim: 53248 }],
      },
    ),
  ),
  preset(
    'deepseek-v3',
    'DeepSeek-V3 671B',
    'MLA + 256-expert MoE (37B active), FP8 training on 2,048 H800s with PP16 (DualPipe) × EP64, 14.8T tokens, 2.664M GPU-hours pretraining (arXiv:2412.19437). 671B excludes the 14B multi-token-prediction module (685B released). 15,360 × 4,096 = 62.9M (60 Mi) tokens is the peak batch, reached after ramping from 3,072 sequences over the first 469B tokens. FP8 block-wise GEMMs with FP32 weight-gradient accumulation (§3.3). DeepSeek’s targeted recompute of RMSNorm / MLA up-projections / SwiGLU (§3.2.3, the Selective module) needs ~88 GiB per H800 here once DualPipe doubles the FP32 gradients under ZeRO-1, so it is approximated as 70% layer checkpointing (~69 GiB).',
    makeConfig(
      'DeepSeek-V3 671B',
      { nLayers: 61, dModel: 7168, nHeads: 128, headDim: 128 },
      { seqLen: 4096, globalBatchSeqs: 15360, microBatchSeqs: 1, totalTokens: 14.8e12 },
      {
        hardware: ['h800', { gpuCount: 2048, pricePerHour: 2 }],
        fabric: 'ib-ndr',
        precision: ['fp8', { recipe: 'blockwise', fp8Activations: true, fp32Grads: true }],
        optimizer: ['adamw', { stateDtype: 'bf16' }],
        recompute: ['recompute-full', { checkpointedPct: 70 }],
        kernel: 'flash-attention',
        parallelism: ['zero1', { tp: 1, pp: 16, ep: 64, virtualStages: 1, schedule: 'dualpipe' }],
        embedding: ['embedding', { vocabSize: 129280, tied: false }],
        posenc: ['rope', { theta: 10000 }],
        norm: ['rmsnorm', { placement: 'pre' }],
        attention: ['mla', { kvLoraRank: 512, qLoraRank: 1536, ropeHeadDim: 64, nopeHeadDim: 128, vHeadDim: 128 }],
        ffn: ['moe', { numExperts: 256, topK: 8, numShared: 1, expertDim: 2048, capacityFactor: 1, denseLayers: 3, denseFfnDim: 18432, nodeLimit: 4 }],
      },
    ),
  ),
  preset(
    'gpt3-175b',
    'GPT-3 175B',
    'The 2020 classic: MHA, learned absolute positions, 2,048 context, GeLU MLP, LayerNorm, 300B tokens (arXiv:2005.14165). The original alternated dense and locally banded sparse attention layers; modelled here as dense MHA. 1,536 × 2,048 = 3.15M (3 Mi) tokens per step approximates the paper’s 3.2M batch. Re-hosted on 1,024 H100s in BF16 (the original used FP16 on V100s).',
    makeConfig(
      'GPT-3 175B',
      { nLayers: 96, dModel: 12288, nHeads: 96, headDim: 128 },
      { seqLen: 2048, globalBatchSeqs: 1536, microBatchSeqs: 1, totalTokens: 300e9 },
      {
        hardware: ['h100', { gpuCount: 1024 }],
        fabric: 'ib-ndr',
        precision: 'bf16',
        optimizer: 'adamw',
        recompute: 'recompute-selective',
        kernel: ['flash-attention', { version: 'fa2' }],
        parallelism: ['zero1', { tp: 8, pp: 8, virtualStages: 2 }],
        embedding: ['embedding', { vocabSize: 50257, tied: true }],
        posenc: ['learned-absolute', { maxPositions: 2048 }],
        norm: ['layernorm', { placement: 'pre' }],
        attention: ['mha', { qkvBias: true }],
        ffn: ['relu-mlp', { ffnDim: 49152, activation: 'gelu', bias: true }],
      },
    ),
  ),
  preset(
    'minimal-1b',
    'Minimal 1B',
    'Llama-3.2-1B-shaped model (tied embeddings, GQA-8) on a single 8× H100 node with plain DDP — fits without recomputation.',
    makeConfig(
      'Minimal 1B',
      { nLayers: 16, dModel: 2048, nHeads: 32, headDim: 64 },
      { seqLen: 4096, globalBatchSeqs: 256, microBatchSeqs: 4, totalTokens: 25e9 },
      {
        hardware: ['h100', { gpuCount: 8 }],
        fabric: 'ib-ndr',
        precision: 'bf16',
        optimizer: 'adamw',
        recompute: 'recompute-none',
        kernel: 'flash-attention',
        parallelism: ['ddp', { tp: 1, pp: 1 }],
        embedding: ['embedding', { vocabSize: 128256, tied: true }],
        posenc: ['rope', { theta: 500000 }],
        norm: 'rmsnorm',
        attention: ['gqa', { numKvHeads: 8 }],
        ffn: ['swiglu', { ffnDim: 8192 }],
      },
    ),
  ),
  preset(
    'frontier-showcase',
    'Frontier Showcase',
    'Everything new at once: 128× B300 (Blackwell Ultra) on XDR, NVFP4 training, Muon, MLA latent KV, NoPE, fine-grained MoE with EP8. Pair with Classic Baseline in A/B.',
    makeConfig('Frontier Showcase', SHOWCASE_MODEL, SHOWCASE_TRAINING, {
      hardware: ['b300', { gpuCount: 128 }],
      fabric: 'ib-xdr',
      precision: 'nvfp4',
      optimizer: 'muon',
      recompute: 'recompute-selective',
      kernel: 'flash-attention',
      parallelism: ['zero1', { tp: 1, pp: 4, ep: 8, virtualStages: 2 }],
      embedding: ['embedding', { vocabSize: 151936, tied: false }],
      posenc: 'nope',
      norm: 'rmsnorm',
      attention: ['mla', { ropeHeadDim: 0 }],
      ffn: ['moe', { numExperts: 128, topK: 8, numShared: 1, expertDim: 1536, capacityFactor: 1, denseLayers: 1, denseFfnDim: 13824, nodeLimit: 0 }],
    }),
    'classic-baseline',
  ),
  preset(
    'classic-baseline',
    'Classic Baseline',
    'The 2023 recipe on the same dims: 128× H200, MHA, RoPE, dense SwiGLU, BF16 + AdamW, FlashAttention-2, TP8 ZeRO-1. A/B partner of Frontier Showcase.',
    makeConfig('Classic Baseline', SHOWCASE_MODEL, SHOWCASE_TRAINING, {
      hardware: ['h200', { gpuCount: 128 }],
      fabric: 'ib-ndr',
      precision: 'bf16',
      optimizer: 'adamw',
      recompute: 'recompute-selective',
      kernel: ['flash-attention', { version: 'fa2' }],
      parallelism: ['zero1', { tp: 8, pp: 1 }],
      embedding: ['embedding', { vocabSize: 151936, tied: false }],
      posenc: ['rope', { theta: 1000000 }],
      norm: 'rmsnorm',
      attention: ['mha', { qkvBias: false }],
      ffn: ['swiglu', { ffnDim: 13824 }],
    }),
    'frontier-showcase',
  ),
];

export const DEFAULT_PRESET_ID = 'llama3-70b';

/** The canonical A/B demo pair from the spec: classic 2023 recipe vs. frontier 2025 recipe. */
export const AB_DEMO = { a: 'classic-baseline', b: 'frontier-showcase' } as const;

export function presetById(id: string): Preset | undefined {
  return PRESETS.find((p) => p.id === id);
}
