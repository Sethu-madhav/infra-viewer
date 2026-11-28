import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchHfConfig, HfFetchError, hfConfigToArch, hfPreset, parseHfRepoId } from '@/data/huggingface';
import { sanitizeConfig } from '@/state/sanitize';
import { simulate } from '@/engine/simulate';
import { presetConfig, within } from './helpers';

/* Trimmed copies of real config.json files from the Hub. */
const QWEN3_MOE = {
  model_type: 'qwen3_moe', attention_bias: false, head_dim: 128, hidden_act: 'silu', hidden_size: 2048, intermediate_size: 6144,
  max_position_embeddings: 40960, mlp_only_layers: [], moe_intermediate_size: 768, num_attention_heads: 32, num_experts: 128,
  num_experts_per_tok: 8, num_hidden_layers: 48, num_key_value_heads: 4, rope_scaling: null, rope_theta: 1000000, sliding_window: null,
  tie_word_embeddings: false, use_sliding_window: false, vocab_size: 151936,
};
const DEEPSEEK_V3 = {
  model_type: 'deepseek_v3', first_k_dense_replace: 3, hidden_act: 'silu', hidden_size: 7168, intermediate_size: 18432, kv_lora_rank: 512,
  max_position_embeddings: 163840, moe_intermediate_size: 2048, n_routed_experts: 256, n_shared_experts: 1, num_attention_heads: 128,
  num_experts_per_tok: 8, num_hidden_layers: 61, num_key_value_heads: 128, q_lora_rank: 1536, qk_nope_head_dim: 128, qk_rope_head_dim: 64,
  rope_scaling: { factor: 40, original_max_position_embeddings: 4096, type: 'yarn' }, rope_theta: 10000, tie_word_embeddings: false,
  topk_group: 4, v_head_dim: 128, vocab_size: 129280,
};
const GPT2 = { activation_function: 'gelu_new', model_type: 'gpt2', n_embd: 768, n_head: 12, n_layer: 12, n_positions: 1024, vocab_size: 50257 };
const MISTRAL_7B = {
  model_type: 'mistral', hidden_act: 'silu', hidden_size: 4096, intermediate_size: 14336, max_position_embeddings: 32768, num_attention_heads: 32,
  num_hidden_layers: 32, num_key_value_heads: 8, rope_theta: 10000, sliding_window: 4096, tie_word_embeddings: false, vocab_size: 32000,
};
const FALCON_7B = {
  model_type: 'falcon', alibi: false, bias: false, hidden_size: 4544, multi_query: true, num_attention_heads: 71, num_hidden_layers: 32, vocab_size: 65024,
};
/** Multimodal wrapper: the language model lives under `text_config`. */
const GEMMA3_MM = {
  model_type: 'gemma3',
  vision_config: { hidden_size: 1152, num_hidden_layers: 27 },
  text_config: {
    model_type: 'gemma3_text', head_dim: 128, hidden_activation: 'gelu_pytorch_tanh', hidden_size: 5376, intermediate_size: 21504,
    num_attention_heads: 32, num_hidden_layers: 62, num_key_value_heads: 16, rope_theta: 1000000, sliding_window: 1024, vocab_size: 262208,
    max_position_embeddings: 131072,
  },
};

const slot = (cfg: ReturnType<typeof hfConfigToArch>['config'], s: keyof typeof cfg.slots) => cfg.slots[s];

describe('parseHfRepoId', () => {
  it('accepts ids and Hub URLs', () => {
    expect(parseHfRepoId('Qwen/Qwen3-8B')).toBe('Qwen/Qwen3-8B');
    expect(parseHfRepoId('  https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/main ')).toBe('deepseek-ai/DeepSeek-V3');
    expect(parseHfRepoId('hf.co/openai-community/gpt2?x=1')).toBe('openai-community/gpt2');
  });
  it('rejects malformed input', () => {
    expect(parseHfRepoId('gpt2')).toBeNull();
    expect(parseHfRepoId('')).toBeNull();
    expect(parseHfRepoId('a/b c')).toBeNull();
  });
});

describe('hfConfigToArch', () => {
  it('maps a fine-grained MoE with QK-norm (Qwen3-30B-A3B)', () => {
    const { config } = hfConfigToArch(QWEN3_MOE, 'Qwen/Qwen3-30B-A3B');
    expect(config.name).toBe('Qwen3-30B-A3B');
    expect(config.model).toEqual({ nLayers: 48, dModel: 2048, nHeads: 32, headDim: 128 });
    expect(slot(config, 'attention')).toEqual({ moduleId: 'gqa', params: { numKvHeads: 4, qkvBias: false } });
    expect(slot(config, 'ffn').moduleId).toBe('moe');
    expect(slot(config, 'ffn').params).toMatchObject({ numExperts: 128, topK: 8, numShared: 0, expertDim: 768, denseLayers: 0 });
    expect(slot(config, 'norm').params).toEqual({ placement: 'pre', qkNorm: true });
    expect(slot(config, 'posenc').params).toMatchObject({ theta: 1000000 });
    const r = simulate(config);
    expect(r.params.total / 1e9).toBeCloseTo(30.5, 0);
    expect(r.params.active / 1e9).toBeCloseTo(3.3, 0);
  });

  it('maps MLA + YaRN + shared experts (DeepSeek-V3) to ~671B total / ~37B active', () => {
    const { config } = hfConfigToArch(DEEPSEEK_V3, 'deepseek-ai/DeepSeek-V3');
    expect(slot(config, 'attention')).toEqual({
      moduleId: 'mla',
      params: { kvLoraRank: 512, qLoraRank: 1536, ropeHeadDim: 64, nopeHeadDim: 128, vHeadDim: 128 },
    });
    expect(slot(config, 'posenc')).toEqual({ moduleId: 'yarn', params: { theta: 10000, scaleFactor: 40, originalContext: 4096 } });
    expect(slot(config, 'ffn').params).toMatchObject({ numExperts: 256, numShared: 1, denseLayers: 3, denseFfnDim: 18432, nodeLimit: 4 });
    const r = simulate(config);
    expect(r.params.total / 1e9).toBeCloseTo(671, -1);
    expect(r.params.active / 1e9).toBeCloseTo(37, -1);
    expect(r.memory.oom).toBe(false);
    // Matches the built-in preset: headDim = V head dim (128); BF16 MLA latent KV = 61 · (512 + 64) · 2 B.
    expect(config.model.headDim).toBe(128);
    expect(config.model).toEqual(presetConfig('deepseek-v3').model);
    expect(r.kvCache.bytesPerToken).toBe(70_272);
    expect(r.kvCache.bytesPerToken).toBe(simulate(presetConfig('deepseek-v3')).kvCache.bytesPerToken);
  });

  it('maps GPT-2: learned positions, LayerNorm, GELU MLP, tied embeddings', () => {
    const { config } = hfConfigToArch(GPT2, 'openai-community/gpt2');
    expect(slot(config, 'posenc')).toEqual({ moduleId: 'learned-absolute', params: { maxPositions: 1024 } });
    expect(slot(config, 'norm').moduleId).toBe('layernorm');
    expect(slot(config, 'attention')).toEqual({ moduleId: 'mha', params: { qkvBias: true } });
    expect(slot(config, 'ffn')).toEqual({ moduleId: 'relu-mlp', params: { ffnDim: 3072, activation: 'gelu', bias: true } });
    expect(slot(config, 'embedding').params).toEqual({ vocabSize: 50257, tied: true });
    expect(config.training.seqLen).toBe(1024);
  });

  it('maps sliding-window attention (Mistral 7B v0.1) and MQA (Falcon 7B)', () => {
    // Plain SWA: every layer is local (schema default localLayerFraction 1).
    expect(slot(hfConfigToArch(MISTRAL_7B, 'mistralai/Mistral-7B-v0.1').config, 'attention')).toEqual({
      moduleId: 'swa',
      params: { numKvHeads: 8, window: 4096, localLayerFraction: 1 },
    });
    const falcon = hfConfigToArch(FALCON_7B, 'tiiuae/falcon-7b').config;
    expect(slot(falcon, 'attention').moduleId).toBe('mqa');
    expect(slot(falcon, 'ffn')).toEqual({ moduleId: 'relu-mlp', params: { ffnDim: 4 * 4544, activation: 'gelu', bias: false } });
  });

  it('lifts text_config out of multimodal wrappers and notes interleaved local attention (Gemma 3)', () => {
    const { config, notes } = hfConfigToArch(GEMMA3_MM, 'google/gemma-3-27b-it');
    expect(config.model).toEqual({ nLayers: 62, dModel: 5376, nHeads: 32, headDim: 128 });
    expect(slot(config, 'ffn')).toEqual({ moduleId: 'geglu', params: { ffnDim: 21504 } });
    // Gemma 3 interleaves 5 local (1024-token window) : 1 global layers → SWA on 5/6 ≈ 83% of layers.
    expect(slot(config, 'attention')).toEqual({ moduleId: 'swa', params: { numKvHeads: 16, window: 1024, localLayerFraction: 0.83 } });
    expect(slot(config, 'norm').params).toEqual({ placement: 'sandwich', qkNorm: true });
    expect(slot(config, 'embedding').params.tied).toBe(true);
    expect(notes.some((n) => n.includes('Interleaved'))).toBe(true);
  });

  it('produces configs that survive sanitising unchanged and fit in memory', () => {
    for (const [raw, id] of [
      [QWEN3_MOE, 'Qwen/Qwen3-30B-A3B'],
      [DEEPSEEK_V3, 'deepseek-ai/DeepSeek-V3'],
      [GPT2, 'openai-community/gpt2'],
      [MISTRAL_7B, 'mistralai/Mistral-7B-v0.1'],
      [FALCON_7B, 'tiiuae/falcon-7b'],
      [GEMMA3_MM, 'google/gemma-3-27b-it'],
    ] as const) {
      const { config } = hfConfigToArch(raw, id);
      expect(sanitizeConfig(config), id).toEqual({ config, warnings: [] });
      const r = simulate(config);
      expect(r.memory.oom, id).toBe(false);
      expect(r.issues.filter((i) => i.severity === 'error'), id).toEqual([]);
    }
  });

  it('rejects configs without core dims', () => {
    expect(() => hfConfigToArch({ model_type: 'bert' }, 'x/y')).toThrow(/missing/);
  });

  it('builds a namespaced preset', () => {
    const p = hfPreset('openai-community/gpt2', hfConfigToArch(GPT2, 'openai-community/gpt2'));
    expect(p.id).toBe('hf:openai-community/gpt2');
    expect(p.name).toBe('gpt2');
    expect(p.description).toMatch(/huggingface\.co\/openai-community\/gpt2/);
  });
});

/* Shapes of looped / interleaved / hybrid config.json files (trimmed to the fields the importer reads). */
/** Looped schema A: explicit `loop_config` core block (Inkling-2-Mini-shaped), SWA 5:1, RoPE-free relative bias. */
const LOOPED_A = {
  model_type: 'inkling', hidden_size: 2048, num_attention_heads: 16, num_key_value_heads: 4, num_hidden_layers: 24, intermediate_size: 8192,
  vocab_size: 128000, max_position_embeddings: 32768, hidden_act: 'silu', sliding_window: 1024, sliding_window_pattern: 6, d_rel: 64,
  rel_extent: 4096, loop_config: { core_start: 6, core_end: 18, num_passes: 3 }, tie_word_embeddings: false,
};
/** Looped schema B: Universal-Transformer `total_ut_steps` over the whole stack (Ouro-1.4B-shaped). */
const LOOPED_B = {
  model_type: 'ouro', hidden_size: 2048, num_attention_heads: 16, num_key_value_heads: 16, num_hidden_layers: 24, intermediate_size: 5632,
  vocab_size: 49152, max_position_embeddings: 4096, rope_theta: 10000, hidden_act: 'silu', total_ut_steps: 4, tie_word_embeddings: false,
};
/** Looped schema C: prelude / recurrent block / coda with mean recurrence + truncated backprop (Huginn-shaped). */
const LOOPED_C = {
  model_type: 'huginn_raven', n_embd: 5280, n_heads: 55, n_layers: 8, n_layers_in_prelude: 2, n_layers_in_recurrent_block: 4, n_layers_in_coda: 2,
  mean_recurrence: 32, mean_backprop_depth: 8, tie_embeddings: true, rope_base: 50000, block_class_name: 'SandwichBlock', vocab_size: 65536,
  block_size: 4096, intermediate_size: 17920,
};
/** Llama 4 Scout: 16 experts top-1 + implicit shared expert on every layer, chunked 8K attention on 3 of 4 layers (iRoPE). */
const LLAMA4_SCOUT = {
  model_type: 'llama4',
  vision_config: { hidden_size: 1408 },
  text_config: {
    model_type: 'llama4_text', hidden_size: 5120, intermediate_size: 8192, intermediate_size_mlp: 16384, num_attention_heads: 40,
    num_key_value_heads: 8, head_dim: 128, num_hidden_layers: 48, num_local_experts: 16, num_experts_per_tok: 1, interleave_moe_layer_step: 1,
    attention_chunk_size: 8192, vocab_size: 202048, max_position_embeddings: 10485760, rope_theta: 500000, hidden_act: 'silu',
    tie_word_embeddings: false, no_rope_layers: Array.from({ length: 48 }, (_, i) => ((i + 1) % 4 === 0 ? 0 : 1)),
  },
};
/** Llama 4 Maverick: 128 experts on every other layer (24 dense + 24 MoE). */
const LLAMA4_MAVERICK = { ...LLAMA4_SCOUT, text_config: { ...LLAMA4_SCOUT.text_config, num_local_experts: 128, interleave_moe_layer_step: 2 } };
const NEMOTRON_H = {
  model_type: 'nemotron_h', hidden_size: 4096, num_attention_heads: 32, num_key_value_heads: 8, num_hidden_layers: 52, intermediate_size: 21504,
  vocab_size: 131072, max_position_embeddings: 8192, hybrid_override_pattern: 'M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-', ssm_state_size: 128,
};
const QWEN3_NEXT = {
  model_type: 'qwen3_next', hidden_size: 2048, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256, num_hidden_layers: 48,
  intermediate_size: 5120, moe_intermediate_size: 512, shared_expert_intermediate_size: 512, num_experts: 512, num_experts_per_tok: 10,
  vocab_size: 151936, max_position_embeddings: 262144, full_attention_interval: 4, linear_key_head_dim: 128, linear_num_key_heads: 16,
  rope_theta: 10000000, decoder_sparse_step: 1, tie_word_embeddings: false,
};
const JAMBA = {
  model_type: 'jamba', hidden_size: 4096, num_attention_heads: 32, num_key_value_heads: 8, num_hidden_layers: 32, intermediate_size: 14336,
  vocab_size: 65536, max_position_embeddings: 262144, attn_layer_period: 8, attn_layer_offset: 4, expert_layer_period: 2, expert_layer_offset: 1,
  num_experts: 16, num_experts_per_tok: 2, mamba_d_state: 16, tie_word_embeddings: false,
};

describe('hfConfigToArch: looped / recurrent-depth families', () => {
  it('schema A (loop_config): 24 physical → 48 effective layers, SWA 1024 on 83% of layers, relative bias → NoPE, fits a mesh', () => {
    const { config, notes } = hfConfigToArch(LOOPED_A, 'acme/Inkling-2-Mini');
    expect(config.model).toEqual({ nLayers: 24, dModel: 2048, nHeads: 16, headDim: 128, loopStart: 6, loopEnd: 18, loopPasses: 3, shareLoopKv: false });
    expect(slot(config, 'attention')).toEqual({ moduleId: 'swa', params: { numKvHeads: 4, window: 1024, localLayerFraction: 0.83 } });
    expect(slot(config, 'posenc').moduleId).toBe('nope');
    expect(notes.some((n) => /RoPE-free relative position bias/.test(n))).toBe(true);
    expect(notes.some((n) => /Looped transformer: 24 physical layers .* = 48 effective layers/.test(n))).toBe(true);
    const r = simulate(config);
    expect(r.params.effectiveLayers).toBe(48);
    expect(r.params.effectiveActive!).toBeGreaterThan(r.params.active);
    expect(r.memory.oom).toBe(false);
    expect(r.issues.filter((i) => i.severity === 'error')).toEqual([]);
  });

  it('schema B (total_ut_steps): 24 physical × 4 = 96 effective layers with 4× the KV cache', () => {
    const { config, notes } = hfConfigToArch(LOOPED_B, 'acme/Ouro-1.4B');
    expect(config.model).toMatchObject({ nLayers: 24, loopStart: 0, loopEnd: 24, loopPasses: 4, shareLoopKv: false });
    expect(config.model.backpropPasses).toBeUndefined();
    expect(notes.some((n) => /96 effective layers/.test(n))).toBe(true);
    const { total_ut_steps: _unused, ...unlooped } = LOOPED_B;
    const r = simulate(config);
    const plain = simulate(hfConfigToArch(unlooped, 'acme/Ouro-plain').config);
    expect(r.params.effectiveLayers).toBe(96);
    expect(r.params.total).toBe(plain.params.total);
    expect(r.kvCache.bytesPerToken).toBe(4 * plain.kvCache.bytesPerToken);
    expect(within(r.params.total, 1.4e9, 0.05)).toBe(true);
  });

  it('schema C (prelude / recurrent / coda): 8 physical → 132 effective, truncated backprop, tied, rope_base, sandwich', () => {
    const { config, notes } = hfConfigToArch(LOOPED_C, 'acme/huginn-0125');
    expect(config.model).toEqual({ nLayers: 8, dModel: 5280, nHeads: 55, headDim: 96, loopStart: 2, loopEnd: 6, loopPasses: 32, backpropPasses: 8, shareLoopKv: false });
    expect(slot(config, 'embedding').params).toEqual({ vocabSize: 65536, tied: true });
    expect(slot(config, 'posenc')).toEqual({ moduleId: 'rope', params: { theta: 50000, rotaryPct: 1 } });
    expect(slot(config, 'norm').params.placement).toBe('sandwich');
    expect(notes.some((n) => /132 effective layers; backprop through the last 8 passes/.test(n))).toBe(true);
    const r = simulate(config);
    expect(r.params.effectiveLayers).toBe(132);
    expect(within(r.params.total, 3.5e9, 0.05)).toBe(true);
    expect(r.memory.oom).toBe(false);
  });
});

describe('hfConfigToArch: interleaved MoE, shared experts and hybrids', () => {
  it('Llama 4 Scout: implicit shared expert → ~109B total / ~17B active, chunked 8K attention on 75% of layers', () => {
    const { config, notes } = hfConfigToArch(LLAMA4_SCOUT, 'meta-llama/Llama-4-Scout-17B-16E');
    expect(slot(config, 'ffn').params).toMatchObject({ numExperts: 16, topK: 1, numShared: 1, expertDim: 8192, denseLayers: 0, denseFfnDim: 16384 });
    expect(slot(config, 'attention')).toEqual({ moduleId: 'swa', params: { numKvHeads: 8, window: 8192, localLayerFraction: 0.75 } });
    expect(notes.some((n) => /Chunked local attention/.test(n))).toBe(true);
    expect(notes.some((n) => /Hybrid iRoPE\/NoPE: 36 of 48/.test(n))).toBe(true);
    const r = simulate(config);
    expect(within(r.params.total, 109e9, 0.03)).toBe(true);
    expect(within(r.params.active, 17e9, 0.06)).toBe(true);
    expect(r.memory.oom).toBe(false);
  });

  it('Llama 4 Maverick: periodic MoE folds to 24 dense + 24 MoE layers and is NOT clamped at 16', () => {
    const { config, notes } = hfConfigToArch(LLAMA4_MAVERICK, 'meta-llama/Llama-4-Maverick-17B-128E');
    expect(slot(config, 'ffn').params).toMatchObject({ numExperts: 128, numShared: 1, denseLayers: 24 });
    expect(notes.some((n) => /24 dense \+ 24 MoE/.test(n))).toBe(true);
    expect(notes.some((n) => /capped/.test(n))).toBe(false);
    const r = simulate(config);
    expect(within(r.params.total, 400e9, 0.03)).toBe(true);
    expect(within(r.params.active, 17e9, 0.06)).toBe(true);
    expect(r.memory.oom).toBe(false);
  });

  it('hybrid SSM / linear-attention models emit an explicit warning note (Nemotron-H, Qwen3-Next, Jamba)', () => {
    for (const [raw, id] of [
      [NEMOTRON_H, 'nvidia/Nemotron-H-8B-Base-8K'],
      [QWEN3_NEXT, 'Qwen/Qwen3-Next-80B-A3B-Instruct'],
      [JAMBA, 'ai21labs/Jamba-v0.1'],
    ] as const) {
      const { config, notes } = hfConfigToArch(raw, id);
      expect(notes.some((n) => /Hybrid SSM \/ linear-attention layers detected/.test(n)), id).toBe(true);
      const r = simulate(config);
      expect(r.memory.oom, id).toBe(false);
      expect(r.issues.filter((i) => i.severity === 'error'), id).toEqual([]);
    }
  });

  it('Jamba: expert_layer_period 2 / offset 1 folds into 16 dense + 16 MoE layers', () => {
    const { config, notes } = hfConfigToArch(JAMBA, 'ai21labs/Jamba-v0.1');
    expect(slot(config, 'ffn').params).toMatchObject({ numExperts: 16, topK: 2, numShared: 0, denseLayers: 16 });
    expect(notes.some((n) => /16 dense \+ 16 MoE/.test(n))).toBe(true);
  });

  it('non-hybrid families emit no hybrid warning, and every family survives sanitising unchanged', () => {
    for (const [raw, id] of [
      [QWEN3_MOE, 'Qwen/Qwen3-30B-A3B'],
      [DEEPSEEK_V3, 'deepseek-ai/DeepSeek-V3'],
      [GPT2, 'openai-community/gpt2'],
      [MISTRAL_7B, 'mistralai/Mistral-7B-v0.1'],
      [FALCON_7B, 'tiiuae/falcon-7b'],
      [GEMMA3_MM, 'google/gemma-3-27b-it'],
      [LOOPED_A, 'acme/Inkling-2-Mini'],
      [LOOPED_B, 'acme/Ouro-1.4B'],
      [LOOPED_C, 'acme/huginn-0125'],
      [LLAMA4_SCOUT, 'meta-llama/Llama-4-Scout-17B-16E'],
      [LLAMA4_MAVERICK, 'meta-llama/Llama-4-Maverick-17B-128E'],
    ] as const) {
      const { config, notes } = hfConfigToArch(raw, id);
      expect(notes.some((n) => /Hybrid SSM/.test(n)), id).toBe(false);
      expect(sanitizeConfig(config), id).toEqual({ config, warnings: [] });
      expect(hfPreset(id, { config, notes }).description, id).toContain(`${config.model.nLayers} layers`);
    }
  });
});

describe('fetchHfConfig', () => {
  afterEach(() => vi.unstubAllGlobals());
  const stub = (status: number, body: unknown = {}) => {
    const f = vi.fn(async () => new Response(JSON.stringify(body), { status }));
    vi.stubGlobal('fetch', f);
    return f;
  };

  it('fetches config.json from the resolve endpoint, with an optional bearer token', async () => {
    const f = stub(200, GPT2);
    await expect(fetchHfConfig('openai-community/gpt2', 'hf_abc')).resolves.toEqual(GPT2);
    expect(f).toHaveBeenCalledWith('https://huggingface.co/openai-community/gpt2/resolve/main/config.json', expect.objectContaining({ headers: { Authorization: 'Bearer hf_abc' } }));
  });

  it('explains gated repos and missing repos', async () => {
    stub(401);
    await expect(fetchHfConfig('meta-llama/Llama-3.1-8B')).rejects.toThrow(/gated or private/);
    stub(404);
    await expect(fetchHfConfig('nobody/nothing')).rejects.toBeInstanceOf(HfFetchError);
  });
});
