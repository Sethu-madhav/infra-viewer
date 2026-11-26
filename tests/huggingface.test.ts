import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchHfConfig, HfFetchError, hfConfigToArch, hfPreset, parseHfRepoId } from '@/data/huggingface';
import { sanitizeConfig } from '@/state/sanitize';
import { simulate } from '@/engine/simulate';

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
    expect(slot(hfConfigToArch(MISTRAL_7B, 'mistralai/Mistral-7B-v0.1').config, 'attention')).toEqual({ moduleId: 'swa', params: { numKvHeads: 8, window: 4096 } });
    const falcon = hfConfigToArch(FALCON_7B, 'tiiuae/falcon-7b').config;
    expect(slot(falcon, 'attention').moduleId).toBe('mqa');
    expect(slot(falcon, 'ffn')).toEqual({ moduleId: 'relu-mlp', params: { ffnDim: 4 * 4544, activation: 'gelu', bias: false } });
  });

  it('lifts text_config out of multimodal wrappers and notes interleaved local attention (Gemma 3)', () => {
    const { config, notes } = hfConfigToArch(GEMMA3_MM, 'google/gemma-3-27b-it');
    expect(config.model).toEqual({ nLayers: 62, dModel: 5376, nHeads: 32, headDim: 128 });
    expect(slot(config, 'ffn')).toEqual({ moduleId: 'geglu', params: { ffnDim: 21504 } });
    expect(slot(config, 'attention')).toEqual({ moduleId: 'gqa', params: { numKvHeads: 16, qkvBias: false } });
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
