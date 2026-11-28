import type { ArchConfig, ModelDims, Params, TrainingConfig } from '@/core/types';
import { simulate } from '@/engine/simulate';
import { makeConfig, type Preset, type SlotSpec } from './presets';

/**
 * Hugging Face Hub import: turn a model repo's `config.json` (transformers format) into a
 * LatentBlocks preset. Architecture fields map onto slots; training-run fields that a
 * `config.json` doesn't carry (cluster, batch, token budget) are filled with sized defaults.
 */

export const HF_PRESET_PREFIX = 'hf:';

type Json = Record<string, unknown>;

const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v);
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
const firstNum = (c: Json, ...keys: string[]): number | undefined => {
  for (const k of keys) {
    const n = num(c[k]);
    if (n !== undefined) return n;
  }
  return undefined;
};
const str = (v: unknown): string | undefined => (typeof v === 'string' ? v : undefined);
const pow2Ceil = (n: number) => 2 ** Math.ceil(Math.log2(Math.max(1, n)));

/** Accepts `org/name`, `https://huggingface.co/org/name[/tree/...]`, or `hf.co/org/name`. Returns null if unparsable. */
export function parseHfRepoId(input: string): string | null {
  let s = input.trim();
  if (!s) return null;
  s = s.replace(/^https?:\/\//, '').replace(/^(www\.)?(huggingface\.co|hf\.co)\//, '');
  s = s.split(/[?#]/)[0]!;
  const parts = s.split('/').filter(Boolean);
  if (parts.length < 2) return null;
  const [org, name] = parts as [string, string];
  const ok = /^[A-Za-z0-9][\w.-]*$/;
  return ok.test(org) && ok.test(name) ? `${org}/${name}` : null;
}

export class HfFetchError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

/** Fetch `config.json` from the Hub. Gated repos (Llama, Gemma …) need a read token. */
export async function fetchHfConfig(repoId: string, token?: string, signal?: AbortSignal): Promise<Json> {
  const url = `https://huggingface.co/${repoId}/resolve/main/config.json`;
  let res: Response;
  try {
    res = await fetch(url, { headers: token ? { Authorization: `Bearer ${token}` } : {}, signal });
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e;
    throw new HfFetchError('Network error reaching huggingface.co — check your connection, or paste config.json instead.');
  }
  if (res.status === 401 || res.status === 403)
    throw new HfFetchError(
      token
        ? `Access denied to ${repoId}. Make sure your token can read it and you've accepted the model's license on its Hub page.`
        : `${repoId} is gated or private. Add a Hugging Face read token, or paste its config.json.`,
      res.status,
    );
  if (res.status === 404) throw new HfFetchError(`No config.json found for ${repoId}. Check the repo id (org/name).`, 404);
  if (!res.ok) throw new HfFetchError(`Hugging Face returned HTTP ${res.status} for ${repoId}.`, res.status);
  try {
    const json: unknown = await res.json();
    if (!isObj(json)) throw new Error();
    return json;
  } catch {
    throw new HfFetchError(`${repoId}/config.json is not valid JSON.`);
  }
}

/** Multimodal / wrapper configs nest the language model under `text_config` / `llm_config`; lift it. */
function textConfig(raw: Json): Json {
  for (const k of ['text_config', 'llm_config', 'language_config']) {
    const inner = raw[k];
    if (isObj(inner) && (num(inner.hidden_size) || num(inner.num_hidden_layers))) {
      return { ...raw, ...inner, model_type: str(inner.model_type) ?? str(raw.model_type) };
    }
  }
  return raw;
}

function ropeInfo(c: Json): { theta: number; scaling: Json | undefined; explicit: boolean } {
  // transformers ≥ 4.56 moved RoPE settings into `rope_parameters`.
  const params = isObj(c.rope_parameters) ? c.rope_parameters : undefined;
  const scaling = isObj(c.rope_scaling) ? c.rope_scaling : params;
  const explicit = num(c.rope_theta) ?? num(c.rope_base) ?? num(params?.rope_theta) ?? num(c.rotary_emb_base);
  return { theta: explicit ?? 10000, scaling, explicit: explicit !== undefined };
}

/**
 * Looped / recurrent-depth schemas → [start, end) core block run `passes` times. Recognised by field shape:
 * A) `loop_config { core_start, core_end, num_passes }` (or flat `loop_layer_index_*` / `loop_num_passes`);
 * B) Universal-Transformer `total_ut_steps` (whole stack looped);
 * C) prelude / recurrent block / coda with `mean_recurrence` (+ truncated `mean_backprop_depth`).
 */
function loopInfo(c: Json, nLayers: number): { start: number; end: number; passes: number; backprop?: number } | undefined {
  const clamp = (n: number) => Math.max(0, Math.min(nLayers, Math.round(n)));
  const lc = isObj(c.loop_config) ? c.loop_config : {};
  const aStart = num(lc.core_start) ?? num(c.loop_layer_index_start);
  const aEnd = num(lc.core_end) ?? num(c.loop_layer_index_end);
  const aPasses = num(lc.num_passes) ?? num(c.loop_num_passes);
  if (aPasses !== undefined && aPasses > 1 && (aStart !== undefined || aEnd !== undefined)) {
    const start = clamp(aStart ?? 0);
    const end = Math.max(start, clamp(aEnd ?? nLayers));
    if (end > start) return { start, end, passes: Math.round(aPasses) };
  }
  const ut = num(c.total_ut_steps);
  if (ut !== undefined && ut > 1) return { start: 0, end: nLayers, passes: Math.round(ut) };
  const rec = num(c.n_layers_in_recurrent_block);
  const mean = num(c.mean_recurrence);
  if (rec !== undefined && rec > 0 && mean !== undefined && mean > 1) {
    const start = clamp(num(c.n_layers_in_prelude) ?? 0);
    const end = Math.max(start, clamp(start + rec));
    const passes = Math.round(mean);
    const bp = num(c.mean_backprop_depth);
    if (end > start) return { start, end, passes, backprop: bp ? Math.max(1, Math.min(passes, Math.round(bp))) : undefined };
  }
  return undefined;
}

/**
 * Share of layers that use local (sliding / chunked) attention, from whichever interleaving schema is present.
 * 1 = every layer local (plain SWA), 0 = explicit schema says no layer is local.
 */
function localFraction(c: Json, nLayers: number, modelType: string): number {
  if (Array.isArray(c.local_layer_ids)) return c.local_layer_ids.length / nLayers;
  if (Array.isArray(c.layer_types) && c.layer_types.length > 0)
    return c.layer_types.filter((t) => /sliding|local|chunk/i.test(String(t))).length / c.layer_types.length;
  const pattern = num(c.sliding_window_pattern);
  if (pattern !== undefined && pattern >= 1) return (Math.round(pattern) - 1) / Math.round(pattern);
  if (Array.isArray(c.no_rope_layers) && c.no_rope_layers.length > 0)
    return c.no_rope_layers.filter((v) => v === 1 || v === true).length / c.no_rope_layers.length;
  // Library defaults when the config omits the pattern.
  if (/^gemma3/.test(modelType)) return 5 / 6;
  if (/^llama4/.test(modelType)) return 3 / 4;
  if (/^(gemma2|cohere2|gpt_oss)/.test(modelType)) return 0.5;
  return 1;
}

export interface HfImport {
  config: ArchConfig;
  /** Approximations and defaults the user should know about. */
  notes: string[];
}

/**
 * Map a transformers `config.json` onto an `ArchConfig`. Throws if the core dims are missing.
 * `name` defaults to the repo's model name.
 */
export function hfConfigToArch(raw: Json, repoId: string): HfImport {
  const c = textConfig(raw);
  const notes: string[] = [];
  const modelType = (str(c.model_type) ?? '').toLowerCase();
  const name = repoId.split('/').pop() ?? repoId;

  /* ── Dims ── */
  const nLayers = firstNum(c, 'num_hidden_layers', 'n_layer', 'num_layers', 'n_layers');
  const dModel = firstNum(c, 'hidden_size', 'n_embd', 'd_model', 'dim');
  const nHeads = firstNum(c, 'num_attention_heads', 'n_head', 'num_heads', 'n_heads');
  if (!nLayers || !dModel || !nHeads) {
    throw new Error('config.json is missing num_hidden_layers / hidden_size / num_attention_heads — is this a decoder language model?');
  }

  const kvLoraRank = num(c.kv_lora_rank);
  const isMla = kvLoraRank !== undefined && kvLoraRank > 0;
  // MLA: `headDim` is the V head dim (matches the built-in DeepSeek-V3 preset, so the MHA KV baseline lines up);
  // the MLA module itself uses nope + rope for Q·Kᵀ and vHeadDim for V.
  const headDim = isMla
    ? (num(c.v_head_dim) ?? num(c.qk_nope_head_dim) ?? 128)
    : (firstNum(c, 'head_dim', 'attention_head_dim') ?? Math.round(dModel / nHeads));
  const model: ModelDims = { nLayers, dModel, nHeads, headDim };

  /* ── Looped / recurrent-depth core ── */
  const loop = loopInfo(c, nLayers);
  if (loop) {
    model.loopStart = loop.start;
    model.loopEnd = loop.end;
    model.loopPasses = loop.passes;
    if (loop.backprop !== undefined) model.backpropPasses = loop.backprop;
    model.shareLoopKv = false;
    const eff = nLayers + (loop.passes - 1) * (loop.end - loop.start);
    notes.push(
      `Looped transformer: ${nLayers} physical layers (core ${loop.start}–${loop.end} × ${loop.passes} passes = ${eff} effective layers; ` +
        `${loop.backprop !== undefined && loop.backprop < loop.passes ? `backprop through the last ${loop.backprop} passes; ` : ''}separate KV cache per pass).`,
    );
  }

  const spec: SlotSpec = {};

  /* ── Embedding ── */
  const vocabSize = firstNum(c, 'vocab_size', 'padded_vocab_size') ?? 32000;
  const tiedDefault = /^(gemma|gpt2|gpt_neo$|opt|bloom|phi$|falcon|mpt)/.test(modelType);
  const tied = typeof c.tie_word_embeddings === 'boolean' ? c.tie_word_embeddings : typeof c.tie_embeddings === 'boolean' ? c.tie_embeddings : tiedDefault;
  spec.embedding = ['embedding', { vocabSize, tied }];

  /* ── Positional encoding ── */
  const maxPos = firstNum(c, 'max_position_embeddings', 'model_max_length', 'n_positions', 'max_seq_len', 'seq_length', 'block_size') ?? 4096;
  const attnCfg = isObj(c.attn_config) ? c.attn_config : {};
  const usesAlibi = c.alibi === true || attnCfg.alibi === true || modelType === 'bloom';
  const learnedAbs = /^(gpt2|gpt_bigcode|opt|gpt_neo$|biogpt)/.test(modelType) || c.position_embedding_type === 'absolute';
  const { theta, scaling, explicit: explicitRope } = ropeInfo(c);
  const ropeType = str(scaling?.rope_type) ?? str(scaling?.type);
  const dRel = num(c.d_rel);
  const relExtent = num(c.rel_extent);
  const relBias = (dRel !== undefined || relExtent !== undefined) && !explicitRope;
  if (usesAlibi) spec.posenc = 'alibi';
  else if (learnedAbs) spec.posenc = ['learned-absolute', { maxPositions: maxPos }];
  else if (relBias) {
    // NoPE rather than ALiBi so ALiBi's long-context distance-penalty warning doesn't fire spuriously.
    spec.posenc = 'nope';
    notes.push(`RoPE-free relative position bias (d_rel=${dRel ?? '—'}, extent=${relExtent ?? '—'}) is approximated as NoPE/relative bias.`);
  }
  else if (ropeType === 'yarn') {
    spec.posenc = [
      'yarn',
      { theta, scaleFactor: num(scaling?.factor) ?? 4, originalContext: num(scaling?.original_max_position_embeddings) ?? Math.round(maxPos / (num(scaling?.factor) ?? 4)) },
    ];
  } else {
    const rotaryPct = num(c.partial_rotary_factor) ?? num(c.rotary_pct) ?? 1;
    spec.posenc = ['rope', { theta, rotaryPct }];
    if (ropeType && ropeType !== 'default') notes.push(`RoPE scaling "${ropeType}" is modelled as plain RoPE (θ=${theta.toLocaleString()}).`);
  }
  if (Array.isArray(c.no_rope_layers) && c.no_rope_layers.length > 0) {
    const ropeLayers = c.no_rope_layers.filter((v) => v === 1 || v === true).length;
    if (ropeLayers > 0 && ropeLayers < c.no_rope_layers.length)
      notes.push(`Hybrid iRoPE/NoPE: ${ropeLayers} of ${c.no_rope_layers.length} layers use RoPE, the rest are NoPE — modelled as ${spec.posenc === 'nope' ? 'NoPE' : 'RoPE'} on every layer.`);
  }

  /* ── Norm ── */
  const layerNorm = /^(gpt2|gpt_neox|gpt_neo$|gptj|opt|bloom|phi$|falcon|starcoder2|stablelm|gpt_bigcode|mpt|cohere)/.test(modelType) && num(c.rms_norm_eps) === undefined;
  const sandwich = /^(gemma2|gemma3)/.test(modelType) || !!str(c.block_class_name)?.toLowerCase().includes('sandwich');
  const qkNorm =
    /^(qwen3|olmo2|gemma3|chameleon)/.test(modelType) || c.qk_layernorm === true || c.use_qk_norm === true || num(c.qk_l2_clip_threshold) !== undefined;
  spec.norm = [layerNorm ? 'layernorm' : 'rmsnorm', { placement: sandwich ? 'sandwich' : 'pre', qkNorm }];
  if (modelType === 'olmo2') notes.push('OLMo 2’s reordered norm (x + Norm(F(x))) is modelled as pre-norm.');

  /* ── Attention ── */
  const qkvBias = c.attention_bias === true || c.qkv_bias === true || c.qk_bias === true || /^(qwen2|gpt2|opt|bloom|phi$|gpt_neox|starcoder2)/.test(modelType);
  if (isMla) {
    spec.attention = [
      'mla',
      {
        kvLoraRank,
        qLoraRank: num(c.q_lora_rank) ?? 0,
        ropeHeadDim: num(c.qk_rope_head_dim) ?? 64,
        nopeHeadDim: num(c.qk_nope_head_dim) ?? 128,
        vHeadDim: num(c.v_head_dim) ?? 128,
      },
    ];
  } else {
    let kv = firstNum(c, 'num_key_value_heads', 'n_head_kv', 'num_kv_heads', 'multi_query_group_num') ?? nHeads;
    if (c.multi_query === true) kv = 1;
    const window = firstNum(c, 'sliding_window', 'sliding_window_size', 'attention_chunk_size');
    const frac = localFraction(c, nLayers, modelType);
    if (window !== undefined && window > 0 && c.use_sliding_window !== false && window < maxPos && frac > 0) {
      const localLayerFraction = Math.round(Math.min(1, Math.max(0.05, frac)) * 100) / 100;
      // Only pass the share when interleaved, so plain SWA (Mistral) keeps the schema default of 1.
      spec.attention = ['swa', localLayerFraction < 1 ? { numKvHeads: kv, window, localLayerFraction } : { numKvHeads: kv, window }];
      if (localLayerFraction < 1)
        notes.push(`Interleaved local/global attention: ${Math.round(localLayerFraction * 100)}% of layers use a ${window.toLocaleString()}-token window.`);
      if (num(c.attention_chunk_size) === window && num(c.sliding_window) === undefined)
        notes.push('Chunked local attention is modelled as a sliding window of the same size.');
    } else {
      spec.attention = kv >= nHeads ? ['mha', { qkvBias }] : kv === 1 ? 'mqa' : ['gqa', { numKvHeads: kv, qkvBias }];
    }
  }

  /* ── FFN ── */
  const gated = !/^(gpt2|gpt_neox|gpt_neo$|gptj|opt|bloom|phi$|falcon|starcoder2|gpt_bigcode|mpt)/.test(modelType);
  // Ungated MLP families without an explicit activation (Falcon, BLOOM, MPT) all use GELU.
  const act = (str(c.hidden_activation) ?? str(c.hidden_act) ?? str(c.activation_function) ?? (gated ? 'silu' : 'gelu')).toLowerCase();
  const gelu = act.startsWith('gelu');
  const ffnDim = firstNum(c, 'intermediate_size', 'n_inner', 'ffn_hidden_size', 'ffn_dim') ?? 4 * dModel;
  // Dense-layer FFN width in MoE stacks (Llama 4 splits `intermediate_size_mlp` dense vs `intermediate_size` expert).
  const denseFfnDim = firstNum(c, 'intermediate_size_mlp') ?? ffnDim;
  const numExperts = firstNum(c, 'n_routed_experts', 'num_local_experts', 'num_experts', 'moe_num_experts') ?? 0;
  const isMoe = numExperts > 1;
  if (isMoe) {
    const expertDim = firstNum(c, 'moe_intermediate_size', 'expert_intermediate_size') ?? ffnDim;
    const sharedDim = num(c.shared_expert_intermediate_size);
    // Llama 4's MoE block always carries one shared expert of the expert width.
    const implicitShared = /^llama4/.test(modelType) && num(c.n_shared_experts) === undefined && sharedDim === undefined ? 1 : undefined;
    const numShared = num(c.n_shared_experts) ?? implicitShared ?? (sharedDim ? Math.max(1, Math.round(sharedDim / expertDim)) : 0);
    let denseLayers = num(c.first_k_dense_replace) ?? num(c.first_k_dense) ?? (Array.isArray(c.mlp_only_layers) ? c.mlp_only_layers.length : 0);
    // Periodic MoE (Jamba `expert_layer_period`, Llama 4 `interleave_moe_layer_step`, Qwen-MoE `decoder_sparse_step`):
    // fold into dense + MoE layer counts so total / active params aren't inflated.
    const jambaPeriod = num(c.expert_layer_period);
    const period = jambaPeriod ?? num(c.interleave_moe_layer_step) ?? num(c.decoder_sparse_step) ?? 1;
    if (period > 1 && denseLayers === 0) {
      const p = Math.round(period);
      // Jamba: MoE where i % p === offset; Llama 4 / Qwen-MoE: MoE where (i + 1) % p === 0.
      const offset = jambaPeriod !== undefined ? Math.round(num(c.expert_layer_offset) ?? 1) % p : p - 1;
      let moeLayers = 0;
      for (let i = 0; i < nLayers; i++) if (i % p === offset) moeLayers++;
      denseLayers = nLayers - moeLayers;
      notes.push(`Periodic MoE (every ${p} layers) is folded into ${denseLayers} dense + ${moeLayers} MoE layers.`);
    }
    spec.ffn = [
      'moe',
      {
        numExperts,
        topK: firstNum(c, 'num_experts_per_tok', 'moe_topk', 'top_k', 'num_experts_per_token') ?? 2,
        numShared,
        expertDim,
        capacityFactor: 1,
        denseLayers,
        denseFfnDim,
        nodeLimit: num(c.topk_group) ?? 0,
      },
    ];
    if (!gated || gelu) notes.push('MoE experts are modelled as SwiGLU.');
  } else if (gated) {
    spec.ffn = [gelu ? 'geglu' : 'swiglu', { ffnDim }];
  } else {
    spec.ffn = ['relu-mlp', { ffnDim, activation: gelu ? 'gelu' : 'relu', bias: typeof c.bias === 'boolean' ? c.bias : c.mlp_bias !== false }];
  }

  /* ── Components the simulator doesn't model: say so rather than silently mislead ── */
  const layerTypes = Array.isArray(c.layer_types) ? c.layer_types.map((t) => String(t).toLowerCase()) : [];
  const hybrid =
    typeof c.hybrid_override_pattern === 'string' ||
    num(c.attn_layer_period) !== undefined ||
    num(c.full_attention_interval) !== undefined ||
    num(c.ssm_state_size) !== undefined ||
    num(c.mamba_d_state) !== undefined ||
    num(c.linear_key_head_dim) !== undefined ||
    layerTypes.some((t) => /mamba|linear_attention|ssm|recurrent/.test(t));
  if (hybrid)
    notes.push('Hybrid SSM / linear-attention layers detected (not yet supported in the simulator) — all layers are approximated as transformer attention, so param counts and KV cache will be overestimated.');
  if (isObj(raw.vision_config) || isObj(c.vision_config)) notes.push('Vision encoder is excluded — only the text decoder is modelled.');
  if (isObj(raw.mtp_config) || isObj(c.mtp_config) || (num(c.num_nextn_predict_layers) ?? 0) > 0) notes.push('Multi-token-prediction (MTP) layers are excluded.');
  if (num(c.sconv_kernel_size) !== undefined) notes.push('Short-convolution layers and their states are excluded.');

  /* ── Training run (not in config.json): context, batch, tokens, cluster ── */
  const seqLen = Math.min(8192, Math.max(1024, pow2Ceil(Math.min(maxPos, num(scaling?.original_max_position_embeddings) ?? maxPos))));
  const training: TrainingConfig = { seqLen, globalBatchSeqs: Math.max(64, Math.round(4_194_304 / seqLen)), microBatchSeqs: 1, totalTokens: 1e12 };
  const policy: SlotSpec = { fabric: 'ib-ndr', precision: 'bf16', optimizer: 'adamw', kernel: 'flash-attention' };

  // Size the cluster: Chinchilla-ish token budget, then the smallest standard mesh that fits in memory.
  const probe = simulate(makeConfig(name, model, training, { ...spec, ...policy, hardware: ['h100', { gpuCount: 8 }], parallelism: ['zero1', { tp: 1, pp: 1 }] }));
  // Looped models: budget on effective (unrolled) active params, since each pass costs compute like a real layer.
  training.totalTokens = Math.min(1e16, Math.max(1e10, Number((20 * (probe.params.effectiveActive ?? probe.params.active)).toPrecision(2))));
  // Largest power of two ≤ 8 that splits the experts evenly.
  const ep = isMoe ? ([8, 4, 2].find((e) => numExperts % e === 0) ?? 1) : 1;
  const divides = (pp: number) => nLayers % pp === 0;
  const meshes: { gpus: number; tp: number; pp: number; recompute: string }[] = [];
  for (const gpus of [8, 64, 256, 1024, 4096, 16384]) {
    for (const [tp, pp] of [
      [1, 1],
      [8, 1],
      [8, 2],
      [8, 4],
      [8, 8],
      [8, 16],
    ] as const) {
      if (!divides(pp) || tp * pp * ep > gpus) continue;
      meshes.push({ gpus, tp, pp, recompute: 'recompute-selective' }, { gpus, tp, pp, recompute: 'recompute-full' });
    }
  }
  const build = (m: (typeof meshes)[number]) =>
    makeConfig(name, model, training, {
      ...spec,
      ...policy,
      recompute: m.recompute,
      hardware: ['h100', { gpuCount: m.gpus }],
      parallelism: ['zero1', { tp: m.tp, pp: m.pp, ep, virtualStages: 1 }],
    });
  // Only consider meshes whose run finishes in a sane time, so tiny models stay on one node.
  let chosen: ArchConfig | undefined;
  for (const m of meshes) {
    const cfg = build(m);
    const r = simulate(cfg);
    if (!r.memory.oom && (r.run.trainingDays <= 120 || m.gpus >= 16384)) {
      chosen = cfg;
      break;
    }
  }
  const config = chosen ?? build({ gpus: 16384, tp: 8, pp: [16, 8, 4, 2, 1].find(divides) ?? 1, recompute: 'recompute-full' });
  if (!chosen) notes.push('No standard H100 mesh fits this model in memory — adjust parallelism in the sidebar.');
  // The MoE schema caps leading dense layers; flag when periodic-MoE folding was clamped (params then overcounted).
  const wantDense = isObj(spec.ffn?.[1]) ? num(spec.ffn[1].denseLayers) : undefined;
  const gotDense = num(config.slots.ffn.params.denseLayers);
  if (wantDense !== undefined && gotDense !== undefined && gotDense < wantDense)
    notes.push(`MoE dense-layer count was capped at ${gotDense} (wanted ${wantDense}), so expert params are overcounted by ${wantDense - gotDense} layers.`);
  notes.push(`Training run is illustrative: ${seqLen.toLocaleString()}-token context, ~4M-token batches, ${fmtTokens(training.totalTokens)} tokens (≈20 per active param), BF16 + AdamW on ${(config.slots.hardware.params.gpuCount as number).toLocaleString()}× H100.`);

  return { config, notes };
}

function fmtTokens(n: number): string {
  if (n >= 1e12) return `${+(n / 1e12).toPrecision(3)}T`;
  if (n >= 1e9) return `${+(n / 1e9).toPrecision(3)}B`;
  return `${+(n / 1e6).toPrecision(3)}M`;
}

/** Build a user preset from an imported config. */
export function hfPreset(repoId: string, imp: HfImport): Preset {
  const arch = imp.config;
  const desc = describe(arch);
  return {
    id: `${HF_PRESET_PREFIX}${repoId}`,
    name: arch.name,
    description: `Imported from huggingface.co/${repoId}. ${desc}. ${imp.notes.join(' ')}`,
    config: arch,
  };
}

function describe(cfg: ArchConfig): string {
  const s = cfg.slots;
  const p = (slot: keyof typeof s): Params => s[slot].params;
  const local = s.attention.moduleId === 'swa' ? (p('attention').localLayerFraction as number | undefined) : undefined;
  const attn =
    s.attention.moduleId === 'gqa'
      ? `GQA-${p('attention').numKvHeads}`
      : s.attention.moduleId === 'swa'
        ? `SWA ${p('attention').window}${local !== undefined && local < 1 ? ` on ${Math.round(local * 100)}% of layers` : ''}`
        : s.attention.moduleId.toUpperCase();
  const ffn = s.ffn.moduleId === 'moe' ? `MoE ${p('ffn').numExperts}×top-${p('ffn').topK}` : s.ffn.moduleId.toUpperCase();
  const m = cfg.model;
  let layers = `${m.nLayers} layers`;
  if (m.loopPasses && m.loopPasses > 1) {
    const start = m.loopStart ?? 0;
    const end = m.loopEnd ?? m.nLayers;
    layers += ` (core ${start}–${end} looped ×${m.loopPasses} = ${m.nLayers + (m.loopPasses - 1) * (end - start)} effective)`;
  }
  return `${layers}, d=${m.dModel}, ${m.nHeads} heads, ${attn}, ${ffn}, ${s.posenc.moduleId}`;
}
