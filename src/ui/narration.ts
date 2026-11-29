import type { ArchConfig, SimulationResult, ZoomLevel } from '@/core/types';
import { registry } from '@/core/registry';
import type { MicroSlot } from '@/state/store';
import type { PHASES } from '@/state/clock';
import { fmtCount } from '@/engine/format';

export type Phase = (typeof PHASES)[number];

/** Longest narration the scrubber shows before the CSS ellipsis would cut it anyway. */
export const NARRATION_MAX = 68;

const clip = (s: string) => (s.length > NARRATION_MAX ? `${s.slice(0, NARRATION_MAX - 1).trimEnd()}…` : s);
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`;
const numParam = (config: ArchConfig, slot: keyof ArchConfig['slots'], key: string, fallback: number) => {
  const v = config.slots[slot]?.params?.[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
};

/**
 * One line telling the viewer what the current phase of the step is doing at this zoom, read from
 * the live config and simulation (mesh, ZeRO stage, schedule, fabric, precision, optimizer…).
 * Pure: the scrubber builds the four phases once per config and swaps the text from its RAF loop.
 */
export function phaseNarration(phase: Phase, zoom: ZoomLevel, microSlot: MicroSlot, config: ArchConfig, sim: SimulationResult | null): string {
  switch (zoom) {
    case 'cluster':
      return clip(clusterLine(phase, config, sim));
    case 'stack':
      return clip(stackLine(phase, config, sim));
    case 'layer':
      return clip(layerLine(phase, config, sim));
    case 'micro':
      return clip(microLine(phase, microSlot, config));
  }
}

function mesh(config: ArchConfig, sim: SimulationResult | null) {
  const par = sim?.context.parallel;
  const p = (k: string) => (par ? (par as unknown as Record<string, number>)[k] : numParam(config, 'parallelism', k, 1)) ?? 1;
  return {
    tp: p('tp'),
    pp: p('pp'),
    cp: p('cp'),
    ep: p('ep'),
    dp: par?.dp ?? 1,
    zero: par?.zeroStage ?? ({ ddp: 0, zero1: 1, zero2: 2, zero3: 3 } as Record<string, 0 | 1 | 2 | 3>)[config.slots.parallelism.moduleId] ?? 0,
    schedule: par?.schedule ?? '1f1b',
  };
}

function clusterLine(phase: Phase, config: ArchConfig, sim: SimulationResult | null): string {
  const m = mesh(config, sim);
  switch (phase) {
    case 'forward': {
      if (m.pp > 1 && m.schedule === 'dualpipe') return `Forward: DualPipe feeds micro-batches from both ends of ${m.pp} stages`;
      const parts: string[] = [];
      if (m.zero === 3) parts.push('ZeRO-3 all-gathers weights');
      if (m.tp > 1) parts.push(`TP ${m.tp} all-reduce`);
      if (m.cp > 1) parts.push(`CP ${m.cp} ring KV`);
      if (m.ep > 1) parts.push(`EP ${m.ep} all-to-all`);
      if (m.pp > 1) parts.push(`activations climb ${m.pp} PP stages`);
      return parts.length ? `Forward: ${parts.join(' · ')}` : `Forward: ${plural(m.dp, 'replica')} each run a batch shard`;
    }
    case 'loss':
      return m.pp > 1 ? `Loss: FP32 cross-entropy on the last of ${m.pp} PP stages` : `Loss: FP32 cross-entropy on every one of ${plural(m.dp, 'replica')}`;
    case 'backward':
      if (m.zero >= 2) return `Backward: ZeRO-${m.zero} reduce-scatters grads as each layer finishes`;
      if (m.pp > 1) return `Backward: gradients run the ${m.pp} PP stages in reverse`;
      return m.dp > 1 ? 'Backward: grads in reverse; DP buckets all-reduce, overlapped' : 'Backward: gradients computed in reverse, layer by layer';
    case 'sync': {
      // Drop the product suffix: "InfiniBand NDR 400G (Quantum-2)" → "InfiniBand NDR 400G".
      const fabric = (sim?.context.fabric.fabric.name ?? 'Fabric').replace(/\s*\(.*\)\s*$/, '');
      if (m.dp <= 1) return `Sync: ${fabric} quiet, dp = 1 so no gradient sync`;
      if (m.zero === 3) return `Sync: ${m.dp} DP ranks each step their own shard, no gather`;
      if (m.zero === 2) return `Sync: ${m.dp} ranks step their shard, then all-gather params`;
      if (m.zero === 1) return `Sync: ${m.dp}-way grad reduce-scatter, shard step, all-gather`;
      return `Sync: ${fabric} surge, ${m.dp}-way DP all-reduce`;
    }
  }
}

function stackLine(phase: Phase, config: ArchConfig, sim: SimulationResult | null): string {
  const m = mesh(config, sim);
  const L = config.model.nLayers;
  switch (phase) {
    case 'forward':
      return `Forward wave climbing ${plural(L, 'layer')}${m.pp > 1 ? ` across ${m.pp} stages` : ''}`;
    case 'loss':
      return 'LM head at the top scores logits; cross-entropy loss';
    case 'backward':
      return `Backward wave descending ${plural(m.pp, 'stage')} to the embedding`;
    case 'sync':
      return 'Weight update: every layer steps once grads are synced';
  }
}

function layerLine(phase: Phase, config: ArchConfig, sim: SimulationResult | null): string {
  const m = mesh(config, sim);
  const dtype = sim?.context.numerics.computeDtype;
  switch (phase) {
    case 'forward': {
      const notes: string[] = [];
      if (config.slots.ffn.moduleId === 'moe') notes.push(`MoE top-${numParam(config, 'ffn', 'topK', 2)}`);
      if (dtype === 'fp8') notes.push('FP8 E4M3');
      else if (dtype === 'fp4') notes.push('NVFP4');
      if (m.zero === 3) notes.push('ZeRO-3 gather');
      return `Forward on the residual: attn ⊕ → FFN ⊕${notes.length ? ` · ${notes.join(' · ')}` : ''}`;
    }
    case 'loss': {
      const d = config.model.dModel;
      const V = numParam(config, 'embedding', 'vocabSize', 0);
      return `Loss: LM head projects d_model${d ? ` ${d}` : ''} → V${V ? ` ${fmtCount(V)}` : ''}`;
    }
    case 'backward': {
      const mode = sim?.context.recompute.mode ?? 'none';
      const fused = sim?.context.kernel?.fusedAttention ?? config.slots.kernel?.moduleId !== 'eager-attention';
      const base =
        mode === 'full'
          ? 'Backward: recompute the layer forward, then grads'
          : mode === 'selective'
            ? fused
              ? 'Backward: recompute norms + activations, then grads'
              : 'Backward: recompute attention core, then grads'
            : 'Backward: grads from saved activations';
      // Only the hybrid (per-tensor) FP8 recipe keeps gradients in E5M2; blockwise and MXFP8 stay E4M3.
      const recipe = config.slots.precision?.params?.recipe ?? 'tensorwise';
      return dtype === 'fp8' ? `${base} · FP8 ${recipe === 'tensorwise' ? 'E5M2' : 'E4M3'}` : base;
    }
    case 'sync': {
      switch (config.slots.optimizer.moduleId) {
        case 'muon':
          return `Muon: momentum, then ${numParam(config, 'optimizer', 'nsSteps', 5)} Newton–Schulz steps per matrix`;
        case 'adam8bit':
          return '8-bit Adam: dequantise m, v blockwise, update, requantise';
        case 'adafactor':
          return 'Adafactor: factored row/col second moments, then update';
        default:
          return 'AdamW: update m and v, step θ, decoupled weight decay';
      }
    }
  }
}

type PhaseText = Record<Phase, string>;

function microLine(phase: Phase, slot: MicroSlot, config: ArchConfig): string {
  const id = config.slots[slot].moduleId;
  const name = registry.get(id)?.meta.shortName ?? id;
  return `${name}: ${microText(slot, id, config)[phase]}`;
}

function microText(slot: MicroSlot, id: string, config: ArchConfig): PhaseText {
  switch (slot) {
    case 'embedding': {
      const tied = config.slots.embedding.params?.tied !== false;
      const V = fmtCount(numParam(config, 'embedding', 'vocabSize', 0));
      return {
        forward: `token ids gather rows of the ${V}-row table`,
        loss: tied ? 'tied head scores logits; softmax picks the target' : 'LM head scores d → V logits, softmax vs the target',
        backward: tied ? 'dense head grad hits every row; lookups add more' : 'dense grads on the head, sparse on looked-up rows',
        sync: tied ? 'one shared table steps for input and head' : 'table and head step as two matrices',
      };
    }
    case 'posenc': {
      const forward: Record<string, string> = {
        rope: 'rotates q, k (never v) by angle pos·θᵢ',
        yarn: 'slows low-freq RoPE dims to stay in the seen range',
        alibi: 'adds −m·(i−j) to the scores before the softmax',
        nope: 'adds nothing; the causal mask alone orders tokens',
        'learned-absolute': 'adds a learned position row to each token',
      };
      const learned = id === 'learned-absolute';
      return {
        forward: forward[id] ?? 'injects token positions',
        loss: learned ? 'position rows wait while the head scores' : 'parameter-free: nothing waits on the loss',
        backward: learned ? 'grads land only on rows below seqLen' : id === 'alibi' ? 'no parameters: the bias has nothing to learn' : id === 'nope' ? 'no parameters: the mask has nothing to learn' : 'grads pass straight through the fixed rule',
        sync: learned ? 'position table steps with the optimizer' : 'no weights, so nothing to update',
      };
    }
    case 'norm':
      return {
        forward: id === 'layernorm' ? 'minus μ, then over σ: slide to centre, then squeeze to unit σ' : id === 'dyt' ? 'tanh(α·x), no stats: bars swell, then flatten at ±1' : 'x / RMS(x): squeeze about 0 to unit RMS; the offset survives',
        loss: 'final norm feeds the LM head the loss reads',
        backward: id === 'layernorm' ? 'grads through 1/σ; γ gets ∂L/∂y · x̂, β gets ∂L/∂y' : id === 'dyt' ? 'grads through tanh′ into γ, β and the one scalar α' : 'grads through 1/RMS; γ collects ∂L/∂y · x̂',
        sync: id === 'layernorm' ? 'γ and β vectors step (tiny)' : id === 'dyt' ? 'α and γ step (tiny)' : 'γ vector steps (tiny)',
      };
    case 'attention': {
      const kv = numParam(config, 'attention', 'numKvHeads', 0);
      const h = config.model.nHeads;
      const W = numParam(config, 'attention', 'window', 4096);
      const f = numParam(config, 'attention', 'localLayerFraction', 1);
      const every = f < 1 ? Math.max(2, Math.round(1 / Math.max(1e-3, 1 - f))) : 0;
      const fwd =
        id === 'mla'
          ? 'caches only c_KV + k_R; per-head K, V re-expand each step'
          : id === 'swa'
            ? every
              ? `${W}-token window; 1 in ${every} layers attends all`
              : `each query attends a ${W}-token window`
            : h && kv && kv < h
              ? `${h} query heads share ${kv} KV heads, causal reads only`
              : 'each head softmaxes over earlier tokens only';
      const shared = id === 'mqa' || id === 'swa' || (id === 'gqa' && !!h && !!kv && kv < h);
      return {
        forward: fwd,
        loss: 'cached K, V held until backward starts',
        backward: id === 'mla' ? 'grads reach W_UK, W_UV, then the cached latent c_KV' : shared ? 'shared K, V sum the grads of every head in the group' : 'dQ, dK, dV return along the same causal weights',
        sync: 'W_Q, W_K, W_V, W_O take an optimizer step',
      };
    }
    case 'kernel': {
      const flash = id === 'flash-attention';
      return {
        forward: flash ? 'Q tiles stream K, V; m, ℓ, O rescale on a new max' : 'S = QKᵀ materialised in HBM, then softmax',
        loss: flash ? 'only softmax stats saved, no s×s matrix' : 'full s×s score matrix sits in HBM',
        backward: flash ? 'per K/V block: recompute S from saved stats, write dK, dV' : 'reads saved P from HBM, writes the L×L dS back',
        sync: 'no weights: the kernel only changes speed and memory',
      };
    }
    case 'ffn': {
      if (id === 'moe') {
        const k = numParam(config, 'ffn', 'topK', 2);
        const n = numParam(config, 'ffn', 'numExperts', 8);
        const c = numParam(config, 'ffn', 'capacityFactor', 1.25);
        return {
          forward: `top-${k} of ${n} experts per token; load vs capacity ${+c.toFixed(2)}`,
          loss: 'load-balance aux loss joins the LM loss',
          backward: 'grads reach kept picks only; dropped tokens skip the expert',
          sync: 'only experts that saw tokens get a gradient step',
        };
      }
      if (id === 'relu-mlp') {
        const gelu = config.slots.ffn.params?.activation === 'gelu';
        return {
          forward: gelu ? 'GELU(up) = u·Φ(u): negatives pass a little, then W_down' : 'ReLU(up): channels with u ≤ 0 output exactly 0, then W_down',
          loss: 'activations saved for backward',
          backward: gelu ? 'GELU′ lets a small gradient through negative channels' : 'dead ReLU channels pass no gradient back to W_up',
          sync: 'W_up and W_down take an optimizer step',
        };
      }
      const act = id === 'geglu' ? 'GELU' : 'SiLU';
      return {
        forward: `${act}(gate) ⊙ up; a gate with g < 0 shuts its channel`,
        loss: 'activations saved for backward',
        backward: `grad to up ×${act}(g), to gate ×up·${act}′(g); shut gates ≈ 0`,
        sync: 'W_up, W_gate and W_down take an optimizer step',
      };
    }
  }
}
