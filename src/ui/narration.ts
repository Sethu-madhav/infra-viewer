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
      return 'Backward: gradients computed in reverse, buckets queue for sync';
    case 'sync': {
      // Drop the product suffix: "InfiniBand NDR 400G (Quantum-2)" → "InfiniBand NDR 400G".
      const fabric = (sim?.context.fabric.fabric.name ?? 'Fabric').replace(/\s*\(.*\)\s*$/, '');
      if (m.dp <= 1) return `Sync: ${fabric} quiet, dp = 1 so no gradient sync`;
      return `Sync: ${fabric} surge, ${m.dp}-way DP ${m.zero >= 1 ? 'reduce-scatter' : 'all-reduce'}`;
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
      const base = mode === 'full' ? 'Backward: recompute the layer forward, then grads' : mode === 'selective' ? 'Backward: recompute attention core, then grads' : 'Backward: grads from saved activations';
      return dtype === 'fp8' ? `${base} · FP8 E5M2` : base;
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
        loss: tied ? 'tied head reuses the table to score logits' : 'separate LM head scores d → V logits',
        backward: 'sparse grads scatter back into the looked-up rows',
        sync: tied ? 'one shared table steps for input and head' : 'table and head step as two matrices',
      };
    }
    case 'posenc': {
      const forward: Record<string, string> = {
        rope: 'rotates q, k pairs by angle pos·θᵢ',
        yarn: 'stretches low-frequency RoPE dims for long context',
        alibi: 'adds a −m·|i−j| distance bias to the scores',
        nope: 'no position signal; the causal mask orders tokens',
        'learned-absolute': 'adds a learned position row to each token',
      };
      const learned = id === 'learned-absolute';
      return {
        forward: forward[id] ?? 'injects token positions',
        loss: learned ? 'position rows wait while the head scores' : 'parameter-free: nothing waits on the loss',
        backward: learned ? 'grads land on the position rows used' : 'grads pass straight through the fixed rule',
        sync: learned ? 'position table steps with the optimizer' : 'no weights, so nothing to update',
      };
    }
    case 'norm':
      return {
        forward: id === 'layernorm' ? 'centre, scale to unit variance, γ·x̂ + β' : id === 'dyt' ? 'tanh(α·x)·γ squashes outliers, no stats' : 'divide each token by its RMS, scale by γ',
        loss: 'final norm feeds the LM head the loss reads',
        backward: id === 'dyt' ? 'grads through tanh′ and α, no reductions' : 'grads flow back through the 1/σ factor',
        sync: id === 'layernorm' ? 'γ and β vectors step (tiny)' : id === 'dyt' ? 'α and γ step (tiny)' : 'γ vector steps (tiny)',
      };
    case 'attention': {
      const kv = numParam(config, 'attention', 'numKvHeads', 0);
      const h = config.model.nHeads;
      const fwd =
        id === 'mla'
          ? 'compresses K, V into a latent, scores q against it'
          : id === 'swa'
            ? `each query attends a ${numParam(config, 'attention', 'window', 4096)}-token window`
            : h && kv && kv < h
              ? `${h} query heads share ${kv} KV heads`
              : 'QKᵀ scores, softmax, weighted sum of V';
      return {
        forward: fwd,
        loss: 'cached K, V held until backward starts',
        backward: 'dQ, dK, dV flow back through the softmax',
        sync: 'W_Q, W_K, W_V, W_O take an optimizer step',
      };
    }
    case 'kernel': {
      const flash = id === 'flash-attention';
      return {
        forward: flash ? 'Q tiles stream K, V through SRAM, online softmax' : 'S = QKᵀ materialised in HBM, then softmax',
        loss: flash ? 'only softmax stats saved, no s×s matrix' : 'full s×s score matrix sits in HBM',
        backward: flash ? 'recomputes S tile by tile from saved stats' : 'reads the saved scores back from HBM',
        sync: 'no weights: the kernel only changes speed and memory',
      };
    }
    case 'ffn': {
      if (id === 'moe') {
        const k = numParam(config, 'ffn', 'topK', 2);
        const n = numParam(config, 'ffn', 'numExperts', 8);
        return {
          forward: `router sends each token to top-${k} of ${n} experts`,
          loss: 'load-balance aux loss joins the LM loss',
          backward: 'grads ride the all-to-all back to picked experts',
          sync: 'only experts that saw tokens get a gradient step',
        };
      }
      const act = id === 'geglu' ? 'GELU(gate) ⊙ up' : id === 'relu-mlp' ? 'ReLU(up)' : 'SiLU(gate) ⊙ up';
      return {
        forward: `${act}, then the down projection`,
        loss: 'activations saved for backward',
        backward: 'grads through W_down, the activation, then W_up',
        sync: id === 'relu-mlp' ? 'W_up and W_down take an optimizer step' : 'W_up, W_gate and W_down take an optimizer step',
      };
    }
  }
}
