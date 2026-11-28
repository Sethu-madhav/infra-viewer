import { Color } from 'three';
import type { AcceleratorSpec, FabricSpec, Params, SimContext, SimulationResult, VisualBuildContext, VisualKeyItem } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { fmtCount } from '@/engine/format';
import { CLAY, THEME } from './theme';
import { CLAY_IDLE } from './lib/clay';
import { COPPER, EMPTY_SOCKET, familyStyle, HBM_CLAY, MIDPLANE } from './lib/hardware';
import { bool, num, str } from './lib/params';
import { sheetCount } from './builders/embedding';
import { slabCount } from './builders/ffn';
import { yarnGamma } from './builders/posenc';
import { flashInputs } from './builders/kernel';
import { railCount, spineCount } from './builders/fabric';

/**
 * "Reading this 3D visual" keys: one short legend per module, painted with the exact clay colours the
 * builders use (THEME / CLAY / familyStyle / HBM_CLAY) and worded from the live params and sim
 * context, so the key changes when the visual does. Every module's `inspect()` returns one.
 */

const A = THEME.accent;
const S = THEME.slot;
const PHASE = THEME.phase;

const hex = (c: string | Color) => '#' + new Color(c).getHexString();
const mix = (a: string, b: string, t: number) => '#' + new Color(a).lerp(new Color(b), t).getHexString();
const int = (n: number) => Math.round(n).toLocaleString('en-US');
const pct = (x: number) => `${Math.round(x * 100)}%`;
const item = (swatch: string, label: string, detail?: string): VisualKeyItem => (detail ? { swatch: hex(swatch), label, detail } : { swatch: hex(swatch), label });
const cap = (items: (VisualKeyItem | false | null | undefined)[]): VisualKeyItem[] => items.filter((x): x is VisualKeyItem => !!x).slice(0, 5);

/** Query heads the attention dioramas draw (the builders cap at 32). */
const drawnHeads = (nHeads: number) => Math.max(1, Math.min(nHeads || 16, 32));
/** K puck: the attention cyan pulled toward cobalt (attention.ts `kColor`). */
const K_TONE = mix(A.cyan, A.cobalt, 0.42);

/* ───────────────────────────── Attention ───────────────────────────── */

export function groupedAttentionKey(kind: 'mha' | 'gqa' | 'mqa', p: Params, ctx: SimContext): VisualKeyItem[] {
  const { nHeads: h, headDim: hd } = ctx.model;
  const H = drawnHeads(h);
  const kv = kind === 'mha' ? h : kind === 'mqa' ? 1 : Math.max(1, Math.min(num(p, 'numKvHeads', 8, 1, 1024), h));
  const drums = Math.min(kv, H);
  const g = h / kv;
  const bias = bool(p, 'qkvBias', false);
  const drawn = H < h ? ` (${H} drawn)` : '';
  return cap([
    item(CLAY.cream, 'Query heads', kind === 'mqa' ? `cream balls on the canopy rim: n_h = ${h}${drawn}` : `cream balls: n_h = ${h}${drawn}${kind === 'gqa' ? `, ${g} per KV drum` : ', one per drum'}`),
    item(A.cyan, 'V puck (lower half)', kind === 'mqa' ? 'one shared K/V core that every query head reads' : `${int(kv)} KV ${kv === 1 ? 'drum' : 'drums'} = n_kv${drums < kv ? ` (${drums} drawn)` : ''}`),
    item(K_TONE, 'K puck (upper half)', `drum height ∝ √d_h (d_h = ${hd}); fewer drums = smaller KV cache`),
    kind === 'mqa'
      ? item(CLAY.boneLight, 'Bone canopy', 'phase-coloured ripples run inward from the heads into the core')
      : item(PHASE.forward, 'Phase collar', 'each drum lifts and its collar tints as the K/V broadcast sweeps by'),
    bias && item(A.gold, 'QKV bias trim', 'gold puck under each drum: the bias added to Q, K and V'),
  ]);
}

export function mlaKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const rank = num(p, 'kvLoraRank', 512);
  const qRank = num(p, 'qLoraRank', 1536);
  const rope = num(p, 'ropeHeadDim', 64);
  const mhaKv = 2 * ctx.model.nHeads * ctx.model.headDim;
  return cap([
    item(A.cyan, 'W_DKV down-projection', `wide cyan slabs narrowing d_model ${int(ctx.model.dModel)} → d_c`),
    item(A.ultraviolet, `Latent c_KV · d_c = ${int(rank)}`, `on the gold cache tray: the only K/V state cached (${int(rank + rope)} vs MHA ${int(mhaKv)} per token)`),
    item(A.magenta, 'W_UK / W_UV up-projections', `magenta K half (nope ${num(p, 'nopeHeadDim', 128)}) and violet V half (${num(p, 'vHeadDim', 128)}) widen back out`),
    rope > 0 && item(A.rose, `Decoupled RoPE key · d_R = ${rope}`, 'pink pipe bypassing the latent, gold rider; thickness ∝ √d_R'),
    qRank > 0 && item(mix(A.teal, A.cyan, 0.3), `Query LoRA · d_c′ = ${int(qRank)}`, 'teal c_Q waist under the pale W_UQ platter'),
  ]);
}

export function swaKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const L = ctx.training.seqLen;
  const W = num(p, 'window', 4096, 1);
  const kv = Math.max(1, Math.min(num(p, 'numKvHeads', 8, 1, 1024), ctx.model.nHeads));
  const full = W >= L;
  return cap([
    item(A.gold, `Window cradle · W = ${int(W)}`, full ? `covers the whole track: W ≥ L = ${int(L)}, i.e. full causal attention` : `spans ${pct(W / L)} of the L = ${int(L)} token track and slides with the flow`),
    item(A.cyan, 'Tokens in the window', 'raised and cyan: held in the rolling KV cache'),
    !full && item(CLAY.slate, 'Evicted tokens', 'dip into the track and grey out just behind the trailing edge'),
    item(PHASE.forward, 'Query token', 'the newest token at the leading edge takes the phase colour'),
    item(K_TONE, `KV drums · n_kv = ${kv}`, 'two-tone K/V drums in the middle carry their query heads'),
  ]);
}

/* ───────────────────────────── Positional encoding ───────────────────────────── */

const RINGS = 4;

export function ropeKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const theta = num(p, 'theta', 10000);
  const frac = num(p, 'rotaryPct', 1, 0.05, 1);
  const hd = ctx.model.headDim;
  const active = Math.max(1, Math.round(RINGS * frac));
  return cap([
    item(S.posenc, 'Frequency rings', `one per band, fastest (smallest) on the left; θ = ${int(theta)}`),
    item(CLAY.navy, 'Navy hands', 'hop θ_i per token: the left ring spins, the right one barely creeps'),
    item(CLAY.cream, 'Cream ball', 'rides each hand: the current token position'),
    active < RINGS && item(CLAY_IDLE, 'Pass-through rings', `rotaryPct ${pct(frac)}: ${hd - Math.round(hd * frac)} of ${hd} head dims are not rotated`),
    item(A.cyan, 'q / k hands (micro)', 'cyan q and magenta k keep a fixed wedge θ_i·Δ: only relative position survives'),
  ]);
}

export function yarnKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const theta = num(p, 'theta', 10000);
  const s = Math.max(1, num(p, 'scaleFactor', 4));
  const orig = num(p, 'originalContext', 4096);
  const gamma = s > 1 ? yarnGamma(RINGS, theta, orig, ctx.model.headDim || 128) : new Array<number>(RINGS).fill(1);
  const kept = gamma.filter((g) => g >= 0.999).length;
  const temp = 0.1 * Math.log(s) + 1;
  return cap([
    item(A.rose, `Untouched rings (${kept} of ${RINGS})`, 'high-frequency bands, γ = 1 (β_fast = 32 turns per original context)'),
    item(A.violet, `Interpolated rings (${RINGS - kept} of ${RINGS})`, `NTK-by-parts ramp: low frequencies slowed by 1/s = 1/${s}`),
    item(CLAY.navy, 'Rim ticks', 'spaced by each ring’s effective wavelength'),
    s > 1 && item(A.gold, `Temperature collar · √(1/t) = ${temp.toFixed(3)}`, `0.1·ln s + 1; context ${int(orig)} → ${int(orig * s)} (${s}×)`),
  ]);
}

export function alibiKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const H = ctx.model.nHeads;
  const base = num(p, 'slopeBase', 8);
  const m = (h: number) => Math.pow(2, (-base * h) / H);
  return cap([
    item(A.coral, `Steep heads · m₁ = ${m(1).toExponential(1)}`, 'front staircases: bias falls fast with distance'),
    item(A.amber, `Shallow heads · m_${H} = ${m(H).toExponential(1)}`, 'back staircases stay tall: they see far'),
    item(CLAY.boneLight, 'Cube height = bias', `−m_h·(i − j), slopes m_h = 2^(−${base}h/${H})`),
    item(CLAY.cream, 'Cream ball', 'hops down its head’s staircase as tokens stream in'),
  ]);
}

export function nopeKey(): VisualKeyItem[] {
  return [
    item(A.ice, 'Plain plate', 'no positional signal is injected at all'),
    item(CLAY.boneLight, 'Bare rails', 'cream tokens roll along with nothing marking where they are'),
    item(A.ice, 'Causal grate (micro)', 'lower-triangular mask in the plinth: the only cue to order'),
  ];
}

export function learnedAbsoluteKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const L = ctx.training.seqLen;
  const max = num(p, 'maxPositions', 2048);
  const over = L > max;
  return cap([
    item(A.rose, 'Position bars', `xylophone of learned vectors, rose → violet along the table; L_max = ${int(max)}`),
    over
      ? item(A.coral, 'L_max stop (overflow)', `seqLen ${int(L)} > L_max ${int(max)}: ghost positions stand past the wall, the ball slams into it`)
      : item(CLAY.navy, 'L_max stop', `navy end-stop; seqLen ${int(L)} fits inside the table`),
    item(PHASE.forward, 'Current position', 'its bar lifts and takes the phase colour'),
    item(CLAY.cream, 'Cream ball', 'hops from bar to bar, one position per token'),
  ]);
}

/* ───────────────────────────── Attention kernel ───────────────────────────── */

export function flashKey(p: Params, ctx: SimContext, r: SimulationResult): VisualKeyItem[] {
  const { gen, fallback, fp8, tileSize } = flashInputs(p, { config: ctx.config, sim: r } as VisualBuildContext);
  const occ = (4 * tileSize * ctx.model.headDim * (fp8 ? 1 : 2)) / 228e3;
  const genItem =
    gen === 'fa4'
      ? item(mix(A.violet, A.cobalt, 0.35), 'FA4 · TMEM bar', 'Blackwell tensor memory; two query rows in flight, 1.75× faster walk')
      : gen === 'fa3'
        ? item(A.teal, 'FA3 · TMA prefetch tile', 'see-through next tile streaming in; ping-pong teal/cyan banks, 1.4× faster')
        : item(A.cyan, 'FA2 · four cyan banks', 'one cursor walks the board');
  return cap([
    item(A.ice, 'Flat tiles', 'scores that never reach HBM (visited tiles stay slightly raised)'),
    item(A.cyan, `Resident tile · B = ${tileSize}`, 'pops out of the board in SRAM and walks it: → forward, ← backward'),
    item(occ <= 1 ? A.teal : A.coral, `SRAM gauge · ${pct(occ)} of 228 KB/SM`, 'Q/K/V/O tiles on the navy SRAM chip; coral = spills'),
    fallback ? { ...genItem, detail: `${genItem.detail} (dimmed: ${ctx.cluster.accelerator.name} falls back to an FA2-class kernel)` } : genItem,
    fp8 ? item(A.gold, 'FP8 collar', 'gold trim on the SRAM chip: QKᵀ / PV in FP8, half-height packets') : item(A.gold, 'm, ℓ, O gauges (micro)', 'gold max, teal sum, cyan output ratchet along each query row'),
  ]);
}

export function eagerKey(ctx: SimContext): VisualKeyItem[] {
  const L = ctx.training.seqLen;
  const heat = Math.min(1, Math.max(0, (Math.log2(Math.max(2, L)) - 10) / 4));
  return cap([
    item(A.amber, `L×L score board (L = ${int(L)})`, 'every tile is raised: S is materialised in HBM'),
    item(CLAY.slate, 'Masked upper triangle', 'low grey tiles: stored even though softmax zeroes them'),
    item(mix(CLAY.boneLight, A.coral, 0.6 * heat), 'HBM pipes', `to the navy HBM block; warm toward coral as L grows (${pct(heat)} at this L)`),
    item(A.gold, 'Softmax row', 'lifts and turns gold as the phase walks the board'),
    item(A.coral, 'S → HBM → P → HBM (micro)', 'amber S and coral P boards with the 3-pass round trip per row'),
  ]);
}

/* ───────────────────────────── FFN ───────────────────────────── */

export function gatedFfnKey(variant: 'swiglu' | 'geglu', p: Params, ctx: SimContext): VisualKeyItem[] {
  const f = num(p, 'ffnDim', 11008);
  const slabs = slabCount(f, ctx.model.dModel);
  const act = variant === 'swiglu' ? 'SiLU' : 'GELU';
  return cap([
    item(S.ffn, 'W_up tower', `${slabs} slabs ∝ d_ff = ${int(f)} (${(f / ctx.model.dModel).toFixed(2)}× d_model)`),
    item(variant === 'swiglu' ? A.gold : A.teal, `W_gate tower → ${act}`, `${variant === 'swiglu' ? 'gold' : 'teal'} twin: the gate branch through ${act}`),
    item(A.violet, '⊙ bridge = W_down', 'gate ⊙ up feeds the down projection; pinches as each wave arrives'),
    item(CLAY.cream, `${act} plot + token`, variant === 'swiglu' ? 'true SiLU (dip near x ≈ −1.28) with a cream token riding it' : 'true GELU with a cream token riding it'),
  ]);
}

export function reluMlpKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const f = num(p, 'ffnDim', 16384);
  const gelu = str(p, 'activation', 'relu') === 'gelu';
  return cap([
    item(S.ffn, 'Hidden-width stack', `${slabCount(f, ctx.model.dModel)} slabs ∝ d_ff = ${int(f)}, no gate`),
    gelu ? item(A.teal, 'GELU curve', 'teal tube tracing the true GELU on top') : item(CLAY.navy, 'ReLU kink', 'navy hockey stick: max(0, x)'),
    item(CLAY.cream, 'Token', 'cream ball riding the activation'),
    bool(p, 'bias', true) && item(A.gold, 'Bias collar', 'gold band under the stack'),
  ]);
}

export function moeKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const E = num(p, 'numExperts', 64);
  const K = num(p, 'topK', 6);
  const shared = num(p, 'numShared', 1);
  const dense = num(p, 'denseLayers', 1);
  const beans = Math.min(E, 64);
  return cap([
    item(CLAY.navy, `Router · E = ${int(E)}, top-${K}`, beans < E ? `each bean stands for ${(E / beans).toFixed(0)} experts` : 'one bean per routed expert'),
    item(A.gold, `Picked experts (top-${K})`, 'lift, stretch and turn gold; beads merge in the gold combine puck'),
    item(CLAY_IDLE, 'Idle experts', `${int(E - K)} routed experts sit out this micro-batch`),
    shared > 0 && item(S.ffn, `Shared experts × ${shared}`, `front ledge, pulse on every token${dense > 0 ? `; small stack = ${dense} dense layer${dense > 1 ? 's' : ''}` : ''}`),
    item(CLAY.cream, 'Dispatch beads', ctx.parallel.ep > 1 ? `arc router → experts; EP = ${ctx.parallel.ep} splits the tray into islands` : 'arc router → experts → combine (reversed on backward)'),
  ]);
}

/* ───────────────────────────── Embedding ───────────────────────────── */

export function embeddingKey(p: Params): VisualKeyItem[] {
  const V = num(p, 'vocabSize', 128256);
  const tied = bool(p, 'tied', false);
  return cap([
    item(S.embedding, `Vocab sheets · V = ${fmtCount(V)}`, `the V × d_model table as a fan (${sheetCount(V)} sheets ∝ log V)`),
    item(CLAY.cream, 'Token lookups', 'cream balls brighten their sheet and rise into the model'),
    tied
      ? item(S.embedding, 'Tied LM head + rod', 'same periwinkle fan on top, linked by a rod with beads: one shared matrix')
      : item(A.gold, 'Untied LM head', 'gold fan on top: a separate W_out matrix'),
    item(A.violet, 'Logit wave', 'bars in front of the head; the target logit spikes in the loss colour'),
  ]);
}

/* ───────────────────────────── Normalisation ───────────────────────────── */

function placementDetail(p: Params): string {
  const pl = str(p, 'placement', 'pre');
  return pl === 'post' ? 'post-norm: 2 small collars on the residual spine above each ⊕' : pl === 'sandwich' ? 'sandwich: collars above and below each sub-block + final norm (5)' : 'pre-norm: under attention and the FFN + final norm (3)';
}

export function normKey(kind: 'rms' | 'layer' | 'dyt', p: Params): VisualKeyItem[] {
  const qk = bool(p, 'qkNorm', false);
  if (kind === 'dyt') {
    const alpha = num(p, 'alpha', 0.5);
    return cap([
      item(A.rose, `tanh(α·x) donuts · α = ${alpha}`, `${placementDetail(p)}; no ball: no mean / variance reduction`),
      item(A.rose, 'Squash', alpha >= 1.5 ? 'large α: the squash turns into a hard clamp' : 'donuts squash and spring back along tanh'),
      item(A.gold, 'γ caps (micro)', 'per-channel gain on the clamped outputs'),
      item(A.teal, 'β shims (micro)', 'per-channel shift under the output bars'),
      qk && item(A.rose, 'QK-Norm rings', 'small rings over the attention diorama'),
    ]);
  }
  const rms = kind === 'rms';
  return cap([
    rms ? item(A.cobalt, 'RMSNorm collars', placementDetail(p)) : item(A.teal, 'LayerNorm collars', `stepped ice + teal pair; ${placementDetail(p)}`),
    item(CLAY.cream, rms ? 'One ball: RMS(x)' : 'Two balls: μ then σ²', rms ? 'the single reduction riding each collar' : 'counter-orbiting mean and variance reductions'),
    item(A.gold, 'γ caps (micro)', rms ? 'y = x / RMS(x) · γ' : 'y = (x − μ) / σ · γ + β'),
    !rms && item(A.teal, 'β ring / shims', 'the learned shift LayerNorm adds'),
    qk && item(rms ? A.cobalt : A.teal, 'QK-Norm rings', 'q̂, k̂ normalised per head over the attention diorama'),
  ]);
}

/* ───────────────────────────── Precision ───────────────────────────── */

export function precisionKey(fmt: 'fp32' | 'bf16' | 'fp8' | 'nvfp4', p: Params, ctx: SimContext): VisualKeyItem[] {
  const tf32 = fmt === 'fp32' && ctx.numerics.computeDtype === 'tf32';
  const bits = { fp32: [8, 23], bf16: [8, 7], fp8: [4, 3], nvfp4: [2, 1] }[fmt];
  const fields = [
    item(A.magenta, 'Sign bit', fmt === 'nvfp4' ? 'E2M1 shards on the cage corners' : 'one per word, two words per format'),
    item(A.gold, `Exponent · ${bits[0]} bits`, fmt === 'fp8' ? 'E4M3 forward → E5M2 backward (one mantissa bit flips to exponent)' : `${fmt.toUpperCase()} dynamic range`),
    item(A.cyan, `Mantissa · ${tf32 ? '10 of 23 bits' : bits[1] === 1 ? '1 bit' : `${bits[1]} bits`}`, tf32 ? 'TF32: 13 trailing bits recess into unpainted clay, wave runs 2× faster' : 'precision bits'),
  ];
  const master = item(A.gold, 'FP32 master ring', `${ctx.numerics.masterWeightBytes} B/param master weights for the optimizer`);
  switch (fmt) {
    case 'fp32':
      return cap([...fields, tf32 && item(CLAY_IDLE, 'Truncated cells', '19 of 32 bits active in TF32 matmuls'), item(S.precision, 'Bit dial', `${tf32 ? 19 : 32} of 32 bits painted`)]);
    case 'bf16':
      return cap([...fields, master, bool(p, 'fp32Grads', false) ? item(A.coral, 'FP32 gradient ring', 'swells in backward / sync: grads accumulate and reduce in FP32') : item(S.precision, 'Bit dial', '16 of 32 bits painted')]);
    case 'fp8': {
      const recipe = str(p, 'recipe', 'tensorwise');
      const scale =
        recipe === 'blockwise'
          ? item(A.amber, 'Block scale studs ×8', 'one amax per 1×128 / 128×128 tile (DeepSeek-V3)')
          : recipe === 'mxfp8'
            ? item(A.cyan, 'MX scale brackets ×4', 'hardware E8M0 micro-scales on the cage edges')
            : item(A.amber, 'Tensor scale orb', 'one delayed amax-history scale per tensor');
      const fp8Act = bool(p, 'fp8Activations', false);
      return cap([...fields, scale, item(fp8Act ? A.cyan : A.cobalt, fp8Act ? 'FP8 activation wafer' : 'BF16 activation slab', fp8Act ? 'thin: saved activations cached in FP8' : 'thicker: saved activations stay BF16')]);
    }
    case 'nvfp4': {
      const had = bool(p, 'hadamard', true);
      return cap([
        ...fields,
        item(A.amber, 'E4M3 block scales', 'one per 16-element micro-block, under the gold FP32 tensor-scale apex'),
        had ? item(A.violet, 'Hadamard frame', 'twists 45° in backward: random Hadamard on Wgrad') : item(A.cobalt, 'BF16 cap', `${num(p, 'bf16LayerPct', 15)}% of layers kept in BF16`),
      ]);
    }
  }
}

/* ───────────────────────────── Optimizer ───────────────────────────── */

export function optimizerKey(kind: 'adamw' | 'adam8bit' | 'muon' | 'adafactor', p: Params, ctx: SimContext): VisualKeyItem[] {
  const master = ctx.numerics.masterWeightBytes > 0 && item(A.gold, 'FP32 master ring', 'the optimizer updates FP32 master weights');
  const orb = item(A.cobalt, 'Parameter orb', 'θ at the centre; pulses on the update');
  switch (kind) {
    case 'adamw': {
      const bf16 = str(p, 'stateDtype', 'fp32') === 'bf16';
      return cap([orb, item(A.cyan, 'm moon', `first moment (β₁), ${bf16 ? 'BF16: smaller moon' : 'FP32'}`), item(A.magenta, 'v moon', `second moment (β₂), ${bf16 ? 'BF16' : 'FP32'}`), master]);
    }
    case 'adam8bit':
      return cap([orb, item(A.cyan, 'm cube', '8-bit first moment'), item(A.magenta, 'v cube', '8-bit second moment'), item(A.amber, 'Quantisation studs', `one scale per block of ${int(num(p, 'blockSize', 2048))} values`), master]);
    case 'muon': {
      const steps = num(p, 'nsSteps', 5);
      const f = num(p, 'adamwFraction', 0.03);
      return cap([
        orb,
        item(A.cyan, 'Orthogonalising gimbal', 'cyan / magenta / gold rings square the update'),
        item(A.gold, `Newton–Schulz pucks × ${steps}`, 'navy → gold as each iteration runs'),
        f > 0 && item(A.amber, `AdamW moon · ${pct(f)}`, 'embeddings, LM head and norms stay on AdamW'),
        master,
      ]);
    }
    case 'adafactor': {
      const factored = bool(p, 'factored', true);
      return cap([
        orb,
        factored ? item(A.amber, 'Row factors', 'amber bars: per-row second-moment statistics') : item(A.violet, 'Full second moment', 'violet pillars: one value per parameter'),
        factored && item(A.teal, 'Column factors', 'teal bars; their outer product (navy pillars) rebuilds v'),
        bool(p, 'momentum', false) && item(A.cyan, 'Momentum moon', 'β₁ > 0 adds a first moment'),
        master,
      ]);
    }
  }
}

/* ───────────────────────────── Recompute ───────────────────────────── */

export function recomputeKey(mode: 'none' | 'selective' | 'full', p: Params, ctx: SimContext): VisualKeyItem[] {
  const fused = ctx.kernel.fusedAttention;
  const kept = item(S.recompute, 'Kept activations', 'painted slabs with a flag: saved for backward');
  if (mode === 'none') return [kept, item(A.amber, 'Still hourglass', 'no sand runs: nothing is recomputed')];
  if (mode === 'selective')
    return cap([
      kept,
      fused ? item(A.cyan, 'SRAM wafers', 'FlashAttention never materialises the attention core: nothing to recompute') : item(CLAY_IDLE, 'Dropped attention core', 'flattened clay, re-inflated just ahead of the gradient front'),
      item(A.amber, 'Hourglass sand', fused ? 'idle: free recompute inside the kernel' : 'runs while the core is recomputed in backward'),
    ]);
  const pctOn = num(p, 'checkpointedPct', 100, 0, 100);
  return cap([kept, item(CLAY_IDLE, `Dropped layers · ${pctOn}%`, 'flatten after forward, re-inflate ahead of the gradient front'), item(A.amber, 'Hourglass sand', 'heavier stream = more recompute FLOPs')]);
}

/* ───────────────────────────── Parallelism ───────────────────────────── */

export function parallelismKey(zero: 0 | 1 | 2 | 3, ctx: SimContext, r: SimulationResult): VisualKeyItem[] {
  const { tp, pp, dp, cp, ep, virtualStages: v, schedule } = ctx.parallel;
  const tier = (k: number) => (zero >= k ? `sharded 1/${dp} across DP` : 'replicated on every DP rank');
  const hasEp = ep > 1 && r.comm.ep.bytesPerStep > 0;
  return cap([
    item(A.ice, 'Weights slab', tier(3)),
    item(A.coral, 'Gradients slab', tier(2)),
    item(A.amber, 'Optimizer-state slab', tier(1)),
    item(A.cyan, `Mesh · TP ${tp} × PP ${pp} × DP ${dp}`, 'cyan TP / magenta PP / gold DP links between rank cubes (≤ 4 per axis)'),
    hasEp
      ? item(A.magenta, `EP ${ep} links`, 'magenta rods: expert all-to-all')
      : cp > 1
        ? item(A.teal, `CP ring · ${cp}`, 'teal beads circling: ring-attention KV exchange')
        : schedule === 'dualpipe'
          ? item(A.coral, 'DualPipe markers', 'cream / coral: forward and backward chunks run in opposite directions')
          : v > 1
            ? item(A.gold, `Virtual stages · v = ${v}`, 'gold ticks on the PP links: interleaved 1F1B')
            : zero > 0 && item(CLAY.navy, 'ZeRO brackets', `navy brackets on the ${zero} sharded tier${zero > 1 ? 's' : ''}`),
  ]);
}

/* ───────────────────────────── Hardware ───────────────────────────── */

export function hardwareKey(spec: AcceleratorSpec, gpuCount: number): VisualKeyItem[] {
  const st = familyStyle(spec, THEME);
  const v = st.variant;
  const dpn = spec.devicesPerNode;
  const nodes = Math.ceil(gpuCount / dpn);
  const partial = gpuCount % dpn !== 0 && gpuCount > 0;
  const hbm = `${spec.hbmGB} GB @ ${spec.hbmBandwidthTBs} TB/s; height ∝ capacity`;
  const unit = st.form === 'rack' ? 'rack' : st.form === 'tpu' ? 'tray' : 'node';
  const chassis = item(
    partial ? EMPTY_SOCKET : st.chassis,
    partial ? 'Empty sockets' : `${unit[0].toUpperCase()}${unit.slice(1)} chassis`,
    partial ? `${gpuCount} devices leave ${nodes * dpn - gpuCount} of ${dpn} slots dark in the last ${unit}` : `${int(nodes)} ${unit}${nodes > 1 ? 's' : ''} × ${dpn} devices`,
  );
  switch (v) {
    case 'h100':
    case 'h200':
    case 'h800':
      return cap([
        item(st.blade, `${v.toUpperCase()} die`, v === 'h800' ? 'export Hopper, sage-lime' : 'one Hopper die per package'),
        v === 'h200' ? item(st.cap, 'Capped HBM3e', `ice caps on the HBM stacks; ${hbm}`) : item(HBM_CLAY, 'HBM stacks', hbm),
        v === 'h800'
          ? item(st.trim, 'Throttled NVLink', `2 narrow switches on a thin bridge: ${spec.scaleUpBandwidthGBs} GB/s`)
          : item(st.trim, '4 NVSwitch-4 chips', `NVLink spine: ${spec.scaleUpBandwidthGBs} GB/s per GPU`),
        chassis,
      ]);
    case 'b200':
    case 'b300':
      return cap([
        item(st.blade, 'Twin reticle dies', 'two dies per package'),
        item(st.seam, 'NV-HBI seam', '10 TB/s die-to-die stitch'),
        item(st.trim, '2 NVSwitch-5 ASICs', `${spec.scaleUpBandwidthGBs} GB/s NVLink 5 per GPU`),
        v === 'b300' ? item(st.glow, 'Liquid cold plates', 'perimeter loop + manifold arch per column') : item(HBM_CLAY, 'HBM3e stacks', hbm),
        chassis,
      ]);
    case 'gb300':
      return cap([
        item(st.blade, 'Blackwell Ultra GPUs', `18 compute trays × 4 in a ${spec.scaleUpDomain}-GPU NVL rack`),
        item(st.cpu, 'Grace CPUs', 'two per compute tray, at the front'),
        item(st.trim, 'NVSwitch trays', '9 mid-rack (27 slots in all)'),
        item(COPPER, 'Copper NVLink spine', 'cable cartridges down the back'),
        chassis,
      ]);
    case 'rubin':
      return cap([
        item(st.blade, 'Rubin twin dies', `NV-HBI seam; ${spec.scaleUpDomain}-GPU rack at ${spec.scaleUpBandwidthGBs} GB/s`),
        item(st.cpu, 'Vera CPUs', 'two per compute tray'),
        item(MIDPLANE, 'Orthogonal midplane', 'cable-less, with switch blades on every slot'),
        item(A.cyan, 'Coolant supply', 'cyan cool header (left)'),
        item(A.coral, 'Coolant return', 'coral warm header (right)'),
      ]);
    case 'mi300x':
    case 'mi325x':
    case 'mi355x': {
      const cdna4 = v === 'mi355x';
      return cap([
        item(st.blade, '8 XCD chiplets', cdna4 ? 'four per IOD on 2 large I/O dies (CDNA 4)' : 'two per IOD on 4 I/O dies (CDNA 3)'),
        item(mix(st.blade, CLAY.navy, 0.55), 'I/O dies', 'darker tiles under the compute chiplets'),
        item(st.trim, 'Infinity Fabric mesh', `switchless: every OAM links to every other (${(dpn * (dpn - 1)) / 2} links)`),
        v === 'mi325x' ? item(st.cap, 'Capped HBM3E + fins', `cream caps; ${hbm}`) : cdna4 ? item(st.glow, 'Liquid loop', `cold plates; ${hbm}`) : item(HBM_CLAY, 'HBM3 stacks', hbm),
        chassis,
      ]);
    }
    case 'v5p':
    case 'v6e':
    case 'v7': {
      const dims = spec.iciTorusDims ?? 3;
      return cap([
        item(st.blade, v === 'v7' ? 'Ironwood dual chiplet' : `TPU ${v} chip`, v === 'v6e' ? '4×2 planar tray, air-cooled fin ridges' : v === 'v7' ? 'two compute chiplets, 8 HBM3e stacks' : 'one large die per package'),
        item(st.trim, v === 'v6e' ? 'ICI bridges (2D)' : `ICI torus rings (${dims}D)`, `${spec.scaleUpBandwidthGBs / 2 / dims} GB/s per axis; pod of ${int(spec.scaleUpDomain)} chips`),
        v === 'v6e' ? item('#b9bcc4', 'Heatsink fins', 'air cooled: no OCS, no liquid') : item(A.ice, 'OCS mirror prisms', 'optical circuit switches reshape the torus'),
        v !== 'v6e' && item(st.glow, 'Cooling loop', v === 'v7' ? 'cold-plate manifolds bridge each row' : 'liquid perimeter loop'),
        chassis,
      ]);
    }
  }
}

/* ───────────────────────────── Fabric ───────────────────────────── */

function fabricTone(spec: FabricSpec): string {
  switch (spec.id) {
    case 'ib-ndr':
      return A.cobalt;
    case 'ib-xdr':
      return mix(A.ice, A.cyan, 0.35);
    case 'roce-400':
      return A.amber;
    case 'roce-800':
      return mix(A.amber, A.emerald, 0.38);
    default:
      if (spec.kind === 'ici') return A.teal;
      if (spec.kind === 'ethernet') return spec.perDeviceBandwidthGBs >= 90 ? mix(A.amber, A.emerald, 0.38) : A.amber;
      return spec.perDeviceBandwidthGBs >= 90 ? A.ice : A.cobalt;
  }
}

export function fabricKey(spec: FabricSpec, p: Params, ctx: SimContext): VisualKeyItem[] {
  const color = fabricTone(spec);
  const acc = ctx.cluster.accelerator;
  const gpus = ctx.cluster.gpuCount;
  if (spec.kind === 'ici') {
    const dims = acc.iciTorusDims ?? 3;
    const axis = acc.iciTorusDims ? acc.scaleUpBandwidthGBs / 2 / acc.iciTorusDims : 200;
    const multiPod = gpus > acc.scaleUpDomain;
    return cap([
      item(color, `ICI ${dims}D torus links`, `grid links + wrap-around arcs at ${int(axis)} GB/s per axis`),
      dims === 3 && item(color, 'Z-axis loops', 'an upright loop over each tray: the third torus axis'),
      multiPod ? item(A.cobalt, 'DCN gateways', `${int(gpus)} chips span ${Math.ceil(gpus / acc.scaleUpDomain)} pods: slower bridges join them`) : item(A.cobalt, 'One pod', `${int(gpus)} of ${int(acc.scaleUpDomain)} chips: no DCN bridges`),
    ]);
  }
  const nics = Math.round(num(p, 'nicsPerGpu', 1, 1, 8));
  const over = num(p, 'oversubscription', 1, 1, 4);
  const L = clusterLayout(gpus, acc.devicesPerNode, 32, 7, acc.scaleUpDomain);
  const spines = spineCount(L.visibleNodes, over);
  const rails = railCount(nics);
  const eff = (spec.perDeviceBandwidthGBs * nics) / over;
  const behaviour =
    spec.id === 'roce-400'
      ? item(color, 'PFC stutter', 'the band stalls and restarts: lossless Ethernet pausing')
      : spec.id === 'roce-800'
        ? item(color, 'Packet spray', 'every leaf uplinks to every spine (adaptive routing)')
        : spec.id === 'ib-xdr'
          ? item(CLAY.navy, 'Dual-core rails', 'two cores per rail, twin navy port strips per spine')
          : item(CLAY.navy, 'Spine ports', 'navy strips where the cables plug in');
  return cap([
    item(color, `${spines} spine switch${spines > 1 ? 'es' : ''}`, over > 1 ? `tapered ${over}:1 oversubscription` : 'non-blocking fat tree'),
    item(color, `${rails} rail${rails > 1 ? 's' : ''} per uplink`, `${nics} NIC${nics > 1 ? 's' : ''}/GPU → ${int(eff)} GB/s per device; band speed ∝ bandwidth`),
    item(color, 'Leaf pads', 'one per node, on top of each tray or rack'),
    behaviour,
  ]);
}
