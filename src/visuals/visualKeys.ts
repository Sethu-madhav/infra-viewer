import { Color } from 'three';
import type { AcceleratorSpec, FabricSpec, Params, SimContext, SimulationResult, VisualBuildContext, VisualKeyItem } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { fmtCount } from '@/engine/format';
import { CLAY, THEME } from './theme';
import { CLAY_IDLE } from './lib/clay';
import { COPPER, EMPTY_SOCKET, familyStyle, HBM_CLAY, NIC_CAGE } from './lib/hardware';
import { rackTrays } from './lib/nodeRecipes';
import { bool, num, str } from './lib/params';
import { sheetCount } from './builders/embedding';
import { slabCount } from './builders/ffn';
import { yarnGamma, yarnTurns } from './builders/posenc';
import { flashInputs } from './builders/kernel';
import { activationWeights, pipeBubble } from './builders/glyphs';
import { drawnRails, ICI_CUBE, iciWrapAround, railCount, spineCount } from './builders/fabric';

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
  const rails = kind === 'mqa' ? 'two heads on the one shared K/V rail' : kind === 'mha' ? 'one head per K/V rail' : 'two heads on each of two shared K/V rails';
  return cap([
    item(CLAY.cream, 'Query heads', kind === 'mqa' ? `cream balls on the canopy rim: n_h = ${h}${drawn}` : `cream balls: n_h = ${h}${drawn}${kind === 'gqa' ? `, ${g} per KV drum` : ', one per drum'}`),
    item(A.cyan, 'V puck (lower half)', kind === 'mqa' ? 'one shared K/V core that every query head reads' : `${int(kv)} KV ${kv === 1 ? 'drum' : 'drums'} = n_kv${drums < kv ? ` (${drums} drawn)` : ''}`),
    item(
      K_TONE,
      'K puck (upper half)',
      kind === 'mqa'
        ? `height ∝ √d_h (d_h = ${hd}); one shared core = the smallest KV cache`
        : `each drum holds one KV head, so total drum volume ∝ n_kv like the KV cache (height ∝ √d_h, d_h = ${hd})`,
    ),
    item(PHASE.forward, 'Causal token track', `the raised query token and every earlier token light in the phase colour, later tokens stay slate (masked). Close-up: ${rails}, strand girth ∝ √weight`),
    bias
      ? item(A.gold, 'QKV bias trim', 'gold puck under each drum: the bias added to Q, K and V')
      : kind === 'mqa'
        ? item(CLAY.boneLight, 'Bone canopy', 'ripples expand from the core out to the heads in forward and run back in during backward')
        : item(PHASE.forward, 'Phase collar', 'each drum lifts and its collar tints as the K/V broadcast sweeps by'),
  ]);
}


export function mlaKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const rank = num(p, 'kvLoraRank', 512);
  const qRank = num(p, 'qLoraRank', 1536);
  const rope = num(p, 'ropeHeadDim', 64);
  const mhaKv = 2 * ctx.model.nHeads * ctx.model.headDim;
  return cap([
    item(A.cyan, 'W_DKV down-projection', `wide cyan slabs narrowing d_model ${int(ctx.model.dModel)} → d_c to the latent waist; the rim track lights the query's causal past`),
    item(A.ultraviolet, `Latent c_KV · d_c = ${int(rank)}`, `on the gold cache tray${rope > 0 ? ' with k_R' : ''}: ${int(rank + rope)} cached per token vs MHA ${int(mhaKv)}`),
    item(A.magenta, 'W_UK / W_UV up-projections', `magenta K (nope ${num(p, 'nopeHeadDim', 128)}) and violet V (${num(p, 'vHeadDim', 128)}) re-expand from c_KV every pass, never cached`),
    rope > 0 && item(A.rose, `Decoupled RoPE key · d_R = ${rope}`, 'rose k_R block cached beside the latent; the rose rod with its gold rider climbs the outside, bypassing the latent'),
    qRank > 0 && item(mix(A.teal, A.cyan, 0.3), `Query LoRA · d_c′ = ${int(qRank)}`, 'teal c_Q waist under the pale W_UQ platter'),
  ]);
}


export function swaKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const L = ctx.training.seqLen;
  const W = num(p, 'window', 4096, 1);
  const kv = Math.max(1, Math.min(num(p, 'numKvHeads', 8, 1, 1024), ctx.model.nHeads));
  const f = num(p, 'localLayerFraction', 1, 0, 1);
  const full = W >= L;
  const interleaved = f < 1 && !full;
  return cap([
    item(A.gold, `Window cradle · W = ${int(W)}`, full ? `covers the query's whole causal past: W ≥ L = ${int(L)}, i.e. full causal attention` : `the last W tokens up to the query, ${pct(W / L)} of the L = ${int(L)} token track; slides with the query`),
    interleaved && item(A.gold, `Global layers · ${pct(1 - f)}`, 'tall gold pips (teal = local); on a global layer the cradle opens and the whole causal past lights'),
    item(PHASE.forward, 'Query and its window', 'the raised query token and the tokens in its window light in the phase colour'),
    !full && item(mix(CLAY.cream, CLAY.slate, 0.5), 'Masked tokens', 'grey, at rest: outside the window or after the query, so not attended (in training nothing is evicted)'),
    !interleaved && item(K_TONE, `KV drums · n_kv = ${kv}`, 'two-tone K/V drums in the middle carry their query heads'),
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
    item(S.posenc, 'Frequency rings', `one pink ring per band, fastest (smallest) on the left; θ = ${int(theta)}`),
    item(CLAY.navy, 'Navy hands + cream ball', 'hop θ_i per token; the ball marks the current position'),
    active < RINGS && item(CLAY_IDLE, 'Pass-through rings', `rotaryPct ${pct(frac)}: ${hd - Math.round(hd * frac)} of ${hd} head dims are not rotated`),
    item(A.cyan, 'q / k hands + gauge (micro)', 'fixed wedge θ_i·Δ; the gauge bar reads cos(θ_i·Δ) and never moves'),
    item(A.teal, 'V lane (micro)', 'teal v cubes slide past unrotated: RoPE turns only q and k'),
  ]);
}


export function yarnKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const theta = num(p, 'theta', 10000);
  const s = Math.max(1, num(p, 'scaleFactor', 4));
  const orig = num(p, 'originalContext', 4096);
  const hd = ctx.model.headDim || 128;
  const gamma = s > 1 ? yarnGamma(RINGS, theta, orig, hd) : new Array<number>(RINGS).fill(1);
  const kept = gamma.filter((g) => g >= 0.999).length;
  const slow = yarnTurns(RINGS, theta, orig, hd).filter((r) => r < 1).length;
  const temp = 0.1 * Math.log(s) + 1;
  return cap([
    item(A.rose, `Untouched rings (${kept} of ${RINGS})`, 'high-frequency bands, γ = 1 (β_fast = 32 turns per original context)'),
    item(A.violet, `Interpolated rings (${RINGS - kept} of ${RINGS})`, `NTK-by-parts ramp: low frequencies slowed by 1/s = 1/${s}`),
    item(A.teal, 'Seen range (teal band)', `angle each pair swept over the original ${int(orig)} tokens; slow hands hit the dark stop at its end`),
    s > 1 && slow > 0 && item(A.coral, 'Past the seen range (coral band)', `where unscaled slow hands would run at ${s}× context; violet ghost hands show it`),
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
    item(CLAY.boneLight, 'Cube height = score kept', `1 − m_h·(i − j): falls as the bias penalty grows; m_h = 2^(−${base}h/${H}), fixed, no parameters`),
    item(CLAY.cream, 'Cream ball', 'hops down its head’s staircase as tokens stream in'),
    item(mix(A.amber, A.coral, 0.5), 'Sinking scores (micro)', 'scores rise, then sink by m_h·(i − j) before softmax; nothing learns in backward'),
  ]);
}

export function nopeKey(): VisualKeyItem[] {
  return [
    item(A.ice, 'Causal mask tiles', 'flat, equal lower triangle: ALiBi with slope 0, nothing added to the scores'),
    item(CLAY.cream, 'Identical tokens', 'unmarked cream row: no positional signal is injected, no parameters'),
    item(mix(CLAY.cream, A.ice, 0.15), 'Current query strip', 'lights every earlier key equally, no decay: the mask alone orders tokens'),
    item(A.ice, 'Causal grate (micro)', 'tokens ride the trough untouched; the grate below is the only cue to order'),
  ];
}


export function learnedAbsoluteKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const L = ctx.training.seqLen;
  const max = num(p, 'maxPositions', 2048);
  const over = L > max;
  return cap([
    item(A.rose, 'Position stacks', `each a row of the learned table: segment height ∝ |value|, rose +, cyan −; L_max = ${int(max)}`),
    over
      ? item(A.coral, 'L_max stop (overflow)', `seqLen ${int(L)} > L_max ${int(max)}: ghost positions stand past the wall, the ball slams into it`)
      : item(CLAY.navy, 'L_max stop', `navy end-stop; seqLen ${int(L)} fits inside the table`),
    item(CLAY.cream, 'Token ball', 'hops one position per token; on forward it takes its stack’s colour: the row is added to it'),
    item(PHASE.backward, 'Gradient', 'backward tints every stack the sequence used'),
    L > 0 && L < max && item(CLAY_IDLE, 'Idle stacks past seqLen', `positions ${int(L)}–${int(max)} never see a token, so never get a gradient`),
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
    item(A.ice, 'Flat tiles', 'the L×L scores are never stored: visited tiles sink back flat (faint cyan tint)'),
    item(A.cyan, `Resident tile · B = ${tileSize}`, 'walks rows in forward; in backward walks K/V columns, recomputing S and writing dK, dV per column'),
    item(occ <= 1 ? A.teal : A.coral, `SRAM gauge · ${pct(occ)} of 228 KB/SM`, 'Q/K/V/O tiles on the navy SRAM chip; coral = spills'),
    fallback ? { ...genItem, detail: `${genItem.detail} (dimmed: ${ctx.cluster.accelerator.name} falls back to an FA2-class kernel)` } : genItem,
    fp8 ? item(A.gold, 'FP8 collar', 'gold trim on the SRAM chip: QKᵀ / PV in FP8, half-height packets') : item(A.gold, 'm, ℓ, O gauges (micro)', 'gold max, teal sum, cyan output; on a new max ℓ and O flash coral and rescale'),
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
    item(A.coral, 'S → HBM → P → HBM (micro)', 'forward: amber S and coral P round-trip per row; backward: saved P read up, dS written down'),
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
    item(A.violet, '⊙ cap → W_down slab', 'violet cap: gate ⊙ up, pinches as each wave arrives; the narrow coral slab on top projects back to d_model'),
    item(CLAY.cream, `${act} plaque + token`, variant === 'swiglu' ? 'on the gate tower: true SiLU, x ∈ [−6, 3], long shallow dip (min −0.28 at x ≈ −1.28)' : 'on the gate tower: true GELU, x ∈ [−6, 3], back to zero quickly (min −0.17 at x ≈ −0.75)'),
    item(CLAY_IDLE, 'Shut gates (micro)', `g < 0: up ⊙ ${act}(g) ≈ 0 (min ${variant === 'swiglu' ? '−0.28' : '−0.17'}); ball shrinks, product bar idles`),
  ]);
}


export function reluMlpKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const f = num(p, 'ffnDim', 16384);
  const gelu = str(p, 'activation', 'relu') === 'gelu';
  return cap([
    item(S.ffn, 'Hidden-width stack', `${slabCount(f, ctx.model.dModel)} slabs ∝ d_ff = ${int(f)}, no gate`),
    gelu ? item(A.teal, 'GELU plaque + token', 'on the stack’s face: the true GELU with a cream token riding it') : item(CLAY.navy, 'ReLU plaque + token', 'on the stack’s face: max(0, x) with a cream token riding it'),
    item(S.ffn, 'W_down slab', `narrow top slab: back to d_model = ${int(ctx.model.dModel)}`),
    bool(p, 'bias', true) && item(A.gold, 'Bias collar', 'gold band under the stack'),
    gelu
      ? item(CLAY_IDLE, 'Negative channels (micro)', 'GELU passes Φ(u) of each value and a small gradient back')
      : item(CLAY_IDLE, 'Dead channels (micro)', 'u ≤ 0: output exactly 0 (bone stub), no gradient: Up bar idles in backward'),
  ]);
}


export function moeKey(p: Params, ctx: SimContext): VisualKeyItem[] {
  const E = num(p, 'numExperts', 64);
  const K = num(p, 'topK', 6);
  const shared = num(p, 'numShared', 1);
  const dense = num(p, 'denseLayers', 1);
  const C = num(p, 'capacityFactor', 1.25);
  const nodeLimit = num(p, 'nodeLimit', 0);
  const ep = ctx.parallel.ep;
  const beans = Math.min(E, 64);
  const limit = nodeLimit > 0 ? `; picks stay in ≤ ${nodeLimit} island${nodeLimit > 1 ? 's' : ''}` : '';
  return cap([
    item(CLAY.navy, `Router · E = ${int(E)}, top-${K}`, `${beans < E ? `each bean = ${(E / beans).toFixed(0)} experts` : 'one bean per routed expert'}; skewed: a few hot experts`),
    item(A.gold, `Picked experts (top-${K})`, "lift and turn gold; backward lights only this step's picks, the rest get no gradient"),
    item(A.teal, `Load meters · capacity ${+C.toFixed(2)}`, 'high quality: recent picks ÷ fair share K/E; navy tick = capacity, coral = over'),
    shared > 0 && item(S.ffn, `Shared experts × ${shared}`, `front ledge, pulse on every token, forward and backward${dense > 0 ? `; small stack = ${dense} dense layer${dense > 1 ? 's' : ''}` : ''}`),
    item(
      ep > 1 ? A.cobalt : CLAY.cream,
      'Dispatch beads',
      ep > 1 ? `EP = ${ep} islands: cream stay on the token's rank (navy chip), cobalt cross ranks (all-to-all)${limit}` : `arc router → experts → combine (reversed on backward)${limit}`,
    ),
  ]);
}

/* ───────────────────────────── Embedding ───────────────────────────── */


export function embeddingKey(p: Params): VisualKeyItem[] {
  const V = num(p, 'vocabSize', 128256);
  const tied = bool(p, 'tied', false);
  return cap([
    item(S.embedding, `Vocab sheets · V = ${fmtCount(V)}`, `the V × d_model table as a fan of ruled pages (${sheetCount(V)} sheets ∝ log V), one row per token id`),
    item(CLAY.cream, 'Token lookups · row strips', 'each token pulls its row out as a cream strip; the ball rides it, then rises into the model'),
    tied
      ? item(S.embedding, 'Tied LM head + rod', 'same periwinkle fan on top, linked by a rod with beads: one shared matrix')
      : item(A.gold, 'Untied LM head', 'gold fan on top: a separate W_out matrix'),
    item(A.violet, 'Softmax logits', 'bars renormalise to a fixed total at the loss; the target is in the loss colour'),
    item(PHASE.backward, 'Gradient tint', tied ? 'dense from the head over the whole shared table; looked-up rows strongest' : 'dense on every head sheet, sparse: only the looked-up rows and their sheets'),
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
      item(A.rose, `tanh(α·x) donut collars · α = ${alpha}`, `S-curved tanh lip, wide in, narrow out; no ball (no stats); ${placementDetail(p)}`),
      item(CLAY.ink, '±1 plates (micro)', 'true bounds: each bar bent on its own, swells then flattens at ±1'),
      item(A.rose, 'tanh plot + beads (micro)', alpha >= 1.5 ? `steep α = ${alpha}: most channels clamp to ±1` : `one bead per channel on tanh(α·x), slope α = ${alpha}`),
      item(A.gold, 'γ caps · β shims (micro)', 'gold x̂ → γ·x̂, teal on to + β; γ, β and α glow in backward'),
      qk && item(A.rose, 'QK-Norm rings', 'small rings over the attention diorama'),
    ]);
  }
  const rms = kind === 'rms';
  return cap([
    rms ? item(A.cobalt, 'RMSNorm funnel collars', `wide in, narrow out: rescale; ${placementDetail(p)}`) : item(A.teal, 'LayerNorm funnel collars', `teal taper on an ice centring plate; ${placementDetail(p)}`),
    item(CLAY.cream, rms ? 'One ball: RMS(x)' : 'Two balls: μ then σ²', rms ? 'the single reduction riding each funnel rim' : 'μ on the plate\'s inner lip (re-centre), σ² on the rim (rescale)'),
    item(CLAY.ink, rms ? 'RMS = 1 gauge (micro)' : 'σ = 1 gauge (micro)', rms ? 'squeeze about 0 to unit RMS; a level, not a clamp: outliers cross it' : 'slide by −μ to 0, then squeeze to unit σ; outliers cross 1'),
    item(A.gold, rms ? 'γ caps (micro)' : 'γ caps · β shims (micro)', rms ? 'gold x̂ → γ·x̂ = y; glow with ∂L/∂γ in backward' : 'gold x̂ → γ·x̂, teal on to + β; both glow in backward'),
    qk
      ? item(rms ? A.cobalt : A.teal, 'QK-Norm rings', 'q̂, k̂ normalised per head over the attention diorama')
      : item(A.ice, 'Mean tick (micro)', rms ? 'the mean shrinks but stays above 0: RMSNorm keeps the offset' : 'the μ bar rides down to 0: LayerNorm removes the offset'),
  ]);
}

/* ───────────────────────────── Precision ───────────────────────────── */

export function precisionKey(fmt: 'fp32' | 'bf16' | 'fp8' | 'nvfp4', p: Params, ctx: SimContext): VisualKeyItem[] {
  const tf32 = fmt === 'fp32' && ctx.numerics.computeDtype === 'tf32';
  const bits = { fp32: [8, 23], bf16: [8, 7], fp8: [4, 3], nvfp4: [2, 1] }[fmt];
  const recipe = str(p, 'recipe', 'tensorwise');
  const word = { fp32: '4 rows of 8', bf16: '2 rows of 8', fp8: 'one row of 8', nvfp4: 'half a row' }[fmt];
  const fields = [
    item(A.magenta, 'Sign bit', `first tile of the word wall (${word} tiles, read left to right)`),
    item(
      A.gold,
      `Exponent · ${bits[0]} bits`,
      fmt === 'fp8'
        ? recipe === 'tensorwise'
          ? 'hybrid recipe: E4M3 forward, E5M2 gradients in backward (one mantissa tile turns gold)'
          : 'E4M3 forward and backward: this recipe needs no E5M2'
        : fmt === 'bf16'
          ? 'the same 8 gold tiles as FP32: same dynamic range'
          : `${fmt.toUpperCase()} dynamic range`,
    ),
    item(
      A.cyan,
      `Mantissa · ${tf32 ? '10 of 23 bits' : bits[1] === 1 ? '1 bit' : `${bits[1]} bits`}`,
      tf32 ? 'TF32 matmuls keep 10; the pulse runs faster (tensor cores, ~8× FP32 peak on A100)' : fmt === 'bf16' ? '16 fewer than FP32: BF16 cuts precision, not range' : 'precision bits',
    ),
  ];
  const master = item(A.gold, 'FP32 master ring', `${ctx.numerics.masterWeightBytes} B/param master weights for the optimizer`);
  switch (fmt) {
    case 'fp32':
      return cap([...fields, tf32 && item(CLAY_IDLE, 'Truncated cells', '13 recessed tiles: 19 of 32 bits active in TF32 matmuls'), item(A.cyan, 'Quantiser rail', 'solid comb: every value here is representable, the bead never snaps')]);
    case 'bf16':
      return cap([
        fields[1],
        fields[2],
        master,
        item(S.precision, 'ULP rail', 'gold FP32 master gains 0.3 ULP a step; the BF16 cube ticks every 2–3 steps, the grey cube without a master never moves'),
        bool(p, 'fp32Grads', false) ? item(A.coral, 'FP32 gradient ring', 'swells in backward / sync: grads accumulate and reduce in FP32') : fields[0],
      ]);
    case 'fp8': {
      const scale =
        recipe === 'blockwise'
          ? item(A.amber, 'Block scale studs ×8', 'one amax per 1×128 / 128×128 tile (DeepSeek-V3)')
          : recipe === 'mxfp8'
            ? item(A.cyan, 'MX scale brackets ×4', 'hardware E8M0 micro-scales clamped on the word')
            : item(A.amber, 'Tensor scale orb', 'one delayed amax-history scale per tensor');
      const rail =
        recipe === 'tensorwise'
          ? item(S.precision, 'Quantiser rail', 'bead snaps to E4M3 / E5M2 codes; the stop turns coral when a spike clips at the delayed scale')
          : recipe === 'mxfp8'
            ? item(S.precision, 'Quantiser rail', 'bead snaps to the nearest E4M3 code; the stop rounds up to a power of two (E8M0)')
            : item(S.precision, 'Quantiser rail', 'bead snaps to the nearest E4M3 code; the stop re-fits each block amax, never clips');
      const fp8Act = bool(p, 'fp8Activations', false);
      return cap([fields[1], fields[2], scale, rail, item(fp8Act ? A.cyan : A.cobalt, fp8Act ? 'FP8 activation wafer' : 'BF16 activation slab', fp8Act ? 'thin: saved activations cached in FP8' : 'thicker: saved activations stay BF16')]);
    }
    case 'nvfp4': {
      const had = bool(p, 'hadamard', true);
      return cap([
        fields[1],
        fields[2],
        item(A.amber, 'E4M3 block-scale tile', 'beside the word: one scale per 16-element micro-block; gold apex = FP32 tensor scale'),
        item(S.precision, 'Quantiser rail', '8 E2M1 codes: coral bar = rounding error, amber stop = block amax'),
        had ? item(A.violet, 'Hadamard frame', 'twists 45° in backward: random Hadamard on Wgrad') : item(A.gold, 'Tensor-scale apex', 'one FP32 scale per tensor over the block scales'),
      ]);
    }
  }
}

/* ───────────────────────────── Optimizer ───────────────────────────── */


export function optimizerKey(kind: 'adamw' | 'adam8bit' | 'muon' | 'adafactor', p: Params, ctx: SimContext): VisualKeyItem[] {
  const master = ctx.numerics.masterWeightBytes > 0 && item(A.gold, 'FP32 master ring', 'the optimizer updates FP32 master weights');
  /** The ball's update rule differs per optimizer; the dish and trail are shared. */
  const ball = (rule: string) => item(A.cobalt, 'Parameter ball on the loss dish', `${rule}; trail = last steps, re-seeds on the rim`);
  switch (kind) {
    case 'adamw': {
      const bf16 = str(p, 'stateDtype', 'fp32') === 'bf16';
      return cap([
        ball('steps along m by lr·m̂ / (√v̂ + ε); squeezes = decoupled weight decay'),
        item(A.coral, 'Gradient arrow', '−g grows in backward, absorbed into m early in sync'),
        item(A.cyan, 'm pointer', `first moment, β₁ 0.9: swings 10% toward each gradient${bf16 ? ' (BF16, thinner)' : ''}`),
        item(A.magenta, 'v halo', `second moment, β₂ 0.95: radius ∝ √v̂; bigger halo, shorter step${bf16 ? ' (BF16)' : ''}`),
        master,
      ]);
    }
    case 'adam8bit':
      return cap([
        ball('same Adam step, m̂ / (√v̂ + ε), from 8-bit state'),
        item(A.cyan, 'm pointer · 8-bit', 'a quarter of AdamW\'s state: snaps to one of 16 notches on requantise'),
        item(A.magenta, 'v halo · 8-bit', 'steps between a few code radii, same snap'),
        item(A.amber, 'Absmax studs', `one scale per block of ${int(num(p, 'blockSize', 2048))} values round the rim; flash on requantise`),
        master,
      ]);
    case 'muon': {
      const steps = num(p, 'nsSteps', 5);
      const f = num(p, 'adamwFraction', 0.03);
      return cap([
        ball('fixed-length step along the orthogonalised momentum U Vᵀ'),
        item(A.cyan, 'Momentum rings', 'matrix columns: unequal and skewed → three equal, orthogonal circles'),
        item(A.gold, `Newton–Schulz pucks × ${steps}`, 'navy → gold; each step rounds the rings further'),
        f > 0 && item(A.amber, `AdamW moon · ${pct(f)}`, 'embeddings, LM head and norms stay on AdamW'),
        master,
      ]);
    }
    case 'adafactor': {
      const factored = bool(p, 'factored', true);
      const mom = bool(p, 'momentum', false);
      return cap([
        ball(mom ? 'steps along m by m̂ / √v̂, clipped' : 'steps by g / √v̂ with update clipping (no momentum: it zig-zags)'),
        factored ? item(A.amber, 'Row factors (stored)', 'solid bars ease to the new EMA in sync, β̂₂ = 1 − t^−0.8') : item(A.violet, 'Full second moment', 'solid violet pillars: one stored value per parameter, β̂₂ = 1 − t^−0.8'),
        factored && item(A.teal, 'Column factors (stored)', 'glass pillars = row × column ÷ mean row: rank-1 v, rebuilt, not stored'),
        mom && item(A.cyan, 'm pointer', 'β₁ > 0 adds a first moment'),
        master,
      ]);
    }
  }
}

/* ───────────────────────────── Recompute ───────────────────────────── */


export function recomputeKey(mode: 'none' | 'selective' | 'full', p: Params, ctx: SimContext): VisualKeyItem[] {
  const fused = ctx.kernel.fusedAttention;
  const pctOn = num(p, 'checkpointedPct', 100, 0, 100);
  const peak = activationWeights(mode, mode === 'full' ? pctOn : 0, fused, ctx.model.nHeads, ctx.training.seqLen, ctx.model.dModel, ctx.model.nLayers);
  const layers = item(S.recompute, 'Layer slabs', mode === 'none' ? 'one slab per layer, all stored whole (flag)' : 'one slab per layer; a flag marks a layer stored whole');
  const gauge = item(S.recompute, `Memory gauge · peak ${pct(peak)}`, 'fat column: activation memory vs no recompute (100%); fills in forward, drains in backward');
  if (mode === 'none') return cap([layers, gauge, item(A.amber, 'Still hourglass', 'no sand runs: nothing is recomputed')]);
  if (mode === 'selective')
    return cap([
      layers,
      gauge,
      fused
        ? item(A.amber, 'Notch · norm + activation outputs', 'dropped, refilled amber ahead of the gradient; FlashAttention never stores the core in any mode')
        : item(A.amber, 'Notch · attention core', 'the 5as/h scores plus norm / activation outputs, refilled amber ahead of the gradient'),
      item(A.amber, 'Hourglass sand', fused ? "a trickle: cheap elementwise reruns (Flash's backward recomputes S on-chip in every mode)" : 'runs while the core is recomputed in backward'),
    ]);
  return cap([
    layers,
    gauge,
    item(S.recompute, `Checkpointed layers · ${pctOn}%`, 'flatten to an input sliver, re-inflate amber ahead of the gradient front'),
    item(A.amber, 'Hourglass sand', pctOn >= 100 ? 'about one extra forward pass per step' : 'heavier stream = more recompute FLOPs (100% ≈ one extra forward)'),
  ]);
}

/* ───────────────────────────── Parallelism ───────────────────────────── */


export function parallelismKey(zero: 0 | 1 | 2 | 3, ctx: SimContext, r: SimulationResult): VisualKeyItem[] {
  const { tp, pp, dp, cp, ep, virtualStages: v, schedule } = ctx.parallel;
  const slice = dp > 1 ? `keeps only its 1/${dp} slice${dp > 40 ? ' (drawn at a minimum width)' : ''}` : 'keeps its slice (1/1 at dp = 1)';
  const tier = (k: number, bytes: string) => `${bytes}; ${zero >= k ? slice : 'replicated on every DP rank'}`;
  const hasEp = ep > 1 && r.comm.ep.bytesPerStep > 0;
  const sched = pp <= 1 ? '1f1b' : schedule === 'dualpipe' ? 'dualpipe' : v > 1 ? 'interleaved' : '1f1b';
  const bubble = pipeBubble(pp, Math.max(1, Math.round(ctx.derived.microBatchesPerStep)), sched, Math.max(1, Math.round(v)));
  return cap([
    item(A.ice, 'Weights tier', tier(3, '2 B/param (BF16)') + (zero >= 3 ? ', regathered per layer in the passes' : '')),
    item(A.coral, 'Gradients tier', zero >= 2 ? `2 B/param; uneven per rank, then reduce-scattered to 1/${dp} in backward` : `2 B/param; uneven per rank until the sync all-reduce${zero ? '' : ', replicated'}`),
    item(A.amber, 'Optimizer-state tier', tier(1, '12 B/param (FP32 master + m + v), the tall tier')),
    item(A.gold, `DP row · ${dp} ranks`, `TP ${tp} = cyan pips, PP ${pp} = magenta pips${pp > 1 ? ` (bubble ${pct(bubble)}: idle stages dim, beads = micro-batches)` : ''}`),
    hasEp
      ? item(A.magenta, `EP ${ep} links`, 'magenta rods: expert all-to-all')
      : cp > 1
        ? item(A.teal, `CP ring · ${cp}`, 'teal beads circling: ring-attention KV exchange')
        : schedule === 'dualpipe' && pp > 1
          ? item(A.coral, 'DualPipe markers', 'cream / coral: forward and backward chunks run in opposite directions')
          : v > 1 && pp > 1
            ? item(A.gold, `Virtual stages · v = ${v}`, 'gold ticks on the PP column: interleaved 1F1B')
            : zero > 0 && item(CLAY.navy, 'ZeRO brackets', `navy bracket at each slice edge on the ${zero} sharded tier${zero > 1 ? 's' : ''}`),
  ]);
}

/* ───────────────────────────── Hardware ───────────────────────────── */

export function hardwareKey(spec: AcceleratorSpec, gpuCount: number): VisualKeyItem[] {
  const st = familyStyle(spec, THEME);
  const v = st.variant;
  const dpn = spec.devicesPerNode;
  const nodes = Math.ceil(gpuCount / dpn);
  const partial = gpuCount % dpn !== 0 && gpuCount > 0;
  const hbm = `${spec.hbmGB} GB @ ${spec.hbmBandwidthTBs} TB/s; amber fill = HBM used, coral = OOM`;
  const unit = st.form === 'rack' ? 'rack' : st.form === 'tpu' ? 'tray' : 'node';
  const chassis = item(
    partial ? EMPTY_SOCKET : st.chassis,
    partial ? 'Empty sockets' : `${unit[0].toUpperCase()}${unit.slice(1)} chassis`,
    partial ? `${gpuCount} devices leave ${nodes * dpn - gpuCount} of ${dpn} slots dark in the last ${unit}` : `${int(nodes)} ${unit}${nodes > 1 ? 's' : ''} × ${dpn} devices`,
  );
  const towers = item(st.fin, 'Fin-stack heatsinks', `air cooled, ${spec.tdpWatts} W: tower height ∝ TDP; lifts for the busy (HFU) share`);
  const plates = item(st.plate, 'Liquid cold plates', 'low-profile plates on manifold rails; band flow ∝ power');
  const cooling = st.coolingClass === 'air' ? towers : plates;
  switch (v) {
    case 'h100':
    case 'h200':
    case 'h800':
      return cap([
        item(st.blade, `${v.toUpperCase()} die`, v === 'h800' ? 'export Hopper (H100 board), sage-lime' : 'one Hopper die per package'),
        cooling,
        item(HBM_CLAY, v === 'h200' ? 'Taller HBM3e stacks' : 'HBM3 stacks', hbm),
        v === 'h800'
          ? item(st.trim, 'Throttled NVLink', `same 4 NVSwitch chips, fewer thinner traces: ${spec.scaleUpBandwidthGBs} GB/s`)
          : item(st.trim, '4 NVSwitch-4 chips', `NVLink spine: ${spec.scaleUpBandwidthGBs} GB/s per GPU; pulses with scale-up traffic`),
        chassis,
      ]);
    case 'b200':
    case 'b300':
      return cap([
        item(st.blade, 'Twin reticle dies', 'two dies per package, stitched by the 10 TB/s NV-HBI seam'),
        cooling,
        item(st.trim, '2 NVSwitch-5 ASICs', `${spec.scaleUpBandwidthGBs} GB/s NVLink 5 per GPU`),
        v === 'b300' ? item(NIC_CAGE, 'On-board SuperNICs', '8 ConnectX-8 cages on the baseboard edges, one per GPU') : item(HBM_CLAY, 'HBM3e stacks', hbm),
        chassis,
      ]);
    case 'gb300': {
      const rt = rackTrays(dpn);
      return cap([
        item(st.blade, 'Blackwell Ultra twin dies', `NV-HBI seam; ${rt.trays} compute ${rt.trays === 1 ? 'tray' : 'trays'} × 4 in a ${spec.scaleUpDomain}-GPU NVL rack`),
        item(st.cpu, 'Grace CPUs', 'two per compute tray, at the front'),
        item(st.trim, 'NVSwitch trays', `${rt.switches} ${rt.switches === 1 ? 'tray' : 'trays'}: ${rt.upper} compute ${rt.upper === 1 ? 'tray' : 'trays'} above, ${rt.lower} below`),
        item(COPPER, 'Copper NVLink spine', 'cable cartridges down the back'),
        chassis,
      ]);
    }
    case 'rubin': {
      const rt = rackTrays(dpn);
      return cap([
        item(st.blade, 'Rubin twin dies', `NV-HBI seam; ${spec.scaleUpDomain}-GPU rack, ${rt.upper} compute trays over ${rt.switches} switch trays over ${rt.lower}`),
        item(st.cpu, 'Vera CPUs', 'two per compute tray'),
        item(st.trim, 'HBM4 base dies', `logic base die under every HBM4 stack; ${spec.hbmGB} GB`),
        item(COPPER, 'Copper NVLink spine', `denser cartridges for NVLink 6 at ${spec.scaleUpBandwidthGBs} GB/s`),
        item(A.cyan, 'Dual coolant headers', 'cyan supply left, coral return right; flow ∝ power'),
      ]);
    }
    case 'mi300x':
    case 'mi325x':
    case 'mi355x': {
      const cdna4 = v === 'mi355x';
      return cap([
        item(st.blade, '8 XCD chiplets', cdna4 ? 'four per I/O die on 2 large IODs (CDNA 4)' : 'two per I/O die on 4 darker IODs (CDNA 3)'),
        item(st.trim, 'Infinity Fabric mesh', `switchless: raised arcs, every OAM to every other (${(dpn * (dpn - 1)) / 2} links)`),
        cooling,
        item(HBM_CLAY, cdna4 || v === 'mi325x' ? 'HBM3E stacks' : 'HBM3 stacks', hbm),
        chassis,
      ]);
    }
    case 'v5p':
    case 'v6e':
    case 'v7': {
      const dims = spec.iciTorusDims ?? 3;
      return cap([
        item(st.blade, v === 'v7' ? 'Ironwood dual chiplet' : `TPU ${v} chip`, v === 'v6e' ? '4×2 on a compact host tray' : v === 'v7' ? 'two compute chiplets, 8 HBM3e stacks' : 'one large die per package, 4 per host'),
        item(st.trim, v === 'v6e' ? 'ICI bridges (2D)' : `ICI torus rings (${dims}D)`, `${spec.scaleUpBandwidthGBs / 2 / dims} GB/s per axis; pod of ${int(spec.scaleUpDomain)} chips`),
        cooling,
        item(HBM_CLAY, 'HBM stacks', hbm),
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
    const wrap = iciWrapAround(acc, gpus);
    const unit = dims === 3 ? `a full ${ICI_CUBE}-chip cube` : `the full ${int(acc.scaleUpDomain)}-chip pod`;
    return cap([
      item(color, wrap ? `ICI ${dims}D torus links` : `ICI ${dims}D mesh links`, wrap ? `grid links + wrap-around arcs (slice ≥ ${unit}) at ${int(axis)} GB/s per axis` : `${int(axis)} GB/s per axis; no wrap-around: the slice is smaller than ${unit}`),
      dims === 3 && item(color, 'Z-axis loops', 'an upright loop over each tray: the third torus axis'),
      dims === 3 && wrap && item(A.ice, 'OCS prisms', 'optical circuit switches at each cube face close the torus'),
      multiPod ? item(CLAY.slate, 'DCN gateways', `${int(gpus)} chips span ${Math.ceil(gpus / acc.scaleUpDomain)} pods: slower bridges join them`) : item(CLAY.slate, 'One pod', `${int(gpus)} of ${int(acc.scaleUpDomain)} chips: no DCN bridges`),
      item(color, 'Band boldness', 'ICI busy share of each phase, from the simulated comm'),
    ]);
  }
  const nics = Math.round(num(p, 'nicsPerGpu', 1, 1, 8));
  const over = num(p, 'oversubscription', 1, 1, 4);
  const L = clusterLayout(gpus, acc.devicesPerNode, 32, 7, acc.scaleUpDomain);
  const spines = spineCount(L.visibleNodes, over);
  const rails = railCount(L.devicesPerNode, nics);
  const leaves = drawnRails(rails);
  const eff = (spec.perDeviceBandwidthGBs * nics) / over;
  const sharp = spec.kind === 'infiniband';
  const behaviour =
    spec.id === 'roce-400'
      ? item(A.coral, 'ECN marks, then PFC', over > 1 ? `hot links tint coral and slow first; past the ${over}:1 taper PFC pauses stop and restart them` : 'hot links tint coral and slow senders; PFC pauses only under a tapered spine')
      : spec.id === 'roce-800'
        ? item(color, 'Packet spray', 'short packet bands on every uplink to every spine at once; no PFC stalls')
        : sharp
          ? item(mix(color, A.gold, 0.6), 'SHARP reduce (sync)', 'uplink bands merge at the root spine; one reduced band returns to each leaf')
          : item(color, 'Band boldness', 'scale-out busy share per phase: faint in forward, DP sync surge');
  return cap([
    item(color, `${leaves} leaf switch${leaves > 1 ? 'es' : ''} = ${int(rails)} rail${rails > 1 ? 's' : ''}${leaves < rails ? ` (${leaves} drawn)` : ''}`, `rail-optimised: NIC k of every node cables to leaf k, so leaves are shared, not one per node`),
    item(color, `${spines} spine switch${spines > 1 ? 'es' : ''}`, `every leaf uplinks to every spine; ${over > 1 ? `tapered ${over}:1: thinner uplinks, coral beads queue on top under load` : 'non-blocking fat tree'}`),
    item(CLAY.navy, 'NIC ports', `${nics} NIC${nics > 1 ? 's' : ''}/GPU × ${L.devicesPerNode} GPUs per node → ${int(eff)} GB/s per device; band speed ∝ bandwidth`),
    spec.id === 'ib-xdr'
      ? item(CLAY.navy, '800G links', 'one thicker link per port; twin port strips on the denser spines; credit-based: slows, never stalls')
      : sharp
        ? item(color, 'Lossless credits', 'tapered links slow smoothly, never stall; band boldness = busy share per phase')
        : item(color, 'Band boldness', 'scale-out busy share per phase: faint in forward, DP sync surge'),
    behaviour,
  ]);
}
