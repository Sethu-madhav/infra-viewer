/**
 * LatentBlocks — core plugin contracts.
 *
 * Everything swappable in the app (positional encodings, attention variants, FFNs,
 * precisions, optimizers, parallelism strategies, accelerators, fabrics …) is an
 * `AtomicModule` living in `src/modules/<slot>/*.module.ts`. The registry discovers
 * those files automatically; core engine / scene / UI code never names a module id.
 *
 * Units convention (used everywhere unless a field name says otherwise):
 *   - parameters / elements: raw counts
 *   - FLOPs: raw floating point operations (1 multiply-add = 2 FLOPs)
 *   - bytes: raw bytes
 *   - time: seconds
 *   - bandwidth fields carry their unit in the name (GBs = gigabytes/second, TBs = terabytes/second)
 */
import type { Object3D } from 'three';

/* ────────────────────────────────────────────────────────────────────────── */
/* Slots & enums                                                             */
/* ────────────────────────────────────────────────────────────────────────── */

export type SlotId =
  | 'embedding'
  | 'posenc'
  | 'norm'
  | 'attention'
  | 'kernel'
  | 'ffn'
  | 'precision'
  | 'optimizer'
  | 'recompute'
  | 'parallelism'
  | 'hardware'
  | 'fabric';

/**
 * `policy` slots are resolved first (in `order`) and each produces a policy object
 * (hardware spec, numerics, optimizer state sizes …) that later modules read.
 * `structure` slots contribute parameter / FLOP / memory counts of the network itself.
 */
export type SlotPhase = 'policy' | 'structure';

export type ZoomLevel = 'cluster' | 'stack' | 'layer' | 'micro';
export type TrainingPhase = 'forward' | 'loss' | 'backward' | 'sync';
export type BottleneckKind = 'compute' | 'memory' | 'interconnect' | 'oom' | 'idle';
export type DType = 'fp32' | 'tf32' | 'bf16' | 'fp16' | 'fp8' | 'fp4';
export type Vec3 = readonly [number, number, number];

/* ────────────────────────────────────────────────────────────────────────── */
/* Tweakable micro-parameters                                                */
/* ────────────────────────────────────────────────────────────────────────── */

export type ParamValue = number | boolean | string;
export type Params = Record<string, ParamValue>;

interface ParamBase {
  label: string;
  description?: string;
  /** Hidden behind an "advanced" disclosure in the UI. */
  advanced?: boolean;
}
export interface NumberParamDef extends ParamBase {
  type: 'int' | 'float';
  default: number;
  min: number;
  max: number;
  step?: number;
  /** UI slider scale. `log` for things like expert counts, theta, GPU count. */
  scale?: 'linear' | 'log' | 'pow2';
  unit?: string;
}
export interface BoolParamDef extends ParamBase {
  type: 'bool';
  default: boolean;
}
export interface EnumParamDef extends ParamBase {
  type: 'enum';
  default: string;
  options: readonly { value: string; label: string }[];
}
export type ParamDef = NumberParamDef | BoolParamDef | EnumParamDef;
export type ParamSchema = Record<string, ParamDef>;
export type ParamsOf<S extends ParamSchema> = {
  [K in keyof S]: S[K] extends BoolParamDef ? boolean : S[K] extends EnumParamDef ? string : number;
};

/* ────────────────────────────────────────────────────────────────────────── */
/* Serializable configuration (URL hash / JSON export)                        */
/* ────────────────────────────────────────────────────────────────────────── */

/** Global transformer dimensions shared by every structural module. */
export interface ModelDims {
  nLayers: number;
  dModel: number;
  /** Number of query heads. */
  nHeads: number;
  /** Per-head dimension (usually dModel / nHeads, but decoupled e.g. for MLA). */
  headDim: number;
  /*
   * Looped / recurrent-depth transformers (Huginn, Ouro, Inkling-2-Mini …): the layers
   * [loopStart, loopEnd) form a core block that is run `loopPasses` times per token, so the
   * network has `nLayers` unique (parameter-holding) layers but
   * L_eff = nLayers + (loopPasses − 1)·(loopEnd − loopStart) unrolled logical layers.
   */
  /** 0-indexed first layer of the looped core block (default 0). */
  loopStart?: number;
  /** Exclusive end layer of the looped core block (default nLayers when looped). */
  loopEnd?: number;
  /** Passes through [loopStart, loopEnd); ≤ 1 (or omitted) means a plain non-looped stack. */
  loopPasses?: number;
  /** Loop passes backpropagated through (truncated BPTT); defaults to `loopPasses`. */
  backpropPasses?: number;
  /** True when every loop pass shares one KV cache slot; default false (separate KV per pass). */
  shareLoopKv?: boolean;
}

export interface TrainingConfig {
  /** Context length in tokens (4k … 1M). */
  seqLen: number;
  /** Global batch size, in sequences. tokensPerStep = globalBatchSeqs * seqLen. */
  globalBatchSeqs: number;
  /** Micro-batch size per model replica per forward pass, in sequences. */
  microBatchSeqs: number;
  /** Total training tokens for the run (e.g. 15e12). */
  totalTokens: number;
}

export interface ModuleSelection {
  moduleId: string;
  params: Params;
}

export interface ArchConfig {
  version: 1;
  name: string;
  model: ModelDims;
  training: TrainingConfig;
  slots: Record<SlotId, ModuleSelection>;
}

/* ────────────────────────────────────────────────────────────────────────── */
/* Research registries                                                       */
/* ────────────────────────────────────────────────────────────────────────── */

export interface Citation {
  label: string;
  url: string;
}

export type AcceleratorFamily =
  | 'hopper'
  | 'blackwell'
  | 'blackwell-ultra'
  | 'rubin'
  | 'cdna3'
  | 'cdna4'
  | 'tpu-v5'
  | 'tpu-v6'
  | 'tpu-v7';

export interface AcceleratorSpec {
  id: string;
  name: string;
  vendor: 'NVIDIA' | 'AMD' | 'Google';
  family: AcceleratorFamily;
  /** HBM capacity per device in decimal GB (10⁹ B) as marketed; the UI shows bytes in binary GiB. */
  hbmGB: number;
  /** HBM bandwidth per device, TB/s. */
  hbmBandwidthTBs: number;
  /** Dense (non-sparse) peak TFLOP/s per dtype. Missing dtype = no native tensor-core support. */
  peakTflops: Partial<Record<DType, number>>;
  /** Scale-up (NVLink / Infinity Fabric / ICI) bandwidth per device, GB/s, bidirectional as marketed. */
  scaleUpBandwidthGBs: number;
  /**
   * TPU only: ICI torus dimensionality (3 for v5p / v7, 2 for v6e). Per-axis ICI bandwidth is
   * scaleUpBandwidthGBs / 2 / dims (one direction, both neighbour links of an axis).
   */
  iciTorusDims?: 2 | 3;
  /** Attention-core throughput multiplier from faster softmax (exp) units, e.g. 2 on Blackwell Ultra / Rubin. */
  attentionSpeedup?: number;
  /** Devices sharing one scale-up domain (8 for HGX, 72 for NVL72, pod slice for TPU). */
  scaleUpDomain: number;
  /** Devices per physical node / tray drawn in the cluster view. */
  devicesPerNode: number;
  /** Board / module TDP in watts. */
  tdpWatts: number;
  /** On-chip SRAM (L2 + shared memory) in MB; used by FlashAttention tiling visuals. */
  sramMB: number;
  /** Typical on-demand cloud price, USD per device-hour (user-overridable). */
  defaultPricePerHour: number;
  /** Default scale-out fabric id (see FabricSpec). */
  defaultFabricId: string;
  releaseYear: number;
  sources: Citation[];
  notes?: string;
}

export interface FabricSpec {
  id: string;
  name: string;
  kind: 'infiniband' | 'ethernet' | 'ici';
  /** Scale-out bandwidth per device, GB/s, unidirectional (e.g. NDR 400 Gb/s → 50 GB/s). */
  perDeviceBandwidthGBs: number;
  /** One-hop latency, microseconds. */
  latencyUs: number;
  sources: Citation[];
}

/* ────────────────────────────────────────────────────────────────────────── */
/* Policies (produced by `policy` slots, consumed by everything else)        */
/* ────────────────────────────────────────────────────────────────────────── */

export interface ClusterPolicy {
  accelerator: AcceleratorSpec;
  gpuCount: number;
  /** Effective $/device-hour (override or accelerator default). */
  pricePerHour: number;
}

export interface FabricPolicy {
  fabric: FabricSpec;
}

export interface NumericsPolicy {
  /** dtype whose peak TFLOP/s is used for matmuls. */
  computeDtype: DType;
  weightBytes: number;
  gradBytes: number;
  activationBytes: number;
  /** FP32 master copy bytes per param kept by the optimizer (0 if none). */
  masterWeightBytes: number;
  /** Bytes per element for gradient / activation collectives. */
  commBytes: number;
  /** Bytes per element of KV cache entries. */
  kvBytes: number;
  /** Average bytes per element of MoE all-to-all (dispatch + combine); defaults to `commBytes`. */
  a2aBytes?: number;
  /**
   * Relative multiplier ≤ 1 on the engine's MATMUL_CEILING for this dtype's peak (scaling-factor
   * bookkeeping, casts, BF16 islands). Applied exactly once.
   */
  efficiency: number;
}

export interface OptimizerPolicy {
  /** Optimizer state bytes per parameter (excluding master weights). */
  stateBytesPerParam: number;
  /** FLOPs per parameter per optimizer step (e.g. Newton–Schulz for Muon). */
  flopsPerParam: number;
  /** HBM bytes touched per parameter per optimizer step. */
  bytesPerParam: number;
  /**
   * Extra (BF16) data-parallel gather bytes per parameter before the optimizer step under ZeRO ≥ 1,
   * e.g. distributed Muon gathering full matrices for Newton–Schulz. Default 0.
   */
  dpGatherBytesPerParam?: number;
}

export interface RecomputePolicy {
  mode: 'none' | 'selective' | 'full';
  /** Extra forward-pass fraction recomputed during backward (0 = none, ~1 = full). */
  extraForwardFraction: number;
}

export interface KernelPolicy {
  /** True when attention scores S = QKᵀ are never materialized in HBM (FlashAttention). */
  fusedAttention: boolean;
  /** Fraction of peak achieved by the attention kernel (FA3 on Hopper ≈ 0.75, eager ≈ 0.35). */
  attentionEfficiency: number;
  /** Tile edge length (tokens) for visuals. */
  tileSize: number;
  /** Dtype of the attention core (QKᵀ, PV). Defaults to BF16 for FP8/FP4 recipes, else the compute dtype. */
  attentionDtype?: DType;
}

export interface ParallelPolicy {
  tp: number;
  pp: number;
  cp: number;
  ep: number;
  /** Derived: gpuCount / (tp * pp * cp). */
  dp: number;
  zeroStage: 0 | 1 | 2 | 3;
  /** Interleaved virtual pipeline stages per rank (≥1). */
  virtualStages: number;
  /** Effective pipeline schedule (defaults to 1F1B, or interleaved when virtualStages > 1). */
  schedule?: PipelineSchedule;
}

export type PipelineSchedule = '1f1b' | 'interleaved' | 'dualpipe';

export interface ResolvedPolicies {
  cluster: ClusterPolicy;
  fabric: FabricPolicy;
  numerics: NumericsPolicy;
  optimizer: OptimizerPolicy;
  recompute: RecomputePolicy;
  kernel: KernelPolicy;
  parallel: ParallelPolicy;
}

/* ────────────────────────────────────────────────────────────────────────── */
/* Metric contributions                                                      */
/* ────────────────────────────────────────────────────────────────────────── */

/**
 * What a module's `computeMetrics` returns. Structural fields are summed by the engine
 * across structure slots; policy fields are taken from the slot that produced them.
 * Every "PerLayer" field is an average over all `nLayers` layers (so heterogeneous
 * stacks like DeepSeek's first-k-dense layers are folded into the average).
 */
export interface MetricContribution {
  /* —— structure —— */
  /** Total parameters per transformer layer. */
  paramsPerLayer?: number;
  /** Parameters touched per token per layer (≠ paramsPerLayer for MoE). */
  activeParamsPerLayer?: number;
  /** Parameters outside the layer stack (embeddings, LM head, final norm). */
  globalParams?: number;
  /** Active parameters outside the layer stack (defaults to globalParams). */
  globalActiveParams?: number;
  /** Forward FLOPs per token per layer from weight matmuls (≈ 2 × active matmul params). */
  matmulFlopsPerTokenPerLayer?: number;
  /** Forward FLOPs per token per layer that scale with context (QKᵀ, AV), causal-masked. */
  attnFlopsPerTokenPerLayer?: number;
  /** Forward FLOPs per token outside the layer stack (LM head projection). */
  globalFlopsPerToken?: number;
  /** Inference KV-cache elements per token per layer. */
  kvCacheElemsPerTokenPerLayer?: number;
  /** Activation elements per token per layer saved for backward (context-independent). */
  activationElemsPerTokenPerLayer?: number;
  /** Activation elements per token per layer that scale with seqLen (eager softmax probs). */
  quadraticActivationElemsPerTokenPerLayer?: number;
  /** Extra HBM bytes per token per layer beyond weights + activations (e.g. materialized S). */
  extraHbmBytesPerTokenPerLayer?: number;
  /**
   * Wasted forward FLOPs per token per layer that run on hardware but are not useful model FLOPs
   * (e.g. MoE capacity-factor padding). Counted in HFU and step time, excluded from MFU.
   */
  paddingFlopsPerTokenPerLayer?: number;
  /** Subset of `kvCacheElemsPerTokenPerLayer` that is NOT sharded by TP (MLA's shared latent + RoPE key). */
  kvTpReplicatedElemsPerTokenPerLayer?: number;
  /** Sliding-window size in tokens (non-additive: the engine takes the smallest across slots). */
  attentionWindow?: number;
  /** MoE all-to-all elements per token per layer, one direction, forward (dispatch). */
  a2aElemsPerTokenPerLayer?: number;
  /** Fraction of layers this contribution touches (MoE layers / total). Informational. */
  layerFraction?: number;
  /**
   * Per-layer (averaged over nLayers) parameters sharded by expert parallelism (routed experts).
   * Subset of `paramsPerLayer`: sharded over ep·tp·pp, gradients synced over the expert-DP group dp·cp/ep.
   */
  expertParamsPerLayer?: number;
  /**
   * Activation BYTES per token held outside the layer stack at peak (e.g. FP32 logits for the
   * cross-entropy loss: vocab × 4 B). Vocab-parallel → sharded by tp; lives on the last PP stage.
   */
  globalActivationBytesPerToken?: number;
  /**
   * Activation elements per token per layer that modern selective recompute drops and re-runs
   * in backward (norm outputs, FFN nonlinearities, MLA up-projections). Subset of
   * `activationElemsPerTokenPerLayer`; only used when recompute mode is 'selective'.
   */
  selectiveRecomputeElemsPerTokenPerLayer?: number;
  /** Forward FLOPs per token per layer re-run in backward under modern selective recompute. */
  selectiveRecomputeFlopsPerTokenPerLayer?: number;
  /**
   * Fraction (0..1) of layers using sliding-window / local attention when `attentionWindow > 0`
   * (interleaved local/global stacks such as Gemma 3's 5:1). Defaults to 1 (every layer local).
   */
  attentionLocalFraction?: number;
  /** Optional 0..1 multiplier on GEMM efficiency (fine-grained MoE grouped-GEMM overhead). Defaults to 1. */
  groupedGemmEfficiency?: number;
  /**
   * LM-head weight count (V·d) for GEMM weight traffic on the last pipeline stage — distinct from
   * `globalParams`, which may be 2·V·d when input embedding and head are untied.
   */
  lmHeadParams?: number;

  /* —— policy —— */
  cluster?: ClusterPolicy;
  fabric?: FabricPolicy;
  numerics?: NumericsPolicy;
  optimizer?: OptimizerPolicy;
  recompute?: RecomputePolicy;
  kernel?: KernelPolicy;
  parallel?: ParallelPolicy;
}

export interface Issue {
  severity: 'error' | 'warning' | 'info';
  message: string;
  slot?: SlotId;
}

/**
 * Context handed to every `computeMetrics` / `compatibility` call.
 * Policy-phase modules run in slot `order`; policies of later slots hold neutral
 * defaults while they run, so a policy module may only rely on earlier policies.
 */
export interface SimContext extends ResolvedPolicies {
  config: ArchConfig;
  model: ModelDims;
  training: TrainingConfig;
  derived: {
    tokensPerStep: number;
    /** Micro-batches per pipeline per step = globalBatchSeqs / (dp * microBatchSeqs). */
    microBatchesPerStep: number;
    /** Total steps = totalTokens / tokensPerStep. */
    totalSteps: number;
    /** Number of nodes = ceil(gpuCount / devicesPerNode). */
    nodeCount: number;
  };
}

/* ────────────────────────────────────────────────────────────────────────── */
/* Simulation result                                                          */
/* ────────────────────────────────────────────────────────────────────────── */

export interface MemoryBreakdown {
  /** Per-GPU bytes. */
  weights: number;
  gradients: number;
  optimizer: number;
  masterWeights: number;
  activations: number;
  /** Communication buffers, workspace, fragmentation, CUDA context. */
  overhead: number;
  total: number;
  capacity: number;
  utilization: number;
  oom: boolean;
}

export interface CommStat {
  /** Bytes sent per GPU per step. */
  bytesPerStep: number;
  /** Raw time on the wire per step. */
  timeS: number;
  /** Portion not hidden behind compute. */
  exposedS: number;
  link: 'scale-up' | 'scale-out' | 'none';
}

export interface RooflinePoint {
  label: string;
  slot: SlotId;
  /** FLOP / byte. */
  arithmeticIntensity: number;
  /** Attainable TFLOP/s per GPU at this intensity (roofline ceiling). */
  attainableTflops: number;
  /** Achieved TFLOP/s per GPU: flops / max(compute time, HBM time). */
  achievedTflops: number;
  bound: 'compute' | 'memory';
}

export interface SlotBottleneck {
  kind: BottleneckKind;
  /** 0 (healthy) … 1 (dominant bottleneck). */
  score: number;
  note?: string;
}

export interface SimulationResult {
  ok: boolean;
  params: {
    total: number;
    active: number;
    embedding: number;
    perLayer: number;
    activePerLayer: number;
    /** Effective active params per token across unrolled loop passes (equals `active` when non-looped). */
    effectiveActive?: number;
    /** Unrolled logical layers L_eff (equals `nLayers` when non-looped). */
    effectiveLayers?: number;
  };
  flops: {
    /** Forward FLOPs per token (active params + attention). */
    perTokenFwd: number;
    /** Model FLOPs per training step (fwd + bwd, no recompute) — numerator of MFU. */
    modelFlopsPerStep: number;
    /** Hardware FLOPs per step including recomputation — numerator of HFU. */
    hardwareFlopsPerStep: number;
    /** Share of FLOPs from context-dependent attention. */
    attentionFraction: number;
    /** The classic 6·N·D estimate (active params) for comparison. */
    sixNDPerStep: number;
  };
  memory: MemoryBreakdown;
  kvCache: {
    bytesPerTokenPerLayer: number;
    bytesPerToken: number;
    /** KV cache for one sequence at the configured seqLen. */
    bytesPerSequence: number;
    /** Same model with plain MHA (nHeads KV heads × headDim). */
    mhaBytesPerToken: number;
    /** 1 − bytesPerToken / mhaBytesPerToken. */
    reductionVsMha: number;
  };
  roofline: {
    peakTflops: number;
    hbmTBs: number;
    /** FLOP/byte where the roofline turns flat. */
    ridgePoint: number;
    points: RooflinePoint[];
  };
  comm: {
    tp: CommStat;
    pp: CommStat;
    dp: CommStat;
    ep: CommStat;
    cp: CommStat;
    totalExposedS: number;
  };
  timing: {
    stepTimeS: number;
    computeS: number;
    memoryStallS: number;
    commExposedS: number;
    bubbleS: number;
    optimizerS: number;
    /** Seconds per phase; sums to stepTimeS. Drives the animation clock. */
    phases: Record<TrainingPhase, number>;
  };
  throughput: {
    tokensPerSec: number;
    tokensPerSecPerGpu: number;
    mfu: number;
    hfu: number;
    achievedTflopsPerGpu: number;
  };
  run: {
    steps: number;
    trainingDays: number;
    gpuHours: number;
    costUsd: number;
    costPerHourUsd: number;
    powerMW: number;
    energyMWh: number;
  };
  bottleneck: {
    dominant: BottleneckKind;
    bySlot: Record<SlotId, SlotBottleneck>;
  };
  issues: Issue[];
  contributions: Record<SlotId, MetricContribution>;
  context: SimContext;
}

/* ────────────────────────────────────────────────────────────────────────── */
/* Visual contracts                                                          */
/* ────────────────────────────────────────────────────────────────────────── */

export interface Theme {
  background: string;
  backgroundDeep: string;
  floor: string;
  fog: string;
  text: string;
  /** Named luminous accents used across the procedural library. */
  accent: {
    cyan: string;
    teal: string;
    magenta: string;
    coral: string;
    amber: string;
    gold: string;
    emerald: string;
    cobalt: string;
    ultraviolet: string;
    violet: string;
    rose: string;
    ice: string;
  };
  phase: Record<TrainingPhase, string>;
  bottleneck: Record<BottleneckKind, string>;
  slot: Record<SlotId, string>;
}

/** Layer-dissection layout (local Y coordinates, layer centred on origin). */
export interface LayerAnchors {
  embeddingY: number;
  posencY: number;
  attentionY: number;
  residual1Y: number;
  ffnY: number;
  residual2Y: number;
  layerBottomY: number;
  layerTopY: number;
  /** Half-height reserved for the attention and FFN sculptures. */
  blockHalfHeight: number;
}

export interface VisualBuildContext {
  theme: Theme;
  view: ZoomLevel;
  slot: SlotId;
  config: ArchConfig;
  /** May be null during the first frame. */
  sim: SimulationResult | null;
  anchors: LayerAnchors;
  quality: 'high' | 'low';
  /**
   * True when the piece is shown on its own (module library) instead of inside the layer, bench or
   * cluster. Builders whose parts are spread over the layer (embedding + LM head, norm collars) use
   * it to pull themselves together into one self-contained sculpture.
   */
  standalone?: boolean;
}

/**
 * Mutable per-frame state. The scene owns ONE instance and mutates it every frame,
 * then calls `handle.update(frame)` for each visual. Never store it, never allocate in update.
 */
export interface FrameState {
  time: number;
  dt: number;
  phase: TrainingPhase;
  /** 0..1 progress inside the current phase. */
  phaseT: number;
  /** 0..1 progress inside the current training step. */
  stepT: number;
  stepIndex: number;
  playing: boolean;
  /** Bottleneck heatmap overlay enabled. */
  heatmap: boolean;
  /** Set by the scene per visual before update(): this slot's bottleneck. */
  severity: SlotBottleneck;
  /** Set by the scene per visual: hex colour of severity.kind (only meaningful when heatmap). */
  heatColor: string;
  hovered: boolean;
  selected: boolean;
  /** Real playback multiplier (HUD speed × SPEED_SCALE, 0.25..8); visuals scale their motion by it. Default 0.5. */
  speed?: number;
  /**
   * How fast this side's training steps run relative to the reference (slower) config:
   * BASE_STEP_VISUAL_S / visualStepS (1 for the slower config, 2 for one twice as fast). Default 1.
   */
  stepRate?: number;
  /** True on the dark 'night' stage tone (visuals dim shader lighting, light selection rings). */
  night?: boolean;
}

export interface VisualHandle {
  /** Root object. The scene positions / scales it; the visual must not rely on world position. */
  object: Object3D;
  /** Per-frame animation. Must not allocate or trigger React renders. */
  update?(frame: FrameState): void;
  /** Free every geometry / material / texture created by the visual. */
  dispose(): void;
  /** Approximate bounding radius (for camera focus); defaults to computed bounds. */
  radius?: number;
}

/** One entry of a visual's legend: the clay colour on screen and what that part stands for. */
export interface VisualKeyItem {
  /** Hex colour of the part as the 3D builder paints it. */
  swatch: string;
  label: string;
  detail?: string;
}

export interface InspectInfo {
  /** Tensor I/O, e.g. { label: 'KV down-proj', shape: '[B, L, d_model] → [B, L, d_c]' }. */
  tensorIO: { label: string; shape: string }[];
  /** Plain-text / unicode equations. */
  equations: string[];
  notes?: string[];
  stats?: { label: string; value: string }[];
  /** How to read the module's 3D visual (2–5 items that follow the params and context). */
  visualKey?: VisualKeyItem[];
}

/* ────────────────────────────────────────────────────────────────────────── */
/* The plugin contract                                                       */
/* ────────────────────────────────────────────────────────────────────────── */

export interface ModuleMeta {
  /** Globally unique, kebab-case. Stored in configs / URLs — never rename. */
  id: string;
  name: string;
  /** Short badge label, e.g. 'GQA', 'RoPE', 'B300'. */
  shortName: string;
  slot: SlotId;
  /** Human taxonomy tier label, e.g. 'Attention Mechanism'. */
  category: string;
  tags: string[];
  description: string;
  paperCitation?: Citation;
  /** Signature accent colour (hex) used by the stack view, chips and charts. */
  color: string;
  /** Sort order inside its slot picker (lower first). */
  order?: number;
}

export interface AtomicModule<P extends Params = Params> {
  meta: ModuleMeta;
  schema: ParamSchema;
  /** Pure: no side effects, no Three.js. */
  computeMetrics(ctx: SimContext, params: P): MetricContribution;
  /** Main sculpture (layer view for structure slots; cluster view for hardware/fabric; dais glyph for other policies). */
  createGeometry(params: P, theme: Theme, ctx: VisualBuildContext): VisualHandle;
  /** Optional close-up kernel visual for the micro view. */
  createMicroGeometry?(params: P, theme: Theme, ctx: VisualBuildContext): VisualHandle;
  /** Validation & warnings (e.g. NVFP4 on a GPU without FP4 tensor cores). */
  compatibility?(ctx: SimContext, params: P): Issue[];
  /** Click-to-inspect payload. */
  inspect?(params: P, ctx: SimContext, result: SimulationResult): InspectInfo;
}

export interface SlotDef {
  id: SlotId;
  label: string;
  /** Taxonomy tier 1..9 from the spec. */
  tier: number;
  tierLabel: string;
  phase: SlotPhase;
  /** Resolution order (policy slots) and UI order. */
  order: number;
  /** Views in which this slot's createGeometry output is shown. */
  views: ZoomLevel[];
  /** Placement of the slot sculpture in the layer view (local coordinates). */
  layerAnchor: Vec3;
  /** Default module id if a config omits the slot. */
  defaultModuleId: string;
}
