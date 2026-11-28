import type {
  ArchConfig,
  AtomicModule,
  BottleneckKind,
  CommStat,
  Issue,
  MetricContribution,
  ModuleSelection,
  Params,
  ParallelPolicy,
  RooflinePoint,
  SimContext,
  SimulationResult,
  SlotBottleneck,
  SlotId,
} from '@/core/types';
import { registry as defaultRegistry, type ModuleRegistry } from '@/core/registry';
import { POLICY_SLOTS, SLOTS, STRUCTURE_SLOTS } from '@/core/slots';
import { normalizeParams } from '@/core/defineModule';
import { deriveContext, neutralPolicies } from './defaults';
import { ext } from './extensions';
import { attentionDtype, peakTflopsFor } from './hardware';
import {
  allReduceBytes,
  allReduceTime,
  p2pTime,
  shardedCollectiveBytes,
  shardedCollectiveTime,
  type Link,
} from './collectives';
import * as K from './constants';
import { fmtBytes, fmtPct } from './format';

/**
 * Analytical LLM-training simulator. Pure function of the config; never throws for a
 * structurally valid config — problems are reported in `issues` (`ok=false` on errors).
 *
 * Flow: normalise params → resolve policy slots in `POLICY_SLOTS` order (later policies hold
 * neutral defaults meanwhile) → structure slots → compatibility → aggregate.
 *
 * Grounding:
 *  - FLOPs: 2·N_active per token + causal attention 2·n_h·(d_k+d_v)·L̄_ctx per layer (Kaplan et al.
 *    2001.08361 §2.1; Chinchilla 2203.15556 App. F); training = 3× forward (+ recompute).
 *  - Memory: Ultra-Scale Playbook (ZeRO-1/2/3 sharding of Ψ·(2+2+12)), activations per Korthikanti et
 *    al. 2205.05198 (sequence-parallel TP sharding, PP first stage holds `pp` micro-batches, selective/full
 *    recompute), interleaved factor (1 + (p−1)/(p·v)).
 *  - Collectives / roofline: scaling-book (ring all-reduce 2(n−1)/n·B/bw; AG/RS (n−1)/n; ridge = peak/bw).
 *  - Pipeline bubble (p−1)/(v·m) of ideal time (Narayanan et al. 2104.04473); DualPipe
 *    (p/2 − 1)(F&B + B − 3W) (DeepSeek-V3 Table 2).
 *  - Looped / recurrent-depth stacks: `nLayers` unique layers, L_eff unrolled forward layers,
 *    L_bwd backpropagated layers (truncated BPTT); weights count once, FLOPs / activations / KV per pass.
 */
export function simulate(config: ArchConfig, registry: ModuleRegistry = defaultRegistry): SimulationResult {
  const issues: Issue[] = [];
  const cfg = sanitizeConfig(config, issues);
  const { model, training } = cfg;

  /* ── 1. resolve modules & params ─────────────────────────────────────── */
  const resolved = {} as Record<SlotId, { module?: AtomicModule; params: Params }>;
  for (const slot of SLOTS) {
    const sel = (cfg.slots as Partial<Record<SlotId, ModuleSelection>>)[slot.id];
    let mod = sel ? registry.get(sel.moduleId) : undefined;
    if (sel && !mod) issues.push({ severity: 'error', slot: slot.id, message: `Unknown module "${sel.moduleId}" — using default` });
    if (mod && mod.meta.slot !== slot.id) {
      issues.push({ severity: 'error', slot: slot.id, message: `Module "${mod.meta.id}" belongs to slot ${mod.meta.slot}` });
      mod = undefined;
    }
    const chosen = mod ?? registry.get(slot.defaultModuleId) ?? registry.forSlot(slot.id)[0];
    resolved[slot.id] = { module: chosen, params: chosen ? normalizeParams(chosen.schema, mod ? sel?.params : undefined) : {} };
  }

  /* ── 2. policy slots ─────────────────────────────────────────────────── */
  const contributions = {} as Record<SlotId, MetricContribution>;
  const pol = neutralPolicies();
  const ctx: SimContext = { ...pol, config: cfg, model, training, derived: deriveContext(cfg, pol) };
  for (const slot of POLICY_SLOTS) {
    const r = resolved[slot.id];
    const c = guard(() => r.module?.computeMetrics(ctx, r.params) ?? {}, {}, issues, slot.id);
    contributions[slot.id] = c;
    if (c.cluster) ctx.cluster = c.cluster;
    if (c.fabric) ctx.fabric = c.fabric;
    if (c.numerics) ctx.numerics = c.numerics;
    if (c.optimizer) ctx.optimizer = c.optimizer;
    if (c.recompute) ctx.recompute = c.recompute;
    if (c.kernel) ctx.kernel = c.kernel;
    if (c.parallel) ctx.parallel = sanitizeParallel(c.parallel);
    ctx.derived = deriveContext(cfg, ctx);
  }

  /* ── 3. structure slots ──────────────────────────────────────────────── */
  for (const slot of STRUCTURE_SLOTS) {
    const r = resolved[slot.id];
    contributions[slot.id] = guard(() => r.module?.computeMetrics(ctx, r.params) ?? {}, {}, issues, slot.id);
  }

  /* ── 4. compatibility ────────────────────────────────────────────────── */
  for (const slot of SLOTS) {
    const r = resolved[slot.id];
    const found = guard(() => r.module?.compatibility?.(ctx, r.params) ?? [], [], issues, slot.id);
    for (const i of found) issues.push({ ...i, slot: i.slot ?? slot.id });
  }

  /* ── 5. aggregate ────────────────────────────────────────────────────── */
  const L = model.nLayers;
  /*
   * Looped / recurrent-depth transformers: layers [loopStart, loopEnd) run `loopPasses` times.
   * L = unique (parameter-holding) layers, Leff = unrolled forward layers, Lbwd = layers the
   * backward pass runs through (truncated BPTT backpropagates only the last `backpropPasses`),
   * Lkv = layers holding a KV slot. All collapse to L for a plain stack.
   */
  const loopPasses = model.loopPasses && model.loopPasses > 1 ? Math.round(model.loopPasses) : 1;
  const loopStart = Math.max(0, Math.min(L, Math.round(model.loopStart ?? 0)));
  const loopEnd = Math.max(loopStart, Math.min(L, Math.round(model.loopEnd ?? (loopPasses > 1 ? L : 0))));
  const loopWidth = loopPasses > 1 ? loopEnd - loopStart : 0;
  const Leff = L + (loopPasses - 1) * loopWidth;
  const bwdPasses = Math.min(loopPasses, Math.max(1, Math.round(model.backpropPasses ?? loopPasses)));
  const Lbwd = L + (bwdPasses - 1) * loopWidth;
  const Lkv = model.shareLoopKv ? L : Leff;
  /** Forward + backward layer-passes per token (3·L for a plain stack). */
  const Ltrain = Leff + 2 * Lbwd;
  const d = model.dModel;
  const s = training.seqLen;
  const T = training.globalBatchSeqs * s;
  const acc = ctx.cluster.accelerator;
  const N = Math.max(1, ctx.cluster.gpuCount);
  const num = ctx.numerics;
  const par = ctx.parallel;
  const { tp, pp, cp, ep, dp } = par;
  const schedule = pp > 1 ? (par.schedule ?? (par.virtualStages > 1 ? 'interleaved' : '1f1b')) : '1f1b';
  const dualpipe = schedule === 'dualpipe';
  const v = pp > 1 && !dualpipe ? par.virtualStages : 1;
  const zero = par.zeroStage;
  const Nm = dp * tp * pp * cp;
  const m = Math.max(1, ctx.derived.microBatchesPerStep);
  const mbs = training.microBatchSeqs;
  const tokMb = (mbs * s) / cp;
  const tokShare = T / Nm;
  const layersStage = L / pp;
  /*
   * Recompute: `rf` = fraction of layers whose whole forward is re-run (full checkpointing only);
   * `rfAttn` = fraction of the attention core re-run. Selective recompute re-runs only the attention
   * core, and nothing at all when the fused kernel already recomputes S in its backward.
   */
  const mode = ctx.recompute.mode;
  const rf = mode === 'full' ? clamp01(ctx.recompute.extraForwardFraction) : 0;
  const rfAttn = mode === 'full' ? rf : mode === 'selective' && !ctx.kernel.fusedAttention ? 1 : 0;
  const wb = num.weightBytes;
  const gb = num.gradBytes;
  const ab = num.activationBytes;

  const sum = (f: (c: MetricContribution) => number | undefined) =>
    STRUCTURE_SLOTS.reduce((acc2, sl) => acc2 + fin(f(contributions[sl.id])), 0);
  const perLayer = sum((c) => c.paramsPerLayer);
  const activePerLayer = sum((c) => c.activeParamsPerLayer ?? c.paramsPerLayer);
  const globalParams = sum((c) => c.globalParams);
  const globalActive = sum((c) => c.globalActiveParams ?? c.globalParams);
  const expertPL = Math.min(perLayer, sum((c) => ext(c).expertParamsPerLayer));
  const matmulPL = sum((c) => c.matmulFlopsPerTokenPerLayer);
  const padPL = sum((c) => c.paddingFlopsPerTokenPerLayer);
  const kvReplPL = sum((c) => c.kvTpReplicatedElemsPerTokenPerLayer);
  const windows = STRUCTURE_SLOTS.map((sl) => fin(contributions[sl.id].attentionWindow)).filter((w) => w > 0);
  const window = windows.length ? Math.min(...windows) : 0;
  // Interleaved local/global stacks: fraction of layers on the window, from the slot setting the window.
  const windowSlot = STRUCTURE_SLOTS.map((sl) => contributions[sl.id]).find((c) => window > 0 && fin(c.attentionWindow) === window);
  const localFrac = window > 0 ? clamp01(windowSlot?.attentionLocalFraction ?? 1) : 1;
  const attnPL = sum((c) => c.attnFlopsPerTokenPerLayer);
  const globalFlops = sum((c) => c.globalFlopsPerToken);
  const kvPL = sum((c) => c.kvCacheElemsPerTokenPerLayer);
  const actPL = sum((c) => c.activationElemsPerTokenPerLayer);
  const quadPL = sum((c) => c.quadraticActivationElemsPerTokenPerLayer);
  const a2aPL = sum((c) => c.a2aElemsPerTokenPerLayer);
  const globalActBytes = sum((c) => ext(c).globalActivationBytesPerToken);
  // Modern selective recompute (norm outputs, FFN nonlinearities, MLA up-projections): dropped elements / re-run FLOPs.
  const selElemsPL = Math.min(actPL, sum((c) => c.selectiveRecomputeElemsPerTokenPerLayer));
  const selFlopsPL = sum((c) => c.selectiveRecomputeFlopsPerTokenPerLayer);

  const params = {
    total: L * perLayer + globalParams,
    active: L * activePerLayer + globalActive,
    embedding: globalParams,
    perLayer,
    activePerLayer,
    effectiveActive: Leff * activePerLayer + globalActive,
    effectiveLayers: Leff,
  };

  /* FLOPs (whole model, per step) */
  const perTokenFwd = Leff * (matmulPL + attnPL) + globalFlops;
  // Forward over Leff layers, backward (2× forward) over the Lbwd backpropagated layers → 3·perTokenFwd·T for a plain stack.
  const modelFlopsPerStep = (Ltrain * (matmulPL + attnPL) + 3 * globalFlops) * T;
  /*
   * HFU numerator adds work that runs on hardware but is not model FLOPs: capacity padding (fwd + bwd),
   * checkpoint recompute (full: re-run a fraction of every layer; selective: eager attention core and/or
   * the modules' selectively-recomputed ops), and the fused-attention backward's on-chip S = QKᵀ recompute
   * (an extra 0.5× of the attention forward on every backpropagated layer, independent of checkpointing).
   */
  const fusedRecomp = ctx.kernel.fusedAttention ? K.FLASH_ATTN_RECOMPUTE_FRACTION * Lbwd * attnPL : 0;
  const selRecomp = mode === 'selective' ? Lbwd * selFlopsPL : 0;
  const wastedPerToken = Ltrain * padPL + rf * Lbwd * (matmulPL + padPL) + rfAttn * Lbwd * attnPL + selRecomp + fusedRecomp;
  const hardwareFlopsPerStep = modelFlopsPerStep + wastedPerToken * T;
  const flops = {
    perTokenFwd,
    modelFlopsPerStep,
    hardwareFlopsPerStep,
    attentionFraction: perTokenFwd > 0 ? (Leff * attnPL) / perTokenFwd : 0,
    // 2·N per forward pass over Leff layers + 4·N per backward pass over Lbwd layers (= 6·N_active·T for a plain stack).
    sixNDPerStep: (2 * params.effectiveActive + 4 * (Lbwd * activePerLayer + globalActive)) * T,
  };

  /* Memory per GPU (worst pipeline stage) */
  const globalStage = pp > 1 ? globalParams / 2 : globalParams;
  const Wd = ((L * (perLayer - expertPL)) / pp + globalStage) / tp;
  const We = (L * expertPL) / (ep * tp * pp);
  const dpShard = dp * cp;
  const edp = Math.max(1, (dp * cp) / ep);
  const shardP = (stage: number) => (zero >= stage ? Wd / dpShard + We / edp : Wd + We);
  // DualPipe runs two pipelines in opposite directions: every rank holds two stages' parameters —
  // and with them two stages' gradients, optimizer states and master weights (DeepSeek-V3 Table 2: 2×).
  const paramCopies = dualpipe ? 2 : 1;
  const mem = {
    weights: shardP(3) * wb * paramCopies,
    gradients: shardP(2) * gb * paramCopies,
    optimizer: shardP(1) * ctx.optimizer.stateBytesPerParam * paramCopies,
    masterWeights: shardP(1) * num.masterWeightBytes * paramCopies,
  };
  const fullElems = actPL + quadPL;
  // Selective: drop the quadratic scores plus whatever the modules mark as cheap to recompute (≥ the layer input).
  const selectiveElems = selElemsPL > 0 ? Math.max(d, actPL - selElemsPL) : actPL;
  const storedElems = mode === 'none' ? fullElems : mode === 'selective' ? selectiveElems : rf * d + (1 - rf) * fullElems;
  const perLayerMb = (tokMb * storedElems * ab) / tp;
  // Every backpropagated layer-pass (all BPTT loop passes) holds its activations until backward.
  const bwdLayersStage = Lbwd / pp;
  // 1F1B: the first stage holds min(m, p) micro-batches; DualPipe holds p + 1 (DeepSeek-V3 Table 2).
  const inflight = pp > 1 ? Math.min(m, dualpipe ? pp + 1 : pp) : 1;
  const interleave = pp > 1 && v > 1 ? 1 + (pp - 1) / (pp * v) : 1;
  // Working buffer of the one layer being recomputed in backward.
  const working =
    mode === 'full' && rf > 0
      ? (tokMb * fullElems * ab) / tp
      : mode === 'selective' && selElemsPL > 0
        ? (tokMb * selElemsPL * ab) / tp
        : 0;
  const logits = (tokMb * globalActBytes) / tp;
  const embedOut = (tokMb * d * ab) / tp;
  const firstStage = perLayerMb * bwdLayersStage * inflight * interleave + working + embedOut * inflight;
  const lastStage = perLayerMb * bwdLayersStage + working + logits;
  const activations = pp > 1 ? Math.max(firstStage, lastStage) : firstStage + logits;
  const zero3Buffer = zero >= 3 ? (2 * (perLayer - expertPL + expertPL / ep) * wb) / tp : 0;
  const subtotal = mem.weights + mem.gradients + mem.optimizer + mem.masterWeights + activations;
  const overhead = K.MEMORY_FIXED_OVERHEAD_BYTES + K.MEMORY_FRAGMENTATION * subtotal + zero3Buffer;
  const capacity = acc.hbmGB * 1e9; // decimal GB as marketed; formatted in GiB by fmtBytes
  const total = subtotal + overhead;
  const memory = { ...mem, activations, overhead, total, capacity, utilization: total / capacity, oom: total > capacity };
  if (memory.oom)
    issues.push({ severity: 'error', slot: 'hardware', message: `Out of memory: ${fmtBytes(total)} needed per device vs ${fmtBytes(capacity)} HBM` });

  /* KV cache (inference view) */
  // Looped stacks keep a separate KV slot per loop pass unless `shareLoopKv`.
  const kvBytesPL = kvPL * num.kvBytes;
  const mhaBytesPerToken = Lkv * 2 * model.nHeads * model.headDim * num.kvBytes;
  const kvBytesPerToken = Lkv * kvBytesPL;
  // Sliding window: local layers keep a ring buffer of the last W tokens, global layers the full context.
  const effSeqKv = window > 0 ? localFrac * Math.min(s, window) + (1 - localFrac) * s : s;
  const kvCache = {
    bytesPerTokenPerLayer: kvBytesPL,
    bytesPerToken: kvBytesPerToken,
    bytesPerSequence: kvBytesPerToken * effSeqKv,
    mhaBytesPerToken,
    reductionVsMha: mhaBytesPerToken > 0 ? 1 - kvBytesPerToken / mhaBytesPerToken : 0,
  };

  /* Compute components & roofline */
  const peakCompute = peakTflopsFor(acc, num.computeDtype) * 1e12;
  const attnDtype = ctx.kernel.attentionDtype ?? attentionDtype(num.computeDtype);
  const peakAttn = peakTflopsFor(acc, attnDtype) * 1e12;
  const peakBf16 = peakTflopsFor(acc, 'bf16') * 1e12;
  const hbmRaw = acc.hbmBandwidthTBs * 1e12;
  const hbm = hbmRaw * K.HBM_EFFICIENCY;
  const dLocal = d / tp;
  const smShare = dualpipe ? 1 - K.DUALPIPE_SM_RESERVE : 1;
  const mmEff = K.MATMUL_CEILING * num.efficiency * (dLocal / (dLocal + K.MATMUL_DIM_KNEE)) * smShare;
  const baseAttnEff = Math.max(0.01, ctx.kernel.attentionEfficiency);
  const speedup = acc.attentionSpeedup ?? 1;
  const attnEff = speedup > 1 ? Math.max(baseAttnEff, Math.min(K.ATTENTION_EFF_CAP, baseAttnEff * speedup)) : baseAttnEff;

  interface Comp { slot: SlotId; label: string; core: boolean; flops: number; bytes: number; peak: number; tF: number; tB: number; recomputeS: number; paddingS: number }
  const comps: Comp[] = [];
  const addComp = (slot: SlotId, label: string, core: boolean, flopsStep: number, bytes: number, peak: number, eff: number, recompFlops: number, padFlops = 0) => {
    const rate = peak * eff;
    comps.push({ slot, label, core, flops: flopsStep, bytes, peak, tF: flopsStep / rate, tB: bytes / hbm, recomputeS: recompFlops / rate, paddingS: padFlops / rate });
  };
  for (const sl of STRUCTURE_SLOTS) {
    const c = contributions[sl.id];
    const shortName = resolved[sl.id].module?.meta.shortName ?? sl.label;
    const mm = fin(c.matmulFlopsPerTokenPerLayer);
    const pad = fin(c.paddingFlopsPerTokenPerLayer);
    const gf = fin(c.globalFlopsPerToken);
    const at = fin(c.attnFlopsPerTokenPerLayer);
    const act = fin(c.activationElemsPerTokenPerLayer);
    // Forward / training GEMM FLOPs per token (training = 3× forward for a plain stack).
    const mmTok = Leff * mm + gf;
    const mmTrain = Ltrain * mm + 3 * gf;
    // Activation write (every forward layer-pass) + read (every backpropagated one), averaged per layer-pass.
    const ioLayers = (Leff + Lbwd) / 2;
    // Forward FLOPs this slot re-runs under modern selective recompute; booked on its first compute component.
    let selFlops = mode === 'selective' ? Lbwd * fin(c.selectiveRecomputeFlopsPerTokenPerLayer) * tokShare : 0;
    if (mmTok > 0) {
      const pc = fin(c.paramsPerLayer);
      const ec = Math.min(pc, fin(ext(c).expertParamsPerLayer));
      const layerW = (L * (pc - ec)) / tp / pp + (L * ec) / (ep * tp * pp);
      // The LM head (V·d) lives on the last stage only; otherwise globals split across first/last stage.
      const globalW = c.lmHeadParams !== undefined ? fin(c.lmHeadParams) / tp : fin(c.globalParams) / tp / pp;
      // Looped core weights are re-read on every pass: forward over Leff, dgrad/wgrad (+ recompute) over Lbwd.
      const wBytes = (layerW * ((Leff / L) * wb + (Lbwd / L) * (wb + gb + rf * wb)) + globalW * (2 * wb + gb + rf * wb)) * m;
      // GEMM operand traffic: weights per micro-batch + input/output rows (fwd, dgrad, wgrad)
      const ioBytes = (mmTrain / 3 / Math.max(1, d)) * ab * 6 * tokShare;
      const rec = rf * Lbwd * (mm + pad) * tokShare + selFlops;
      const padFlops = Ltrain * pad * tokShare;
      const slotMmEff = mmEff * Math.min(1, Math.max(0.01, c.groupedGemmEfficiency ?? 1));
      addComp(sl.id, shortName, false, mmTrain * tokShare + padFlops + rec, wBytes + ioBytes, peakCompute, slotMmEff, rec, padFlops);
      selFlops = 0;
    }
    if (mmTok > 0 || at > 0) {
      // Unfused elementwise kernels around the GEMMs (activation fn, residual, casts, norm-in-epilogue
      // misses) stream every saved activation ACT_TRAFFIC_PASSES times; they serialise with the GEMMs.
      const ewElems = (ioLayers * act + fin(ext(c).globalActivationBytesPerToken) / Math.max(1, ab)) * tokShare * (1 + rf / 3);
      if (ewElems > 0)
        addComp(sl.id, `${shortName} (elementwise)`, false, ewElems * K.ELEMENTWISE_FLOPS_PER_ELEM, ewElems * ab * K.ACT_TRAFFIC_PASSES, peakAttn, 1, 0);
    }
    if (at > 0) {
      const ioElems = 2 * d + fin(c.kvCacheElemsPerTokenPerLayer);
      const bytes = (ioLayers * ioElems * ab * K.ACT_TRAFFIC_PASSES + Ltrain * fin(c.extraHbmBytesPerTokenPerLayer)) * tokShare;
      const rec = rfAttn * Lbwd * at * tokShare + selFlops;
      // Fused (Flash) backward recomputes S = QKᵀ on-chip: +0.5× forward attention per backpropagated layer.
      const fusedAttnRec = ctx.kernel.fusedAttention ? K.FLASH_ATTN_RECOMPUTE_FRACTION * Lbwd * at * tokShare : 0;
      addComp(sl.id, `${shortName} core`, true, Ltrain * at * tokShare + rec + fusedAttnRec, bytes, peakAttn, attnEff, rec);
      selFlops = 0;
    }
    if (mmTok === 0 && at === 0 && (act > 0 || selFlops > 0)) {
      const flopElems = Ltrain * act * tokShare;
      const byteElems = ioLayers * act * tokShare;
      addComp(sl.id, `${shortName} (elementwise)`, false, flopElems * K.ELEMENTWISE_FLOPS_PER_ELEM + selFlops, byteElems * ab * K.ACT_TRAFFIC_PASSES, peakAttn, 1, selFlops);
    }
  }
  const optParams = shardP(1);
  const optFlops = optParams * ctx.optimizer.flopsPerParam;
  const optBytes = optParams * ctx.optimizer.bytesPerParam;
  const optimizerS = Math.max(optFlops / (peakBf16 * K.OPTIMIZER_PEAK_FRACTION), optBytes / hbm);

  const points: RooflinePoint[] = comps.map((c) => roofPoint(c.label, c.slot, c.flops, c.bytes, c.peak, hbmRaw, Math.max(c.tF, c.tB)));
  points.push(roofPoint('Optimizer update', 'optimizer', optFlops, optBytes, peakBf16, hbmRaw, optimizerS));

  // The pipeline runs at the pace of its fullest stage: ⌈L / (p·v)⌉·v layers vs the L/p average
  // (DeepSeek-V3: 61 layers on PP16 → 4-layer stages, +5%).
  const stageImbalance = pp > 1 ? (Math.ceil(L / (pp * v)) * v) / layersStage : 1;
  if (stageImbalance > 1) for (const c of comps) { c.tF *= stageImbalance; c.tB *= stageImbalance; c.recomputeS *= stageImbalance; c.paddingS *= stageImbalance; }
  const computeS = comps.reduce((a, c) => a + c.tF, 0);
  const memoryStallS = comps.reduce((a, c) => a + Math.max(0, c.tB - c.tF), 0);
  const recomputeS = comps.reduce((a, c) => a + c.recomputeS, 0);
  const paddingS = comps.reduce((a, c) => a + c.paddingS, 0);
  const attnCoreS = comps.filter((c) => c.core).reduce((a, c) => a + Math.max(c.tF, c.tB), 0);
  const busyS = computeS + memoryStallS;

  /* Communication per GPU per step */
  const scaleUp: Link = { kind: 'scale-up', bw: (acc.scaleUpBandwidthGBs / 2) * 1e9 * K.SCALEUP_BUS_EFFICIENCY, latency: K.SCALEUP_LATENCY_S };
  const fab = ctx.fabric.fabric;
  const scaleOut: Link = {
    kind: 'scale-out',
    bw: Math.max(1e6, fab.perDeviceBandwidthGBs * 1e9 * (K.FABRIC_BUS_EFFICIENCY[fab.kind] ?? 0.75)),
    latency: fab.latencyUs * 1e-6 + K.SOFTWARE_LATENCY_S,
  };
  /*
   * TPU ICI: a 1-D collective rides one torus axis (two neighbour links, ≈ 200 GB/s per direction);
   * only a group larger than one axis (ICI_AXIS_CHIPS) can stripe over several axes. Beyond the pod
   * (span > scaleUpDomain) traffic falls back to DCN — the scale-out fabric.
   */
  const torusDims = acc.iciTorusDims ?? 0;
  const iciAxisGBs = torusDims > 0 ? acc.scaleUpBandwidthGBs / 2 / torusDims : 0;
  const iciLink = (n: number): Link => {
    const axes = Math.min(torusDims, Math.max(1, Math.ceil(Math.log(Math.max(2, n)) / Math.log(K.ICI_AXIS_CHIPS))));
    return { kind: 'scale-up', bw: axes * iciAxisGBs * 1e9 * K.ICI_BUS_EFFICIENCY, latency: K.ICI_LATENCY_S };
  };
  /** `span`: rank stride × group size (does the group fit in one scale-up domain?); `n`: group size. */
  const linkFor = (span: number, n: number = span): Link =>
    span > acc.scaleUpDomain ? scaleOut : torusDims > 0 ? iciLink(n) : scaleUp;
  const cb = num.commBytes;
  const none: CommStat = { bytesPerStep: 0, timeS: 0, exposedS: 0, link: 'none' };

  let tpComm = none;
  if (tp > 1) {
    const size = tokMb * d * cb;
    // 2 collectives per layer-pass forward (Leff) and backward (Lbwd), + 2·rf per recomputed backward layer.
    const count = m * ((2 * (Leff + Lbwd)) / pp + (2 * rf * Lbwd) / pp);
    const link = linkFor(tp, tp);
    const t = count * allReduceTime(tp, size, link);
    tpComm = { bytesPerStep: count * allReduceBytes(tp, size), timeS: t, exposedS: t * K.TP_EXPOSED_FRACTION, link: link.kind };
  }
  let cpComm = none;
  if (cp > 1) {
    // MLA's shared latent is replicated across TP ranks, not sharded.
    const chunk = tokMb * cb * ((kvPL - kvReplPL) / tp + kvReplPL);
    // Sliding window: a chunk only needs KV from the ⌈W / (s/cp)⌉ preceding ranks.
    // Interleaved local/global: global layers still ring over all cp − 1 peers.
    const localSteps = Math.min(cp - 1, Math.ceil(window / (s / cp)));
    const steps = window > 0 ? localFrac * localSteps + (1 - localFrac) * (cp - 1) : cp - 1;
    // One KV pass per forward layer-pass; KV + dKV (+ recompute) per backpropagated one.
    const sends = (m * (Leff + (2 + rfAttn) * Lbwd) * steps) / pp;
    const link = linkFor(tp * cp, cp);
    const t = (sends * chunk) / link.bw + sends * link.latency;
    cpComm = { bytesPerStep: sends * chunk, timeS: t, exposedS: Math.max(0, t - K.CP_OVERLAP * attnCoreS), link: link.kind };
  }
  let epComm = none;
  if (ep > 1 && a2aPL > 0) {
    const size = (tokMb / tp) * a2aPL * (num.a2aBytes ?? cb);
    const count = m * ((2 * (Leff + Lbwd)) / pp + (2 * rf * Lbwd) / pp);
    const link = linkFor(tp * ep, ep);
    const t = count * shardedCollectiveTime(ep, size, link);
    const overlap = dualpipe ? K.EP_OVERLAP_DUALPIPE : K.EP_OVERLAP;
    epComm = { bytesPerStep: count * shardedCollectiveBytes(ep, size), timeS: t, exposedS: Math.max(0, t - overlap * busyS), link: link.kind };
  }
  let ppComm = none;
  if (pp > 1) {
    const size = (tokMb * d * cb) / tp;
    const count = 2 * m * v;
    const link = linkFor(tp * cp * dp * pp, 2);
    const t = count * p2pTime(size, link);
    ppComm = { bytesPerStep: count * size, timeS: t, exposedS: t * Math.min(1, K.PP_EXPOSED_BASE + (pp - 1) / (v * m)), link: link.kind };
  }
  let dpComm = none;
  if (dpShard > 1 || edp > 1) {
    const link = linkFor(tp * cp * dp, dpShard);
    const gD = Wd * gb;
    const gE = We * gb;
    const pD = Wd * wb;
    const pE = We * wb;
    const rs = (n: number, b: number) => [shardedCollectiveTime(n, b, link), shardedCollectiveBytes(n, b)] as const;
    const ar = (n: number, b: number) => [allReduceTime(n, b, link), allReduceBytes(n, b)] as const;
    const parts: (readonly [number, number])[] = [];
    let window: number;
    if (zero === 0) {
      parts.push(ar(dpShard, gD), ar(edp, gE));
      window = ((2 / 3) * busyS) / m;
    } else if (zero === 1) {
      parts.push(rs(dpShard, gD), rs(edp, gE), rs(dpShard, pD), rs(edp, pE));
      window = busyS / m;
    } else if (zero === 2) {
      for (const p of [rs(dpShard, gD), rs(edp, gE)]) parts.push([p[0] * m, p[1] * m]);
      parts.push(rs(dpShard, pD), rs(edp, pE));
      window = (2 / 3) * busyS + busyS / (3 * m);
    } else {
      const gathers = m * (2 + rf);
      for (const p of [rs(dpShard, gD), rs(edp, gE)]) parts.push([p[0] * m, p[1] * m]);
      for (const p of [rs(dpShard, pD), rs(edp, pE)]) parts.push([p[0] * gathers, p[1] * gathers]);
      window = busyS;
    }
    // Distributed optimizers that need whole matrices (e.g. Muon's Newton–Schulz) gather them across DP first.
    const gatherB = fin(ctx.optimizer.dpGatherBytesPerParam);
    if (zero >= 1 && gatherB > 0) parts.push(rs(dpShard, Wd * gatherB), rs(edp, We * gatherB));
    const t = parts.reduce((a, p) => a + p[0], 0);
    const bytes = parts.reduce((a, p) => a + p[1], 0);
    const floor = zero <= 1 ? t / (layersStage + 1) : 0.05 * t;
    dpComm = { bytesPerStep: bytes, timeS: t, exposedS: Math.max(floor, t - K.DP_OVERLAP * window), link: link.kind };
  }
  const mbExposed = tpComm.exposedS + cpComm.exposedS + epComm.exposedS + ppComm.exposedS;
  const totalExposedS = mbExposed + dpComm.exposedS;
  const comm = { tp: tpComm, pp: ppComm, dp: dpComm, ep: epComm, cp: cpComm, totalExposedS };

  /* Timing */
  // 1F1B / interleaved: (p−1)/(v·m) of the ideal step. DualPipe: (p/2 − 1)(F&B + B − 3W) (DeepSeek-V3
  // Table 2) — zero-bubble W splitting fills most of the naive (p/2 − 1)/m bubble.
  const bubbleFrac =
    pp <= 1 ? 0 : dualpipe ? (Math.max(0, pp / 2 - 1) * K.DUALPIPE_BUBBLE_FACTOR) / m : (pp - 1) / (v * m);
  const bubbleS = (busyS + mbExposed) * bubbleFrac;
  const stepTimeS = Math.max(1e-9, busyS + totalExposedS + bubbleS + optimizerS);
  const work = busyS + mbExposed + bubbleS;
  // Forward share of the layer-passes: Leff forward vs (2 + rf)·Lbwd backward (1 / (3 + rf) for a plain stack).
  const fwdFrac = Leff / (Leff + (2 + rf) * Lbwd);
  const headS = comps.filter((c) => c.slot === 'embedding').reduce((a, c) => a + Math.max(c.tF, c.tB), 0);
  const loss = Math.min(headS / 3, work * fwdFrac * 0.5);
  const forward = work * fwdFrac - loss;
  const backward = work - forward - loss;
  const timing = {
    stepTimeS,
    computeS,
    memoryStallS,
    commExposedS: totalExposedS,
    bubbleS,
    optimizerS,
    phases: { forward, loss, backward, sync: Math.max(0, stepTimeS - forward - loss - backward) },
  };

  /* Throughput & run */
  const mfu = modelFlopsPerStep / (stepTimeS * N * peakCompute);
  const throughput = {
    tokensPerSec: T / stepTimeS,
    tokensPerSecPerGpu: T / stepTimeS / N,
    mfu,
    hfu: hardwareFlopsPerStep / (stepTimeS * N * peakCompute),
    achievedTflopsPerGpu: modelFlopsPerStep / (stepTimeS * N) / 1e12,
  };
  const steps = ctx.derived.totalSteps;
  const seconds = steps * stepTimeS;
  const gpuHours = (N * seconds) / 3600;
  const busyFrac = clamp01(busyS / stepTimeS);
  const powerMW = (N * acc.tdpWatts * (K.IDLE_POWER_FRACTION + (1 - K.IDLE_POWER_FRACTION) * busyFrac) * K.NODE_POWER_OVERHEAD * K.PUE) / 1e6;
  const run = {
    steps,
    trainingDays: seconds / 86400,
    gpuHours,
    costUsd: gpuHours * ctx.cluster.pricePerHour,
    costPerHourUsd: N * ctx.cluster.pricePerHour,
    powerMW,
    energyMWh: powerMW * (seconds / 3600),
  };

  /* Bottlenecks */
  const share = (x: number) => clamp01(x / stepTimeS);
  const slotTime = (slot: SlotId) => comps.filter((c) => c.slot === slot).reduce((a, c) => a + Math.max(c.tF, c.tB), 0);
  const slotStall = (slot: SlotId) => comps.filter((c) => c.slot === slot).reduce((a, c) => a + Math.max(0, c.tB - c.tF), 0);
  const structural = (slot: SlotId): SlotBottleneck => {
    const t = slotTime(slot);
    const stall = slotStall(slot);
    if (t <= 0) return { kind: 'idle', score: 0, note: 'No measurable compute' };
    const memBound = stall > 0.5 * t;
    return { kind: memBound ? 'memory' : 'compute', score: share(t), note: `${fmtPct(share(t))} of step${memBound ? ', HBM-bound' : ''}` };
  };
  const scaleOutExposed = [tpComm, cpComm, epComm, ppComm, dpComm].filter((c) => c.link === 'scale-out').reduce((a, c) => a + c.exposedS, 0);
  const ffnS = structural('ffn');
  const ffnB = paddingS > 0 ? { ...ffnS, note: `${ffnS.note}; ${fmtPct(share(paddingS))} on capacity padding` } : ffnS;
  const kernelKind: BottleneckKind = attnCoreS > 0 && comps.some((c) => c.core && c.tB > c.tF) ? 'memory' : 'compute';
  const parallelComm = tpComm.exposedS + ppComm.exposedS + cpComm.exposedS + dpComm.exposedS;
  const bySlot: Record<SlotId, SlotBottleneck> = {
    hardware: memory.oom
      ? { kind: 'oom', score: 1, note: `${fmtBytes(memory.total)} > ${fmtBytes(capacity)} HBM` }
      : memory.utilization > 0.85
        ? { kind: 'memory', score: clamp01(memory.utilization), note: `HBM ${fmtPct(memory.utilization)} full` }
        : { kind: 'compute', score: share(computeS), note: `HBM ${fmtPct(memory.utilization)} used, ${fmtPct(share(computeS))} of step in math` },
    fabric: scaleOutExposed > 0
      ? { kind: 'interconnect', score: share(scaleOutExposed), note: `${fmtPct(share(scaleOutExposed))} of step waiting on scale-out` }
      : { kind: 'idle', score: 0, note: 'No exposed scale-out traffic' },
    precision: { kind: 'compute', score: share(computeS), note: `${num.computeDtype.toUpperCase()} matmuls at ${Math.round(peakCompute / 1e12)} TF peak` },
    optimizer: {
      kind: 'memory',
      score: clamp01(Math.max(share(optimizerS), (mem.optimizer + mem.masterWeights) / capacity)),
      note: `${fmtBytes(mem.optimizer + mem.masterWeights)} states/GPU`,
    },
    recompute: { kind: 'compute', score: share(recomputeS), note: `${fmtPct(share(recomputeS))} of step re-running forward` },
    kernel: { kind: kernelKind, score: share(attnCoreS), note: kernelKind === 'memory' ? 'Attention scores round-trip HBM' : `${fmtPct(share(attnCoreS))} of step in attention core` },
    parallelism:
      bubbleS >= parallelComm
        ? { kind: 'idle', score: share(bubbleS), note: `Pipeline bubble ${fmtPct(share(bubbleS))}` }
        : { kind: 'interconnect', score: share(parallelComm), note: `Exposed TP/PP/CP/DP comm ${fmtPct(share(parallelComm))}` },
    embedding: structural('embedding'),
    posenc: { ...structural('posenc'), note: 'Rotation / bias fused into attention' },
    norm: structural('norm'),
    attention: structural('attention'),
    ffn:
      epComm.exposedS > 0.25 * slotTime('ffn')
        ? { kind: 'interconnect', score: share(epComm.exposedS + slotTime('ffn')), note: `MoE all-to-all exposed ${fmtPct(share(epComm.exposedS))}` }
        : ffnB,
  };
  const dominantScores: [BottleneckKind, number][] = [
    ['compute', computeS],
    ['memory', memoryStallS + optimizerS],
    ['interconnect', totalExposedS],
    ['idle', bubbleS],
  ];
  const dominant: BottleneckKind = memory.oom ? 'oom' : dominantScores.reduce((a, b) => (b[1] > a[1] ? b : a))[0];

  return {
    ok: !issues.some((i) => i.severity === 'error'),
    params,
    flops,
    memory,
    kvCache,
    roofline: { peakTflops: peakCompute / 1e12, hbmTBs: acc.hbmBandwidthTBs, ridgePoint: peakCompute / hbmRaw, points },
    comm,
    timing,
    throughput,
    run,
    bottleneck: { dominant, bySlot },
    issues,
    contributions,
    context: ctx,
  };
}

/* ── helpers ───────────────────────────────────────────────────────────── */

function fin(x: number | undefined): number {
  return typeof x === 'number' && Number.isFinite(x) ? x : 0;
}
function clamp01(x: number): number {
  return Number.isFinite(x) ? Math.min(1, Math.max(0, x)) : 0;
}

function roofPoint(label: string, slot: SlotId, flops: number, bytes: number, peak: number, hbmRaw: number, timeS: number): RooflinePoint {
  const ai = bytes > 0 ? flops / bytes : 0;
  const ridge = peak / hbmRaw;
  const attainable = Math.min(peak, ai * hbmRaw) / 1e12;
  const achieved = timeS > 0 ? Math.min(attainable, flops / timeS / 1e12) : 0;
  return { label, slot, arithmeticIntensity: ai, attainableTflops: attainable, achievedTflops: achieved, bound: ai < ridge ? 'memory' : 'compute' };
}

function guard<T>(fn: () => T, fallback: T, issues: Issue[], slot: SlotId): T {
  try {
    return fn();
  } catch (e) {
    issues.push({ severity: 'error', slot, message: `Module failed: ${e instanceof Error ? e.message : String(e)}` });
    return fallback;
  }
}

function posInt(x: unknown, fallback: number): number {
  return typeof x === 'number' && Number.isFinite(x) && x >= 1 ? Math.round(x) : fallback;
}

function sanitizeParallel(p: ParallelPolicy): ParallelPolicy {
  return {
    tp: posInt(p.tp, 1),
    pp: posInt(p.pp, 1),
    cp: posInt(p.cp, 1),
    ep: posInt(p.ep, 1),
    dp: typeof p.dp === 'number' && Number.isFinite(p.dp) && p.dp >= 1 ? p.dp : 1,
    zeroStage: p.zeroStage,
    virtualStages: posInt(p.virtualStages, 1),
    ...(p.schedule === '1f1b' || p.schedule === 'interleaved' || p.schedule === 'dualpipe' ? { schedule: p.schedule } : {}),
  };
}

/** Clamp model / training numbers to sane positive values (reporting what was fixed). */
function sanitizeConfig(config: ArchConfig, issues: Issue[]): ArchConfig {
  const m = config.model ?? ({} as ArchConfig['model']);
  const t = config.training ?? ({} as ArchConfig['training']);
  let bad = false;
  const pos = (x: unknown, fb: number) => {
    if (typeof x === 'number' && Number.isFinite(x) && x >= 1) return Math.round(x);
    bad = true;
    return fb;
  };
  const model: ArchConfig['model'] = { nLayers: pos(m.nLayers, 1), dModel: pos(m.dModel, 64), nHeads: pos(m.nHeads, 1), headDim: pos(m.headDim, 64) };
  // Optional looped-transformer fields: clamped and kept only when present, so plain configs stay identical.
  const num = (x: unknown) => typeof x === 'number' && Number.isFinite(x);
  const clampInt = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, Math.round(x)));
  if (num(m.loopStart)) model.loopStart = clampInt(m.loopStart!, 0, model.nLayers);
  if (num(m.loopEnd)) model.loopEnd = clampInt(m.loopEnd!, 0, model.nLayers);
  if (num(m.loopPasses)) model.loopPasses = clampInt(m.loopPasses!, 1, 64);
  if (num(m.backpropPasses)) model.backpropPasses = clampInt(m.backpropPasses!, 1, 64);
  if (typeof m.shareLoopKv === 'boolean') model.shareLoopKv = m.shareLoopKv;
  const seqLen = pos(t.seqLen, 1);
  const globalBatchSeqs = pos(t.globalBatchSeqs, 1);
  const microBatchSeqs = Math.min(globalBatchSeqs, pos(t.microBatchSeqs, 1));
  const totalTokens = typeof t.totalTokens === 'number' && Number.isFinite(t.totalTokens) && t.totalTokens >= 0 ? t.totalTokens : ((bad = true), 0);
  if (bad) issues.push({ severity: 'error', message: 'Invalid model / training dimensions were clamped to valid values' });
  return { ...config, model, training: { seqLen, globalBatchSeqs, microBatchSeqs, totalTokens }, slots: config.slots ?? ({} as ArchConfig['slots']) };
}
