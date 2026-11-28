import { useEffect, useRef, type ReactNode } from 'react';
import type { SimulationResult } from '@/core/types';
import { THEME } from '@/visuals/theme';
import { peakTflopsFor } from '@/engine';
import { useStore } from '@/state/store';
import { useActiveSim, useSim, getSimError } from '@/state/sim';
import { clock } from '@/state/clock';
import { CommBreakdown, Roofline, StepBar, VramBar } from './charts';
import { Section } from './controls';
import { fmtBytes, fmtCount, fmtDays, fmtPct, fmtRate, fmtSeconds, fmtTflops, fmtUsd, splitUnit } from './format';
import { Icon } from './icons';

function Tile({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: 'good' | 'bad' | 'warn' }) {
  const [v, unit] = typeof value === 'string' ? splitUnit(value) : [value, ''];
  return (
    <div className={`lb-tile ${tone ? `is-${tone}` : ''}`}>
      <div className="lb-kicker">{label}</div>
      <div className="lb-tile-v">
        {v}
        {unit && <span className="lb-tile-unit">{unit}</span>}
      </div>
      {sub && <div className="lb-tile-sub">{sub}</div>}
    </div>
  );
}

/**
 * Headline figure: a large value with its unit set small beside it and the caption to the right,
 * the way the KPI tiles read in the Soft 3D language.
 */
function Kpi({ label, value, unit, sub, tone }: { label: string; value: ReactNode; unit?: string; sub?: ReactNode; tone?: 'good' | 'bad' }) {
  const [v, u] = typeof value === 'string' && unit === undefined ? splitUnit(value) : [value, unit ?? ''];
  return (
    <div className={`lb-kpi-row ${tone ? `is-${tone}` : ''}`}>
      <div className="lb-kpi-row-l">{label}</div>
      <div className="lb-kpi-row-b">
        <span className="lb-kpi-row-v">
          {v}
          {u && <span className="lb-kpi-row-u">{u}</span>}
        </span>
        {sub && <span className="lb-kpi-row-sub">{sub}</span>}
      </div>
    </div>
  );
}

/** Animated "tokens trained so far" counter driven by the shared clock (ref-updated). */
function LiveTokens({ sim }: { sim: SimulationResult }) {
  const ref = useRef<HTMLSpanElement>(null);
  const side = useStore((s) => s.activeSide);
  const tokensPerStep = sim.context.derived.tokensPerStep;
  useEffect(() => {
    let raf = 0;
    let last = 0;
    const loop = (t: number) => {
      if (t - last > 120 && ref.current) {
        last = t;
        const c = clock.sides[side];
        ref.current.textContent = fmtCount((c.stepIndex + c.stepT) * tokensPerStep);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [side, tokensPerStep]);
  return <span ref={ref}>0</span>;
}

/**
 * MFU is measured against the peak of the compute dtype, so FP8/FP4 runs read lower than BF16 ones
 * at the same speed. The tile names the denominator and adds a BF16-equivalent figure.
 */
function MfuTile({ sim }: { sim: SimulationResult }) {
  const dtype = sim.context.numerics.computeDtype;
  const { mfu, hfu, achievedTflopsPerGpu } = sim.throughput;
  const bf16Peak = peakTflopsFor(sim.context.cluster.accelerator, 'bf16');
  const bf16Eq = bf16Peak > 0 ? achievedTflopsPerGpu / bf16Peak : NaN;
  const badBelow = dtype === 'fp4' ? 0.12 : 0.2;
  return (
    <Kpi
      label={`MFU (vs ${dtype.toUpperCase()})`}
      value={fmtPct(mfu)}
      sub={
        <>
          {dtype !== 'bf16' && Number.isFinite(bf16Eq) && (
            <>
              <span title="Achieved TFLOP/s ÷ BF16 dense peak">BF16-eq {fmtPct(bf16Eq)}</span>
              <br />
            </>
          )}
          HFU {fmtPct(hfu)}
          <br />
          {fmtTflops(achievedTflopsPerGpu)}
        </>
      }
      tone={mfu >= 0.4 ? 'good' : mfu < badBelow ? 'bad' : undefined}
    />
  );
}

function Body({ sim, peer, side }: { sim: SimulationResult; peer: SimulationResult | null; side: 'a' | 'b' }) {
  const focusSlot = useStore((s) => s.focusSlot);
  const cmp = { compareSim: peer, activeLabel: side.toUpperCase(), compareLabel: side === 'a' ? 'B' : 'A' };
  const mem = sim.memory;
  const kv = sim.kvCache;
  return (
    <>
      <div className="lb-kpi-rows">
        <Kpi
          label="Throughput"
          value={fmtRate(sim.throughput.tokensPerSec)}
          sub={
            <>
              {fmtRate(sim.throughput.tokensPerSecPerGpu)}
              <br />
              per GPU
            </>
          }
        />
        <MfuTile sim={sim} />
        <Kpi
          label="Step time"
          value={fmtSeconds(sim.timing.stepTimeS)}
          sub={
            <>
              {fmtCount(sim.context.derived.tokensPerStep)} tokens
              <br />
              per step
            </>
          }
        />
        <Kpi
          label="Tokens trained (sim)"
          value={<LiveTokens sim={sim} />}
          unit=""
          sub={
            <>
              of {fmtCount(sim.context.training.totalTokens)}
              <br />
              tokens
            </>
          }
        />
      </div>

      <Section
        title="VRAM per GPU"
        right={
          <span className={`lb-mono ${mem.oom ? 'lb-bad' : 'lb-muted'}`}>
            {mem.oom ? 'OOM · ' : ''}
            {fmtBytes(mem.total)} / {fmtBytes(mem.capacity)} ({fmtPct(mem.utilization, 0)})
          </span>
        }
      >
        <VramBar sim={sim} {...cmp} />
      </Section>

      <Section title="Step time breakdown" right={<span className="lb-mono lb-muted">{fmtSeconds(sim.timing.stepTimeS)}</span>}>
        <StepBar sim={sim} {...cmp} />
      </Section>

      <Section title="Roofline" right={<span className="lb-mono lb-muted">{fmtTflops(sim.roofline.peakTflops)} · {sim.roofline.hbmTBs} TB/s</span>}>
        <Roofline sim={sim} {...cmp} onSelectSlot={focusSlot} />
      </Section>

      <Section title="Communication" right={<span className="lb-mono lb-muted">exposed {fmtSeconds(sim.comm.totalExposedS)}</span>}>
        <CommBreakdown sim={sim} />
        <div className="lb-comm-legend">
          <span>
            <i className="lb-comm-hidden" /> overlapped
          </span>
          <span>
            <i className="lb-comm-exposed" /> exposed
          </span>
        </div>
      </Section>

      <Section title="KV cache (inference)">
        <div className="lb-tiles lb-tiles--3">
          <Tile label="Per token" value={fmtBytes(kv.bytesPerToken)} sub={`${fmtBytes(kv.bytesPerTokenPerLayer)} / layer`} />
          <Tile label="Per sequence" value={fmtBytes(kv.bytesPerSequence)} sub={`@ ${fmtCount(sim.context.training.seqLen)} ctx`} />
          <Tile label="vs MHA" value={kv.reductionVsMha > 0.005 ? `−${fmtPct(kv.reductionVsMha, 0)}` : '—'} sub={`MHA ${fmtBytes(kv.mhaBytesPerToken)}/tok`} tone={kv.reductionVsMha > 0.5 ? 'good' : undefined} />
        </div>
      </Section>

      <Section title="Training run">
        <div className="lb-tiles lb-tiles--3">
          <Tile label="Wall clock" value={fmtDays(sim.run.trainingDays)} sub={`${fmtCount(sim.run.steps)} steps`} />
          <Tile label="Total cost" value={fmtUsd(sim.run.costUsd)} sub={`${fmtCount(sim.run.gpuHours)} GPU·h`} />
          <Tile label="Cluster $/hr" value={fmtUsd(sim.run.costPerHourUsd)} sub={`${fmtUsd(sim.context.cluster.pricePerHour)}/GPU·h`} />
          <Tile label="Power" value={`${sim.run.powerMW.toFixed(sim.run.powerMW < 10 ? 2 : 1)} MW`} sub={`${fmtCount(sim.run.energyMWh)} MWh`} />
          <Tile
            label="Params"
            value={fmtCount(sim.params.total)}
            sub={
              sim.params.effectiveActive && sim.params.effectiveActive > sim.params.active * 1.005
                ? `${fmtCount(sim.params.active)} active · ${fmtCount(sim.params.effectiveActive)} eff`
                : `${fmtCount(sim.params.active)} active`
            }
          />
          <Tile label="FLOPs / step" value={fmtCount(sim.flops.modelFlopsPerStep)} sub={`attn ${fmtPct(sim.flops.attentionFraction, 0)}`} />
        </div>
      </Section>
    </>
  );
}

/** Right telemetry drawer (mounted only while open). */
export function TelemetryDrawer() {
  const sim = useActiveSim();
  const side = useStore((s) => s.activeSide);
  const abMode = useStore((s) => s.abMode);
  const peerSim = useSim(side === 'a' ? 'b' : 'a');
  const setTelemetryOpen = useStore((s) => s.setTelemetryOpen);
  const dominant = sim?.bottleneck.dominant;
  return (
    <aside className="lb-drawer lb-glass" aria-label="Training telemetry">
      <header className="lb-panel-head">
        <div>
          <div className="lb-kicker">Telemetry · per step</div>
          <h2>
            Training
            {abMode !== 'off' && <span className={`lb-side-tag lb-side-tag--${side}`}>{side.toUpperCase()}</span>}
            {dominant && (
              <span className="lb-sev" style={{ ['--c' as string]: THEME.bottleneck[dominant] }}>
                <i /> {dominant}-bound
              </span>
            )}
          </h2>
        </div>
        <button type="button" className="lb-icon-btn" onClick={() => setTelemetryOpen(false)} aria-label="Close telemetry">
          <Icon name="close" />
        </button>
      </header>
      <div className="lb-panel-scroll">
        {sim ? (
          <Body sim={sim} peer={abMode !== 'off' ? peerSim : null} side={side} />
        ) : (
          <div className="lb-empty-state">
            <p>Simulator not available yet.</p>
            <p className="lb-muted lb-mono">{getSimError() || 'Waiting for engine…'}</p>
          </div>
        )}
      </div>
    </aside>
  );
}
