import type { BottleneckKind, SimulationResult } from '@/core/types';
import { THEME } from '@/visuals/theme';
import { useStore } from '@/state/store';
import { useSim } from '@/state/sim';
import { fmtBytes, fmtDays, fmtDeltaPct, fmtRatio, fmtTflops, fmtUsd } from './format';
import { Icon } from './icons';

/* ───────────────────────── A/B diff banner ───────────────────────── */

interface Badge {
  label: string;
  value: string;
  detail: string;
  good: boolean | null;
}

function badges(a: SimulationResult, b: SimulationResult): Badge[] {
  const out: Badge[] = [];
  const rel = (x: number, y: number) => (x > 0 ? y / x - 1 : 0);
  const tps = a.throughput.tokensPerSec > 0 ? b.throughput.tokensPerSec / a.throughput.tokensPerSec : NaN;
  if (Number.isFinite(tps))
    out.push({
      label: 'tokens/sec',
      value: tps >= 1 ? fmtRatio(tps) : `${fmtRatio(1 / tps)} slower`,
      detail: 'B throughput vs A',
      good: Math.abs(tps - 1) < 0.01 ? null : tps > 1,
    });
  const kv = rel(a.kvCache.bytesPerToken, b.kvCache.bytesPerToken);
  out.push({ label: 'KV cache', value: fmtDeltaPct(kv), detail: `${fmtBytes(a.kvCache.bytesPerToken)} → ${fmtBytes(b.kvCache.bytesPerToken)} / token`, good: Math.abs(kv) < 0.005 ? null : kv < 0 });
  const hr = rel(a.run.costPerHourUsd, b.run.costPerHourUsd);
  out.push({ label: '$/hr', value: fmtDeltaPct(hr), detail: `${fmtUsd(a.run.costPerHourUsd)} → ${fmtUsd(b.run.costPerHourUsd)}`, good: Math.abs(hr) < 0.005 ? null : hr < 0 });
  const cost = rel(a.run.costUsd, b.run.costUsd);
  out.push({ label: 'run cost', value: fmtDeltaPct(cost), detail: `${fmtUsd(a.run.costUsd)} → ${fmtUsd(b.run.costUsd)}`, good: Math.abs(cost) < 0.005 ? null : cost < 0 });
  const days = b.run.trainingDays - a.run.trainingDays;
  out.push({
    label: 'training',
    value: `${days > 0 ? '+' : days < 0 ? '−' : '±'}${fmtDays(Math.abs(days))}`,
    detail: `${fmtDays(a.run.trainingDays)} → ${fmtDays(b.run.trainingDays)}`,
    good: Math.abs(days) < 0.01 ? null : days < 0,
  });
  const dtA = a.context.numerics.computeDtype;
  const dtB = b.context.numerics.computeDtype;
  if (dtA !== dtB) {
    // MFU denominators differ (each side's own dtype peak) → compare achieved TFLOP/s instead.
    const ta = a.throughput.achievedTflopsPerGpu;
    const tb = b.throughput.achievedTflopsPerGpu;
    const r = ta > 0 ? tb / ta : NaN;
    if (Number.isFinite(r))
      out.push({
        label: 'TFLOP/s/GPU',
        value: r >= 1 ? fmtRatio(r) : `${fmtRatio(1 / r)} lower`,
        detail: `${fmtTflops(ta)} (${dtA.toUpperCase()}) → ${fmtTflops(tb)} (${dtB.toUpperCase()}): MFU uses different peaks`,
        good: Math.abs(r - 1) < 0.01 ? null : r > 1,
      });
  }
  const mfu = (b.throughput.mfu - a.throughput.mfu) * 100;
  out.push({ label: 'MFU', value: `${mfu > 0 ? '+' : mfu < 0 ? '−' : '±'}${Math.abs(mfu).toFixed(1)} pt`, detail: `${(a.throughput.mfu * 100).toFixed(1)}% (vs ${dtA.toUpperCase()}) → ${(b.throughput.mfu * 100).toFixed(1)}% (vs ${dtB.toUpperCase()})`, good: Math.abs(mfu) < 0.05 ? null : mfu > 0 });
  const vram = rel(a.memory.total, b.memory.total);
  out.push({
    label: 'VRAM/GPU',
    value: b.memory.oom ? (a.memory.oom ? `OOM both · ${fmtDeltaPct(vram)}` : 'OOM') : fmtDeltaPct(vram),
    detail: `${fmtBytes(a.memory.total)} → ${fmtBytes(b.memory.total)}${b.memory.oom ? ' (exceeds HBM)' : ''}`,
    good: b.memory.oom && !a.memory.oom ? false : Math.abs(vram) < 0.005 ? null : vram < 0,
  });
  return out;
}

export function DiffBanner() {
  const abMode = useStore((s) => s.abMode);
  const nameA = useStore((s) => s.configs.a.name);
  const nameB = useStore((s) => s.configs.b.name);
  const a = useSim('a');
  const b = useSim('b');
  if (abMode === 'off') return null;
  return (
    <div className="lb-diff lb-glass" role="status">
      <div className="lb-diff-title">
        <span className="lb-side-tag lb-side-tag--b">B</span>
        <span className="lb-diff-names">
          {nameB} <span className="lb-muted">vs</span> {nameA}
        </span>
        <span className="lb-side-tag lb-side-tag--a">A</span>
      </div>
      <div className="lb-diff-badges">
        {a && b ? (
          badges(a, b).map((x) => (
            <span key={x.label} className={`lb-delta ${x.good === null ? '' : x.good ? 'is-good' : 'is-bad'}`} title={x.detail}>
              <b className="lb-mono">{x.value}</b> {x.label}
            </span>
          ))
        ) : (
          <span className="lb-muted">Simulator not ready</span>
        )}
      </div>
    </div>
  );
}

/* ───────────────────────── Heatmap legend ───────────────────────── */

const LEGEND: { kind: BottleneckKind; label: string }[] = [
  { kind: 'compute', label: 'Compute-bound' },
  { kind: 'memory', label: 'HBM memory' },
  { kind: 'interconnect', label: 'Interconnect' },
  { kind: 'oom', label: 'OOM' },
];

export function HeatLegend() {
  const heatmap = useStore((s) => s.heatmap);
  const side = useStore((s) => s.activeSide);
  const sim = useSim(side);
  if (!heatmap) return null;
  return (
    <div className="lb-heat-legend lb-glass">
      <div className="lb-kicker">Bottleneck heatmap</div>
      <ul>
        {LEGEND.map((l) => (
          <li key={l.kind} className={sim?.bottleneck.dominant === l.kind ? 'is-dominant' : ''}>
            {/* Raw clay colour, not toned: it names the tint the heatmap paints on the scene. */}
            <i className="lb-dot" style={{ ['--c' as string]: THEME.bottleneck[l.kind] }} />
            {l.label}
          </li>
        ))}
      </ul>
    </div>
  );
}

/* ───────────────────────── Toasts ───────────────────────── */

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const dismiss = useStore((s) => s.dismissToast);
  return (
    <div className="lb-toasts" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`lb-toast lb-glass is-${t.kind}`}>
          <Icon name={t.kind === 'error' ? 'error' : t.kind === 'warning' ? 'warn' : 'info'} size={14} />
          <span>{t.message}</span>
          <button type="button" className="lb-icon-btn" aria-label="Dismiss" onClick={() => dismiss(t.id)}>
            <Icon name="close" size={12} />
          </button>
        </div>
      ))}
    </div>
  );
}
