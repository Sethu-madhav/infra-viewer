import type { SimulationResult } from '@/core/types';
import { THEME } from '@/visuals/theme';
import { fmtBytes, fmtPct, fmtSeconds, fmtTflops } from './format';

/* ───────────────────────── Stacked horizontal bar ───────────────────────── */

export interface Segment {
  key: string;
  label: string;
  value: number;
  color: string;
  display: string;
}

/** Thin stacked bar with 2px gaps, optional capacity marker, legend with values. */
export function StackedBar({ segments, total, marker, markerLabel, danger }: { segments: Segment[]; total: number; marker?: number; markerLabel?: string; danger?: boolean }) {
  const scale = Math.max(total, marker ?? 0, 1e-12);
  return (
    <div className="lb-stack">
      <div className={`lb-stack-bar ${danger ? 'is-danger' : ''}`}>
        {segments
          .filter((s) => s.value > 0)
          .map((s) => (
            <div key={s.key} className="lb-stack-seg" style={{ width: `${(s.value / scale) * 100}%`, background: s.color }} title={`${s.label}: ${s.display}`} />
          ))}
        {marker !== undefined && (
          <div className="lb-stack-marker" style={{ left: `${Math.min(100, (marker / scale) * 100)}%` }} title={markerLabel}>
            <span>{markerLabel}</span>
          </div>
        )}
      </div>
      <ul className="lb-legend">
        {segments.map((s) => (
          <li key={s.key} title={s.label}>
            <i style={{ background: s.color }} />
            <span>{s.label}</span>
            <b className="lb-mono">{s.display}</b>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function VramBar({ sim }: { sim: SimulationResult }) {
  const m = sim.memory;
  const segs: Segment[] = [
    { key: 'w', label: 'Weights', value: m.weights, color: THEME.accent.cobalt, display: fmtBytes(m.weights) },
    { key: 'g', label: 'Gradients', value: m.gradients, color: THEME.accent.violet, display: fmtBytes(m.gradients) },
    { key: 'o', label: 'Optimizer', value: m.optimizer, color: THEME.accent.amber, display: fmtBytes(m.optimizer) },
    { key: 'mw', label: 'Master wts', value: m.masterWeights, color: THEME.accent.gold, display: fmtBytes(m.masterWeights) },
    { key: 'a', label: 'Activations', value: m.activations, color: THEME.accent.cyan, display: fmtBytes(m.activations) },
    { key: 'x', label: 'Overhead', value: m.overhead, color: '#6d6a9c', display: fmtBytes(m.overhead) },
  ];
  return <StackedBar segments={segs} total={m.total} marker={m.capacity} markerLabel={`${fmtBytes(m.capacity)} HBM`} danger={m.oom} />;
}

export function StepBar({ sim }: { sim: SimulationResult }) {
  const t = sim.timing;
  const total = t.stepTimeS || 1;
  const seg = (key: string, label: string, v: number, color: string): Segment => ({ key, label, value: v, color, display: `${fmtSeconds(v)} · ${fmtPct(v / total, 0)}` });
  return (
    <StackedBar
      total={total}
      segments={[
        seg('c', 'Compute', t.computeS, THEME.bottleneck.compute),
        seg('m', 'Memory stall', t.memoryStallS, THEME.bottleneck.memory),
        seg('n', 'Exposed comm', t.commExposedS, THEME.bottleneck.interconnect),
        seg('b', 'Pipeline bubble', t.bubbleS, '#6d6a9c'),
        seg('o', 'Optimizer', t.optimizerS, THEME.accent.rose),
      ]}
    />
  );
}

/* ───────────────────────── Communication breakdown ───────────────────────── */

export function CommBreakdown({ sim }: { sim: SimulationResult }) {
  const rows = (['tp', 'pp', 'dp', 'ep', 'cp'] as const).map((k) => ({ k, ...sim.comm[k] }));
  const max = Math.max(1e-9, ...rows.map((r) => r.timeS));
  return (
    <table className="lb-comm">
      <tbody>
        {rows.map((r) => (
          <tr key={r.k} className={r.timeS <= 0 ? 'is-zero' : ''}>
            <th>{r.k.toUpperCase()}</th>
            <td className="lb-comm-bar">
              <div title={`wire ${fmtSeconds(r.timeS)} · exposed ${fmtSeconds(r.exposedS)}`}>
                <span className="lb-comm-hidden" style={{ width: `${(r.timeS / max) * 100}%` }} />
                <span className="lb-comm-exposed" style={{ width: `${(r.exposedS / max) * 100}%` }} />
              </div>
            </td>
            <td className="lb-mono">{fmtBytes(r.bytesPerStep)}</td>
            <td className="lb-mono">{fmtSeconds(r.exposedS)}</td>
            <td className="lb-muted">{r.link === 'none' ? '—' : r.link}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/* ───────────────────────── Roofline (log-log) ───────────────────────── */

const W = 300;
const H = 190;
const PAD = { l: 38, r: 10, t: 10, b: 26 };

export function Roofline({ sim }: { sim: SimulationResult }) {
  const r = sim.roofline;
  const pts = r.points.filter((p) => p.arithmeticIntensity > 0 && p.attainableTflops > 0);
  const peak = r.peakTflops || 1;
  const xsAll = [r.ridgePoint, ...pts.map((p) => p.arithmeticIntensity)].filter((x) => x > 0);
  const xMin = Math.pow(10, Math.floor(Math.log10(Math.min(...xsAll, 1)) - 0.3));
  const xMax = Math.pow(10, Math.ceil(Math.log10(Math.max(...xsAll, 10)) + 0.3));
  const ysAll = [peak, ...pts.map((p) => p.attainableTflops), r.hbmTBs * xMin];
  const yMin = Math.pow(10, Math.floor(Math.log10(Math.max(1e-3, Math.min(...ysAll)))));
  const yMax = Math.pow(10, Math.ceil(Math.log10(peak * 1.5)));
  const sx = (x: number) => PAD.l + ((Math.log10(x) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * (W - PAD.l - PAD.r);
  const sy = (y: number) => H - PAD.b - ((Math.log10(Math.max(y, yMin)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * (H - PAD.t - PAD.b);
  const roof = (x: number) => Math.min(peak, r.hbmTBs * x);
  const xTicks: number[] = [];
  for (let e = Math.log10(xMin); e <= Math.log10(xMax) + 1e-9; e++) xTicks.push(Math.pow(10, e));
  const yTicks: number[] = [];
  for (let e = Math.log10(yMin); e <= Math.log10(yMax) + 1e-9; e++) yTicks.push(Math.pow(10, e));
  const tick = (v: number) => (v >= 1000 ? `${v / 1000}k` : v >= 1 ? String(v) : String(v));
  const roofPath = `M${sx(xMin)},${sy(roof(xMin))} L${sx(r.ridgePoint)},${sy(peak)} L${sx(xMax)},${sy(peak)}`;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="lb-roofline" role="img" aria-label="Roofline plot">
      {xTicks.map((x) => (
        <g key={`x${x}`}>
          <line x1={sx(x)} x2={sx(x)} y1={PAD.t} y2={H - PAD.b} className="lb-grid" />
          <text x={sx(x)} y={H - PAD.b + 12} textAnchor="middle" className="lb-axis">
            {tick(x)}
          </text>
        </g>
      ))}
      {yTicks.map((y) => (
        <g key={`y${y}`}>
          <line x1={PAD.l} x2={W - PAD.r} y1={sy(y)} y2={sy(y)} className="lb-grid" />
          <text x={PAD.l - 4} y={sy(y) + 3} textAnchor="end" className="lb-axis">
            {tick(y)}
          </text>
        </g>
      ))}
      <text x={W - PAD.r} y={H - 2} textAnchor="end" className="lb-axis">
        FLOP / byte →
      </text>
      <text x={4} y={PAD.t + 2} className="lb-axis" transform={`rotate(90 4 ${PAD.t + 2})`}>
        TFLOP/s
      </text>
      <line x1={sx(r.ridgePoint)} x2={sx(r.ridgePoint)} y1={sy(peak)} y2={H - PAD.b} className="lb-ridge" />
      <text x={sx(r.ridgePoint) + 3} y={H - PAD.b - 4} className="lb-axis">
        ridge {r.ridgePoint.toFixed(0)}
      </text>
      <path d={roofPath} className="lb-roof" />
      {pts.map((p, i) => {
        const c = THEME.slot[p.slot] ?? '#fff';
        const x = sx(p.arithmeticIntensity);
        const y = sy(p.attainableTflops);
        return (
          <g key={i} className="lb-roof-pt">
            <circle cx={x} cy={y} r={9} fill="transparent" />
            <circle cx={x} cy={y} r={4.5} fill={c} stroke={THEME.backgroundDeep} strokeWidth={2} />
            {pts.length <= 6 && (
              <text x={x + 7} y={y - 6} className="lb-roof-label">
                {p.label}
              </text>
            )}
            <title>{`${p.label} — ${p.arithmeticIntensity.toFixed(1)} FLOP/B, ${fmtTflops(p.attainableTflops)} (${p.bound}-bound)`}</title>
          </g>
        );
      })}
    </svg>
  );
}
