import type { KeyboardEvent } from 'react';
import type { SimulationResult, SlotId } from '@/core/types';
import { THEME } from '@/visuals/theme';
import { fmtBytes, fmtPct, fmtSeconds, fmtTflops } from './format';
import { tone } from './theme';

/* ───────────────────────── Stacked horizontal bar ───────────────────────── */

export interface Segment {
  key: string;
  label: string;
  value: number;
  color: string;
  display: string;
}

/** The other config of an A/B pair, drawn as a slimmer bar on the same ruler. */
export interface BarCompare {
  label: string;
  segments: Segment[];
  total: number;
  marker?: number;
  markerLabel?: string;
  danger?: boolean;
}

function Bar({ segments, scale, marker, markerLabel, danger, peer = false }: { segments: Segment[]; scale: number; marker?: number; markerLabel?: string; danger?: boolean; peer?: boolean }) {
  return (
    <div className={`lb-stack-bar ${peer ? 'lb-stack-bar--peer' : ''} ${danger ? 'is-danger' : ''}`}>
      {segments
        .filter((s) => s.value > 0)
        .map((s) => (
          <div key={s.key} className="lb-stack-seg" style={{ width: `${(s.value / scale) * 100}%`, background: tone(s.color) }} title={`${s.label}: ${s.display}`} />
        ))}
      {marker !== undefined && (
        <div className="lb-stack-marker" style={{ left: `${Math.min(100, (marker / scale) * 100)}%` }} title={markerLabel}>
          <span>{markerLabel}</span>
        </div>
      )}
    </div>
  );
}

/**
 * Thin stacked bar with 2px gaps, optional capacity marker, legend with values. Given `compare`,
 * both configs share one scale: the active bar (`label`) on top, the peer's slimmer bar beneath.
 */
export function StackedBar({
  segments,
  total,
  marker,
  markerLabel,
  danger,
  label,
  compare,
}: {
  segments: Segment[];
  total: number;
  marker?: number;
  markerLabel?: string;
  danger?: boolean;
  label?: string;
  compare?: BarCompare | null;
}) {
  if (!compare) {
    const scale = Math.max(total, marker ?? 0, 1e-12);
    return (
      <div className="lb-stack">
        <Bar segments={segments} scale={scale} marker={marker} markerLabel={markerLabel} danger={danger} />
        <Legend segments={segments} />
      </div>
    );
  }
  const scale = Math.max(total, compare.total, marker ?? 0, compare.marker ?? 0, 1e-12);
  const peerMarker = compare.marker !== undefined && compare.marker !== marker ? compare.marker : undefined;
  return (
    <div className="lb-stack lb-stack--ab">
      <div className="lb-stack-row">
        <span className="lb-stack-tag">{label ?? 'A'}</span>
        <Bar segments={segments} scale={scale} marker={marker} markerLabel={markerLabel} danger={danger} />
      </div>
      <div className="lb-stack-row lb-stack-row--peer">
        <span className="lb-stack-tag">{compare.label}</span>
        <Bar segments={compare.segments} scale={scale} marker={peerMarker} markerLabel={compare.markerLabel} danger={compare.danger} peer />
      </div>
      {(markerLabel || compare.markerLabel) && (
        <div className="lb-stack-caption lb-mono">
          {markerLabel && (
            <span>
              {label ?? 'A'} {markerLabel}
            </span>
          )}
          {compare.markerLabel && compare.markerLabel !== markerLabel && (
            <span>
              {compare.label} {compare.markerLabel}
            </span>
          )}
        </div>
      )}
      <Legend segments={segments} compare={compare} label={label} />
    </div>
  );
}

function Legend({ segments, compare, label }: { segments: Segment[]; compare?: BarCompare; label?: string }) {
  return (
    <ul className="lb-legend">
      {segments.map((s) => {
        const peer = compare?.segments.find((c) => c.key === s.key);
        return (
          <li key={s.key} title={peer ? `${s.label}: ${label ?? 'A'} ${s.display} · ${compare!.label} ${peer.display}` : s.label}>
            <i style={{ background: tone(s.color) }} />
            <span>{s.label}</span>
            <b className="lb-mono">
              {s.display}
              {peer && <span className="lb-legend-peer"> / {peer.display}</span>}
            </b>
          </li>
        );
      })}
    </ul>
  );
}

interface CompareProps {
  /** The other side of an A/B pair (null / omitted when A/B is off). */
  compareSim?: SimulationResult | null;
  activeLabel?: string;
  compareLabel?: string;
}

function vramParts(sim: SimulationResult) {
  const m = sim.memory;
  const segs: Segment[] = [
    { key: 'w', label: 'Weights', value: m.weights, color: THEME.accent.cobalt, display: fmtBytes(m.weights) },
    { key: 'g', label: 'Gradients', value: m.gradients, color: THEME.accent.violet, display: fmtBytes(m.gradients) },
    { key: 'o', label: 'Optimizer', value: m.optimizer, color: THEME.accent.amber, display: fmtBytes(m.optimizer) },
    { key: 'mw', label: 'Master wts', value: m.masterWeights, color: THEME.accent.gold, display: fmtBytes(m.masterWeights) },
    { key: 'a', label: 'Activations', value: m.activations, color: THEME.accent.cyan, display: fmtBytes(m.activations) },
    { key: 'x', label: 'Overhead', value: m.overhead, color: '#5d6661', display: fmtBytes(m.overhead) },
  ];
  return { segments: segs, total: m.total, marker: m.capacity, markerLabel: `${fmtBytes(m.capacity)} HBM`, danger: m.oom };
}

export function VramBar({ sim, compareSim, activeLabel = 'A', compareLabel = 'B' }: { sim: SimulationResult } & CompareProps) {
  const a = vramParts(sim);
  return <StackedBar {...a} label={activeLabel} compare={compareSim ? { label: compareLabel, ...vramParts(compareSim) } : null} />;
}

function stepParts(sim: SimulationResult) {
  const t = sim.timing;
  const total = t.stepTimeS || 1;
  const seg = (key: string, label: string, v: number, color: string): Segment => ({ key, label, value: v, color, display: `${fmtSeconds(v)} · ${fmtPct(v / total, 0)}` });
  return {
    total,
    segments: [
      seg('c', 'Compute', t.computeS, THEME.bottleneck.compute),
      seg('m', 'Memory stall', t.memoryStallS, THEME.bottleneck.memory),
      seg('n', 'Exposed comm', t.commExposedS, THEME.bottleneck.interconnect),
      seg('b', 'Pipeline bubble', t.bubbleS, '#5d6661'),
      seg('o', 'Optimizer', t.optimizerS, THEME.accent.rose),
    ],
  };
}

export function StepBar({ sim, compareSim, activeLabel = 'A', compareLabel = 'B' }: { sim: SimulationResult } & CompareProps) {
  return <StackedBar {...stepParts(sim)} label={activeLabel} compare={compareSim ? { label: compareLabel, ...stepParts(compareSim) } : null} />;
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

const usable = (sim: SimulationResult) => sim.roofline.points.filter((p) => p.arithmeticIntensity > 0 && p.attainableTflops > 0);

export function Roofline({
  sim,
  compareSim,
  activeLabel = 'A',
  compareLabel = 'B',
  onSelectSlot,
}: { sim: SimulationResult; onSelectSlot?: (slot: SlotId) => void } & CompareProps) {
  const r = sim.roofline;
  const pts = usable(sim);
  const peak = r.peakTflops || 1;
  // The peer config (A/B on) shares the axes, so neither side's roof or points fall off the plot.
  const cr = compareSim?.roofline ?? null;
  const cpts = compareSim ? usable(compareSim) : [];
  const cpeak = cr ? cr.peakTflops || 1 : 0;
  const xsAll = [r.ridgePoint, ...pts.map((p) => p.arithmeticIntensity), ...(cr ? [cr.ridgePoint, ...cpts.map((p) => p.arithmeticIntensity)] : [])].filter((x) => x > 0);
  const xMin = Math.pow(10, Math.floor(Math.log10(Math.min(...xsAll, 1)) - 0.3));
  const xMax = Math.pow(10, Math.ceil(Math.log10(Math.max(...xsAll, 10)) + 0.3));
  const ysAll = [
    peak,
    ...pts.flatMap((p) => [p.attainableTflops, p.achievedTflops].filter((v) => v > 0)),
    r.hbmTBs * xMin,
    ...(cr ? [cpeak, cr.hbmTBs * xMin, ...cpts.flatMap((p) => [p.attainableTflops, p.achievedTflops].filter((v) => v > 0))] : []),
  ];
  const yMin = Math.pow(10, Math.floor(Math.log10(Math.max(1e-3, Math.min(...ysAll)))));
  const yMax = Math.pow(10, Math.ceil(Math.log10(Math.max(peak, cpeak) * 1.5)));
  const sx = (x: number) => PAD.l + ((Math.log10(x) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * (W - PAD.l - PAD.r);
  const sy = (y: number) => H - PAD.b - ((Math.log10(Math.max(y, yMin)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * (H - PAD.t - PAD.b);
  const roof = (x: number) => Math.min(peak, r.hbmTBs * x);
  const xTicks: number[] = [];
  for (let e = Math.log10(xMin); e <= Math.log10(xMax) + 1e-9; e++) xTicks.push(Math.pow(10, e));
  const yTicks: number[] = [];
  for (let e = Math.log10(yMin); e <= Math.log10(yMax) + 1e-9; e++) yTicks.push(Math.pow(10, e));
  const tick = (v: number) => (v >= 1000 ? `${v / 1000}k` : v >= 1 ? String(v) : String(v));
  // Points that land on the same pixel (e.g. every elementwise op) share one marker and label.
  type Placed = { p: (typeof pts)[number]; names: string[]; x: number; yCeil: number; yAch: number; ly: number; left: boolean };
  const placed: Placed[] = [];
  for (const p of pts) {
    const x = sx(p.arithmeticIntensity);
    const yAch = sy(Math.max(p.achievedTflops, yMin));
    const twin = placed.find((q) => Math.abs(q.x - x) < 3 && Math.abs(q.yAch - yAch) < 3);
    if (twin) twin.names.push(p.label);
    else placed.push({ p, names: [p.label], x, yCeil: sy(p.attainableTflops), yAch, ly: 0, left: x > W * 0.62 });
  }
  placed.sort((u, v) => u.yAch - v.yAch);
  // Labels sit beside the achieved dot (left of it near the right edge); nudge down on overlap.
  placed.forEach((q, i) => {
    q.ly = q.yAch + 3;
    for (let j = 0; j < i; j++) {
      const o = placed[j]!;
      if (o.left === q.left && Math.abs(o.x - q.x) < 70 && q.ly - o.ly < 10) q.ly = o.ly + 10;
    }
  });
  const roofPath = `M${sx(xMin)},${sy(roof(xMin))} L${sx(r.ridgePoint)},${sy(peak)} L${sx(xMax)},${sy(peak)}`;
  const peerRoofPath = cr
    ? `M${sx(xMin)},${sy(Math.min(cpeak, cr.hbmTBs * xMin))} L${sx(Math.max(xMin, cr.ridgePoint))},${sy(Math.min(cpeak, cr.hbmTBs * Math.max(xMin, cr.ridgePoint)))} L${sx(xMax)},${sy(cpeak)}`
    : '';
  // Peer points, matched to the active point of the same label (else slot) for the A→B connectors.
  const peers = cpts.map((p) => {
    const match = pts.find((q) => q.label === p.label) ?? pts.find((q) => q.slot === p.slot);
    return { p, x: sx(p.arithmeticIntensity), y: sy(Math.max(p.achievedTflops, yMin)), to: match ? { x: sx(match.arithmeticIntensity), y: sy(Math.max(match.achievedTflops, yMin)) } : null };
  });
  const activate = (slot: SlotId) => (e: KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onSelectSlot?.(slot);
    }
  };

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
      {cr && <path d={peerRoofPath} className="lb-roof lb-roof--peer" />}
      <path d={roofPath} className="lb-roof" />
      {peers.map(({ p, x, y, to }, i) => {
        const c = THEME.slot[p.slot] ?? '#fff';
        return (
          <g key={`peer${i}`} className="lb-roof-peer">
            {to && (Math.abs(to.x - x) > 2 || Math.abs(to.y - y) > 2) && <line x1={x} y1={y} x2={to.x} y2={to.y} className="lb-roof-link" style={{ stroke: tone(c) }} />}
            <circle cx={x} cy={y} r={4} fill="none" style={{ stroke: tone(c) }} strokeWidth={1.4} strokeDasharray="2 1.5" opacity={0.55} />
            <title>{`${compareLabel}: ${p.label} — ${p.arithmeticIntensity.toFixed(1)} FLOP/B · achieved ${fmtTflops(p.achievedTflops)} of ${fmtTflops(p.attainableTflops)} ceiling (${p.bound}-bound)`}</title>
          </g>
        );
      })}
      {placed.map(({ p, names, x, yCeil, yAch, ly, left }, i) => {
        const c = THEME.slot[p.slot] ?? '#fff';
        const frac = p.attainableTflops > 0 ? p.achievedTflops / p.attainableTflops : 0;
        return (
          <g
            key={i}
            className={`lb-roof-pt ${onSelectSlot ? 'is-link' : ''}`}
            {...(onSelectSlot ? { role: 'button', tabIndex: 0, onClick: () => onSelectSlot(p.slot), onKeyDown: activate(p.slot), 'aria-label': `Show ${p.label} in 3D` } : {})}
          >
            {/* ceiling (hollow) → achieved (filled): the gap is time lost to overheads */}
            <line x1={x} x2={x} y1={yCeil} y2={yAch} style={{ stroke: tone(c) }} className="lb-roof-gap" />
            <circle cx={x} cy={yCeil} r={3.5} fill="none" style={{ stroke: tone(c) }} strokeWidth={1.4} opacity={0.75} />
            <circle cx={x} cy={yAch} r={9} fill="transparent" />
            <circle cx={x} cy={yAch} r={4.5} style={{ fill: tone(c), stroke: 'var(--surface)' }} strokeWidth={2} />
            <text x={left ? x - 7 : x + 7} y={ly} textAnchor={left ? 'end' : 'start'} className="lb-roof-label">
              {names.length > 1 ? `${names[0]} +${names.length - 1}` : p.label}{' '}
              <tspan className="lb-roof-frac">{Math.round(frac * 100)}%</tspan>
            </text>
            <title>{`${cr ? `${activeLabel}: ` : ''}${names.join(', ')} — ${p.arithmeticIntensity.toFixed(1)} FLOP/B · achieved ${fmtTflops(p.achievedTflops)} of ${fmtTflops(p.attainableTflops)} ceiling (${p.bound}-bound)`}</title>
          </g>
        );
      })}
      <g className="lb-roof-key" transform={`translate(${PAD.l + 6}, ${PAD.t + 8})`}>
        <circle cx={0} cy={0} r={3} fill="none" stroke="currentColor" strokeWidth={1.2} />
        <text x={6} y={3} className="lb-axis">ceiling</text>
        <circle cx={48} cy={0} r={3.5} fill="currentColor" />
        <text x={55} y={3} className="lb-axis">achieved</text>
        {cr && (
          <>
            <line x1={104} x2={116} y1={0} y2={0} stroke="currentColor" strokeWidth={1.5} />
            <text x={119} y={3} className="lb-axis">
              {activeLabel}
            </text>
            <line x1={134} x2={146} y1={0} y2={0} stroke="currentColor" strokeWidth={1.5} strokeDasharray="3 2" />
            <circle cx={153} cy={0} r={3} fill="none" stroke="currentColor" strokeWidth={1.2} strokeDasharray="2 1.5" />
            <text x={159} y={3} className="lb-axis">
              {compareLabel}
            </text>
          </>
        )}
      </g>
    </svg>
  );
}
