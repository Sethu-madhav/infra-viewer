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

function Bar({ segments, scale, marker, markerLabel, danger }: { segments: Segment[]; scale: number; marker?: number; markerLabel?: string; danger?: boolean }) {
  return (
    <div className={`lb-stack-bar ${danger ? 'is-danger' : ''}`}>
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

/** Thin stacked bar with 2px gaps, optional capacity marker, and legend with values. */
export function StackedBar({
  segments,
  total,
  marker,
  markerLabel,
  danger,
  oneColumn,
}: {
  segments: Segment[];
  total: number;
  marker?: number;
  markerLabel?: string;
  danger?: boolean;
  /** One legend row per segment, for long labels or values that would truncate in two columns. */
  oneColumn?: boolean;
}) {
  const scale = Math.max(total, marker ?? 0, 1e-12);
  return (
    <div className="lb-stackchart">
      <Bar segments={segments} scale={scale} marker={marker} markerLabel={markerLabel} danger={danger} />
      <Legend segments={segments} oneColumn={oneColumn} />
    </div>
  );
}

function Legend({ segments, oneColumn }: { segments: Segment[]; oneColumn?: boolean }) {
  return (
    <ul className={`lb-legend ${oneColumn ? 'is-one-col' : ''}`}>
      {segments.map((s) => (
        <li key={s.key} title={s.label}>
          <i style={{ background: tone(s.color) }} />
          <span>{s.label}</span>
          <b className="lb-mono">{s.display}</b>
        </li>
      ))}
    </ul>
  );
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

export function VramBar({ sim }: { sim: SimulationResult }) {
  return <StackedBar {...vramParts(sim)} />;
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

export function StepBar({ sim }: { sim: SimulationResult }) {
  return <StackedBar {...stepParts(sim)} oneColumn />;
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

export function Roofline({ sim, onSelectSlot }: { sim: SimulationResult; onSelectSlot?: (slot: SlotId) => void }) {
  const r = sim.roofline;
  const pts = usable(sim);
  const peak = r.peakTflops || 1;
  const xsAll = [r.ridgePoint, ...pts.map((p) => p.arithmeticIntensity)].filter((x) => x > 0);
  const xMin = Math.pow(10, Math.floor(Math.log10(Math.min(...xsAll, 1)) - 0.3));
  const xMax = Math.pow(10, Math.ceil(Math.log10(Math.max(...xsAll, 10)) + 0.3));
  const ysAll = [peak, ...pts.flatMap((p) => [p.attainableTflops, p.achievedTflops].filter((v) => v > 0)), r.hbmTBs * xMin];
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
  // Labels sit beside their achieved dot. Each tries a few slots (right, left, then stepped below)
  // and takes the first that stays inside the plot and clears every earlier label and every dot.
  const labelText = (q: Placed) => `${q.names.length > 1 ? `${q.names[0]} +${q.names.length - 1}` : q.p.label} ${Math.round((q.p.attainableTflops > 0 ? q.p.achievedTflops / q.p.attainableTflops : 0) * 100)}%`;
  type Box = { x0: number; x1: number; y0: number; y1: number };
  const hit = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  const dots: Box[] = placed.flatMap((q) => [
    { x0: q.x - 5, x1: q.x + 5, y0: q.yAch - 5, y1: q.yAch + 5 },
    { x0: q.x - 4, x1: q.x + 4, y0: q.yCeil - 4, y1: q.yCeil + 4 },
  ]);
  dots.push({ x0: PAD.l, x1: PAD.l + 125, y0: PAD.t, y1: PAD.t + 14 }); // ceiling/achieved key
  // The roof and the ridge line: crossing them is allowed, but costs more than a clear slot.
  const lines: Box[] = [{ x0: sx(r.ridgePoint) - 1, x1: sx(r.ridgePoint) + 1, y0: sy(peak), y1: H - PAD.b }];
  for (let px = PAD.l; px <= W - PAD.r; px += 3) {
    const xv = Math.pow(10, Math.log10(xMin) + ((px - PAD.l) / (W - PAD.l - PAD.r)) * (Math.log10(xMax) - Math.log10(xMin)));
    const py = sy(roof(xv));
    lines.push({ x0: px - 1.5, x1: px + 1.5, y0: py - 1.5, y1: py + 1.5 });
  }
  const taken: Box[] = [];
  type Seg = [number, number, number, number];
  const leaders: Seg[] = [];
  const cross = ([a, b, c, d]: Seg, [e, f, g, h]: Seg) => {
    const o = (px: number, py: number, qx: number, qy: number, rx: number, ry: number) => Math.sign((qx - px) * (ry - py) - (qy - py) * (rx - px));
    return o(a, b, c, d, e, f) !== o(a, b, c, d, g, h) && o(e, f, g, h, a, b) !== o(e, f, g, h, c, d);
  };
  const leaderFor = (q: Placed, left: boolean, ly: number): Seg | undefined => (Math.abs(ly - 3 - q.yAch) > 6 ? [q.x, q.yAch, left ? q.x - 6 : q.x + 6, ly - 3] : undefined);
  const count = (bs: Box[], b: Box) => bs.reduce((n, t) => n + (hit(t, b) ? 1 : 0), 0);
  // Candidate slots: beside the dot, then stepped above and below it, on either side. Each slot is
  // scored (overlapping a label is worst, then a dot, then a line, then distance from the dot).
  const offsets = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, 6];
  for (const q of placed) {
    const w = labelText(q).length * 5.6;
    const boxFor = (left: boolean, ly: number): Box => (left ? { x0: q.x - 7 - w, x1: q.x - 7, y0: ly - 8, y1: ly + 2 } : { x0: q.x + 7, x1: q.x + 7 + w, y0: ly - 8, y1: ly + 2 });
    const preferLeft = q.x > W * 0.62;
    let best = { left: preferLeft, ly: q.yAch + 3, cost: Infinity };
    for (const step of offsets) {
      for (const left of [preferLeft, !preferLeft]) {
        const ly = q.yAch + 3 + step * 10;
        const b = boxFor(left, ly);
        if (b.x0 < PAD.l || b.x1 > W - PAD.r || b.y0 < PAD.t || b.y1 > H - PAD.b) continue;
        const lead = leaderFor(q, left, ly);
        const tangles = lead ? leaders.filter((l) => cross(l, lead)).length + taken.filter((t) => cross(lead, [t.x0, t.y0, t.x1, t.y1]) || cross(lead, [t.x0, t.y1, t.x1, t.y0])).length : 0;
        const cost = 1000 * count(taken, b) + 300 * tangles + 100 * count(dots, b) + 5 * count(lines, b) + Math.abs(step) * 3 + (left === preferLeft ? 0 : 1);
        if (cost < best.cost) best = { left, ly, cost };
      }
    }
    q.left = best.left;
    q.ly = best.ly;
    taken.push(boxFor(q.left, q.ly));
    const lead = leaderFor(q, q.left, q.ly);
    if (lead) leaders.push(lead);
  }
  const roofPath = `M${sx(xMin)},${sy(roof(xMin))} L${sx(r.ridgePoint)},${sy(peak)} L${sx(xMax)},${sy(peak)}`;
  const activate = (slot: SlotId) => (e: KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onSelectSlot?.(slot);
    }
  };

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="lb-roofline" role="img" aria-label="Roofline plot">
      {xTicks.map((x, i) => (
        <g key={`x${x}`}>
          <line x1={sx(x)} x2={sx(x)} y1={PAD.t} y2={H - PAD.b} className="lb-grid" />
          {/* Edge ticks anchor inward so they are not clipped by the viewBox. */}
          <text x={sx(x)} y={H - PAD.b + 12} textAnchor={i === xTicks.length - 1 ? 'end' : 'middle'} className="lb-axis">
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
      <text x={(PAD.l + W - PAD.r) / 2} y={H - 2} textAnchor="middle" className="lb-axis">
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
            {Math.abs(ly - 3 - yAch) > 6 && <line x1={x} y1={yAch} x2={left ? x - 6 : x + 6} y2={ly - 3} className="lb-roof-leader" />}
            <text x={left ? x - 7 : x + 7} y={ly} textAnchor={left ? 'end' : 'start'} className="lb-roof-label">
              {names.length > 1 ? `${names[0]} +${names.length - 1}` : p.label}{' '}
              <tspan className="lb-roof-frac">{Math.round(frac * 100)}%</tspan>
            </text>
            <title>{`${names.join(', ')} — ${p.arithmeticIntensity.toFixed(1)} FLOP/B · achieved ${fmtTflops(p.achievedTflops)} of ${fmtTflops(p.attainableTflops)} ceiling (${p.bound}-bound)`}</title>
          </g>
        );
      })}
      <g className="lb-roof-key" transform={`translate(${PAD.l + 6}, ${PAD.t + 8})`}>
        <circle cx={0} cy={0} r={3} fill="none" stroke="currentColor" strokeWidth={1.2} />
        <text x={6} y={3} className="lb-axis">ceiling</text>
        <circle cx={60} cy={0} r={3.5} fill="currentColor" />
        <text x={67} y={3} className="lb-axis">achieved</text>
      </g>
    </svg>
  );
}
