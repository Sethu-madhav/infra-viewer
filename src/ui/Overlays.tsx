import type { BottleneckKind, ZoomLevel } from '@/core/types';
import { THEME } from '@/visuals/theme';
import { registry } from '@/core/registry';
import { ZOOM_LEVELS, useStore } from '@/state/store';
import { useSim } from '@/state/sim';
import { fmtInt } from './format';
import { Icon } from './icons';
import { setGuideOpen, useGuideOpen } from './guide';
import { useLibrary } from '@/state/library';

/* ───────────────────────── Chapter status (current view, top centre) ───────────────────────── */

export const ZOOM_LABEL: Record<ZoomLevel, string> = { cluster: 'Cluster', stack: 'Model stack', layer: 'Layer', micro: 'Micro-kernel' };

/** Two-digit chapter number for a zoom level ("01" … "04"). */
export const zoomIndex = (z: ZoomLevel) => String(ZOOM_LEVELS.indexOf(z) + 1).padStart(2, '0');

/**
 * One line naming where the camera is, like a chapter heading: "● 03 · LAYER · ONE TRANSFORMER
 * BLOCK". The dot takes the colour of the dominant bottleneck, so it doubles as a status light.
 */
export function ChapterStatus() {
  const zoom = useStore((s) => s.zoom);
  const microId = useStore((s) => s.config.slots[s.microSlot].moduleId);
  const sim = useSim();
  let sub = '';
  if (zoom === 'cluster' && sim) {
    const c = sim.context.cluster;
    sub = `${fmtInt(c.gpuCount)} × ${c.accelerator.name} · ${fmtInt(sim.context.derived.nodeCount)} nodes`;
  } else if (zoom === 'stack' && sim) {
    const pp = sim.context.parallel.pp;
    sub = `${sim.context.model.nLayers} layers · ${pp} pipeline stage${pp === 1 ? '' : 's'}`;
  } else if (zoom === 'layer') {
    sub = 'One transformer block, dissected';
  } else if (zoom === 'micro') {
    sub = `${registry.get(microId)?.meta.name ?? microId}, up close`;
  }
  const dominant = sim?.bottleneck.dominant;
  return (
    <div className="lb-status" key={zoom}>
      <span
        className="lb-status-dot"
        style={dominant ? { ['--c' as string]: THEME.bottleneck[dominant] } : undefined}
        title={dominant ? `${dominant}-bound` : undefined}
      />
      <span className="lb-status-n">{zoomIndex(zoom)}</span>
      <span>{ZOOM_LABEL[zoom]}</span>
      {sub && <span className="lb-status-sub">· {sub}</span>}
    </div>
  );
}

/* ───────────────────────── Field guide (controls card) ───────────────────────── */

const MORE_KEYS: { key: string; label: string }[] = [
  { key: 'Space', label: 'Play / pause' },
  { key: 'H', label: 'Bottleneck heatmap' },
  { key: 'L', label: 'Module library' },
  { key: 'C', label: 'Compact / full labels' },
  { key: 'Esc', label: 'Reframe the view' },
];

/** In the module library, H and C don't apply; its own keys take their place. */
const LIBRARY_KEYS: { key: string; label: string }[] = [
  { key: '← →', label: 'Previous / next module' },
  { key: 'V', label: 'Sculpture / close-up' },
  { key: 'R', label: 'Turntable on / off' },
  { key: 'L', label: 'Back to your architecture' },
  { key: 'Esc', label: 'Reframe the view' },
];

export function FieldGuide() {
  const open = useGuideOpen();
  const library = useLibrary((s) => s.open);
  if (!open) return null;
  return (
    <section className="lb-guide lb-glass" aria-label="Field guide">
      <header className="lb-guide-head">
        <div>
          <div className="lb-kicker">Field guide</div>
          <h3>Find your way around the model</h3>
        </div>
        <button type="button" className="lb-icon-btn" onClick={() => setGuideOpen(false)} aria-label="Close guide" title="Close (Esc) · reopen with ?">
          <Icon name="close" />
        </button>
      </header>
      <div className="lb-guide-grid">
        <div className="lb-guide-tile">
          <span className="lb-guide-mouse" aria-hidden="true" />
          <p>
            <b>Drag &amp; scroll</b>
            Orbit and zoom; click any block to inspect it
          </p>
        </div>
        <span className="lb-guide-or">OR</span>
        <div className="lb-guide-tile">
          <span className="lb-keys" aria-hidden="true">
            {ZOOM_LEVELS.map((z, i) => (
              <span key={z} className="lb-key">
                {i + 1}
              </span>
            ))}
          </span>
          <p>
            <b>Number keys</b>
            Jump from cluster down to a single kernel
          </p>
        </div>
      </div>
      <ul className="lb-guide-more">
        {(library ? LIBRARY_KEYS : MORE_KEYS).map((k) => (
          <li key={k.key}>
            <span className="lb-key">{k.key}</span>
            {k.label}
          </li>
        ))}
      </ul>
    </section>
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
  const sim = useSim();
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
