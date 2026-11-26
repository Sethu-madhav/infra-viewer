import { useEffect, useRef } from 'react';
import { THEME } from '@/visuals/theme';
import { MICRO_SLOTS, SPEEDS, ZOOM_LEVELS, useStore } from '@/state/store';
import { useSim } from '@/state/sim';
import { PHASES, clock, phaseFractions } from '@/state/clock';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { fmtInt, fmtSeconds } from './format';
import { Icon } from './icons';
import { tone } from './theme';
import { ZOOM_LABEL, zoomIndex } from './Overlays';
const PHASE_LABEL = { forward: 'Forward', loss: 'Loss', backward: 'Backward', sync: 'Grad sync' } as const;

function Scrubber() {
  const activeSide = useStore((s) => s.activeSide);
  const abMode = useStore((s) => s.abMode);
  const sim = useSim(activeSide);
  const fr = phaseFractions(sim);
  const trackRef = useRef<HTMLDivElement>(null);
  const headRef = useRef<HTMLDivElement>(null);
  const headBRef = useRef<HTMLDivElement>(null);
  const stepRef = useRef<HTMLSpanElement>(null);
  const phaseRef = useRef<HTMLSpanElement>(null);
  const sideRef = useRef(activeSide);
  sideRef.current = activeSide;
  const showB = abMode !== 'off';

  // Ref-driven HUD updates: no React renders per frame.
  useEffect(() => {
    let raf = 0;
    let lastText = '';
    const out = { phase: 'forward' as (typeof PHASES)[number], phaseT: 0, stepT: 0, stepIndex: 0 };
    const loop = () => {
      const side = sideRef.current;
      clock.phaseInto(side, out);
      if (headRef.current) headRef.current.style.left = `${clock.sides.a.stepT * 100}%`;
      if (headBRef.current) headBRef.current.style.left = `${clock.sides.b.stepT * 100}%`;
      const a = clock.sides.a.stepIndex;
      const b = clock.sides.b.stepIndex;
      const txt = showB ? `A ${fmtInt(a)} · B ${fmtInt(b)}` : fmtInt(a);
      if (txt !== lastText && stepRef.current) {
        stepRef.current.textContent = txt;
        lastText = txt;
      }
      if (phaseRef.current && phaseRef.current.dataset.phase !== out.phase) {
        phaseRef.current.dataset.phase = out.phase;
        phaseRef.current.textContent = PHASE_LABEL[out.phase];
        phaseRef.current.style.color = tone(THEME.phase[out.phase]);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [showB]);

  const scrub = (clientX: number) => {
    const el = trackRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    clock.scrubTo((clientX - r.left) / r.width);
  };

  return (
    <div className="lb-scrub-wrap">
      <div className="lb-scrub-meta">
        <span className="lb-kicker">Step</span>
        <span ref={stepRef} className="lb-mono lb-step">
          0
        </span>
        <span ref={phaseRef} className="lb-phase-name">
          Forward
        </span>
        <span className="lb-muted lb-mono lb-hide-sm">{sim ? `${fmtSeconds(sim.timing.stepTimeS)} / step (real)` : 'sim pending'}</span>
      </div>
      <div
        ref={trackRef}
        className="lb-scrub"
        role="slider"
        aria-label="Training phase scrubber"
        aria-valuemin={0}
        aria-valuemax={1}
        tabIndex={0}
        onPointerDown={(e) => {
          (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
          useStore.getState().setPlaying(false);
          scrub(e.clientX);
        }}
        onPointerMove={(e) => {
          if (e.buttons & 1) scrub(e.clientX);
        }}
      >
        {PHASES.map((p, i) => (
          <div key={p} className="lb-scrub-seg" style={{ flexGrow: fr[i], ['--c' as string]: THEME.phase[p] }} title={`${PHASE_LABEL[p]} · ${sim ? fmtSeconds(sim.timing.phases[p]) : '—'}`}>
            <span>{fr[i]! > 0.09 ? PHASE_LABEL[p] : ''}</span>
          </div>
        ))}
        <div ref={headRef} className="lb-scrub-head" />
        {showB && <div ref={headBRef} className="lb-scrub-head lb-scrub-head--b" />}
      </div>
    </div>
  );
}

function MicroChips() {
  const microSlot = useStore((s) => s.microSlot);
  const setMicroSlot = useStore((s) => s.setMicroSlot);
  const config = useStore((s) => s.configs[s.activeSide]);
  return (
    <div className="lb-seg lb-seg--sm" aria-label="Micro-kernel subject">
      {MICRO_SLOTS.map((s) => {
        const mod = registry.get(config.slots[s].moduleId);
        return (
          <button type="button" key={s} className={microSlot === s ? 'is-on' : ''} onClick={() => setMicroSlot(s)} title={SLOTS.find((d) => d.id === s)!.label} disabled={!!mod && !mod.createMicroGeometry}>
            {mod?.meta.shortName ?? s}
          </button>
        );
      })}
    </div>
  );
}

/** Bottom timeline: transport, phase scrubber, speed, zoom selector, heatmap toggle. */
export function Timeline() {
  const playing = useStore((s) => s.playing);
  const togglePlay = useStore((s) => s.togglePlay);
  const speed = useStore((s) => s.speed);
  const setSpeed = useStore((s) => s.setSpeed);
  const zoom = useStore((s) => s.zoom);
  const setZoom = useStore((s) => s.setZoom);
  const heatmap = useStore((s) => s.heatmap);
  const toggleHeatmap = useStore((s) => s.toggleHeatmap);

  return (
    <footer className="lb-timeline lb-glass">
      <div className="lb-transport">
        <button type="button" className={`lb-play ${playing ? 'is-playing' : ''}`} onClick={togglePlay} aria-label={playing ? 'Pause (Space)' : 'Play (Space)'} title="Play / pause (Space)">
          <Icon name={playing ? 'pause' : 'play'} size={18} />
        </button>
        <button type="button" className="lb-icon-btn" onClick={() => clock.reset()} title="Reset step counter">
          <Icon name="reset" />
        </button>
        <label className="lb-speed" title="Speed multiplier">
          <select className="lb-select lb-select--bare" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </label>
      </div>
      <Scrubber />
      <div className="lb-timeline-right">
        <nav className="lb-chapters" role="radiogroup" aria-label="Zoom level">
          {ZOOM_LEVELS.map((z, i) => (
            <button
              type="button"
              role="radio"
              aria-checked={zoom === z}
              aria-label={ZOOM_LABEL[z]}
              key={z}
              className={`lb-chapter ${zoom === z ? 'is-on' : ''}`}
              onClick={() => setZoom(z)}
              title={`${ZOOM_LABEL[z]} (${i + 1})`}
            >
              <i aria-hidden="true" />
              <span className="lb-chapter-n" aria-hidden="true">
                {zoomIndex(z)}
              </span>
              <span className="lb-hide-md" aria-hidden="true">
                {ZOOM_LABEL[z]}
              </span>
            </button>
          ))}
        </nav>
        {zoom === 'micro' && <MicroChips />}
        <button type="button" className={`lb-btn lb-heat-btn ${heatmap ? 'is-on' : ''}`} onClick={toggleHeatmap} title="Bottleneck heatmap (H)">
          <Icon name="flame" />
          <span className="lb-hide-sm">Heatmap</span>
        </button>
      </div>
    </footer>
  );
}
