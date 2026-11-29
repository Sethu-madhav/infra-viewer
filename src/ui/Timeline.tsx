import { useEffect, useMemo, useRef } from 'react';
import { THEME } from '@/visuals/theme';
import { MICRO_SLOTS, SPEEDS, useStore } from '@/state/store';
import { useSim } from '@/state/sim';
import { PHASES, clock, phaseFractions } from '@/state/clock';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { fmtInt, fmtSeconds } from './format';
import { Appearance } from './Appearance';
import { Icon } from './icons';
import { tone } from './theme';
import { phaseNarration } from './narration';
import { useLibrary } from '@/state/library';

const PHASE_LABEL = { forward: 'Forward', loss: 'Loss', backward: 'Backward', sync: 'Grad sync' } as const;

function Scrubber() {
  const sim = useSim();
  const fr = phaseFractions(sim);
  const trackRef = useRef<HTMLDivElement>(null);
  const headRef = useRef<HTMLDivElement>(null);
  const stepRef = useRef<HTMLSpanElement>(null);
  const phaseRef = useRef<HTMLSpanElement>(null);
  const phaseDotRef = useRef<HTMLSpanElement>(null);
  const narrationRef = useRef<HTMLSpanElement>(null);
  const zoom = useStore((s) => s.zoom);
  const microSlot = useStore((s) => s.microSlot);
  const config = useStore((s) => s.config);
  // The four phase lines are built once per config / zoom; the RAF loop only swaps text.
  const narration = useMemo(
    () => Object.fromEntries(PHASES.map((p) => [p, phaseNarration(p, zoom, microSlot, config, sim)])) as Record<(typeof PHASES)[number], string>,
    [zoom, microSlot, config, sim],
  );
  const narrationTable = useRef(narration);
  const library = useLibrary((s) => s.open);
  narrationTable.current = narration;

  // Ref-driven HUD updates: no React renders per frame.
  useEffect(() => {
    let raf = 0;
    let lastText = '';
    const out = { phase: 'forward' as (typeof PHASES)[number], phaseT: 0, stepT: 0, stepIndex: 0 };
    const loop = () => {
      clock.phaseInto(out);
      if (headRef.current) headRef.current.style.left = `${clock.stepT * 100}%`;
      const txt = fmtInt(clock.stepIndex);
      if (txt !== lastText && stepRef.current) {
        stepRef.current.textContent = txt;
        lastText = txt;
      }
      if (phaseRef.current && phaseRef.current.dataset.phase !== out.phase) {
        phaseRef.current.dataset.phase = out.phase;
        phaseRef.current.textContent = PHASE_LABEL[out.phase];
      }
      // Ink text beside a sphere in the phase colour, since pale phase hues fail contrast as text.
      // The sphere keeps its own marker: a React re-render must not leave it on a stale phase.
      const dot = phaseDotRef.current;
      if (dot && dot.dataset.phase !== out.phase) {
        dot.dataset.phase = out.phase;
        dot.style.setProperty('--c', THEME.phase[out.phase]);
      }
      const say = narrationRef.current;
      const line = narrationTable.current[out.phase];
      if (say && say.textContent !== line) {
        say.textContent = line;
        say.title = line;
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const scrub = (clientX: number) => {
    const el = trackRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    clock.scrubTo((clientX - r.left) / r.width);
  };

  const label = (p: (typeof PHASES)[number], f: number) => (f > 0.16 && sim ? `${PHASE_LABEL[p]} ${fmtSeconds(sim.timing.phases[p])}` : f > 0.07 ? PHASE_LABEL[p] : '');

  return (
    <>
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
        onKeyDown={(e) => {
          const st = useStore.getState();
          const step = (dir: number) => {
            st.setPlaying(false);
            clock.scrubTo(clock.stepT + dir * (e.shiftKey ? 0.1 : 0.02));
          };
          switch (e.key) {
            case 'ArrowLeft':
              step(-1);
              break;
            case 'ArrowRight':
              step(1);
              break;
            case 'Home':
              st.setPlaying(false);
              clock.scrubTo(0);
              break;
            case 'End':
              st.setPlaying(false);
              clock.scrubTo(0.999);
              break;
            case ' ':
            case 'Enter':
              st.togglePlay();
              break;
            default:
              return;
          }
          e.preventDefault();
          e.stopPropagation();
        }}
      >
        {/* A thick bar in the phase colours with each phase named under its segment. */}
        <div className="lb-scrub-bar">
          {PHASES.map((p, i) => (
            <div key={p} className="lb-scrub-seg" style={{ flexGrow: fr[i], background: tone(THEME.phase[p]) }} title={`${PHASE_LABEL[p]} · ${sim ? fmtSeconds(sim.timing.phases[p]) : '—'}`} />
          ))}
        </div>
        <div className="lb-scrub-labels" aria-hidden="true">
          {PHASES.map((p, i) => (
            <span key={p} style={{ flexGrow: fr[i] }}>
              {label(p, fr[i]!)}
            </span>
          ))}
        </div>
        <div ref={headRef} className="lb-scrub-head" />
      </div>
      <div className="lb-scrub-meta">
        <div className="lb-scrub-step">
          <span className="lb-kicker">Step</span>
          <span ref={stepRef} className="lb-mono lb-step">
            0
          </span>
        </div>
        <div className="lb-scrub-phase">
          <span ref={phaseDotRef} className="lb-dot" />
          {/* Invisible copies of every phase name hold the box at the widest one, so the
              scrubber beside it keeps one length as the phase text swaps. */}
          <span className="lb-stack">
            {PHASES.map((p) => (
              <span key={p} className="lb-phase-name lb-stack-sizer" aria-hidden="true">
                {PHASE_LABEL[p]}
              </span>
            ))}
            <span ref={phaseRef} className="lb-phase-name">
              Forward
            </span>
          </span>
          <span className="lb-muted lb-mono lb-hide-sm">{sim ? `${fmtSeconds(sim.timing.stepTimeS)} / step` : 'sim pending'}</span>
        </div>
        {/* The narration describes the architecture, so it stays out of the module library.
            Like the phase name, it is sized to the longest of the four phase lines. */}
        {!library && (
          <span className="lb-phase-narration lb-hide-md">
            <span className="lb-stack">
              {PHASES.map((p) => (
                <span key={p} className="lb-stack-sizer" aria-hidden="true">
                  {narration[p]}
                </span>
              ))}
              <span ref={narrationRef} aria-live="off" />
            </span>
          </span>
        )}
      </div>
    </>
  );
}

function MicroChips() {
  const microSlot = useStore((s) => s.microSlot);
  const setMicroSlot = useStore((s) => s.setMicroSlot);
  const config = useStore((s) => s.config);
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

/** Bottom timeline: reset and speed, phase scrubber, micro-kernel subject, heatmap, theme and stage. */
export function Timeline() {
  const speed = useStore((s) => s.speed);
  const setSpeed = useStore((s) => s.setSpeed);
  const zoom = useStore((s) => s.zoom);
  const heatmap = useStore((s) => s.heatmap);
  const toggleHeatmap = useStore((s) => s.toggleHeatmap);
  const labelsCompact = useStore((s) => s.labelsCompact);
  const toggleLabels = useStore((s) => s.toggleLabelsCompact);
  const playing = useStore((s) => s.playing);
  const togglePlay = useStore((s) => s.togglePlay);
  const library = useLibrary((s) => s.open);

  return (
    <footer className="lb-timeline lb-glass">
      <div className="lb-transport">
        <button type="button" className="lb-icon-btn lb-play-btn" onClick={togglePlay} title={playing ? 'Pause (Space)' : 'Play (Space)'} aria-label={playing ? 'Pause' : 'Play'} aria-pressed={playing}>
          <Icon name={playing ? 'pause' : 'play'} />
        </button>
        <button type="button" className="lb-icon-btn" onClick={() => clock.reset()} title="Reset step counter" aria-label="Reset step counter">
          <Icon name="reset" />
        </button>
        <label className="lb-speed" title="Speed multiplier">
          <select className="lb-select lb-select--bare" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Speed multiplier">
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="lb-scrub-wrap">
        <Scrubber />
      </div>
      <div className="lb-timeline-right">
        {zoom === 'micro' && !library && <MicroChips />}
        {zoom === 'layer' && !library && (
          <button
            type="button"
            className={`lb-btn lb-toggle-btn ${labelsCompact ? 'is-on' : ''}`}
            aria-pressed={labelsCompact}
            onClick={toggleLabels}
            title={labelsCompact ? 'Show full labels (C)' : 'Collapse labels to module names (C)'}
          >
            <Icon name="tag" />
            <span className="lb-hide-sm">Compact labels</span>
          </button>
        )}
        {!library && (
          <button type="button" className={`lb-btn lb-heat-btn ${heatmap ? 'is-on' : ''}`} aria-pressed={heatmap} onClick={toggleHeatmap} title="Bottleneck heatmap (H)">
            <Icon name="flame" />
            <span className="lb-hide-sm">Heatmap</span>
          </button>
        )}
        <span className="lb-divider" />
        <Appearance />
      </div>
    </footer>
  );
}
