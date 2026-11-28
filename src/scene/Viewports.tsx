import { useEffect } from 'react';
import { useStore } from '@/state/store';
import { useSim } from '@/state/sim';
import { clock } from '@/state/clock';
import { fmtSeconds } from '@/ui/format';
import { useStageTone } from '@/ui/stage';
import { STAGE_TONES } from '@/visuals/theme';
import { SceneCanvas } from './SceneCanvas';

/** Keeps the shared training clock normalised against both sims (A/B share one reference). */
function ClockConfigurator() {
  const simA = useSim('a');
  const simB = useSim('b');
  const abMode = useStore((s) => s.abMode);
  useEffect(() => {
    clock.configure(simA, simB, abMode !== 'off');
  }, [simA, simB, abMode]);
  return null;
}

function SideBadge({ side }: { side: 'a' | 'b' }) {
  const name = useStore((s) => s.configs[side].name);
  const active = useStore((s) => s.activeSide === side);
  const setActiveSide = useStore((s) => s.setActiveSide);
  const sim = useSim(side);
  return (
    <button type="button" className={`lb-viewport-badge lb-viewport-badge--${side} ${active ? 'is-active' : ''}`} aria-pressed={active} onClick={() => setActiveSide(side)}>
      <b className="lb-side-tag">{side.toUpperCase()}</b>
      <span>{name}</span>
      {sim && <span className="lb-mono lb-muted">{fmtSeconds(sim.timing.stepTimeS)}/step</span>}
    </button>
  );
}

/**
 * One full-bleed canvas, or two side-by-side canvases (synced camera + shared clock) in split mode.
 * `data-stage` says whether the stage behind is pale or dark, so the overlays drawn in the viewport
 * (callouts, captions, tooltips, badges) pick white or dark cards regardless of the HUD theme.
 */
export function Viewports() {
  const abMode = useStore((s) => s.abMode);
  const activeSide = useStore((s) => s.activeSide);
  const stage = useStageTone();
  const split = abMode === 'split';
  return (
    <div className={`lb-viewports ${split ? 'is-split' : ''}`} data-stage={STAGE_TONES[stage].light ? 'light' : 'dark'}>
      <ClockConfigurator />
      <div key="a" className={`lb-viewport ${split && activeSide === 'a' ? 'is-active' : ''}`}>
        <SceneCanvas side="a" ghostB={abMode === 'ghost'} quality={split ? 'low' : 'high'} />
        {abMode !== 'off' && <SideBadge side="a" />}
        {abMode === 'ghost' && <div className="lb-ghost-note">B shown as translucent ghost</div>}
      </div>
      {split && (
        <div key="b" className={`lb-viewport ${activeSide === 'b' ? 'is-active' : ''}`}>
          <SceneCanvas side="b" quality="low" />
          <SideBadge side="b" />
        </div>
      )}
    </div>
  );
}
