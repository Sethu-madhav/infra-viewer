import { useEffect } from 'react';
import { useSim } from '@/state/sim';
import { clock } from '@/state/clock';
import { useStageTone } from '@/ui/stage';
import { STAGE_TONES } from '@/visuals/theme';
import { SceneCanvas } from './SceneCanvas';

/** Keeps the shared training clock synced with the active simulation. */
function ClockConfigurator() {
  const sim = useSim();
  useEffect(() => {
    clock.configure(sim);
  }, [sim]);
  return null;
}

/**
 * Full-bleed WebGL canvas. `data-stage` says whether the stage behind is pale or dark, so the
 * overlays drawn in the viewport (callouts, captions, tooltips, badges) pick white or dark cards
 * regardless of the HUD theme.
 */
export function Viewports() {
  const stage = useStageTone();
  return (
    <div className="lb-viewports" data-stage={STAGE_TONES[stage].light ? 'light' : 'dark'}>
      <ClockConfigurator />
      <div className="lb-viewport">
        <SceneCanvas quality="high" />
      </div>
    </div>
  );
}
