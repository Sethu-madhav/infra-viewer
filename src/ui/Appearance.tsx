import { useRef, type CSSProperties, type KeyboardEvent } from 'react';
import { STAGE_TONES } from '@/visuals/theme';
import { Icon } from './icons';
import { STAGE_CHOICES, resolveStage, setStageChoice, useStageChoice, type StageChoice } from './stage';
import { setThemeMode, useThemeMode } from './theme';

/**
 * Stage colour picker: one clay sphere per stage tone. A radio group with a roving tab stop, so
 * Tab enters once and the arrow keys move (and select) like native radios.
 */
function StagePicker() {
  const choice = useStageChoice();
  const mode = useThemeMode();
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const move = (e: KeyboardEvent, i: number) => {
    const step = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const j = (i + step + STAGE_CHOICES.length) % STAGE_CHOICES.length;
    setStageChoice(STAGE_CHOICES[j]!);
    refs.current[j]?.focus();
  };
  const name = (c: StageChoice) => (c === 'auto' ? `Auto (${STAGE_TONES[resolveStage(c, mode)].label.toLowerCase()}, follows theme)` : STAGE_TONES[c].label);
  return (
    <div className="lb-swatches" role="radiogroup" aria-label="Stage colour">
      {STAGE_CHOICES.map((c, i) => {
        const on = c === choice;
        return (
          <button
            type="button"
            role="radio"
            aria-checked={on}
            aria-label={name(c)}
            title={`Stage: ${name(c)}`}
            key={c}
            ref={(el) => {
              refs.current[i] = el;
            }}
            tabIndex={on ? 0 : -1}
            className={`lb-swatch ${c === 'auto' ? 'lb-swatch--auto' : ''} ${on ? 'is-on' : ''}`}
            // Auto shows both tones it switches between, split on the diagonal.
            style={(c === 'auto' ? { ['--c' as string]: STAGE_TONES.sky.swatch, ['--c2' as string]: STAGE_TONES.night.swatch } : { ['--c' as string]: STAGE_TONES[c].swatch }) as CSSProperties}
            onClick={() => setStageChoice(c)}
            onKeyDown={(e) => move(e, i)}
          />
        );
      })}
    </div>
  );
}

/** HUD theme toggle beside the stage swatches: the two viewing preferences live together. */
export function Appearance() {
  const themeMode = useThemeMode();
  const nextTheme = themeMode === 'dark' ? 'light' : 'dark';
  return (
    <div className="lb-appearance">
      <button type="button" className="lb-icon-btn" onClick={() => setThemeMode(nextTheme)} title={`Switch to ${nextTheme} theme`} aria-label={`Switch to ${nextTheme} theme`}>
        <Icon name={themeMode === 'dark' ? 'sun' : 'moon'} />
      </button>
      <StagePicker />
    </div>
  );
}
