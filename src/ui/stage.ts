import { useSyncExternalStore } from 'react';
import type { StageTone } from '@/visuals/theme';
import { useThemeMode, type ThemeMode } from './theme';

/**
 * Stage colour for the 3D viewport. 'auto' follows the HUD theme (light → sky, dark → night);
 * the other values pin one of the STAGE_TONES. Persisted in localStorage, not the share URL,
 * since it is a viewing preference rather than part of a configuration.
 */
export type StageChoice = 'auto' | StageTone;

export const STAGE_CHOICES: StageChoice[] = ['auto', 'sky', 'sage', 'grey', 'night'];

const KEY = 'lb-stage';
const listeners = new Set<() => void>();

function load(): StageChoice {
  try {
    const v = localStorage.getItem(KEY);
    if (v && (STAGE_CHOICES as string[]).includes(v)) return v as StageChoice;
  } catch {
    /* blocked storage: default */
  }
  return 'auto';
}

let current: StageChoice = typeof window === 'undefined' ? 'auto' : load();

export function setStageChoice(choice: StageChoice): void {
  current = choice;
  try {
    localStorage.setItem(KEY, choice);
  } catch {
    /* the choice just doesn't persist */
  }
  listeners.forEach((l) => l());
}

export function useStageChoice(): StageChoice {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
    () => 'auto',
  );
}

export function resolveStage(choice: StageChoice, mode: ThemeMode): StageTone {
  return choice === 'auto' ? (mode === 'light' ? 'sky' : 'night') : choice;
}

/** The stage tone currently shown in the viewport. */
export function useStageTone(): StageTone {
  return resolveStage(useStageChoice(), useThemeMode());
}
