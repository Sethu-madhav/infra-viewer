import type { Theme } from '@/core/types';

/**
 * Green-black studio with bone ink and a muted sage accent (tasteskill palette "green-black-bone").
 * Accent keys keep their historical names so module visuals stay stable, but every value is a
 * desaturated, mutually harmonious tone: no violet (OKLCH hue 270–330), no neon.
 */
export const THEME: Theme = {
  background: '#161c1a',
  backgroundDeep: '#0f1312',
  floor: '#141a18',
  fog: '#121715',
  text: '#e3e2da',
  accent: {
    cyan: '#60c9ce',
    teal: '#79cdb1',
    magenta: '#ef8860',
    coral: '#e77358',
    amber: '#dfac48',
    gold: '#ebc85e',
    emerald: '#71cc89',
    cobalt: '#6799f8',
    ultraviolet: '#5d8be9',
    violet: '#9ab7f4',
    rose: '#f59299',
    ice: '#c7e3df',
  },
  phase: {
    forward: '#79cdb1',
    loss: '#dfac48',
    backward: '#ef8860',
    sync: '#ebc85e',
  },
  bottleneck: {
    compute: '#71cc89',
    memory: '#dfac48',
    interconnect: '#6799f8',
    oom: '#e0675e',
    idle: '#5d6661',
  },
  slot: {
    embedding: '#9ab7f4',
    posenc: '#f59299',
    norm: '#6799f8',
    attention: '#60c9ce',
    kernel: '#c7e3df',
    ffn: '#ef8860',
    precision: '#ebc85e',
    optimizer: '#dfac48',
    recompute: '#79cdb1',
    parallelism: '#5d8be9',
    hardware: '#71cc89',
    fabric: '#6799f8',
  },
};

/* ───────────────────────── Soft 3D (clay) look ───────────────────────── */

/**
 * Neutral clay tones for the parts that carry no slot identity: plinths, trays, sockets, chips.
 * Slot and data colours stay in THEME; these are the "unpainted clay" around them.
 */
export const CLAY = {
  /** Plinth / ground clay. */
  bone: '#e9e2d6',
  /** Lighter clay for platforms and trays sitting on a plinth. */
  boneLight: '#f4efe7',
  /** Cream used for small balls / tokens riding on coloured parts. */
  cream: '#f4efe6',
  /** Chip / package navy. */
  navy: '#2f3769',
  /** Dark socket / ink (selection rings, leader lines). */
  ink: '#10181c',
  /** Grey for idle / neutral blocks. */
  slate: '#8e948d',
} as const;

export type StageTone = 'sky' | 'sage' | 'grey' | 'night';

/**
 * Flat stage colours (background, fog and the shadow-catching floor all read as this one colour).
 * `shadow` tints cast shadows and ambient occlusion so they read as coloured shade, not grey.
 * `light` marks the tones on which the HUD overlays use light (ink-on-pale) styling.
 */
export const STAGE_TONES: Record<StageTone, { bg: string; top: string; shadow: string; light: boolean; label: string }> = {
  sky: { bg: '#8fcdee', top: '#a6d8f2', shadow: '#1e3f6e', light: true, label: 'Sky' },
  sage: { bg: '#a9dcc8', top: '#bde5d5', shadow: '#1d4a3c', light: true, label: 'Sage' },
  grey: { bg: '#e2e2de', top: '#ecece9', shadow: '#3a3f4a', light: true, label: 'Grey' },
  night: { bg: '#0f1312', top: '#161c1a', shadow: '#000000', light: false, label: 'Night' },
};
