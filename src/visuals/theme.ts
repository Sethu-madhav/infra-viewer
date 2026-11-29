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
 * One stage tone. Every colour is a scene (pre-tone-map) sRGB hex: it is decoded to linear, lit /
 * blended in the composer's linear buffer and then goes through Khronos PBR Neutral, whose toe
 * crushes dark values (the darkest channel x < 0.08 linear becomes 6.25·x²). Dark tones therefore
 * need noticeably lighter inputs than the colour they show; the `→ #xxxxxx` notes give the
 * expected on-screen colour.
 */
export interface StageToneSpec {
  /** Flat stage colour: background, fog, the backdrop below the horizon and the ground-pool rim. */
  bg: string;
  /** Backdrop colour overhead (the dome fades from `bg` at the horizon to this). */
  top: string;
  /** Ground-pool colour right under the subject; it fades out to exactly `bg`. `bg` = no pool. */
  floor: string;
  /** Tint of cast shadows and ambient occlusion, so they read as coloured shade, not grey. */
  shadow: string;
  /** Opacity of the shadow-catching floor where it is fully shadowed. */
  shadowOpacity: number;
  /** Intensity of the cool, camera-relative back/rim light (0 = off). */
  rim: number;
  /** Tones on which the HUD overlays use light (ink-on-pale) styling. */
  light: boolean;
  label: string;
  /**
   * Display (post-tone-map) colour of the stage as it shows on screen, for UI swatches. Equal to
   * `bg` on the light tones; night's `bg` is a lifted scene input, so its swatch is the colour it
   * renders as.
   */
  swatch: string;
}

export const STAGE_TONES: Record<StageTone, StageToneSpec> = {
  // bg → #84c6e8, floor → #91cbe8 on screen.
  sky: { bg: '#8fcdee', top: '#a6d8f2', floor: '#9bd2ef', shadow: '#1e3f6e', shadowOpacity: 0.26, rim: 0, light: true, label: 'Sky', swatch: '#8fcdee' },
  // bg → #a1d6c2, floor → #acdac8.
  sage: { bg: '#a9dcc8', top: '#bde5d5', floor: '#b3dfce', shadow: '#1d4a3c', shadowOpacity: 0.26, rim: 0, light: true, label: 'Sage', swatch: '#a9dcc8' },
  // bg → #ddddd9, floor → #e3e3e0.
  grey: { bg: '#e2e2de', top: '#ecece9', floor: '#e8e8e5', shadow: '#3a3f4a', shadowOpacity: 0.26, rim: 0, light: true, label: 'Grey', swatch: '#e2e2de' },
  // Dim cool studio: bg → #161a20, top → #1d2228, floor → #29303a; a full shadow on the pool → ~#111822.
  // (The old '#0f1312' rendered as ~#000605: the Neutral toe turned it into a black void.)
  night: { bg: '#35373a', top: '#3b3e41', floor: '#454950', shadow: '#05080d', shadowOpacity: 0.5, rim: 0.7, light: false, label: 'Night', swatch: '#161a20' },
};
