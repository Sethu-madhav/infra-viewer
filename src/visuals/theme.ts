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
