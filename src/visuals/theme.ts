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
    cyan: '#8cc5c8',
    teal: '#9fc7b8',
    magenta: '#d99a82',
    coral: '#d9826d',
    amber: '#d9b26a',
    gold: '#e3cd8f',
    emerald: '#93c79e',
    cobalt: '#7f9fd9',
    ultraviolet: '#7391cc',
    violet: '#a9bbe0',
    rose: '#e0a3a6',
    ice: '#d4e3e1',
  },
  phase: {
    forward: '#9fc7b8',
    loss: '#d9b26a',
    backward: '#d99a82',
    sync: '#e3cd8f',
  },
  bottleneck: {
    compute: '#93c79e',
    memory: '#d9b26a',
    interconnect: '#7f9fd9',
    oom: '#e0675e',
    idle: '#5d6661',
  },
  slot: {
    embedding: '#a9bbe0',
    posenc: '#e0a3a6',
    norm: '#7f9fd9',
    attention: '#8cc5c8',
    kernel: '#d4e3e1',
    ffn: '#d99a82',
    precision: '#e3cd8f',
    optimizer: '#d9b26a',
    recompute: '#9fc7b8',
    parallelism: '#7391cc',
    hardware: '#93c79e',
    fabric: '#7f9fd9',
  },
};
