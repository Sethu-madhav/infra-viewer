import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * Attention-matrix tile grid painted on a pale board: a FlashAttention cursor (the tile resident in
 * SRAM, solid uHot paint) walking the causal tiles, or a fully materialised matrix (eager, uFill = 1).
 * Plane uv; uTiles = tile counts; uCursor = (kvTile, qTile). Matte paint only: masked tiles are left
 * as bare board, visited tiles are a mid tint, the grout is a darker line; no shimmer, no glow.
 */
export const tileGridVertex = /* glsl */ `
varying vec2 vUv2;
void main() {
  vUv2 = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const tileGridFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform vec2 uTiles;
uniform vec2 uCursor;
uniform float uFill;
uniform float uCausal;
uniform float uOpacity;
uniform vec3 uColor;
uniform vec3 uHot;
varying vec2 vUv2;
void main() {
  vec2 g = vUv2 * uTiles;
  vec2 id = floor(g);
  vec2 f = fract(g);
  float row = uTiles.y - 1.0 - id.y;
  float grout = smoothstep(0.0, 0.08, f.x) * smoothstep(0.0, 0.08, f.y) * (1.0 - smoothstep(0.92, 1.0, f.x)) * (1.0 - smoothstep(0.92, 1.0, f.y));
  float masked = (uCausal > 0.5 && id.x > row) ? 1.0 : 0.0;
  float cur = (abs(id.x - uCursor.x) < 0.5 && abs(row - uCursor.y) < 0.5) ? 1.0 : 0.0;
  float rowActive = abs(row - uCursor.y) < 0.5 ? 1.0 : 0.0;
  float visited = (row < uCursor.y || (rowActive > 0.5 && id.x < uCursor.x)) ? 1.0 : 0.0;
  vec3 board = vec3(0.93, 0.91, 0.87);
  vec3 tint = mix(uColor, vec3(1.0), 0.65);
  float amount = max(uFill, max(visited * 0.6, rowActive * 0.35)) * (1.0 - masked);
  vec3 c = mix(mix(board, tint, 0.5 * (1.0 - masked)), uColor, amount);
  c = mix(c, uHot, cur * (1.0 - masked));
  c *= mix(0.78, 1.0, grout);
  float a = clamp(0.55 + uOpacity + 0.3 * uFill, 0.0, 0.95);
  gl_FragColor = vec4(fxApply(c), fxAlpha(a));
}
`;
