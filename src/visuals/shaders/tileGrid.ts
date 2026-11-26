import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * Attention-matrix tile grid with an SRAM shimmer cursor (FlashAttention) or a fully
 * materialised matrix (eager). Plane uv; uTiles = tile counts; uCursor = (kvTile, qTile)
 * currently resident in SRAM; uFill = 1 → every (causal) tile is materialised.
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
  float edge = smoothstep(0.0, 0.07, f.x) * smoothstep(0.0, 0.07, f.y) * (1.0 - smoothstep(0.93, 1.0, f.x)) * (1.0 - smoothstep(0.93, 1.0, f.y));
  float masked = (uCausal > 0.5 && id.x > row) ? 1.0 : 0.0;
  float cur = (abs(id.x - uCursor.x) < 0.5 && abs(row - uCursor.y) < 0.5) ? 1.0 : 0.0;
  float rowActive = abs(row - uCursor.y) < 0.5 ? 1.0 : 0.0;
  float visited = (row < uCursor.y || (rowActive > 0.5 && id.x < uCursor.x)) ? 1.0 : 0.0;
  float shimmer = 0.5 + 0.5 * sin(uTime * 14.0 + id.x * 7.3 + id.y * 13.1 + f.x * 6.0);
  float diag = 1.0 - smoothstep(0.0, 2.5, abs(id.x - row));
  vec3 c = uColor * (0.10 + 0.25 * diag) * (1.0 - masked);
  c += uColor * uFill * (0.45 + 0.25 * shimmer) * (1.0 - masked);
  c += uColor * visited * 0.28 * (1.0 - uFill) * (1.0 - masked);
  c += uColor * rowActive * 0.25 * (1.0 - masked);
  c += uHot * cur * (1.6 + 1.2 * shimmer) * (1.0 - masked);
  float a = (uOpacity + 0.35 * uFill + 0.6 * cur + 0.15 * visited) * (1.0 - masked * 0.85);
  a *= 0.25 + 0.75 * edge;
  gl_FragColor = vec4(fxApply(c * (0.35 + 0.65 * edge)), fxAlpha(clamp(a, 0.0, 1.0)));
}
`;
