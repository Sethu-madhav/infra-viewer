import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * Luminous fibre / laser beam on TubeGeometry (uv.x runs along the curve).
 * Dashed pulses travel along the tube. Defines:
 *   USE_FLOW   — pulses follow the training-phase flow (uFlow) instead of uTime
 *   USE_ACTIVE — per-tube on/off via `aIdx` attribute indexing uniform uActive[64] (MoE top-k)
 *   JITTER     — noisy, flickering pulses (lossy Ethernet / RoCE look)
 * Attribute `aRand` (per tube, merged geometry) offsets pulse phases.
 */
export const beamVertex = /* glsl */ `
${FX_UNIFORMS}
attribute float aRand;
#ifdef USE_ACTIVE
attribute float aIdx;
uniform float uActive[64];
#endif
varying float vU;
varying float vRand;
varying float vActive;
varying vec3 vN;
varying vec3 vV;
void main() {
  vU = uv.x;
  vRand = aRand;
  vActive = 1.0;
#ifdef USE_ACTIVE
  vActive = uActive[int(aIdx + 0.5)];
#endif
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vV = normalize(-mv.xyz);
  vN = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mv;
}
`;

export const beamFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform vec3 uColor;
uniform float uIntensity;
uniform float uBase;
uniform float uDash;
uniform float uSpeed;
uniform float uPhaseMix;
varying float vU;
varying float vRand;
varying float vActive;
varying vec3 vN;
varying vec3 vV;
void main() {
  if (vActive < 0.01) discard;
#ifdef USE_FLOW
  float clock = uFlow;
#else
  float clock = uTime;
#endif
  float u = vU;
#ifdef JITTER
  u += 0.04 * sin(uTime * 23.0 + vRand * 40.0 + vU * 31.0);
#endif
  float s = fract(u * uDash - clock * uSpeed + vRand);
  float dash = smoothstep(0.0, 0.12, s) * (1.0 - smoothstep(0.12, 0.55, s));
#ifdef JITTER
  dash *= 0.55 + 0.45 * step(0.35, hash11(floor(uTime * 14.0) + vRand * 91.0));
#endif
  float core = pow(abs(dot(normalize(vN), normalize(vV))), 1.4);
  vec3 c = mix(uColor, uPhaseColor, uPhaseMix * uActivity);
  float k = (uBase + dash * 2.2 * (0.3 + 0.7 * uActivity)) * (0.35 + 0.9 * core) * vActive;
  gl_FragColor = vec4(fxApply(c * uIntensity * k), fxAlpha(clamp(k, 0.0, 1.0)));
}
`;
