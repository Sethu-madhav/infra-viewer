import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * Solid clay pipe / cable on TubeGeometry (uv.x runs along the curve), Soft 3D look: matte clay
 * shading in the pipe colour with painted bands that travel along it (cream tinted toward the phase
 * colour). Nothing adds light. Defines:
 *   USE_FLOW   — bands follow the training-phase flow (uFlow) instead of uTime
 *   USE_ACTIVE — per-tube on/off via `aIdx` attribute indexing uniform uActive[64] (MoE top-k);
 *                off tubes are discarded, partly-on tubes show a fainter band
 *   JITTER     — stuttering bands (lossy Ethernet / RoCE look)
 * Attribute `aRand` (per tube, merged geometry) offsets band phases.
 * uIntensity sets how boldly the band is painted (callers boost it for busy phases); uBase is kept
 * for API compatibility and unused.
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
varying vec3 vWorldNormal;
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
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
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
varying vec3 vWorldNormal;
void main() {
  if (vActive < 0.01) discard;
#ifdef USE_FLOW
  float clock = uFlow;
#else
  float clock = uTime;
#endif
  float u = vU;
#ifdef JITTER
  u += 0.03 * sin(uTime * 23.0 + vRand * 40.0 + vU * 31.0);
#endif
  float s = fract(u * uDash - clock * uSpeed + vRand);
  // A short painted band with soft edges, not a glowing dash.
  float band = smoothstep(0.0, 0.05, s) * (1.0 - smoothstep(0.16, 0.22, s));
#ifdef JITTER
  band *= 0.3 + 0.7 * step(0.35, hash11(floor(uTime * 14.0) + vRand * 91.0));
#endif
  vec3 n = normalize(vN);
  vec3 nW = normalize(vWorldNormal);
  if (!gl_FrontFacing) { n = -n; nW = -nW; }
  // World-space clay shading (stage key light + hemisphere fill), so the lighting stays put as
  // the camera orbits; the view-space normal only feeds the faint rim.
  float rim = pow(1.0 - abs(dot(n, normalize(vV))), 3.0);
  float light = lbClayLight(nW);
  vec3 body = uColor * light * mix(0.8, 1.0, vActive) + vec3(rim * 0.05);
  vec3 paint = mix(vec3(0.91, 0.86, 0.79), uPhaseColor, clamp(uPhaseMix * uActivity, 0.0, 1.0)) * light;
  float k = band * clamp(uIntensity, 0.0, 2.0) * 0.6 * (0.35 + 0.65 * uActivity) * vActive;
  vec3 col = mix(body, paint, clamp(k, 0.0, 0.9));
  gl_FragColor = vec4(fxApply(col), fxAlpha(1.0));
}
`;
