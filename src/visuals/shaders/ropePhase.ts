import { FX_APPLY, FX_UNIFORMS, INSTANCE_HELPERS } from './common';

/**
 * RoPE phase-angle rainbow rings. Torus uv.x runs around the ring; hue = θ_i·pos + angle,
 * where θ_i is the per-ring rotary frequency (instanced attribute `aFreq`, or uniform uFreq).
 * Rings precess slightly (wobble) in the vertex shader — zero CPU cost per frame.
 */
export const ropeVertex = /* glsl */ `
${FX_UNIFORMS}
${INSTANCE_HELPERS}
uniform float uFreq;
uniform float uWobble;
#ifdef USE_FREQ_ATTR
attribute float aFreq;
#endif
varying float vU;
varying float vV2;
varying float vF;
varying vec3 vN;
varying vec3 vV;
void main() {
  float f = uFreq;
#ifdef USE_FREQ_ATTR
  f = aFreq;
#endif
  vF = f;
  vU = uv.x;
  vV2 = uv.y;
  float w = sin(uTime * (0.4 + f * 0.6)) * uWobble;
  float cw = cos(w), sw = sin(w);
  vec3 p = position;
  p = vec3(p.x, p.y * cw - p.z * sw, p.y * sw + p.z * cw);
  vec3 nn = vec3(normal.x, normal.y * cw - normal.z * sw, normal.y * sw + normal.z * cw);
  vec4 mv = modelViewMatrix * lbLocal(p);
  vV = normalize(-mv.xyz);
  vN = lbNormal(nn);
  gl_Position = projectionMatrix * mv;
}
`;

export const ropeFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform float uCycles;
uniform float uSpeed;
uniform float uIntensity;
uniform float uSat;
uniform float uHueShift;
varying float vU;
varying float vV2;
varying float vF;
varying vec3 vN;
varying vec3 vV;
void main() {
  float pos = uTime * uSpeed;
  float ph = vU * uCycles + pos * vF;
  vec3 rgb = hsv2rgb(vec3(fract(ph + uHueShift), uSat, 1.0));
  float stripe = 0.55 + 0.45 * sin(ph * 6.2831853 * 2.0);
  float fres = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);
  float pulse = 0.6 + 0.4 * uActivity;
  vec3 c = rgb * uIntensity * (0.35 + 0.65 * stripe) * pulse + rgb * fres * 1.2 + uPhaseColor * fres * 0.6 * uActivity;
  gl_FragColor = vec4(fxApply(c), fxAlpha(0.75 + 0.25 * fres));
}
`;
