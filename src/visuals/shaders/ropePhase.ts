import { FX_APPLY, FX_UNIFORMS, INSTANCE_HELPERS } from './common';

/**
 * RoPE phase rings as painted clay: a pale cream body with matte bands of colour around the ring.
 * Torus uv.x runs around the ring; band phase = θ_i·pos + angle, where θ_i is the per-ring rotary
 * frequency (instanced attribute `aFreq`, or uniform uFreq) and pos follows the training flow, so
 * faster rings scroll their bands faster and the bands reverse in backward. Rings precess slightly
 * (wobble) in the vertex shader at zero CPU cost per frame.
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
  vec3 n = normalize(vN);
  if (!gl_FrontFacing) n = -n;
  float pos = uFlow * uSpeed;
  float ph = vU * uCycles + pos * vF;
  // Two painted bands per cycle with soft (not glowing) edges; hue still encodes the phase angle.
  float s = fract(ph * 2.0);
  float band = smoothstep(0.08, 0.16, s) * (1.0 - smoothstep(0.42, 0.5, s));
  vec3 paint = hsv2rgb(vec3(fract(ph + uHueShift), uSat, 0.86));
  vec3 cream = vec3(0.957, 0.937, 0.902);
  vec3 base = mix(cream, paint, band * clamp(uIntensity, 0.4, 1.0));
  // Same view-space clay lighting as the crystal shader: warm key from the upper left plus a
  // sky/ground hemisphere fill, so the rings sit with the rest of the lit clay.
  float key = max(dot(n, normalize(vec3(-0.5, 0.75, 0.45))), 0.0);
  float hemi = mix(0.62, 1.0, n.y * 0.5 + 0.5);
  vec3 col = base * (hemi * 0.78 + key * 0.38);
  // During activity the phase colour washes faintly over the cream, never added as light.
  col = mix(col, uPhaseColor / 1.8, (1.0 - band) * 0.18 * uActivity);
  gl_FragColor = vec4(fxApply(col), fxAlpha(1.0));
}
`;
