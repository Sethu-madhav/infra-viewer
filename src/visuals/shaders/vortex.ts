import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * Funnel on a LatheGeometry (uv.x around, uv.y along the profile 0..1), painted like a striped clay
 * vase: spiral stripes twist faster toward the waist (the bottleneck) and slowly turn with the
 * phase flow; colour runs input (uColorA) → waist (uColorB) → output (uColorC). Shaded with a fixed
 * key + hemisphere in view space so it sits with the lit clay; nearly opaque, never additive.
 */
export const vortexVertex = /* glsl */ `
varying vec2 vUv2;
varying vec3 vN;
varying vec3 vV;
void main() {
  vUv2 = uv;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vV = normalize(-mv.xyz);
  vN = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mv;
}
`;

export const vortexFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform vec3 uColorA;
uniform vec3 uColorB;
uniform vec3 uColorC;
uniform float uArms;
uniform float uTwist;
uniform float uIntensity;
varying vec2 vUv2;
varying vec3 vN;
varying vec3 vV;
void main() {
  float d = vUv2.y - 0.5;
  float w = 1.0 - min(abs(d) * 2.0, 1.0);
  float twist = uTwist * sign(d) * sqrt(abs(d));
  float spin = uFlow * 0.15;
  float s = sin((vUv2.x + twist - spin * (1.0 + w * 1.5)) * 6.2831853 * uArms);
  float stripe = smoothstep(-0.15, 0.15, s);
  vec3 base = d < 0.0 ? mix(uColorA, uColorB, w) : mix(uColorC, uColorB, w);
  // Two-tone paint: stripes are the base colour, the gaps a paler wash of it.
  vec3 paint = mix(mix(base, vec3(1.0), 0.45), base, stripe);
  vec3 n = normalize(vN);
  if (!gl_FrontFacing) n = -n;
  float key = max(dot(n, normalize(vec3(-0.5, 0.75, 0.45))), 0.0);
  float hemi = mix(0.62, 1.0, n.y * 0.5 + 0.5);
  vec3 c = paint * (hemi * 0.75 + key * 0.4) * clamp(uIntensity * 1.4, 0.7, 1.1);
  gl_FragColor = vec4(fxApply(c), fxAlpha(0.92));
}
`;
