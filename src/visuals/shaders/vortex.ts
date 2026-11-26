import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * MLA vortex funnel on a LatheGeometry (uv.x around, uv.y along the profile 0..1).
 * Spiral arms twist faster toward the waist (the latent bottleneck); colour runs
 * input (uColorA) → latent (uColorB, at waist) → output (uColorC).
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
  float y = vUv2.y;
  float d = y - 0.5;
  float w = 1.0 - min(abs(d) * 2.0, 1.0);
  float twist = uTwist * sign(d) * sqrt(abs(d));
  float spin = uTime * 0.12 + uFlow * 0.25;
  float s = sin((vUv2.x + twist - spin * (1.0 + w * 2.5)) * 6.2831853 * uArms);
  float arms = smoothstep(0.35, 1.0, s);
  float rings = smoothstep(0.85, 1.0, sin((abs(d) * 9.0 + uFlow * 0.8 * sign(-d)) * 6.2831853));
  vec3 col = d < 0.0 ? mix(uColorA, uColorB, w) : mix(uColorC, uColorB, w);
  float fres = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);
  float k = 0.12 + arms * 0.9 + w * w * 1.2 + rings * 0.6 * uActivity + fres * 0.6;
  vec3 c = col * k * uIntensity + uPhaseColor * rings * 0.5 * uActivity;
  gl_FragColor = vec4(fxApply(c), fxAlpha(clamp(0.08 + arms * 0.45 + w * 0.25 + fres * 0.3, 0.0, 1.0)));
}
`;
