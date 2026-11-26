import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * GPU flow-particle column. Each point has aSeed = (angle, radius, phase, speed).
 * Height follows uFlow (integrated on the CPU from the phase direction), so particles
 * rise in forward, sink in backward and hover/swirl during loss/sync. Optional waist pinch.
 */
export const particleVertex = /* glsl */ `
${FX_UNIFORMS}
attribute vec4 aSeed;
uniform float uBottom;
uniform float uHeight;
uniform float uSwirl;
uniform float uSize;
uniform float uSpeed;
uniform float uPinch;
varying float vFade;
varying float vSeed;
void main() {
  float t = fract(aSeed.z + uFlow * uSpeed * (0.6 + 0.8 * aSeed.w));
  float y = uBottom + t * uHeight;
  float ang = aSeed.x + uTime * uSwirl * (0.5 + aSeed.w);
  float pinch = mix(1.0, uPinch, exp(-pow((t - 0.5) * 4.0, 2.0)));
  float r = aSeed.y * pinch;
  vec4 mv = modelViewMatrix * vec4(cos(ang) * r, y, sin(ang) * r, 1.0);
  vFade = smoothstep(0.0, 0.12, t) * (1.0 - smoothstep(0.85, 1.0, t));
  vSeed = aSeed.w;
  gl_PointSize = uSize * 420.0 / max(-mv.z, 0.5) * (0.45 + 0.55 * uActivity);
  gl_Position = projectionMatrix * mv;
}
`;

export const particleFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform vec3 uColor;
uniform float uPhaseMix;
uniform float uIntensity;
varying float vFade;
varying float vSeed;
void main() {
  float d = length(gl_PointCoord - 0.5);
  float a = smoothstep(0.5, 0.0, d);
  a *= a * vFade;
  if (a < 0.01) discard;
  vec3 c = mix(uColor, uPhaseColor, uPhaseMix) * uIntensity * (0.7 + 0.6 * vSeed);
  gl_FragColor = vec4(fxApply(c) * a, fxAlpha(a));
}
`;
