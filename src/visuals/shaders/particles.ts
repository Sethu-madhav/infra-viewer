import { FX_APPLY, FX_UNIFORMS } from './common';

/**
 * GPU flow column of small matte clay balls (point sprites shaded as spheres). Each point has
 * aSeed = (angle, radius, phase, speed). Height follows uFlow (integrated on the CPU from the phase
 * direction), so balls rise in forward, sink in backward and hover/swirl during loss/sync. Balls
 * grow in at the bottom and shrink out at the top rather than fading. Optional waist pinch.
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
varying float vSeed;
void main() {
  float t = fract(aSeed.z + uFlow * uSpeed * (0.6 + 0.8 * aSeed.w));
  float y = uBottom + t * uHeight;
  float ang = aSeed.x + uTime * uSwirl * (0.5 + aSeed.w);
  float pinch = mix(1.0, uPinch, exp(-pow((t - 0.5) * 4.0, 2.0)));
  float r = aSeed.y * pinch;
  vec4 mv = modelViewMatrix * vec4(cos(ang) * r, y, sin(ang) * r, 1.0);
  float grow = smoothstep(0.0, 0.1, t) * (1.0 - smoothstep(0.88, 1.0, t));
  vSeed = aSeed.w;
  gl_PointSize = uSize * 260.0 / max(-mv.z, 0.5) * (0.6 + 0.4 * uActivity) * grow;
  gl_Position = projectionMatrix * mv;
}
`;

export const particleFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform vec3 uColor;
uniform float uPhaseMix;
uniform float uIntensity;
varying float vSeed;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  p.y = -p.y;
  float r2 = dot(p, p);
  if (r2 > 1.0) discard;
  // Sphere normal from the sprite coordinate (view space), taken to world space so the balls are
  // lit by the stage's key light like the rest of the clay, whatever the camera angle.
  vec3 n = vec3(p, sqrt(1.0 - r2));
  vec3 nW = normalize((vec4(n, 0.0) * viewMatrix).xyz);
  vec3 c = mix(uColor, uPhaseColor, clamp(uPhaseMix * 0.5, 0.0, 1.0)) * (0.88 + 0.24 * vSeed);
  vec3 col = c * lbClayLight(nW) * mix(0.78, 1.0, smoothstep(1.0, 0.55, r2));
  gl_FragColor = vec4(fxApply(col), fxAlpha(1.0));
}
`;
