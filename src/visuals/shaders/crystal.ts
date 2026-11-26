import { FX_APPLY, FX_UNIFORMS, INSTANCE_HELPERS } from './common';

/**
 * Faceted luminous crystal: fake-glass body + fresnel rim + phase-coloured pulse band
 * travelling along local Y (direction follows the training phase via uFlow).
 * Supports InstancedMesh (instanceColor) and an optional per-instance `aGlow` (define USE_GLOW).
 */
export const crystalVertex = /* glsl */ `
${FX_UNIFORMS}
${INSTANCE_HELPERS}
uniform float uBase;
uniform float uHeight;
varying vec3 vN;
varying vec3 vV;
varying float vH;
varying vec3 vCol;
varying float vGlow;
varying float vSeed;
#ifdef USE_GLOW
attribute float aGlow;
#endif
void main() {
  vH = (position.y - uBase) / uHeight;
  vCol = vec3(1.0);
#ifdef USE_INSTANCING_COLOR
  vCol = instanceColor;
#endif
  vGlow = 0.0;
#ifdef USE_GLOW
  vGlow = aGlow;
#endif
  vSeed = lbInstanceSeed();
  vec4 mv = modelViewMatrix * lbLocal(position);
  vV = normalize(-mv.xyz);
  vN = lbNormal(normal);
  gl_Position = projectionMatrix * mv;
}
`;

export const crystalFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform vec3 uColor;
uniform float uBody;
uniform float uRim;
uniform float uRimPower;
uniform float uOpacity;
uniform float uPulse;
uniform float uGlowGain;
uniform float uBands;
varying vec3 vN;
varying vec3 vV;
varying float vH;
varying vec3 vCol;
varying float vGlow;
varying float vSeed;
void main() {
  vec3 n = normalize(vN);
  if (!gl_FrontFacing) n = -n;
  float ndv = abs(dot(n, normalize(vV)));
  float fres = pow(1.0 - ndv, uRimPower);
  vec3 base = uColor * vCol;
  float lam = 0.45 + 0.55 * max(dot(n, normalize(vec3(0.35, 0.8, 0.45))), 0.0);
  float b = fract(vH * uBands - uFlow * 0.5 + vSeed);
  float pulse = exp(-pow((b - 0.5) * 7.0, 2.0)) * uPulse * (0.25 + 0.75 * uActivity);
  vec3 col = base * (uBody * lam) + base * uRim * fres + uPhaseColor * pulse * 2.2 + base * vGlow * uGlowGain;
  float a = clamp(uOpacity + fres * 0.55 + pulse * 0.4 + vGlow * 0.4, 0.0, 1.0);
  gl_FragColor = vec4(fxApply(col), fxAlpha(a));
}
`;
