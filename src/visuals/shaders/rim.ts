import { FX_APPLY, FX_UNIFORMS, INSTANCE_HELPERS } from './common';

/**
 * Fresnel edge shell for hero meshes. On the Soft 3D stage it is a soft pale sheen painted over the
 * silhouette (the colour washed toward white, alpha capped), the way matte clay catches light at
 * grazing angles; it never adds light.
 */
export const rimVertex = /* glsl */ `
${INSTANCE_HELPERS}
varying vec3 vN;
varying vec3 vV;
void main() {
  vec4 mv = modelViewMatrix * lbLocal(position);
  vV = normalize(-mv.xyz);
  vN = lbNormal(normal);
  gl_Position = projectionMatrix * mv;
}
`;

export const rimFragment = /* glsl */ `
${FX_UNIFORMS}
${FX_APPLY}
uniform vec3 uColor;
uniform float uIntensity;
uniform float uPower;
uniform float uPhaseMix;
varying vec3 vN;
varying vec3 vV;
void main() {
  vec3 n = normalize(vN);
  if (!gl_FrontFacing) n = -n;
  float fres = pow(1.0 - abs(dot(n, normalize(vV))), uPower);
  vec3 tint = mix(uColor, uPhaseColor / 1.8, uPhaseMix * uActivity);
  vec3 c = mix(tint, vec3(1.0), 0.6);
  float a = clamp(fres * min(uIntensity, 1.0) * 0.55, 0.0, 0.45);
  gl_FragColor = vec4(fxApply(c), fxAlpha(a));
}
`;
