import { FX_APPLY, FX_UNIFORMS, INSTANCE_HELPERS } from './common';

/** Additive fresnel rim shell — the cheap "glass edge" glow wrapped around hero meshes. */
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
  vec3 c = mix(uColor, uPhaseColor, uPhaseMix * uActivity) * uIntensity * fres;
  gl_FragColor = vec4(fxApply(c), fxAlpha(fres));
}
`;
