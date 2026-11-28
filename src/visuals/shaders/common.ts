/**
 * Shared GLSL chunks. Every LatentBlocks shader includes FX_UNIFORMS + FX_APPLY so the
 * heatmap tint / hover boost (HeatFx uniforms) and phase animation (Kit uniforms) are uniform
 * across visuals. ShaderMaterial (not Raw) — three injects instancing attributes / defines.
 */
export const FX_UNIFORMS = /* glsl */ `
uniform float uTime;
uniform float uFlow;
uniform float uDir;
uniform float uActivity;
uniform vec3 uPhaseColor;
uniform float uHeat;
uniform vec3 uHeatColor;
uniform float uBoost;
uniform float uGhost;
uniform float uNight;
`;

export const FX_APPLY = /* glsl */ `
vec3 fxApply(vec3 c) {
  float l = max(max(c.r, c.g), c.b);
  c = mix(c, uHeatColor * max(l, 1.0), uHeat * 0.85);
  // Ghost (B overlay): side-B clay tint, keeps the original brightness.
  c = mix(c, vec3(0.85, 0.60, 0.51) * max(l, 0.8), uGhost * 0.6);
  return c * uBoost;
}
/** Fragment alpha scaled down in ghost mode (ShaderMaterial ignores material.opacity); matches GHOST_OPACITY. */
float fxAlpha(float a) { return a * mix(1.0, 0.24, uGhost); }
/** World-space direction of the stage's key light (matches KEY_DIR in scene/Stage.tsx). */
const vec3 LB_KEY_DIR = vec3(-0.4640, 0.8607, 0.2096);
/**
 * Matte clay lighting in world space: hemisphere fill + key light, dimmed on the night stage so
 * shader-lit parts sit with the MeshPhysical clay instead of glowing daylight-bright.
 */
float lbClayLight(vec3 nW) {
  float key = max(dot(nW, LB_KEY_DIR), 0.0);
  float hemi = mix(0.62, 1.0, nW.y * 0.5 + 0.5);
  float night = step(0.5, uNight);
  return hemi * mix(0.8, 0.5, night) + key * mix(0.42, 0.36, night);
}
vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
  return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
float hash11(float p) { return fract(sin(p * 127.1) * 43758.5453); }
`;

/** Vertex helpers that honour InstancedMesh transforms. */
export const INSTANCE_HELPERS = /* glsl */ `
vec4 lbLocal(vec3 p) {
  vec4 q = vec4(p, 1.0);
#ifdef USE_INSTANCING
  q = instanceMatrix * q;
#endif
  return q;
}
vec3 lbNormal(vec3 n) {
#ifdef USE_INSTANCING
  n = mat3(instanceMatrix) * n;
#endif
  return normalize(normalMatrix * n);
}
float lbInstanceSeed() {
#ifdef USE_INSTANCING
  return fract(sin(dot(instanceMatrix[3].xyz, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
#else
  return 0.0;
#endif
}
`;
