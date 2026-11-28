import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { Environment, Lightformer, SoftShadows } from '@react-three/drei';
import { BackSide, Color, Object3D, ShaderMaterial, ShadowMaterial, Vector3, type DirectionalLight } from 'three';
import { STAGE_TONES, type StageTone } from '@/visuals/theme';
import { cam } from './CameraRig';

/**
 * Soft 3D stage: one flat colour everywhere (background, fog, an invisible shadow-catching floor),
 * a single warm key light casting soft shadows, a sky/ground hemisphere fill, and a quiet studio
 * environment so matte clay gets a gentle sheen. Objects sit on the colour like Peter Tarka-style
 * dioramas; depth comes from contact shadows and ambient occlusion (SceneCanvas), not from glow.
 */

/** Gradient dome: slightly lighter overhead, the stage colour at and below the horizon. */
function Backdrop({ tone }: { tone: StageTone }) {
  const mat = useMemo(
    () =>
      new ShaderMaterial({
        side: BackSide,
        depthWrite: false,
        fog: false,
        uniforms: { top: { value: new Color() }, base: { value: new Color() } },
        vertexShader: /* glsl */ `
          varying vec3 vPos;
          void main() {
            vPos = normalize(position);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }`,
        fragmentShader: /* glsl */ `
          uniform vec3 top; uniform vec3 base;
          varying vec3 vPos;
          void main() {
            gl_FragColor = vec4(mix(base, top, smoothstep(0.05, 0.9, vPos.y)), 1.0);
            #include <colorspace_fragment>
          }`,
      }),
    [],
  );
  useEffect(() => {
    const t = STAGE_TONES[tone];
    mat.uniforms.top.value.set(t.top);
    mat.uniforms.base.value.set(t.bg);
  }, [mat, tone]);
  useEffect(() => () => mat.dispose(), [mat]);
  return (
    <mesh scale={900} renderOrder={-1000} material={mat} frustumCulled={false}>
      <sphereGeometry args={[1, 48, 24]} />
    </mesh>
  );
}

/** Direction the key light comes from (upper left, a little toward the viewer). */
const KEY_DIR = new Vector3(-0.62, 1.15, 0.28).normalize();
/** Light-space basis of the shadow camera (three aims it with lookAt and up = +Y). */
const LIGHT_X = new Vector3().crossVectors(new Vector3(0, 1, 0), KEY_DIR).normalize();
const LIGHT_Y = new Vector3().crossVectors(KEY_DIR, LIGHT_X).normalize();
/**
 * Smallest shadow frustum half-size: a close-up on one slot (or a micro diorama) still covers the
 * neighbouring layer geometry that casts shadows into view.
 */
const MIN_HALF = 14;
/** Frustum sizes snap to quarter-octave steps, so the texel size only changes in discrete jumps. */
const quantHalf = (h: number) => Math.pow(2, Math.ceil(Math.log2(Math.max(MIN_HALF, h)) * 4) / 4);

/**
 * Key light whose orthographic shadow camera follows the orbit target and scales with the viewing
 * distance, so every zoom level (a 7-unit micro kernel to a 300-unit cluster) gets crisp contact
 * shadows from one light. The frustum size is quantised and its centre snapped to whole shadow-map
 * texels in light space, so panning and flying never make the shadow edges shimmer.
 */
function KeyLight({ quality, night }: { quality: 'high' | 'low'; night: boolean }) {
  const light = useRef<DirectionalLight>(null);
  const target = useMemo(() => new Object3D(), []);
  const last = useRef({ half: -1, a: NaN, b: NaN, c: NaN, size: 0 });
  const size = quality === 'high' ? 2048 : 1024;
  useFrame(() => {
    const l = light.current;
    if (!l) return;
    const span = Math.max(6, cam.pos.distanceTo(cam.target));
    const half = quantHalf(span * 0.95);
    const texel = (2 * half) / size;
    const t = cam.target;
    // Target in light space, snapped to the texel grid across the map and coarser along the light.
    const a = Math.round(t.dot(LIGHT_X) / texel) * texel;
    const b = Math.round(t.dot(LIGHT_Y) / texel) * texel;
    const depthStep = half * 0.05;
    const c = Math.round(t.dot(KEY_DIR) / depthStep) * depthStep;
    const p = last.current;
    if (half === p.half && a === p.a && b === p.b && c === p.c && size === p.size) return;
    p.half = half;
    p.a = a;
    p.b = b;
    p.c = c;
    p.size = size;
    target.position.set(0, 0, 0).addScaledVector(LIGHT_X, a).addScaledVector(LIGHT_Y, b).addScaledVector(KEY_DIR, c);
    target.updateMatrixWorld();
    const dist = half * 2.2;
    l.position.copy(target.position).addScaledVector(KEY_DIR, dist);
    const sc = l.shadow.camera;
    sc.left = -half;
    sc.right = half;
    sc.top = half;
    sc.bottom = -half;
    sc.near = 0.1;
    sc.far = dist + half * 3.2;
    sc.updateProjectionMatrix();
    l.shadow.normalBias = half * 0.0012;
    l.shadow.needsUpdate = true;
  });
  return (
    <>
      <primitive object={target} />
      <directionalLight
        ref={light}
        target={target}
        castShadow
        intensity={night ? 2.0 : 2.4}
        color="#fff4e6"
        shadow-mapSize-width={size}
        shadow-mapSize-height={size}
        shadow-bias={-0.0003}
      />
    </>
  );
}

/** Invisible floor that only shows the shadows falling on it, tinted with the stage's shade. */
function ShadowFloor({ tone }: { tone: StageTone }) {
  const mat = useMemo(() => new ShadowMaterial({ transparent: true, depthWrite: true }), []);
  useEffect(() => {
    const t = STAGE_TONES[tone];
    mat.color.set(t.shadow);
    mat.opacity = t.light ? 0.26 : 0.5;
  }, [mat, tone]);
  useEffect(() => () => mat.dispose(), [mat]);
  return (
    <mesh rotation-x={-Math.PI / 2} position={[0, -0.01, 0]} receiveShadow material={mat} renderOrder={-10}>
      <planeGeometry args={[3000, 3000]} />
    </mesh>
  );
}

export function Stage({ quality, tone }: { quality: 'high' | 'low'; tone: StageTone }) {
  const t = STAGE_TONES[tone];
  const night = !t.light;
  return (
    <>
      <color attach="background" args={[t.bg]} />
      <fog attach="fog" args={[t.bg, 160, 900]} />
      <Backdrop tone={tone} />
      {quality === 'high' && <SoftShadows size={18} samples={12} focus={0.6} />}

      <hemisphereLight args={[night ? '#c9d4ea' : '#ffffff', t.bg, night ? 0.55 : 1.05]} />
      <KeyLight quality={quality} night={night} />
      <directionalLight position={[40, 18, 30]} intensity={night ? 0.35 : 0.55} color="#dfe9ff" />

      {/* Soft studio reflections: a wide overhead softbox and two low side cards. */}
      <Environment resolution={128} frames={1} environmentIntensity={night ? 0.35 : 0.55}>
        <Lightformer form="rect" intensity={2} color="#ffffff" position={[0, 14, 4]} rotation-x={Math.PI / 2} scale={[30, 30, 1]} />
        <Lightformer form="rect" intensity={0.8} color="#fff1de" position={[-18, 4, 6]} rotation-y={Math.PI / 2} scale={[16, 6, 1]} />
        <Lightformer form="rect" intensity={0.6} color="#e4eeff" position={[18, 4, 6]} rotation-y={-Math.PI / 2} scale={[16, 6, 1]} />
      </Environment>

      <ShadowFloor tone={tone} />
    </>
  );
}
