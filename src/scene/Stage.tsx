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

/**
 * Key light whose orthographic shadow camera follows the orbit target and scales with the viewing
 * distance, so every zoom level (a 7-unit micro kernel to a 300-unit cluster) gets crisp contact
 * shadows from one light.
 */
function KeyLight({ quality, night }: { quality: 'high' | 'low'; night: boolean }) {
  const light = useRef<DirectionalLight>(null);
  const target = useMemo(() => new Object3D(), []);
  const last = useRef({ span: -1, x: NaN, y: NaN, z: NaN });
  useFrame(() => {
    const l = light.current;
    if (!l) return;
    const span = Math.max(6, cam.pos.distanceTo(cam.target));
    const t = cam.target;
    const p = last.current;
    // Re-fit only on a meaningful change: refitting every frame makes the shadow edges shimmer.
    if (Math.abs(span - p.span) < span * 0.02 && Math.abs(t.x - p.x) + Math.abs(t.y - p.y) + Math.abs(t.z - p.z) < span * 0.01) return;
    p.span = span;
    p.x = t.x;
    p.y = t.y;
    p.z = t.z;
    const half = span * 0.95;
    target.position.copy(t);
    target.updateMatrixWorld();
    l.position.copy(t).addScaledVector(KEY_DIR, span * 2);
    const sc = l.shadow.camera;
    sc.left = -half;
    sc.right = half;
    sc.top = half;
    sc.bottom = -half;
    sc.near = 0.1;
    sc.far = span * 5;
    sc.updateProjectionMatrix();
    l.shadow.normalBias = span * 0.0012;
    l.shadow.needsUpdate = true;
  });
  const size = quality === 'high' ? 2048 : 1024;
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
