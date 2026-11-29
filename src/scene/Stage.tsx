import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { Environment, Lightformer, SoftShadows } from '@react-three/drei';
import {
  BackSide,
  Color,
  type DirectionalLight,
  type Mesh,
  Object3D,
  ShaderMaterial,
  ShadowMaterial,
  UniformsLib,
  UniformsUtils,
  Vector3,
} from 'three';
import { STAGE_TONES, type StageTone } from '@/visuals/theme';
import { cam } from './CameraRig';

/**
 * Soft 3D stage: one flat colour everywhere (background, fog, an invisible shadow-catching floor),
 * a single warm key light casting soft shadows, a sky/ground hemisphere fill, and a quiet studio
 * environment so matte clay gets a gentle sheen. Objects sit on the colour like Peter Tarka-style
 * dioramas; depth comes from contact shadows and ambient occlusion (SceneCanvas), not from glow.
 * A soft ground pool under the subject gives the floor a presence, and on the night tone a cool
 * back light separates clay silhouettes from the dark background.
 *
 * Per-tone colours live in STAGE_TONES (theme.ts); the tunables below are shared by every tone.
 */

/* ───────────────────────── Tunables ───────────────────────── */

/** Light-tone lighting (kept as tuned). */
const DAY = { hemi: 1.05, key: 2.4, fill: 0.55, env: 0.55 } as const;
/** Night lighting; the rim light's intensity is STAGE_TONES.night.rim. */
const NIGHT = { hemi: 0.55, key: 2.0, fill: 0.35, env: 0.35 } as const;
/** Colour of the camera-relative rim / back light (night only). */
const RIM_COLOR = '#a9c1ff';
/**
 * Rim light direction in camera-aligned terms: `back` along the view direction (behind the
 * subject), `side` to the camera's right, `up` overhead. Normalised at use.
 */
const RIM_DIR = { back: 1.0, side: 0.55, up: 0.75 } as const;

/** Ground-pool radius as a multiple of the camera-to-target distance. */
const POOL_RADIUS_PER_DIST = 1.6;
/** Ground-pool radius limits (world units). */
const POOL_MIN_RADIUS = 10;
const POOL_MAX_RADIUS = 600;
/** Fraction of the radius that stays at full `floor` colour before the falloff starts (0 = peaked). */
const POOL_CORE = 0.0;
/** Pool radius snaps to 1/POOL_RADIUS_STEPS octaves and its centre to this fraction of the radius. */
const POOL_RADIUS_STEPS = 8;
const POOL_CENTER_SNAP = 0.08;
/** Rate (1/s) at which the pool eases toward its snapped goal: big = follows tightly, small = lazy. */
const POOL_FOLLOW = 2.5;
/** Pool height: just below the shadow floor (y = -0.01); it writes no depth, so they cannot z-fight. */
const POOL_Y = -0.02;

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
        intensity={night ? NIGHT.key : DAY.key}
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
    mat.opacity = t.shadowOpacity;
  }, [mat, tone]);
  useEffect(() => () => mat.dispose(), [mat]);
  return (
    <mesh rotation-x={-Math.PI / 2} position={[0, -0.01, 0]} receiveShadow material={mat} renderOrder={-10}>
      <planeGeometry args={[3000, 3000]} />
    </mesh>
  );
}

/**
 * Ground pool: a floor-level disc, slightly lighter than the stage under the subject and fading
 * smoothly (zero slope at the rim) to exactly `bg`, so it has no visible edge and merges with the
 * backdrop and fog. Same colour handling as Backdrop: linear uniforms, `colorspace_fragment` (a
 * no-op into the linear composer buffer) and scene fog toward `bg`, so at its rim (or with
 * floor = bg) a pool pixel is bit-identical to a bg-coloured backdrop pixel.
 *
 * Opaque, drawn right after the backdrop (renderOrder), no depth write: clay and the transparent
 * shadow floor draw over it, and N8AO still reads the shadow floor's depth as before.
 * It follows the orbit target in XZ and scales with the viewing distance; the goal is snapped
 * (radius in 1/8 octaves, centre to a fraction of the radius) and eased toward, so orbiting never
 * moves it and pans / fly-tos glide rather than drag it along.
 */
function GroundPool({ tone }: { tone: StageTone }) {
  const ref = useRef<Mesh>(null);
  const mat = useMemo(
    () =>
      new ShaderMaterial({
        depthWrite: false,
        fog: true,
        uniforms: UniformsUtils.merge([
          UniformsLib.fog,
          { base: { value: new Color() }, floorCol: { value: new Color() }, core: { value: POOL_CORE } },
        ]),
        vertexShader: /* glsl */ `
          #include <fog_pars_vertex>
          varying vec2 vLocal;
          void main() {
            vLocal = position.xy;
            vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
            gl_Position = projectionMatrix * mvPosition;
            #include <fog_vertex>
          }`,
        fragmentShader: /* glsl */ `
          uniform vec3 base; uniform vec3 floorCol; uniform float core;
          varying vec2 vLocal;
          #include <fog_pars_fragment>
          void main() {
            float w = 1.0 - smoothstep(core, 1.0, length(vLocal));
            gl_FragColor = vec4(mix(base, floorCol, w), 1.0);
            #include <colorspace_fragment>
            #include <fog_fragment>
          }`,
      }),
    [],
  );
  useEffect(() => {
    const t = STAGE_TONES[tone];
    mat.uniforms.base.value.set(t.bg);
    mat.uniforms.floorCol.value.set(t.floor);
  }, [mat, tone]);
  useEffect(() => () => mat.dispose(), [mat]);

  const state = useRef({ x: 0, z: 0, r: -1 });
  useFrame((_, dt) => {
    const m = ref.current;
    if (!m) return;
    const span = Math.max(1, cam.pos.distanceTo(cam.target));
    const raw = Math.min(POOL_MAX_RADIUS, Math.max(POOL_MIN_RADIUS, span * POOL_RADIUS_PER_DIST));
    const goalR = Math.pow(2, Math.round(Math.log2(raw) * POOL_RADIUS_STEPS) / POOL_RADIUS_STEPS);
    const snap = goalR * POOL_CENTER_SNAP;
    const goalX = Math.round(cam.target.x / snap) * snap;
    const goalZ = Math.round(cam.target.z / snap) * snap;
    const s = state.current;
    if (s.r < 0) {
      s.x = goalX;
      s.z = goalZ;
      s.r = goalR;
    } else {
      const k = 1 - Math.exp(-Math.min(dt, 0.1) * POOL_FOLLOW);
      s.x += (goalX - s.x) * k;
      s.z += (goalZ - s.z) * k;
      s.r += (goalR - s.r) * k;
    }
    m.position.set(s.x, POOL_Y, s.z);
    m.scale.setScalar(s.r);
  });
  return (
    <mesh ref={ref} rotation-x={-Math.PI / 2} renderOrder={-500} material={mat}>
      <circleGeometry args={[1, 96]} />
    </mesh>
  );
}

/**
 * Cool back light for the night stage, kept behind and to the right of the subject from wherever
 * the camera orbits, so clay silhouettes pick up a faint cool edge against the dark background.
 * No shadows. Direction only: the light's target stays at the origin.
 */
function RimLight({ intensity }: { intensity: number }) {
  const ref = useRef<DirectionalLight>(null);
  const tmp = useMemo(() => new Vector3(), []);
  useFrame(() => {
    const l = ref.current;
    if (!l) return;
    let fx = cam.target.x - cam.pos.x;
    let fz = cam.target.z - cam.pos.z;
    const len = Math.hypot(fx, fz);
    if (len < 1e-4) return; // looking straight down: keep the last direction
    fx /= len;
    fz /= len;
    // Camera right on the ground plane = forward × up.
    tmp.set(fx * RIM_DIR.back - fz * RIM_DIR.side, RIM_DIR.up, fz * RIM_DIR.back + fx * RIM_DIR.side).normalize();
    l.position.copy(tmp).multiplyScalar(100);
  });
  return <directionalLight ref={ref} intensity={intensity} color={RIM_COLOR} />;
}

export function Stage({ quality, tone }: { quality: 'high' | 'low'; tone: StageTone }) {
  const t = STAGE_TONES[tone];
  const night = !t.light;
  const L = night ? NIGHT : DAY;
  return (
    <>
      <color attach="background" args={[t.bg]} />
      <fog attach="fog" args={[t.bg, 160, 900]} />
      <Backdrop tone={tone} />
      <GroundPool tone={tone} />
      {quality === 'high' && <SoftShadows size={18} samples={12} focus={0.6} />}

      <hemisphereLight args={[night ? '#c9d4ea' : '#ffffff', t.bg, L.hemi]} />
      <KeyLight quality={quality} night={night} />
      <directionalLight position={[40, 18, 30]} intensity={L.fill} color="#dfe9ff" />
      {t.rim > 0 && <RimLight intensity={t.rim} />}

      {/* Soft studio reflections: a wide overhead softbox and two low side cards. */}
      <Environment resolution={128} frames={1} environmentIntensity={L.env}>
        <Lightformer form="rect" intensity={2} color="#ffffff" position={[0, 14, 4]} rotation-x={Math.PI / 2} scale={[30, 30, 1]} />
        <Lightformer form="rect" intensity={0.8} color="#fff1de" position={[-18, 4, 6]} rotation-y={Math.PI / 2} scale={[16, 6, 1]} />
        <Lightformer form="rect" intensity={0.6} color="#e4eeff" position={[18, 4, 6]} rotation-y={-Math.PI / 2} scale={[16, 6, 1]} />
      </Environment>

      <ShadowFloor tone={tone} />
    </>
  );
}
