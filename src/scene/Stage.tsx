import { useEffect, useMemo } from 'react';
import { Environment, Grid, Lightformer, MeshReflectorMaterial } from '@react-three/drei';
import { BackSide, Color, ShaderMaterial } from 'three';
import { THEME } from '@/visuals/theme';

/** Vertical gradient dome (green-black) with a faint, neutral horizon lift. */
function Backdrop() {
  const mat = useMemo(
    () =>
      new ShaderMaterial({
        side: BackSide,
        depthWrite: false,
        fog: false,
        uniforms: {
          top: { value: new Color(THEME.backgroundDeep) },
          mid: { value: new Color('#151b19') },
          horizon: { value: new Color('#243029') },
        },
        vertexShader: /* glsl */ `
          varying vec3 vPos;
          void main() {
            vPos = normalize(position);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }`,
        fragmentShader: /* glsl */ `
          uniform vec3 top; uniform vec3 mid; uniform vec3 horizon;
          varying vec3 vPos;
          void main() {
            float h = vPos.y;
            vec3 c = mix(mid, top, smoothstep(0.0, 0.65, h));
            c = mix(c, horizon, exp(-abs(h) * 9.0) * 0.45);
            c = mix(c, top, smoothstep(0.0, -0.4, h));
            gl_FragColor = vec4(c, 1.0);
          }`,
      }),
    [],
  );
  useEffect(() => () => mat.dispose(), [mat]);
  return (
    <mesh scale={600} renderOrder={-1000} material={mat} frustumCulled={false}>
      <sphereGeometry args={[1, 48, 24]} />
    </mesh>
  );
}

/** Studio stage: backdrop, fog, reflective floor + quiet grid, lights and a local environment. */
export function Stage({ quality }: { quality: 'high' | 'low' }) {
  return (
    <>
      <color attach="background" args={[THEME.backgroundDeep]} />
      <fog attach="fog" args={[THEME.fog, 90, 420]} />
      <Backdrop />

      <ambientLight intensity={0.3} color="#cfd6cf" />
      <directionalLight position={[30, 50, 30]} intensity={1.6} color="#efeee6" />
      <directionalLight position={[-40, 25, -50]} intensity={0.8} color={THEME.accent.magenta} />
      <pointLight position={[-22, 14, 16]} intensity={300} distance={120} color={THEME.accent.teal} />
      <pointLight position={[24, 10, -14]} intensity={220} distance={120} color={THEME.accent.cobalt} />

      <Environment resolution={256} frames={1}>
        <Lightformer form="rect" intensity={2.2} color="#e3e2da" position={[0, 12, -14]} scale={[22, 6, 1]} />
        <Lightformer form="rect" intensity={1.2} color={THEME.accent.teal} position={[-16, 4, 6]} rotation-y={Math.PI / 2} scale={[14, 3, 1]} />
        <Lightformer form="rect" intensity={1.0} color={THEME.accent.magenta} position={[16, 4, 6]} rotation-y={-Math.PI / 2} scale={[14, 3, 1]} />
        <Lightformer form="ring" intensity={0.9} color={THEME.accent.ice} position={[0, 18, 8]} scale={8} />
      </Environment>

      <mesh rotation-x={-Math.PI / 2} position={[0, -0.02, 0]}>
        <planeGeometry args={[900, 900]} />
        {quality === 'high' ? (
          <MeshReflectorMaterial
            resolution={512}
            blur={[320, 90]}
            mixBlur={1}
            mixStrength={1.1}
            mixContrast={1}
            depthScale={0.6}
            minDepthThreshold={0.4}
            maxDepthThreshold={1.3}
            roughness={0.85}
            metalness={0.55}
            color={THEME.floor}
            mirror={0.5}
          />
        ) : (
          <meshStandardMaterial color={THEME.floor} metalness={0.6} roughness={0.55} />
        )}
      </mesh>
      <Grid
        position={[0, 0.005, 0]}
        args={[10, 10]}
        infiniteGrid
        cellSize={1}
        cellThickness={0.5}
        cellColor="#1f2724"
        sectionSize={7}
        sectionThickness={1}
        sectionColor="#34413b"
        fadeDistance={160}
        fadeStrength={2.2}
        followCamera={false}
      />
    </>
  );
}
