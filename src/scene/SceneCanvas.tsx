import { useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { PerformanceMonitor } from '@react-three/drei';
import { Bloom, EffectComposer, N8AO, SMAA, ToneMapping } from '@react-three/postprocessing';
import { ToneMappingMode } from 'postprocessing';
import { NoToneMapping, PCFSoftShadowMap } from 'three';
import { useStore, type Side } from '@/state/store';
import { STAGE_TONES, type StageTone } from '@/visuals/theme';
import { useStageTone } from '@/ui/stage';
import { Stage } from './Stage';
import { CameraDirector, CameraRig, cam } from './CameraRig';
import { ArchScene } from './ArchScene';
import { InspectPopover } from './InspectPopover';

/**
 * Post chain, linear in → display out. The renderer itself does no tone mapping (NoToneMapping);
 * ToneMapping is the last effect, the equivalent of three's OutputPass, so it runs exactly once.
 * - N8AO (screen-space radius, so it reads the same at every zoom level) gives the clay its soft
 *   contact darkening in creases and where parts meet a plinth, tinted with the stage's shade.
 * - Bloom only on the night stage, where small lit parts (LEDs, tokens) may glow a little.
 * - Composer buffers are not multisampled by the WebGL context (`antialias` is off), so the high
 *   tier uses composer MSAA and the low tier (split view, two canvases) gets SMAA, which works in
 *   linear space and therefore sits before tone mapping.
 * - Khronos PBR Neutral keeps the sRGB-designed palette's hues; ACES skews bright blues toward
 *   violet and oversaturates emissive highlights.
 */
function Effects({ quality, tone }: { quality: 'high' | 'low'; tone: StageTone }) {
  const t = STAGE_TONES[tone];
  return (
    <EffectComposer multisampling={quality === 'high' ? 4 : 0}>
      <N8AO
        screenSpaceRadius
        aoRadius={quality === 'high' ? 44 : 32}
        distanceFalloff={0.3}
        intensity={t.light ? 2.6 : 3.2}
        color={t.shadow}
        quality={quality === 'high' ? 'ultra' : 'performance'}
        halfRes={quality === 'low'}
      />
      {t.light ? <></> : <Bloom mipmapBlur luminanceThreshold={1.0} luminanceSmoothing={0.3} intensity={0.3} radius={0.55} />}
      {quality === 'low' ? <SMAA /> : <></>}
      <ToneMapping mode={ToneMappingMode.NEUTRAL} />
    </EffectComposer>
  );
}

const DPR_FULL: Record<'high' | 'low', [number, number]> = { high: [1, 2], low: [1, 1.5] };

interface Props {
  side: Side;
  /** Render config B as a translucent ghost inside this (A) canvas. */
  ghostB?: boolean;
  quality: 'high' | 'low';
}

/** One WebGL canvas: stage, camera rig, the side's scene (+ optional ghost B), popover, post FX. */
export function SceneCanvas({ side, ghostB = false, quality }: Props) {
  const select = useStore((s) => s.select);
  const tone = useStageTone();
  // Adaptive resolution (drei PerformanceMonitor): drop to 1× when the measured frame rate declines,
  // restore when it recovers. Driven through the `dpr` prop, since the Canvas re-applies it on render.
  const [degraded, setDegraded] = useState(false);
  return (
    <Canvas
      dpr={degraded ? 1 : DPR_FULL[quality]}
      gl={{ antialias: false, powerPreference: 'high-performance', toneMapping: NoToneMapping }}
      shadows={{ type: PCFSoftShadowMap }}
      camera={{ fov: 40, near: 0.1, far: 1500, position: [cam.pos.x, cam.pos.y, cam.pos.z] }}
      onPointerMissed={() => select(null)}
      onPointerLeave={() => {
        document.body.style.cursor = '';
        const st = useStore.getState();
        if (st.hoveredSide === side && st.hoveredSlot) st.hover(null, side);
      }}
    >
      <PerformanceMonitor onDecline={() => setDegraded(true)} onIncline={() => setDegraded(false)} flipflops={3} onFallback={() => setDegraded(true)} />
      <Stage quality={quality} tone={tone} />
      <CameraRig side={side} />
      {side === 'a' && <CameraDirector />}
      <ArchScene side={side} quality={quality} />
      {ghostB && <ArchScene side="b" ghost quality={quality} />}
      <InspectPopover hostSides={ghostB ? ['a', 'b'] : [side]} />
      <Effects quality={quality} tone={tone} />
    </Canvas>
  );
}
