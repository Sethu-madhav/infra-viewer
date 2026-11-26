import { useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { PerformanceMonitor } from '@react-three/drei';
import { Bloom, EffectComposer, SMAA, ToneMapping, Vignette } from '@react-three/postprocessing';
import { ToneMappingMode } from 'postprocessing';
import { NoToneMapping } from 'three';
import { useStore, type Side } from '@/state/store';
import { Stage } from './Stage';
import { CameraDirector, CameraRig, cam } from './CameraRig';
import { ArchScene } from './ArchScene';
import { InspectPopover } from './InspectPopover';

/**
 * Post chain, linear in → display out. The renderer itself does no tone mapping (NoToneMapping);
 * ToneMapping is the last effect, the equivalent of three's OutputPass, so it runs exactly once.
 * - Composer buffers are not multisampled by the WebGL context (`antialias` is off), so the high
 *   tier uses composer MSAA and the low tier (split view, two canvases) gets SMAA, which works in
 *   linear space and therefore sits before tone mapping.
 * - Khronos PBR Neutral keeps the sRGB-designed palette's hues; ACES skews bright blues toward
 *   violet and oversaturates emissive highlights.
 */
function Effects({ quality }: { quality: 'high' | 'low' }) {
  return (
    <EffectComposer multisampling={quality === 'high' ? 4 : 0}>
      <Bloom mipmapBlur luminanceThreshold={1.1} luminanceSmoothing={0.3} intensity={0.45} radius={0.6} />
      <Vignette eskil={false} offset={0.3} darkness={0.45} />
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
  // Adaptive resolution (drei PerformanceMonitor): drop to 1× when the measured frame rate declines,
  // restore when it recovers. Driven through the `dpr` prop, since the Canvas re-applies it on render.
  const [degraded, setDegraded] = useState(false);
  return (
    <Canvas
      dpr={degraded ? 1 : DPR_FULL[quality]}
      gl={{ antialias: false, powerPreference: 'high-performance', toneMapping: NoToneMapping }}
      camera={{ fov: 40, near: 0.1, far: 1500, position: [cam.pos.x, cam.pos.y, cam.pos.z] }}
      onPointerMissed={() => select(null)}
      onPointerLeave={() => {
        document.body.style.cursor = '';
        const st = useStore.getState();
        if (st.hoveredSide === side && st.hoveredSlot) st.hover(null, side);
      }}
    >
      <PerformanceMonitor onDecline={() => setDegraded(true)} onIncline={() => setDegraded(false)} flipflops={3} onFallback={() => setDegraded(true)} />
      <Stage quality={quality} />
      <CameraRig side={side} />
      {side === 'a' && <CameraDirector />}
      <ArchScene side={side} quality={quality} />
      {ghostB && <ArchScene side="b" ghost quality={quality} />}
      <InspectPopover hostSides={ghostB ? ['a', 'b'] : [side]} />
      <Effects quality={quality} />
    </Canvas>
  );
}
