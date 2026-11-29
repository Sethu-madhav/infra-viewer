import { useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { PerformanceMonitor } from '@react-three/drei';
import { Bloom, EffectComposer, N8AO, SMAA, ToneMapping, Vignette } from '@react-three/postprocessing';
import { EffectPass, ToneMappingMode, VignetteTechnique, type EffectComposer as EffectComposerImpl } from 'postprocessing';
import { NoToneMapping, PCFSoftShadowMap } from 'three';
import { useStore } from '@/state/store';
import { STAGE_TONES, type StageTone } from '@/visuals/theme';
import { useStageTone } from '@/ui/stage';
import { Stage } from './Stage';
import { CameraDirector, CameraRig, cam } from './CameraRig';
import { ArchScene } from './ArchScene';
import { InspectPopover } from './InspectPopover';
import { LibraryScene } from './LibraryScene';
import { useLibrary } from '@/state/library';

/**
 * Post chain, linear in → display out. The renderer itself does no tone mapping (NoToneMapping);
 * ToneMapping is the last effect, the equivalent of three's OutputPass, so it runs exactly once.
 * - N8AO (screen-space radius, so it reads the same at every zoom level) gives the clay its soft
 *   contact darkening in creases and where parts meet a plinth, tinted with the stage's shade.
 * - Bloom only on the night stage, where small lit parts (LEDs, tokens) may glow a little.
 * - Composer buffers are not multisampled by the WebGL context (`antialias` is off), so the high
 *   tier uses composer MSAA and the low tier gets SMAA, which works in linear space and therefore
 *   sits before tone mapping.
 * - Khronos PBR Neutral keeps the sRGB-designed palette's hues; ACES skews bright blues toward
 *   violet and oversaturates emissive highlights. Its toe crushes near-black values, which is why
 *   the night stage colours in STAGE_TONES are much lighter than what they show on screen.
 * - Night only: a faint quadratic vignette (Eskil: mix toward black by |uv·offset|²), in scene
 *   linear before tone mapping like lens falloff. Corner darkening = 2·(VIGNETTE_OFFSET/2)².
 * - The final (to-screen) pass dithers its 8-bit output (±½ LSB after sRGB encoding), so the
 *   wide, shallow night gradients (backdrop, ground pool, vignette) don't band.
 */
const VIGNETTE_OFFSET = 0.5;

function Effects({ quality, tone }: { quality: 'high' | 'low'; tone: StageTone }) {
  const t = STAGE_TONES[tone];
  const composer = useRef<EffectComposerImpl>(null);
  // Passes are rebuilt whenever the effect list changes, so re-check (no allocation) every frame:
  // dither only the pass that writes the display buffer, never a linear intermediate.
  useFrame(() => {
    const passes = composer.current?.passes;
    if (!passes) return;
    for (let i = 0; i < passes.length; i++) {
      const p = passes[i];
      if (p instanceof EffectPass && p.dithering !== p.renderToScreen) p.dithering = p.renderToScreen;
    }
  });
  return (
    <EffectComposer ref={composer} multisampling={quality === 'high' ? 4 : 0}>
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
      {t.light ? <></> : <Vignette technique={VignetteTechnique.ESKIL} offset={VIGNETTE_OFFSET} darkness={1} />}
      <ToneMapping mode={ToneMappingMode.NEUTRAL} />
    </EffectComposer>
  );
}

const DPR_FULL: Record<'high' | 'low', [number, number]> = { high: [1, 2], low: [1, 1.5] };

interface Props {
  quality: 'high' | 'low';
}

/** WebGL canvas: stage, camera rig, the architecture scene (or the module library), inspect popover, post FX. */
export function SceneCanvas({ quality }: Props) {
  const select = useStore((s) => s.select);
  const library = useLibrary((s) => s.open);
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
        if (st.hoveredSlot) st.hover(null);
      }}
    >
      <PerformanceMonitor onDecline={() => setDegraded(true)} onIncline={() => setDegraded(false)} flipflops={3} onFallback={() => setDegraded(true)} />
      <Stage quality={quality} tone={tone} />
      <CameraRig />
      {library ? (
        <LibraryScene quality={quality} />
      ) : (
        <>
          <CameraDirector />
          <ArchScene quality={quality} />
          <InspectPopover />
        </>
      )}
      <Effects quality={quality} tone={tone} />
    </Canvas>
  );
}
