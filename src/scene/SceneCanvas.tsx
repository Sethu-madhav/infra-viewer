import { Canvas } from '@react-three/fiber';
import { Bloom, EffectComposer, ToneMapping, Vignette } from '@react-three/postprocessing';
import { ToneMappingMode } from 'postprocessing';
import { NoToneMapping } from 'three';
import { useStore, type Side } from '@/state/store';
import { Stage } from './Stage';
import { CameraDirector, CameraRig, cam } from './CameraRig';
import { ArchScene } from './ArchScene';
import { InspectPopover } from './InspectPopover';

function Effects({ quality }: { quality: 'high' | 'low' }) {
  return (
    <EffectComposer multisampling={quality === 'high' ? 4 : 0}>
      <Bloom mipmapBlur luminanceThreshold={1.25} luminanceSmoothing={0.25} intensity={0.38} radius={0.55} />
      <Vignette eskil={false} offset={0.3} darkness={0.5} />
      <ToneMapping mode={ToneMappingMode.ACES_FILMIC} />
    </EffectComposer>
  );
}

interface Props {
  side: Side;
  /** Render config B as a translucent ghost inside this (A) canvas. */
  ghostB?: boolean;
  quality: 'high' | 'low';
}

/** One WebGL canvas: stage, camera rig, the side's scene (+ optional ghost B), popover, post FX. */
export function SceneCanvas({ side, ghostB = false, quality }: Props) {
  const select = useStore((s) => s.select);
  return (
    <Canvas
      dpr={quality === 'high' ? [1, 2] : [1, 1.5]}
      gl={{ antialias: false, powerPreference: 'high-performance', toneMapping: NoToneMapping }}
      camera={{ fov: 40, near: 0.1, far: 1500, position: [cam.pos.x, cam.pos.y, cam.pos.z] }}
      onPointerMissed={() => select(null)}
      onPointerLeave={() => {
        document.body.style.cursor = '';
        const st = useStore.getState();
        if (st.hoveredSide === side && st.hoveredSlot) st.hover(null, side);
      }}
    >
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
