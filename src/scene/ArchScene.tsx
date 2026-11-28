import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import type { FrameState, SlotBottleneck } from '@/core/types';
import { SLOTS, layerPlacement } from '@/core/slots';
import { THEME } from '@/visuals/theme';
import { SPEED_SCALE, useStore, type Side } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { clock } from '@/state/clock';
import { useStageTone } from '@/ui/stage';
import { SceneContext, type SceneRuntime } from './sceneContext';
import { SlotVisual } from './SlotVisual';
import { GHOST_OFFSET, slotDepsKey, VIEW_ORIGIN } from './views';
import { StackTower } from './StackTower';
import { LayerExtras } from './LayerExtras';
import { ClusterTraffic } from './ClusterTraffic';
import { HoverTooltip, MicroCaption } from './SceneLabels';

const IDLE: SlotBottleneck = { kind: 'idle', score: 0 };
const LAYER_SLOTS = SLOTS.filter((s) => s.views.includes('layer'));
const CLUSTER_SLOTS = SLOTS.filter((s) => s.views.includes('cluster'));

function makeFrame(): FrameState {
  return {
    time: 0,
    dt: 0,
    phase: 'forward',
    phaseT: 0,
    stepT: 0,
    stepIndex: 0,
    playing: true,
    heatmap: false,
    severity: IDLE,
    heatColor: THEME.bottleneck.idle,
    hovered: false,
    selected: false,
  };
}

/** The single per-scene frame loop: advances the shared clock and drives every visual. */
function FrameDriver({ runtime }: { runtime: SceneRuntime }) {
  const frame = useMemo(makeFrame, []);
  const night = useRef(false);
  night.current = useStageTone() === 'night';
  useFrame((state, dt) => {
    clock.tick(performance.now());
    const st = useStore.getState();
    frame.time = state.clock.elapsedTime;
    frame.dt = dt;
    clock.phaseInto(runtime.side, frame);
    frame.playing = st.playing;
    frame.heatmap = st.heatmap;
    frame.speed = st.speed * SPEED_SCALE;
    frame.stepRate = clock.stepRate(runtime.side);
    frame.night = night.current;
    const bySlot = runtime.sim.current?.bottleneck.bySlot;
    const ghost = runtime.ghost;
    for (const e of runtime.entries) {
      if (e.broken || !e.handle.update) continue;
      const sev = bySlot?.[e.slot] ?? IDLE;
      frame.severity = sev;
      frame.heatColor = THEME.bottleneck[sev.kind] ?? THEME.bottleneck.idle;
      frame.hovered = !ghost && st.hoveredSlot === e.slot && st.hoveredSide === runtime.side;
      frame.selected = !ghost && st.selectedSlot === e.slot && st.activeSide === runtime.side;
      try {
        e.handle.update(frame);
      } catch (err) {
        e.broken = true;
        console.warn(`[LatentBlocks] update() failed for slot ${e.slot}; visual frozen`, err);
      }
    }
    frame.severity = IDLE;
    frame.heatColor = THEME.bottleneck.idle;
    frame.hovered = false;
    frame.selected = false;
    for (const u of runtime.updaters) u(frame);
  });
  return null;
}

interface Props {
  side: Side;
  ghost?: boolean;
  quality: 'high' | 'low';
}

/** All content for one config (side) at the current zoom level. */
export function ArchScene({ side, ghost = false, quality }: Props) {
  const config = useStore((s) => s.configs[side]);
  const zoom = useStore((s) => s.zoom);
  const microSlot = useStore((s) => s.microSlot);
  const sim = simulateSafe(config);

  const runtime = useMemo<SceneRuntime>(
    () => ({ side, ghost, quality, entries: new Set(), updaters: new Set(), sim: { current: sim }, config: { current: config } }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [side, ghost, quality],
  );
  // Kept current during render so child layout effects (visual builds) see fresh values.
  runtime.sim.current = sim;
  runtime.config.current = config;

  const clusterKey = useMemo(
    () => JSON.stringify([config.slots.hardware, config.slots.fabric, config.slots.parallelism, config.slots.ffn?.moduleId]),
    [config.slots.hardware, config.slots.fabric, config.slots.parallelism, config.slots.ffn?.moduleId],
  );

  let content: React.ReactNode = null;
  if (zoom === 'cluster') {
    content = (
      <group position={VIEW_ORIGIN.cluster as unknown as [number, number, number]}>
        {CLUSTER_SLOTS.map((s) => (
          <SlotVisual key={s.id} slot={s.id} selection={config.slots[s.id]} view="cluster" position={s.layerAnchor} depsKey={clusterKey} />
        ))}
        {!ghost && <ClusterTraffic />}
      </group>
    );
  } else if (zoom === 'stack') {
    content = <StackTower />;
  } else if (zoom === 'layer') {
    content = (
      <group position={VIEW_ORIGIN.layer as unknown as [number, number, number]}>
        {LAYER_SLOTS.map((s) => {
          const at = layerPlacement(s.id, config.slots[s.id].moduleId);
          return <SlotVisual key={s.id} slot={s.id} selection={config.slots[s.id]} view="layer" position={at.position} scale={at.scale} depsKey={slotDepsKey(s.id, config)} />;
        })}
        {!ghost && <LayerExtras />}
      </group>
    );
  } else {
    content = (
      <group position={VIEW_ORIGIN.micro as unknown as [number, number, number]}>
        <SlotVisual key={microSlot} slot={microSlot} selection={config.slots[microSlot]} view="micro" position={[0, 0, 0]} depsKey={slotDepsKey(microSlot, config)} />
        {!ghost && <MicroCaption />}
      </group>
    );
  }

  return (
    <SceneContext.Provider value={runtime}>
      <FrameDriver runtime={runtime} />
      <group position={(ghost ? GHOST_OFFSET : [0, 0, 0]) as unknown as [number, number, number]}>{content}</group>
      {!ghost && <HoverTooltip />}
    </SceneContext.Provider>
  );
}
