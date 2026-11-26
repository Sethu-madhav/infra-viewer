import { SceneHtml } from './SceneHtml';
import { useThree } from '@react-three/fiber';
import { useStore, type Side } from '@/state/store';
import { InspectCard } from '@/ui/InspectCard';
import { useSlotAnchor } from './SceneLabels';

/** <SceneHtml> popover anchored beside the selected slot visual (in the canvas hosting `hostSides`). */
export function InspectPopover({ hostSides }: { hostSides: Side[] }) {
  const activeSide = useStore((s) => s.activeSide);
  const selected = useStore((s) => s.selectedSlot);
  const side = hostSides.includes(activeSide) ? activeSide : null;
  const anchor = useSlotAnchor(side ?? 'a', side ? selected : null);
  const gl = useThree((s) => s.gl);
  /** Keep the card inside the visible canvas area, between the HUD side panels, by sliding it. */
  const keepInView = (el: HTMLDivElement, x: number, y: number) => {
    const card = el.firstElementChild as HTMLElement | null;
    if (!card) return;
    const canvas = gl.domElement.getBoundingClientRect();
    const drawer = document.querySelector('.lb-drawer')?.getBoundingClientRect();
    const sidebar = document.querySelector('.lb-sidebar')?.getBoundingClientRect();
    const pad = 12;
    const minX = Math.max(pad, sidebar && sidebar.right > canvas.left ? sidebar.right - canvas.left + pad : pad);
    const maxX = (drawer && drawer.left < canvas.right ? drawer.left - canvas.left : canvas.width) - pad;
    const w = card.offsetWidth;
    const h = card.offsetHeight;
    const left = x + 18;
    const top = y - h * 0.45;
    const dx = Math.round(Math.max(minX - left, Math.min(0, maxX - (left + w))));
    const dy = Math.round(Math.max(pad - top, Math.min(0, canvas.height - pad - (top + h))));
    const t = `translate(${18 + dx}px, ${dy - h * 0.45}px)`;
    if (card.style.transform !== t) card.style.transform = t;
  };
  if (!side || !selected || !anchor) return null;
  const pos: [number, number, number] = [anchor.center.x + anchor.radius * 0.55, anchor.center.y + anchor.radius * 0.2, anchor.center.z];
  return (
    <SceneHtml position={pos} style={{ transform: 'translate(18px, -45%)' }} onFrame={keepInView}>
      <InspectCard side={side} slot={selected} />
    </SceneHtml>
  );
}
