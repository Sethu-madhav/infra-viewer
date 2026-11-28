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
  /**
   * Keep the card inside the visible canvas area by sliding it: horizontally between the HUD side
   * panels, vertically below the top bar / A/B diff banner and above the timeline. If it is still
   * taller than that band it gets a max-height and scrolls.
   */
  const keepInView = (el: HTMLDivElement, x: number, y: number) => {
    const card = el.firstElementChild as HTMLElement | null;
    if (!card) return;
    const canvas = gl.domElement.getBoundingClientRect();
    const drawer = document.querySelector('.lb-drawer')?.getBoundingClientRect();
    const sidebar = document.querySelector('.lb-sidebar')?.getBoundingClientRect();
    const pad = 12;
    const minX = Math.max(pad, sidebar && sidebar.right > canvas.left ? sidebar.right - canvas.left + pad : pad);
    const maxX = (drawer && drawer.left < canvas.right ? drawer.left - canvas.left : canvas.width) - pad;
    const below = (sel: string) => {
      const r = document.querySelector(sel)?.getBoundingClientRect();
      return r && r.height > 0 && r.bottom > canvas.top && r.top < canvas.top + canvas.height / 2 ? r.bottom - canvas.top + pad : pad;
    };
    const minY = Math.max(pad, below('.lb-topbar'), below('.lb-diff'));
    const tl = document.querySelector('.lb-timeline')?.getBoundingClientRect();
    const maxY = (tl && tl.height > 0 && tl.top < canvas.bottom ? tl.top - canvas.top : canvas.height) - pad;
    const body = card.firstElementChild as HTMLElement | null; // the scrollable .lb-inspect
    const maxH = `${Math.max(160, Math.floor(Math.min(maxY - minY, 560, window.innerHeight * 0.7)))}px`;
    if (body && body.style.maxHeight !== maxH) body.style.maxHeight = maxH;
    const w = card.offsetWidth;
    const h = card.offsetHeight;
    const left = x + 18;
    const top = y - h * 0.45;
    const dx = Math.round(Math.max(minX - left, Math.min(0, maxX - (left + w))));
    const dy = Math.round(Math.max(minY - top, Math.min(0, maxY - (top + h))));
    const t = `translate(${18 + dx}px, ${dy - h * 0.45}px)`;
    if (card.style.transform !== t) card.style.transform = t;
    // Leader from the anchor (the wrapper's origin, before the translate) to the card's nearer side.
    const leader = card.lastElementChild as HTMLElement | null;
    if (leader?.classList.contains('lb-leader')) {
      const ax = -(18 + dx);
      const ay = h * 0.45 - dy;
      const ex = ax < 0 ? 0 : w;
      const ey = Math.max(14, Math.min(h - 14, ay));
      const len = Math.hypot(ex - ax, ey - ay);
      const hidden = ax >= 0 && ax <= w; // the card was slid over its own anchor
      const css = hidden ? 'display:none' : `left:${ax.toFixed(1)}px;top:${ay.toFixed(1)}px;width:${len.toFixed(1)}px;transform:rotate(${Math.atan2(ey - ay, ex - ax).toFixed(4)}rad)`;
      if (leader.dataset.css !== css) {
        leader.dataset.css = css;
        leader.style.cssText = css;
      }
    }
  };
  if (!side || !selected || !anchor) return null;
  const pos: [number, number, number] = [anchor.center.x + anchor.radius * 0.55, anchor.center.y + anchor.radius * 0.2, anchor.center.z];
  return (
    <SceneHtml position={pos} style={{ transform: 'translate(18px, -45%)' }} onFrame={keepInView}>
      <InspectCard side={side} slot={selected} />
      {/* Positioned each frame by keepInView; it stays after the card so `body` is still the card. */}
      <span className="lb-leader" aria-hidden="true" />
    </SceneHtml>
  );
}
