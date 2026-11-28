import { useEffect, useRef } from 'react';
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
  /** Safe band inside the canvas (canvas px), cached; refreshed only when the layout changes. */
  const safe = useRef({ minX: 12, maxX: 0, minY: 12, maxY: 0, maxH: '' });
  const size = useRef({ w: 0, h: 0 });
  const cardEl = useRef<HTMLElement | null>(null);
  const ro = useRef<ResizeObserver | null>(null);

  // Measure the HUD layout (sidebar, drawer, top bar, A/B diff banner, timeline) against the canvas.
  // This is the only place that reads layout; the per-frame keepInView uses the cached numbers.
  useEffect(() => {
    const pad = 12;
    const measure = () => {
      const canvas = gl.domElement.getBoundingClientRect();
      const rect = (sel: string) => document.querySelector(sel)?.getBoundingClientRect();
      const drawer = rect('.lb-drawer');
      const sidebar = rect('.lb-sidebar');
      const minX = Math.max(pad, sidebar && sidebar.width > 0 && sidebar.right > canvas.left ? sidebar.right - canvas.left + pad : pad);
      const maxX = (drawer && drawer.width > 0 && drawer.left < canvas.right ? drawer.left - canvas.left : canvas.width) - pad;
      const below = (sel: string) => {
        const r = rect(sel);
        return r && r.height > 0 && r.bottom > canvas.top && r.top < canvas.top + canvas.height / 2 ? r.bottom - canvas.top + pad : pad;
      };
      const minY = Math.max(pad, below('.lb-topbar'), below('.lb-diff'));
      const tl = rect('.lb-timeline');
      const maxY = (tl && tl.height > 0 && tl.top < canvas.bottom ? tl.top - canvas.top : canvas.height) - pad;
      const maxH = `${Math.max(160, Math.floor(Math.min(maxY - minY, 560, window.innerHeight * 0.7)))}px`;
      safe.current = { minX, maxX, minY, maxY, maxH };
      const body = cardEl.current?.firstElementChild as HTMLElement | null; // the scrollable .lb-inspect
      if (body && body.style.maxHeight !== maxH) body.style.maxHeight = maxH;
    };
    const observer = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.target === cardEl.current) {
          const b = e.borderBoxSize?.[0];
          size.current = b ? { w: b.inlineSize, h: b.blockSize } : { w: (e.target as HTMLElement).offsetWidth, h: (e.target as HTMLElement).offsetHeight };
        }
      }
      measure();
    });
    ro.current = observer;
    observer.observe(gl.domElement);
    for (const sel of ['.lb-diff', '.lb-sidebar', '.lb-drawer', '.lb-topbar', '.lb-timeline']) {
      const el = document.querySelector(sel);
      if (el) observer.observe(el);
    }
    if (cardEl.current) observer.observe(cardEl.current);
    // Panels slide in and out with CSS transitions, which ResizeObserver does not see.
    const onTransition = (e: TransitionEvent) => {
      if ((e.target as Element | null)?.matches?.('.lb-sidebar, .lb-drawer, .lb-diff, .lb-timeline')) measure();
    };
    let raf = 0;
    const later = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(measure);
    };
    const unsub = useStore.subscribe((s, p) => {
      if (s.sidebarOpen !== p.sidebarOpen || s.telemetryOpen !== p.telemetryOpen || s.abMode !== p.abMode || s.selectedSlot !== p.selectedSlot || s.activeSide !== p.activeSide) later();
    });
    window.addEventListener('resize', later);
    document.addEventListener('transitionend', onTransition);
    measure();
    return () => {
      cancelAnimationFrame(raf);
      unsub();
      window.removeEventListener('resize', later);
      document.removeEventListener('transitionend', onTransition);
      observer.disconnect();
      ro.current = null;
    };
  }, [gl, selected, side]);

  /**
   * Keep the card inside the visible canvas area by sliding it: horizontally between the HUD side
   * panels, vertically below the top bar / A/B diff banner and above the timeline. Runs every frame,
   * so it only reads cached numbers and writes styles when they change.
   */
  const keepInView = (el: HTMLDivElement, x: number, y: number) => {
    const card = el.firstElementChild as HTMLElement | null;
    if (!card) return;
    if (cardEl.current !== card) {
      // A new card mounted: observe it and take its size once.
      if (cardEl.current) ro.current?.unobserve(cardEl.current);
      cardEl.current = card;
      ro.current?.observe(card);
      size.current = { w: card.offsetWidth, h: card.offsetHeight };
      const body = card.firstElementChild as HTMLElement | null;
      if (body && safe.current.maxH && body.style.maxHeight !== safe.current.maxH) body.style.maxHeight = safe.current.maxH;
    }
    const { minX, maxX, minY, maxY } = safe.current;
    const { w, h } = size.current;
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
    // z 24: above scene labels and scaffold tags (20), below the HUD panels, top bar and timeline.
    <SceneHtml position={pos} zIndex={24} style={{ transform: 'translate(18px, -45%)' }} onFrame={keepInView}>
      <InspectCard side={side} slot={selected} />
      {/* Positioned each frame by keepInView; it stays after the card so `body` is still the card. */}
      <span className="lb-leader" aria-hidden="true" />
    </SceneHtml>
  );
}
