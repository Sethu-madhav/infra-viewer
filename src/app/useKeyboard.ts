import { useEffect } from 'react';
import { ZOOM_LEVELS, goToZoom, useStore } from '@/state/store';
import { setGuideOpen, toggleGuide } from '@/ui/guide';

function isTyping(t: EventTarget | null): boolean {
  const el = t as HTMLElement | null;
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
}

/** Global shortcuts: 1–4 zoom, Space play/pause, H heatmap, B A/B toggle, ? field guide, Esc deselect / close guide. */
export function useKeyboard(): void {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isTyping(e.target) && e.key !== 'Escape') return;
      const st = useStore.getState();
      if (e.key >= '1' && e.key <= '4') {
        goToZoom(ZOOM_LEVELS[Number(e.key) - 1]!);
        e.preventDefault();
      } else if (e.key === ' ' || e.code === 'Space') {
        // Let focused buttons keep their native Space activation.
        if ((e.target as HTMLElement | null)?.tagName === 'BUTTON') return;
        st.togglePlay();
        e.preventDefault();
      } else if (e.key === 'h' || e.key === 'H') {
        st.toggleHeatmap();
      } else if (e.key === 'b' || e.key === 'B') {
        st.cycleAbMode();
      } else if (e.key === '?') {
        toggleGuide();
      } else if (e.key === 'Escape') {
        if (isTyping(e.target)) (e.target as HTMLElement).blur();
        if (st.selectedSlot) st.reframe();
        else setGuideOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}
