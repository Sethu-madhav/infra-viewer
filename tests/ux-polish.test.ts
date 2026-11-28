import { beforeEach, describe, expect, it } from 'vitest';
import { parseShorthandNumber } from '@/ui/controls';
import { useStore } from '@/state/store';

describe('parseShorthandNumber', () => {
  it('reads k as 1024 on power-of-two params and 1000 elsewhere', () => {
    expect(parseShorthandNumber('8k', 'pow2')).toBe(8192);
    expect(parseShorthandNumber('8k', 'log')).toBe(8000);
    expect(parseShorthandNumber('8k', 'linear')).toBe(8000);
    expect(parseShorthandNumber('64K', 'pow2')).toBe(65536);
  });

  it('handles large suffixes, decimals, separators and binary units', () => {
    expect(parseShorthandNumber('15T')).toBe(1.5e13);
    expect(parseShorthandNumber('4.5B')).toBe(4.5e9);
    expect(parseShorthandNumber('16,384')).toBe(16384);
    expect(parseShorthandNumber('64Ki')).toBe(65536);
  });

  it('rejects garbage with NaN', () => {
    for (const bad of ['', 'abc', '8kk', '1.2.3', 'k8']) expect(parseShorthandNumber(bad), bad).toBeNaN();
  });
});

describe('focusSlot cross-zoom navigation', () => {
  const initial = useStore.getState();
  beforeEach(() => useStore.setState(initial, true));

  it('jumps from layer to cluster for hardware and keeps the selection', () => {
    useStore.getState().setZoom('layer');
    useStore.getState().focusSlot('hardware');
    const s = useStore.getState();
    expect(s.zoom).toBe('cluster');
    expect(s.selectedSlot).toBe('hardware');
  });

  it('jumps from cluster to layer for the FFN', () => {
    useStore.getState().setZoom('cluster');
    useStore.getState().focusSlot('ffn');
    const s = useStore.getState();
    expect(s.zoom).toBe('layer');
    expect(s.selectedSlot).toBe('ffn');
  });

  it('stays in micro and swaps the micro subject for a micro slot', () => {
    useStore.getState().setZoom('micro');
    useStore.getState().setMicroSlot('attention');
    const nonce = useStore.getState().flyNonce;
    useStore.getState().focusSlot('norm');
    const s = useStore.getState();
    expect(s.zoom).toBe('micro');
    expect(s.microSlot).toBe('norm');
    expect(s.selectedSlot).toBe('norm');
    expect(s.flyNonce).toBe(nonce + 1);
  });

  it('setMicroSlot re-frames the camera in micro view', () => {
    useStore.getState().setZoom('micro');
    useStore.getState().setMicroSlot('attention');
    const nonce = useStore.getState().flyNonce;
    useStore.getState().setMicroSlot('embedding');
    expect(useStore.getState().flyNonce).toBe(nonce + 1);
  });
});
