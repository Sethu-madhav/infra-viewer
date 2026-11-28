import { describe, expect, it } from 'vitest';
import { PRESETS } from '@/data/presets';
import { sanitizeConfig } from '@/state/sanitize';
import { decodeShared, encodeShared, encodeSharedCompact, fromBase64Url, parseImported, toBase64Url } from '@/state/url';
import { useStore } from '@/state/store';
import { presetConfig } from './helpers';

describe('share URLs', () => {
  it('compact links round-trip every preset exactly', () => {
    for (const p of PRESETS) {
      const a = sanitizeConfig(p.config).config;
      const d = decodeShared('#' + encodeSharedCompact({ a, zoom: 'layer' }))!;
      expect(d.zoom).toBe('layer');
      expect(sanitizeConfig(d.a).config, p.id).toEqual(a);
    }
  });

  it('compact links are shorter than the legacy full form', () => {
    const a = sanitizeConfig(presetConfig('llama3-405b')).config;
    const full = encodeShared({ a, zoom: 'layer' });
    const compact = encodeSharedCompact({ a, zoom: 'layer' });
    expect(compact.length).toBeLessThan(full.length);
    const cluster = decodeShared('#' + encodeSharedCompact({ a, zoom: 'cluster' }))!;
    expect(cluster.zoom).toBe('cluster');
    expect(sanitizeConfig(cluster.a).config).toEqual(a);
  });

  it('legacy full-form and A/B hashes still decode config A', () => {
    const a = sanitizeConfig(presetConfig('gpt3-175b')).config;
    const b = sanitizeConfig(presetConfig('minimal-1b')).config;
    const legacy = toBase64Url(JSON.stringify({ a, b, ab: 'ghost', zoom: 'micro' }));
    const d = decodeShared('#' + legacy)!;
    expect(sanitizeConfig(d.a).config).toEqual(a);
    expect(d.zoom).toBe('micro');
  });

  it('omits micro / heat at their defaults', () => {
    const a = sanitizeConfig(presetConfig('llama3-70b')).config;
    const raw = JSON.parse(fromBase64Url(encodeSharedCompact({ a, zoom: 'layer', micro: 'attention', heat: false })));
    expect(raw).not.toHaveProperty('micro');
    expect(raw).not.toHaveProperty('heat');
    const d = decodeShared('#' + encodeSharedCompact({ a, zoom: 'layer' }))!;
    expect(d.micro).toBe('attention');
    expect(d.heat).toBe(false);
  });

  it('rejects an unknown micro subject', () => {
    const a = sanitizeConfig(presetConfig('llama3-70b')).config;
    const hash = encodeSharedCompact({ a, zoom: 'micro' });
    const raw = JSON.parse(fromBase64Url(hash));
    const tampered = toBase64Url(JSON.stringify({ ...raw, micro: 'moe' }));
    expect(decodeShared('#' + tampered)!.micro).toBe('attention');
  });

  it('round-trips micro and heat through share links and imported bundles', () => {
    const a = sanitizeConfig(presetConfig('llama3-70b')).config;
    const d = decodeShared('#' + encodeSharedCompact({ a, zoom: 'micro', micro: 'ffn', heat: true }))!;
    expect(d.micro).toBe('ffn');
    expect(d.heat).toBe(true);

    const imp = parseImported(JSON.stringify({ a, zoom: 'micro', micro: 'ffn', heat: true }))!;
    expect(imp.micro).toBe('ffn');
    expect(imp.heat).toBe(true);
    const before = useStore.getState();
    useStore.getState().loadConfig(imp, 'import');
    expect(useStore.getState().microSlot).toBe('ffn');
    expect(useStore.getState().heatmap).toBe(true);
    useStore.setState(before, true);
  });
});
