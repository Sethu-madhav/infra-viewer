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
      const d = decodeShared('#' + encodeSharedCompact({ a, ab: 'off', zoom: 'layer' }))!;
      expect(d.b, p.id).toBeUndefined();
      expect(d.ab).toBe('off');
      expect(d.zoom).toBe('layer');
      expect(sanitizeConfig(d.a).config, p.id).toEqual(a);
    }
  });

  it('compact links are shorter than the legacy full form and carry B only while A/B is on', () => {
    const a = sanitizeConfig(presetConfig('llama3-405b')).config;
    const b = sanitizeConfig(presetConfig('deepseek-v3')).config;
    const full = encodeShared({ a, b, ab: 'off', zoom: 'layer' });
    const off = encodeSharedCompact({ a, b, ab: 'off', zoom: 'layer' });
    expect(off.length).toBeLessThan(full.length / 2);
    const split = decodeShared('#' + encodeSharedCompact({ a, b, ab: 'split', zoom: 'cluster' }))!;
    expect(split.ab).toBe('split');
    expect(split.zoom).toBe('cluster');
    expect(sanitizeConfig(split.b).config).toEqual(b);
  });

  it('legacy full-form hashes still decode', () => {
    const a = sanitizeConfig(presetConfig('gpt3-175b')).config;
    const b = sanitizeConfig(presetConfig('minimal-1b')).config;
    const d = decodeShared('#' + encodeShared({ a, b, ab: 'ghost', zoom: 'micro' }))!;
    expect(sanitizeConfig(d.a).config).toEqual(a);
    expect(sanitizeConfig(d.b).config).toEqual(b);
    expect(d.ab).toBe('ghost');
    expect(d.zoom).toBe('micro');
  });

  it('omits micro / heat at their defaults', () => {
    const a = sanitizeConfig(presetConfig('llama3-70b')).config;
    const raw = JSON.parse(fromBase64Url(encodeSharedCompact({ a, ab: 'off', zoom: 'layer', micro: 'attention', heat: false })));
    expect(raw).not.toHaveProperty('micro');
    expect(raw).not.toHaveProperty('heat');
    const d = decodeShared('#' + encodeSharedCompact({ a, ab: 'off', zoom: 'layer' }))!;
    expect(d.micro).toBe('attention');
    expect(d.heat).toBe(false);
  });

  it('rejects an unknown micro subject', () => {
    const a = sanitizeConfig(presetConfig('llama3-70b')).config;
    const hash = encodeSharedCompact({ a, ab: 'off', zoom: 'micro' });
    const raw = JSON.parse(fromBase64Url(hash));
    const tampered = toBase64Url(JSON.stringify({ ...raw, micro: 'moe' }));
    expect(decodeShared('#' + tampered)!.micro).toBe('attention');
  });

  it('round-trips micro and heat through share links and imported bundles', () => {
    const a = sanitizeConfig(presetConfig('llama3-70b')).config;
    const d = decodeShared('#' + encodeSharedCompact({ a, ab: 'off', zoom: 'micro', micro: 'ffn', heat: true }))!;
    expect(d.micro).toBe('ffn');
    expect(d.heat).toBe(true);

    const imp = parseImported(JSON.stringify({ a, ab: 'off', zoom: 'micro', micro: 'ffn', heat: true }))!;
    expect(imp.micro).toBe('ffn');
    expect(imp.heat).toBe(true);
    const before = useStore.getState();
    useStore.getState().loadConfigs(imp, 'import');
    expect(useStore.getState().microSlot).toBe('ffn');
    expect(useStore.getState().heatmap).toBe(true);
    useStore.setState(before, true);
  });
});
