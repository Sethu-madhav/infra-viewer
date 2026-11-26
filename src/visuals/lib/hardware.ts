import type { AcceleratorFamily, AcceleratorSpec, Theme } from '@/core/types';

export type NodeForm = 'hgx' | 'rack' | 'oam' | 'tpu';

export interface FamilyStyle {
  form: NodeForm;
  chassis: string;
  trim: string;
  blade: string;
  glow: string;
  cooling: boolean;
}

/**
 * Visual identity per accelerator family: Hopper emerald-gold, Blackwell cobalt, B-Ultra electric cobalt
 * + liquid cooling, Rubin gold-ultraviolet liquid-cooled rack, CDNA coral / CDNA 4 ember chiplets,
 * TPU teal (v7 violet-teal, liquid-cooled).
 */
export function familyStyle(spec: Pick<AcceleratorSpec, 'family' | 'devicesPerNode'>, theme: Theme): FamilyStyle {
  const fam: AcceleratorFamily = spec.family;
  const rack = spec.devicesPerNode >= 36;
  switch (fam) {
    case 'hopper':
      return { form: 'hgx', chassis: '#0f1a14', trim: theme.accent.gold, blade: '#123a28', glow: theme.accent.emerald, cooling: false };
    case 'blackwell':
      return { form: rack ? 'rack' : 'hgx', chassis: '#0c1128', trim: theme.accent.ice, blade: '#14204a', glow: theme.accent.cobalt, cooling: rack };
    case 'blackwell-ultra':
      return { form: rack ? 'rack' : 'hgx', chassis: '#0a0f30', trim: '#7fd8ff', blade: '#16245e', glow: '#4d8dff', cooling: true };
    case 'rubin':
      return { form: 'rack', chassis: '#140a26', trim: theme.accent.gold, blade: '#2a1250', glow: theme.accent.ultraviolet, cooling: true };
    case 'cdna3':
      return { form: 'oam', chassis: '#1c0b0d', trim: theme.accent.coral, blade: '#3a1214', glow: '#ff4d5e', cooling: false };
    case 'cdna4':
      return { form: 'oam', chassis: '#1f0d08', trim: theme.accent.amber, blade: '#43190c', glow: '#ff7a3c', cooling: true };
    case 'tpu-v5':
    case 'tpu-v6':
      return { form: 'tpu', chassis: '#08201d', trim: theme.accent.teal, blade: '#0d3a33', glow: theme.accent.teal, cooling: fam === 'tpu-v5' };
    case 'tpu-v7':
      return { form: 'tpu', chassis: '#0d1430', trim: theme.accent.teal, blade: '#1b1f4a', glow: theme.accent.violet, cooling: true };
    default:
      return { form: 'hgx', chassis: '#101326', trim: theme.accent.ice, blade: '#1a2040', glow: theme.accent.cyan, cooling: false };
  }
}

/** Height of the top of a node in the cluster view (fabric leaf ports attach here). */
export function nodeTopFor(spec: Pick<AcceleratorSpec, 'family' | 'devicesPerNode' | 'hbmGB'> | null | undefined): number {
  if (!spec) return 3.0;
  const form = familyStyle(spec, FALLBACK_THEME).form;
  if (form === 'rack') return 7.0;
  if (form === 'tpu') return 2.0;
  if (form === 'oam') return 1.9;
  return 3.0;
}

const FALLBACK_THEME = { accent: { gold: '', ice: '', coral: '', teal: '', emerald: '', cobalt: '', cyan: '', amber: '', ultraviolet: '', violet: '' } } as unknown as Theme;
