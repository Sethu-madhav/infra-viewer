import { useEffect, useMemo, useState, type ReactNode } from 'react';
import type { VisualKeyItem } from '@/core/types';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { useStore } from '@/state/store';
import { useSim } from '@/state/sim';
import { DOCK_KEY_CAP, splitKeys } from '@/library/staging';

/**
 * Caption dock: a small fixed plate pinned bottom-centre of the free stage (between the open side
 * panels, just above the timeline) naming the piece on show and how to read it: kicker, module
 * name with its colour dot, then the visual key as one wrapping row of compact chips (the first
 * few, the rest behind "+n"; each chip's detail shows on hover). It is a HUD overlay rather than a
 * card hung off the model, so it never covers the piece or slides under the timeline. Shared by the
 * module library's solo view and the main app's micro-kernel view.
 */
export function CaptionDock({ kicker, name, color, keys, note }: { kicker: ReactNode; name: string; color: string; keys: readonly VisualKeyItem[]; note?: string }) {
  const [expanded, setExpanded] = useState(false);
  // A new piece starts collapsed again.
  useEffect(() => setExpanded(false), [name, keys]);
  const { shown, hidden } = splitKeys(keys, expanded);
  return (
    <div className="lb-dock" style={{ ['--c' as string]: color }} role="note" aria-label={`${name}: how to read this view`}>
      <div className="lb-dock-head">
        <span className="lb-dock-kicker lb-mono">{kicker}</span>
        <span className="lb-dock-name">
          <span className="lb-dot" />
          {name}
        </span>
      </div>
      {shown.length > 0 && (
        <ul className="lb-dock-keys">
          {shown.map((k, i) => (
            <li key={`${i}:${k.label}`} className="lb-dock-key" title={k.detail} tabIndex={k.detail ? 0 : undefined} aria-label={k.detail ? `${k.label}: ${k.detail}` : undefined}>
              <span className="lb-dot" style={{ ['--c' as string]: k.swatch }} />
              {k.label}
            </li>
          ))}
          {(hidden > 0 || (expanded && keys.length > DOCK_KEY_CAP + 1)) && (
            <li>
              <button type="button" className="lb-dock-more lb-mono" aria-expanded={expanded} onClick={() => setExpanded(!expanded)} title={expanded ? 'Show fewer' : `Show ${hidden} more`} aria-label={expanded ? 'Show fewer keys' : `Show ${hidden} more keys`}>
                {expanded ? '−' : `+${hidden}`}
              </button>
            </li>
          )}
        </ul>
      )}
      {note && <div className="lb-dock-note">{note}</div>}
    </div>
  );
}

/** The micro-kernel view's caption: the module up close and its visual key. */
export function MicroCaptionDock() {
  const microSlot = useStore((s) => s.microSlot);
  const sel = useStore((s) => s.config.slots[s.microSlot]);
  const sim = useSim();
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === microSlot)!;
  const hasMicro = !!mod?.createMicroGeometry;
  const keys = useMemo<VisualKeyItem[]>(() => {
    if (!hasMicro || !mod?.inspect || !sim) return [];
    try {
      return mod.inspect(sel.params, sim.context, sim).visualKey ?? [];
    } catch {
      return [];
    }
  }, [hasMicro, mod, sel.params, sim]);
  return (
    <CaptionDock
      kicker={
        <>
          {String(def.tier).padStart(2, '0')} · {def.label} · micro-kernel
        </>
      }
      name={mod?.meta.name ?? sel.moduleId}
      color={mod?.meta.color ?? '#8e948d'}
      keys={keys}
      note={hasMicro ? undefined : 'No close-up available for this module'}
    />
  );
}
