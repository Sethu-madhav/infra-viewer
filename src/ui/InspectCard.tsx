import { useState } from 'react';
import type { InspectInfo, SlotId } from '@/core/types';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { MICRO_SLOTS, useStore, type MicroSlot } from '@/state/store';
import { useSim } from '@/state/sim';
import { ModuleChips, ParamControls, SeverityChip } from './controls';
import { Icon } from './icons';

const stop = (e: { stopPropagation(): void }) => e.stopPropagation();

/** Click-to-inspect card: module identity, tensor I/O, equations, stats, quick-swap & params. */
export function InspectCard({ slot }: { slot: SlotId }) {
  const sel = useStore((s) => s.config.slots[slot]);
  const select = useStore((s) => s.select);
  const zoom = useStore((s) => s.zoom);
  const microSlot = MICRO_SLOTS.includes(slot as MicroSlot) ? (slot as MicroSlot) : null;
  const zoomMicro = () => {
    const st = useStore.getState();
    st.setMicroSlot(microSlot!);
    st.setZoom('micro');
  };
  // Once the body scrolls under the pinned header, a hairline closes the header off.
  const [scrolled, setScrolled] = useState(false);
  const sim = useSim();
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === slot)!;
  // Byline under the name: the paper's authors and year ("Ainslie et al. 2023"), else the short name.
  const byline = mod?.meta.paperCitation?.label.split(' — ')[0] ?? mod?.meta.shortName;

  let info: InspectInfo | null = null;
  if (mod?.inspect && sim) {
    try {
      info = mod.inspect(sel.params, sim.context, sim);
    } catch (err) {
      console.warn(`[LatentBlocks] inspect() failed for ${mod.meta.id}`, err);
    }
  }

  return (
    <div
      className={`lb-glass lb-inspect${scrolled ? ' is-scrolled' : ''}`}
      style={{ ['--c' as string]: mod?.meta.color ?? '#8e948d' }}
      onPointerDown={stop}
      onPointerUp={stop}
      onClick={stop}
      onWheel={stop}
      onDoubleClick={stop}
      onScroll={(e) => setScrolled(e.currentTarget.scrollTop > 0)}
    >
      <header className="lb-inspect-head">
        <div>
          <div className="lb-kicker">
            <span className="lb-index lb-mono">{String(def.tier).padStart(2, '0')}</span>
            {def.tierLabel} · {def.label}
          </div>
          <h3>{mod?.meta.name ?? sel.moduleId}</h3>
          {byline && byline !== mod?.meta.name && <div className="lb-inspect-byline">{byline}</div>}
        </div>
        <button type="button" className="lb-icon-btn" aria-label="Close" onClick={() => select(null)}>
          <Icon name="close" />
        </button>
      </header>

      {/* Adjustable first: swap, params and the kernel jump sit right under the name. */}
      <div className="lb-inspect-controls">
        <div className="lb-kicker lb-kicker--rule">Swap module</div>
        <ModuleChips slot={slot} />
        <ParamControls slot={slot} />
        {microSlot && zoom !== 'micro' && (
          <button type="button" className="lb-btn lb-zoom-micro" onClick={zoomMicro} title="Open the close-up kernel view for this module">
            Open micro-kernel view <kbd>4</kbd>
          </button>
        )}
      </div>

      <div className="lb-inspect-meta">
        <SeverityChip b={sim?.bottleneck.bySlot[slot]} />
        {mod?.meta.paperCitation && (
          <a href={mod.meta.paperCitation.url} target="_blank" rel="noreferrer" className="lb-cite">
            ↗ Read the paper
          </a>
        )}
      </div>
      {mod?.meta.description && <p className="lb-inspect-desc">{mod.meta.description}</p>}
      {sim?.bottleneck.bySlot[slot]?.note && <p className="lb-inspect-note">{sim.bottleneck.bySlot[slot].note}</p>}

      {info && <InspectBlocks info={info} />}
      {!info && <p className="lb-inspect-note lb-muted">{sim ? 'No inspect payload for this module.' : 'Simulator not ready — metrics unavailable.'}</p>}
    </div>
  );
}

/** The module's inspect payload: how to read the visual, tensor I/O, equations, stats and notes. */
export function InspectBlocks({ info }: { info: InspectInfo }) {
  return (
    <>
      {info.visualKey && info.visualKey.length > 0 && (
        <div className="lb-inspect-block">
          <div className="lb-kicker lb-kicker--rule">Reading this 3D visual</div>
          <ul className="lb-visual-key">
            {info.visualKey.map((k, i) => (
              <li key={i}>
                <span className="lb-dot" style={{ ['--c' as string]: k.swatch }} />
                <b>{k.label}</b>
                {k.detail && <> — {k.detail}</>}
              </li>
            ))}
          </ul>
        </div>
      )}
      {info.tensorIO.length > 0 && (
        <div className="lb-inspect-block">
          <div className="lb-kicker lb-kicker--rule">Tensor I/O</div>
          <table className="lb-io">
            <tbody>
              {info.tensorIO.map((t, i) => (
                <tr key={i}>
                  <td>{t.label}</td>
                  <td className="lb-mono">{t.shape}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {info.equations.length > 0 && (
        <div className="lb-inspect-block">
          <div className="lb-kicker lb-kicker--rule">Equations</div>
          {info.equations.map((eq, i) => (
            <pre key={i} className="lb-eq">
              {eq}
            </pre>
          ))}
        </div>
      )}
      {info.stats && info.stats.length > 0 && (
        <div className="lb-inspect-block lb-stats-grid">
          {info.stats.map((s, i) => (
            <div key={i}>
              <div className="lb-kicker">{s.label}</div>
              <div className="lb-mono">{s.value}</div>
            </div>
          ))}
        </div>
      )}
      {info.notes?.map((n, i) => (
        <p key={i} className="lb-inspect-note">
          {n}
        </p>
      ))}
    </>
  );
}
