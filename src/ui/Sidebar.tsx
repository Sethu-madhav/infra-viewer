import { Fragment, useEffect, useRef, useState } from 'react';
import { useShallow } from 'zustand/react/shallow';
import type { Issue, NumberParamDef, SlotDef } from '@/core/types';
import { UI_SLOT_ORDER } from '@/core/slots';
import { registry } from '@/core/registry';
import { useStore } from '@/state/store';
import { useActiveSim } from '@/state/sim';
import { getSimError } from '@/state/sim';
import { ModuleChips, NumberSlider, ParamControl, ParamControls, Section, SeverityChip } from './controls';
import { fmtCount, fmtDays, fmtPct, fmtSeconds, fmtTokens } from './format';
import { Icon } from './icons';

const num = (label: string, min: number, max: number, scale: NumberParamDef['scale'] = 'linear', type: 'int' | 'float' = 'int', step?: number): NumberParamDef => ({
  type,
  label,
  min,
  max,
  scale,
  step,
  default: min,
});

const DIMS = {
  nLayers: num('Layers', 1, 256),
  dModel: num('d_model', 256, 32768, 'log'),
  nHeads: num('Query heads', 1, 256, 'log'),
  headDim: num('Head dim', 32, 512, 'linear', 'int', 16),
  seqLen: num('Context length', 1024, 1048576, 'pow2'),
  globalBatchSeqs: num('Global batch (seqs)', 1, 65536, 'log'),
  microBatchSeqs: num('Micro-batch (seqs)', 1, 64, 'log'),
  totalTokens: num('Training tokens', 1e9, 1e14, 'log', 'float'),
  loopPasses: {
    ...num('Loop passes', 1, 32),
    description: 'Recurrent depth: times the core block [start, end) runs per token (1 = plain stack)',
  },
};

const SHARE_LOOP_KV = {
  type: 'bool',
  label: 'Share KV across loops',
  description: 'All loop passes reuse one KV cache slot instead of one per pass',
  default: false,
} as const;

/** Head dim snapped to a multiple of 8 within the slider range. */
const snapHeadDim = (v: number) => Math.min(DIMS.headDim.max, Math.max(DIMS.headDim.min, Math.round(v / 8) * 8));

function ModelAndTraining({ forceOpen }: { forceOpen: boolean }) {
  const side = useStore((s) => s.activeSide);
  const model = useStore((s) => s.configs[s.activeSide].model);
  const training = useStore((s) => s.configs[s.activeSide].training);
  const setModel = useStore((s) => s.setModel);
  const setTraining = useStore((s) => s.setTraining);
  // Lock d_model: changing the head count rescales head_dim (and vice versa) so the width stays fixed.
  const [lockD, setLockD] = useState(false);
  const onHeads = (v: number) => setModel(side, lockD ? { nHeads: v, headDim: snapHeadDim(model.dModel / v) } : { nHeads: v });
  const onHeadDim = (v: number) =>
    setModel(side, lockD ? { headDim: v, nHeads: Math.min(DIMS.nHeads.max, Math.max(1, Math.round(model.dModel / v))) } : { headDim: v });
  const loopPasses = model.loopPasses ?? 1;
  const looped = loopPasses > 1;
  const loopStart = Math.min(model.loopStart ?? 0, model.nLayers);
  const loopEnd = Math.max(loopStart, Math.min(model.loopEnd ?? model.nLayers, model.nLayers));
  const effLayers = looped ? model.nLayers + (loopPasses - 1) * Math.max(0, (model.loopEnd ?? model.nLayers) - (model.loopStart ?? 0)) : model.nLayers;
  const onLayers = (v: number) =>
    setModel(side, looped ? { nLayers: v, loopStart: Math.min(loopStart, v), loopEnd: Math.min(loopEnd, v) } : { nLayers: v });
  const onLoopPasses = (v: number) => {
    if (v <= 1) setModel(side, { loopPasses: undefined, loopStart: undefined, loopEnd: undefined, backpropPasses: undefined, shareLoopKv: undefined });
    else if (!looped) setModel(side, { loopPasses: v, loopStart: 0, loopEnd: model.nLayers });
    else setModel(side, { loopPasses: v, ...(model.backpropPasses !== undefined && model.backpropPasses > v ? { backpropPasses: v } : {}) });
  };
  const coreStart = { ...num('Core start', 0, model.nLayers), description: 'First layer of the looped core block (0-indexed)' };
  const coreEnd = { ...num('Core end', loopStart, model.nLayers), description: 'Exclusive end layer of the looped core block' };
  return (
    <Section
      title={
        <Fragment>
          <span className="lb-tier">00</span>
          Model & training
        </Fragment>
      }
      defaultOpen={false}
      forceOpen={forceOpen}
      right={
        <span className="lb-section-summary lb-mono" title="layers · d_model · context">
          {looped ? `${model.nLayers}L (${effLayers} eff)` : `${model.nLayers}L`} · d{model.dModel} · {fmtTokens(training.seqLen)}
        </span>
      }
    >
      <div className="lb-params">
        <NumberSlider def={DIMS.nLayers} value={model.nLayers} onChange={onLayers} />
        <NumberSlider def={DIMS.loopPasses} value={loopPasses} format={(v) => (v > 1 ? `×${v}` : 'off')} onChange={onLoopPasses} />
        {looped && (
          <Fragment>
            <NumberSlider
              def={coreStart}
              value={loopStart}
              onChange={(v) => setModel(side, { loopStart: v, loopEnd: Math.max(v, loopEnd) })}
            />
            <NumberSlider def={coreEnd} value={loopEnd} onChange={(v) => setModel(side, { loopEnd: v })} />
            <ParamControl def={SHARE_LOOP_KV} value={model.shareLoopKv ?? false} onChange={(v) => setModel(side, { shareLoopKv: v === true })} />
          </Fragment>
        )}
        <div className="lb-lock-row">
          <NumberSlider def={DIMS.dModel} value={model.dModel} disabled={lockD} onChange={(v) => setModel(side, { dModel: Math.max(128, Math.round(v / 128) * 128) })} />
          <button
            type="button"
            className={`lb-icon-btn lb-lock ${lockD ? 'is-on' : ''}`}
            aria-pressed={lockD}
            onClick={() => setLockD(!lockD)}
            title={lockD ? 'd_model locked: heads and head dim trade off against each other' : 'Lock d_model while changing heads / head dim'}
            aria-label="Lock d_model"
          >
            <Icon name={lockD ? 'lock' : 'unlock'} size={14} />
          </button>
        </div>
        <NumberSlider def={DIMS.nHeads} value={model.nHeads} onChange={onHeads} />
        <NumberSlider def={DIMS.headDim} value={model.headDim} onChange={onHeadDim} />
        <NumberSlider def={DIMS.seqLen} value={training.seqLen} format={fmtTokens} onChange={(v) => setTraining(side, { seqLen: v })} />
        <NumberSlider def={DIMS.globalBatchSeqs} value={training.globalBatchSeqs} onChange={(v) => setTraining(side, { globalBatchSeqs: v })} />
        <NumberSlider def={DIMS.microBatchSeqs} value={training.microBatchSeqs} onChange={(v) => setTraining(side, { microBatchSeqs: v })} />
        <NumberSlider def={DIMS.totalTokens} value={training.totalTokens} format={(v) => fmtCount(v)} onChange={(v) => setTraining(side, { totalTokens: v })} />
      </div>
    </Section>
  );
}

/** Compact always-visible KPIs for the active side (the drawer has the full telemetry). */
function MiniKpis() {
  const sim = useActiveSim();
  if (!sim) return null;
  const mfuBad = sim.throughput.mfu < (sim.context.numerics.computeDtype === 'fp4' ? 0.12 : 0.2);
  const kpis: { label: string; value: string; tone?: 'good' | 'bad' }[] = [
    { label: 'tok/s', value: fmtCount(sim.throughput.tokensPerSec) },
    { label: 'MFU', value: fmtPct(sim.throughput.mfu, 0), tone: sim.throughput.mfu >= 0.4 ? 'good' : mfuBad ? 'bad' : undefined },
    { label: 'step', value: fmtSeconds(sim.timing.stepTimeS) },
    { label: 'VRAM', value: sim.memory.oom ? 'OOM' : fmtPct(sim.memory.utilization, 0), tone: sim.memory.oom ? 'bad' : undefined },
    { label: 'run', value: fmtDays(sim.run.trainingDays) },
  ];
  return (
    <div className="lb-kpis" role="status" aria-label="Key metrics">
      {kpis.map((k) => (
        <div key={k.label} className={`lb-kpi ${k.tone ? `is-${k.tone}` : ''}`}>
          <span className="lb-kpi-v">{k.value}</span>
          <span className="lb-kpi-l">{k.label}</span>
        </div>
      ))}
    </div>
  );
}

function SlotBlock({ def }: { def: SlotDef }) {
  const side = useStore((s) => s.activeSide);
  const moduleId = useStore((s) => s.configs[s.activeSide].slots[def.id].moduleId);
  const selected = useStore((s) => s.selectedSlot === def.id);
  const select = useStore((s) => s.select);
  const focusSlot = useStore((s) => s.focusSlot);
  const sim = useActiveSim();
  const mod = registry.get(moduleId);
  const ref = useRef<HTMLDivElement>(null);
  // A block picked in the 3D view scrolls into sight (its tier opens via Section.openWhen).
  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [selected]);
  return (
    <div ref={ref} className={`lb-slot ${selected ? 'is-selected' : ''}`} style={{ ['--c' as string]: mod?.meta.color ?? '#8e948d' }}>
      <div className="lb-slot-head">
        <button type="button" className="lb-slot-name" onClick={() => (selected ? select(null) : focusSlot(def.id))} title="Inspect in scene">
          {def.label}
        </button>
        <SeverityChip b={sim?.bottleneck.bySlot[def.id]} compact />
      </div>
      <ModuleChips side={side} slot={def.id} />
      <ParamControls side={side} slot={def.id} />
    </div>
  );
}

const ISSUE_ICON: Record<Issue['severity'], 'error' | 'warn' | 'info'> = { error: 'error', warning: 'warn', info: 'info' };

function Issues() {
  const sim = useActiveSim();
  const focusSlot = useStore((s) => s.focusSlot);
  if (!sim) {
    return (
      <div className="lb-issues">
        <div className="lb-issue lb-issue--info">
          <Icon name="info" size={14} />
          <span>Simulator not ready{getSimError() ? `: ${getSimError()}` : ''}</span>
        </div>
      </div>
    );
  }
  if (sim.issues.length === 0) return null;
  const order = { error: 0, warning: 1, info: 2 };
  const issues = [...sim.issues].sort((a, b) => order[a.severity] - order[b.severity]);
  return (
    <div className="lb-issues">
      {issues.map((iss, i) => (
        <button type="button" key={i} className={`lb-issue lb-issue--${iss.severity}`} onClick={() => iss.slot && focusSlot(iss.slot)} disabled={!iss.slot}>
          <Icon name={ISSUE_ICON[iss.severity]} size={14} />
          <span>{iss.message}</span>
        </button>
      ))}
    </div>
  );
}

const norm = (x: string) => x.toLowerCase();

/** Does a slot match the search query (slot label, module names, ids, tags, vendor)? */
function slotMatches(def: SlotDef, q: string): boolean {
  if (norm(def.label).includes(q) || def.id.includes(q)) return true;
  return registry.forSlot(def.id).some((m) =>
    [m.meta.id, m.meta.name, m.meta.shortName, ...m.meta.tags].some((t) => norm(t).includes(q)),
  );
}

const MODEL_TERMS = ['model', 'training', ...Object.values(DIMS).map((d) => d.label)].map(norm);

/** One-line summary of the modules selected in a tier, for the collapsed section header. */
function TierSummary({ slots }: { slots: SlotDef[] }) {
  const ids = useStore(useShallow((s) => slots.map((d) => s.configs[s.activeSide].slots[d.id].moduleId)));
  const text = ids.map((id) => registry.get(id)?.meta.shortName ?? id).join(' · ');
  return (
    <span className="lb-section-summary lb-mono" title={text}>
      {text}
    </span>
  );
}

/** Left sidebar: the module swapper, grouped by taxonomy tier. */
export function Sidebar() {
  const side = useStore((s) => s.activeSide);
  const abMode = useStore((s) => s.abMode);
  const presetId = useStore((s) => s.presetIds[s.activeSide]);
  const pristine = useStore((s) => s.pristine[s.activeSide]);
  const resetPreset = useStore((s) => s.resetPreset);
  const setSidebarOpen = useStore((s) => s.setSidebarOpen);
  const selectedSlot = useStore((s) => s.selectedSlot);
  const [query, setQuery] = useState('');
  const q = norm(query.trim());
  const groups: { tier: number; label: string; slots: SlotDef[] }[] = [];
  for (const d of UI_SLOT_ORDER) {
    if (q && !slotMatches(d, q)) continue;
    const g = groups.find((x) => x.tier === d.tier);
    if (g) g.slots.push(d);
    else groups.push({ tier: d.tier, label: d.tierLabel, slots: [d] });
  }
  const showModel = !q || MODEL_TERMS.some((t) => t.includes(q));
  return (
    <aside className="lb-sidebar lb-glass" aria-label="Module swapper">
      <header className="lb-panel-head">
        <div>
          <div className="lb-kicker">Module swapper</div>
          <h2>
            Architecture
            {abMode !== 'off' && <span className={`lb-side-tag lb-side-tag--${side}`}>{side.toUpperCase()}</span>}
          </h2>
        </div>
        <div className="lb-panel-actions">
          {presetId && !pristine && (
            <button type="button" className="lb-icon-btn" onClick={() => resetPreset(side)} title="Reset to the loaded preset" aria-label="Reset preset">
              <Icon name="reset" />
            </button>
          )}
          <button type="button" className="lb-icon-btn" onClick={() => setSidebarOpen(false)} aria-label="Close sidebar">
            <Icon name="close" />
          </button>
        </div>
      </header>
      <MiniKpis />
      <label className="lb-search">
        <Icon name="search" size={13} />
        <input
          type="search"
          placeholder="Filter modules (e.g. MoE, FP8, AMD)"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') setQuery('');
            e.stopPropagation(); // keep 1–4 / B / H typed here out of the global shortcuts
          }}
          aria-label="Filter modules"
        />
      </label>
      <div className="lb-panel-scroll">
        <Issues />
        {showModel && <ModelAndTraining forceOpen={!!q} />}
        {groups.map((g) => (
          <Section
            key={g.tier}
            defaultOpen={g.tier === 4 || g.tier === 5}
            forceOpen={!!q}
            openWhen={g.slots.some((d) => d.id === selectedSlot)}
            title={
              <Fragment>
                <span className="lb-tier">{String(g.tier).padStart(2, '0')}</span>
                {g.label}
              </Fragment>
            }
            right={<TierSummary slots={g.slots} />}
          >
            {g.slots.map((d) => (
              <SlotBlock key={d.id} def={d} />
            ))}
          </Section>
        ))}
        {q && groups.length === 0 && !showModel && <div className="lb-empty">No module matches “{query}”</div>}
      </div>
    </aside>
  );
}
