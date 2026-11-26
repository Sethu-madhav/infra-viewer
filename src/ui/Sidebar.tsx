import { Fragment } from 'react';
import type { Issue, NumberParamDef, SlotDef } from '@/core/types';
import { UI_SLOT_ORDER } from '@/core/slots';
import { registry } from '@/core/registry';
import { useStore } from '@/state/store';
import { useActiveSim } from '@/state/sim';
import { getSimError } from '@/state/sim';
import { ModuleChips, NumberSlider, ParamControls, Section, SeverityChip } from './controls';
import { fmtCount, fmtTokens } from './format';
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
};

function ModelAndTraining() {
  const side = useStore((s) => s.activeSide);
  const model = useStore((s) => s.configs[s.activeSide].model);
  const training = useStore((s) => s.configs[s.activeSide].training);
  const setModel = useStore((s) => s.setModel);
  const setTraining = useStore((s) => s.setTraining);
  return (
    <Section title="Model & Training">
      <div className="lb-params">
        <NumberSlider def={DIMS.nLayers} value={model.nLayers} onChange={(v) => setModel(side, { nLayers: v })} />
        <NumberSlider def={DIMS.dModel} value={model.dModel} onChange={(v) => setModel(side, { dModel: Math.max(128, Math.round(v / 128) * 128) })} />
        <NumberSlider def={DIMS.nHeads} value={model.nHeads} onChange={(v) => setModel(side, { nHeads: v })} />
        <NumberSlider def={DIMS.headDim} value={model.headDim} onChange={(v) => setModel(side, { headDim: v })} />
        <NumberSlider def={DIMS.seqLen} value={training.seqLen} format={fmtTokens} onChange={(v) => setTraining(side, { seqLen: v })} />
        <NumberSlider def={DIMS.globalBatchSeqs} value={training.globalBatchSeqs} onChange={(v) => setTraining(side, { globalBatchSeqs: v })} />
        <NumberSlider def={DIMS.microBatchSeqs} value={training.microBatchSeqs} onChange={(v) => setTraining(side, { microBatchSeqs: v })} />
        <NumberSlider def={DIMS.totalTokens} value={training.totalTokens} format={(v) => fmtCount(v)} onChange={(v) => setTraining(side, { totalTokens: v })} />
      </div>
    </Section>
  );
}

function SlotBlock({ def }: { def: SlotDef }) {
  const side = useStore((s) => s.activeSide);
  const moduleId = useStore((s) => s.configs[s.activeSide].slots[def.id].moduleId);
  const selected = useStore((s) => s.selectedSlot === def.id);
  const select = useStore((s) => s.select);
  const sim = useActiveSim();
  const mod = registry.get(moduleId);
  return (
    <div className={`lb-slot ${selected ? 'is-selected' : ''}`} style={{ ['--c' as string]: mod?.meta.color ?? '#8b5cff' }}>
      <div className="lb-slot-head">
        <button type="button" className="lb-slot-name" onClick={() => select(selected ? null : def.id)} title="Inspect in scene">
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
  const select = useStore((s) => s.select);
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
        <button type="button" key={i} className={`lb-issue lb-issue--${iss.severity}`} onClick={() => iss.slot && select(iss.slot)} disabled={!iss.slot}>
          <Icon name={ISSUE_ICON[iss.severity]} size={14} />
          <span>{iss.message}</span>
        </button>
      ))}
    </div>
  );
}

/** Left sidebar — Atomic Module Swapper grouped by taxonomy tier. */
export function Sidebar() {
  const side = useStore((s) => s.activeSide);
  const abMode = useStore((s) => s.abMode);
  const setSidebarOpen = useStore((s) => s.setSidebarOpen);
  const groups: { tier: number; label: string; slots: SlotDef[] }[] = [];
  for (const d of UI_SLOT_ORDER) {
    const g = groups.find((x) => x.tier === d.tier);
    if (g) g.slots.push(d);
    else groups.push({ tier: d.tier, label: d.tierLabel, slots: [d] });
  }
  return (
    <aside className="lb-sidebar lb-glass" aria-label="Atomic module swapper">
      <header className="lb-panel-head">
        <div>
          <div className="lb-kicker">Atomic Module Swapper</div>
          <h2>
            Architecture
            {abMode !== 'off' && <span className={`lb-side-tag lb-side-tag--${side}`}>{side.toUpperCase()}</span>}
          </h2>
        </div>
        <button type="button" className="lb-icon-btn" onClick={() => setSidebarOpen(false)} aria-label="Close sidebar">
          <Icon name="close" />
        </button>
      </header>
      <div className="lb-panel-scroll">
        <Issues />
        <ModelAndTraining />
        {groups.map((g) => (
          <Section
            key={g.tier}
            title={
              <Fragment>
                <span className="lb-tier">{g.tier}</span>
                {g.label}
              </Fragment>
            }
          >
            {g.slots.map((d) => (
              <SlotBlock key={d.id} def={d} />
            ))}
          </Section>
        ))}
      </div>
    </aside>
  );
}
