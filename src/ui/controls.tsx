import { useEffect, useMemo, useState, type ReactNode } from 'react';
import type { AtomicModule, NumberParamDef, ParamDef, ParamValue, SlotBottleneck, SlotId } from '@/core/types';
import { carryOverParams } from '@/core/defineModule';
import { registry } from '@/core/registry';
import { acceleratorById } from '@/data/registries/accelerators';
import { THEME } from '@/visuals/theme';
import { useStore } from '@/state/store';
import { useSim } from '@/state/sim';
import { fmtParamValue, fmtPct } from './format';
import { Icon } from './icons';

/* ───────────────────────── Number slider (linear / log / pow2) ───────────────────────── */

const LOG_STEPS = 1000;

function toSlider(def: NumberParamDef, v: number): number {
  const scale = def.scale ?? 'linear';
  if (scale === 'pow2') return Math.log2(Math.max(1, v));
  if (scale === 'log' && def.min > 0) return (Math.log(v / def.min) / Math.log(def.max / def.min)) * LOG_STEPS;
  return v;
}

function fromSlider(def: NumberParamDef, s: number): number {
  const scale = def.scale ?? 'linear';
  let v: number;
  if (scale === 'pow2') v = 2 ** Math.round(s);
  else if (scale === 'log' && def.min > 0) v = def.min * Math.pow(def.max / def.min, s / LOG_STEPS);
  else v = s;
  v = Math.min(def.max, Math.max(def.min, v));
  if (def.type === 'int') v = Math.round(v);
  else if (scale === 'log') v = Number(v.toPrecision(3));
  return v;
}

function sliderBounds(def: NumberParamDef): { min: number; max: number; step: number } {
  const scale = def.scale ?? 'linear';
  if (scale === 'pow2') return { min: Math.ceil(Math.log2(Math.max(1, def.min))), max: Math.floor(Math.log2(Math.max(1, def.max))), step: 1 };
  if (scale === 'log' && def.min > 0) return { min: 0, max: LOG_STEPS, step: 1 };
  return { min: def.min, max: def.max, step: def.step ?? (def.type === 'int' ? 1 : (def.max - def.min) / 200) };
}

const BINARY: Record<string, number> = { ki: 1024, mi: 1024 ** 2, gi: 1024 ** 3, ti: 1024 ** 4 };
const SHORT_EXP: Record<string, number> = { k: 1, m: 2, b: 3, g: 3, t: 4 };

/**
 * Parse a typed number with shorthand: commas / spaces / underscores are ignored, `Ki Mi Gi Ti` are
 * binary, and `k m b|g t` are powers of 1024 on a pow2 slider ("8k" context → 8192) and powers of
 * 1000 otherwise ("15T" tokens → 1.5e13, "128k" vocab → 128000). Returns NaN when unparseable.
 */
export function parseShorthandNumber(raw: string, scale?: NumberParamDef['scale']): number {
  const t = raw.replace(/[,\s_]/g, '').toLowerCase();
  const m = /^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(ki|mi|gi|ti|k|m|b|g|t)?$/.exec(t);
  if (!m) return NaN;
  const n = Number(m[1]);
  const suf = m[2];
  if (!suf) return n;
  if (suf in BINARY) return n * BINARY[suf]!;
  return n * (scale === 'pow2' ? 1024 : 1000) ** SHORT_EXP[suf]!;
}

export function NumberSlider({
  def,
  value,
  onChange,
  format,
  disabled = false,
}: {
  def: NumberParamDef;
  value: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
  disabled?: boolean;
}) {
  const b = sliderBounds(def);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(String(value));
  useEffect(() => {
    if (!editing) setDraft(String(value));
  }, [value, editing]);
  const commit = () => {
    setEditing(false);
    const n = parseShorthandNumber(draft, def.scale);
    if (Number.isFinite(n)) {
      let v = Math.min(def.max, Math.max(def.min, n));
      if (def.type === 'int') v = Math.round(v);
      onChange(v);
    }
  };
  const pct = ((toSlider(def, value) - b.min) / (b.max - b.min || 1)) * 100;
  return (
    <div className={`lb-param ${disabled ? 'is-disabled' : ''}`} title={def.description}>
      <div className="lb-param-head">
        <span className="lb-param-label">{def.label}</span>
        {editing && !disabled ? (
          <input
            className="lb-param-input"
            autoFocus
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commit}
            onKeyDown={(e) => {
              if (e.key === 'Enter') commit();
              if (e.key === 'Escape') setEditing(false);
              e.stopPropagation();
            }}
          />
        ) : (
          <button type="button" className="lb-param-value" onClick={() => setEditing(true)} title="Click to type a value" disabled={disabled}>
            {format ? format(value) : fmtParamValue(value, def.unit)}
          </button>
        )}
      </div>
      <input
        type="range"
        className="lb-range"
        style={{ ['--p' as string]: `${Math.max(0, Math.min(100, pct))}%` }}
        min={b.min}
        max={b.max}
        step={b.step}
        value={toSlider(def, value)}
        onChange={(e) => onChange(fromSlider(def, Number(e.target.value)))}
        aria-label={def.label}
        disabled={disabled}
      />
    </div>
  );
}

/* ───────────────────────── Schema-driven param control ───────────────────────── */

export function ParamControl({ def, value, onChange }: { def: ParamDef; value: ParamValue | undefined; onChange: (v: ParamValue) => void }) {
  if (def.type === 'bool') {
    const on = typeof value === 'boolean' ? value : def.default;
    return (
      <label className="lb-param lb-param--row" title={def.description}>
        <span className="lb-param-label">{def.label}</span>
        <button type="button" role="switch" aria-checked={on} className={`lb-switch ${on ? 'is-on' : ''}`} onClick={() => onChange(!on)}>
          <span />
        </button>
      </label>
    );
  }
  if (def.type === 'enum') {
    const v = typeof value === 'string' ? value : def.default;
    if (def.options.length <= 4) {
      return (
        <div className="lb-param" title={def.description}>
          <span className="lb-param-label">{def.label}</span>
          <div className="lb-seg">
            {def.options.map((o) => (
              <button type="button" key={o.value} className={o.value === v ? 'is-on' : ''} onClick={() => onChange(o.value)}>
                {o.label}
              </button>
            ))}
          </div>
        </div>
      );
    }
    return (
      <label className="lb-param" title={def.description}>
        <span className="lb-param-label">{def.label}</span>
        <select className="lb-select" value={v} onChange={(e) => onChange(e.target.value)}>
          {def.options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
      </label>
    );
  }
  return <NumberSlider def={def} value={typeof value === 'number' ? value : def.default} onChange={onChange} />;
}

/** All params of the module currently selected in `slot` — 100% generated from its schema. */
export function ParamControls({ slot }: { slot: SlotId }) {
  const sel = useStore((s) => s.config.slots[slot]);
  const setParam = useStore((s) => s.setParam);
  const mod = registry.get(sel.moduleId);
  if (!mod) return null;
  const entries = Object.entries(mod.schema);
  if (entries.length === 0) return null;
  const basic = entries.filter(([, d]) => !d.advanced);
  const advanced = entries.filter(([, d]) => d.advanced);
  return (
    <div className="lb-params">
      {basic.map(([k, d]) => (
        <ParamControl key={k} def={d} value={sel.params[k]} onChange={(v) => setParam(slot, k, v)} />
      ))}
      {advanced.length > 0 && (
        <details className="lb-adv">
          <summary>
            <Caret />
            Advanced ({advanced.length})
          </summary>
          {advanced.map(([k, d]) => (
            <ParamControl key={k} def={d} value={sel.params[k]} onChange={(v) => setParam(slot, k, v)} />
          ))}
        </details>
      )}
    </div>
  );
}

/* ───────────────────────── Module chips & severity ───────────────────────── */

type ChipStatus = { severity: 'error' | 'warning'; message: string };

export function ModuleChips({ slot }: { slot: SlotId }) {
  const current = useStore((s) => s.config.slots[slot].moduleId);
  const params = useStore((s) => s.config.slots[slot].params);
  const setModule = useStore((s) => s.setModule);
  const sim = useSim();
  const mods = registry.forSlot(slot);
  // Would each option be compatible with the rest of this config? Run its compatibility check
  // against the live context with the params it would inherit on a swap.
  const status = useMemo(() => {
    const out = new Map<string, ChipStatus>();
    if (!sim) return out;
    for (const m of registry.forSlot(slot)) {
      if (!m.compatibility) continue;
      try {
        const issues = m.compatibility(sim.context, carryOverParams(m.schema, params));
        const hit = issues.find((i) => i.severity === 'error') ?? issues.find((i) => i.severity === 'warning');
        if (hit) out.set(m.meta.id, { severity: hit.severity as ChipStatus['severity'], message: hit.message });
      } catch {
        // A check that can't run against this context says nothing.
      }
    }
    return out;
  }, [sim, slot, params]);
  if (mods.length === 0) return <div className="lb-empty">No modules registered yet</div>;
  if (slot === 'hardware') {
    // Group accelerators by vendor (NVIDIA / AMD / Google) to keep the long list scannable.
    const groups = new Map<string, typeof mods>();
    for (const m of mods) {
      const v = acceleratorById(m.meta.id)?.vendor ?? 'Other';
      groups.set(v, [...(groups.get(v) ?? []), m]);
    }
    return (
      <div className="lb-chip-groups" role="radiogroup">
        {[...groups].map(([vendor, list]) => (
          <div key={vendor} className="lb-chip-group">
            <span className="lb-chip-vendor">{vendor}</span>
            <Chips mods={list} current={current} status={status} onPick={(id) => setModule(slot, id)} />
          </div>
        ))}
      </div>
    );
  }
  return (
    <div className="lb-chips" role="radiogroup">
      <Chips mods={mods} current={current} status={status} onPick={(id) => setModule(slot, id)} inline />
    </div>
  );
}

function Chips({
  mods,
  current,
  status,
  onPick,
  inline = false,
}: {
  mods: readonly AtomicModule[];
  current: string;
  status: Map<string, ChipStatus>;
  onPick: (id: string) => void;
  inline?: boolean;
}) {
  const chips = mods.map((m) => {
    const on = m.meta.id === current;
    const st = status.get(m.meta.id);
    return (
      <button
        type="button"
        role="radio"
        aria-checked={on}
        key={m.meta.id}
        className={`lb-chip ${on ? 'is-on' : ''} ${st ? (st.severity === 'error' ? 'has-error' : 'has-warn') : ''}`}
        style={{ ['--c' as string]: m.meta.color }}
        title={`${m.meta.name} — ${m.meta.description}${st ? `\n⚠ ${st.message}` : ''}`}
        onClick={() => onPick(m.meta.id)}
      >
        {m.meta.shortName}
      </button>
    );
  });
  return inline ? <>{chips}</> : <div className="lb-chips">{chips}</div>;
}

const KIND_LABEL: Record<SlotBottleneck['kind'], string> = {
  compute: 'compute',
  memory: 'HBM',
  interconnect: 'comm',
  oom: 'OOM',
  idle: 'ok',
};

export function SeverityChip({ b, compact = false }: { b: SlotBottleneck | undefined; compact?: boolean }) {
  if (!b) return null;
  const color = THEME.bottleneck[b.kind];
  return (
    <span className="lb-sev" style={{ ['--c' as string]: color, opacity: b.kind === 'idle' ? 0.6 : 0.5 + 0.5 * b.score }} title={b.note ?? `${KIND_LABEL[b.kind]} bound (${fmtPct(b.score, 0)})`}>
      <i />
      {compact ? KIND_LABEL[b.kind] : `${KIND_LABEL[b.kind]} ${b.kind === 'idle' ? '' : fmtPct(b.score, 0)}`}
    </span>
  );
}

/**
 * Disclosure chevron for collapsible headers: points right when closed, down when open. With no
 * `open` prop it follows the enclosing <details> (see .lb-adv in index.css).
 */
export function Caret({ open }: { open?: boolean }) {
  return (
    <span className={`lb-caret ${open ? 'is-open' : ''}`} aria-hidden="true">
      <Icon name="chevron-right" size={12} />
    </span>
  );
}

export function Section({
  title,
  right,
  children,
  defaultOpen = true,
  forceOpen = false,
  openWhen = false,
}: {
  title: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  /** Show the body regardless of the user's toggle (e.g. while a search matches inside). */
  forceOpen?: boolean;
  /** Open the section whenever this turns true (the user can still collapse it afterwards). */
  openWhen?: boolean;
}) {
  const [userOpen, setOpen] = useState(defaultOpen);
  useEffect(() => {
    if (openWhen) setOpen(true);
  }, [openWhen]);
  const open = forceOpen || userOpen;
  return (
    <section className={`lb-section ${open ? 'is-open' : 'is-closed'}`}>
      <div className="lb-section-head">
        <button type="button" className="lb-section-toggle" onClick={() => setOpen(!open)} aria-expanded={open} disabled={forceOpen}>
          <Caret open={open} />
          <span className="lb-section-title">{title}</span>
        </button>
        {right && <span className="lb-section-right">{right}</span>}
      </div>
      {open && <div className="lb-section-body">{children}</div>}
    </section>
  );
}
