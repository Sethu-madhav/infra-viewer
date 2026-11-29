import { Fragment, useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from 'react';
import type { AtomicModule, InspectInfo, VisualKeyItem } from '@/core/types';
import { registry } from '@/core/registry';
import { slotDef } from '@/core/slots';
import { useStore } from '@/state/store';
import { simulateSafe } from '@/state/sim';
import { stepLibrary, useLibrary, useLibraryShown, type UserGroup } from '@/state/library';
import {
  GROUP_BY,
  allModules,
  displayedView,
  groupModules,
  hasMicro,
  libraryParams,
  moduleMatches,
  sandboxConfig,
  type ModuleGroup,
} from '@/library/sandbox';
import { ParamControl } from './controls';
import { InspectBlocks } from './InspectCard';
import { Icon } from './icons';
import { CaptionDock } from './CaptionDock';
import { useReducedMotion } from './motion';

/** Keep keys typed into library fields out of the global shortcuts. */
const stopKeys = (e: KeyboardEvent) => e.stopPropagation();

/* ───────────────────────── Add-to-group menu ───────────────────────── */

/** "＋" next to a module: tick it into any of the user's groups, or start a new group with it. */
function GroupMenu({ moduleId, label = false }: { moduleId: string; label?: boolean }) {
  const userGroups = useLibrary((s) => s.userGroups);
  const toggleInGroup = useLibrary((s) => s.toggleInGroup);
  const createGroup = useLibrary((s) => s.createGroup);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const ref = useRef<HTMLDivElement>(null);
  const inAny = userGroups.some((g) => g.ids.includes(moduleId));
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener('pointerdown', away);
    return () => window.removeEventListener('pointerdown', away);
  }, [open]);
  const create = () => {
    createGroup(name || 'New group', moduleId);
    setName('');
    setOpen(false);
  };
  return (
    <div className={`lb-gmenu ${label ? 'lb-gmenu--left' : ''}`} ref={ref}>
      <button
        type="button"
        className={label ? `lb-btn ${inAny ? 'is-on' : ''}` : `lb-icon-btn lb-icon-btn--sm ${inAny ? 'is-in' : ''}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          setOpen(!open);
        }}
        title={inAny ? 'In your groups: edit' : 'Add to a group'}
        aria-label="Add to a group"
      >
        <Icon name={inAny ? 'check' : 'plus'} size={label ? 14 : 12} />
        {label && <span>{inAny ? 'In your groups' : 'Add to group'}</span>}
      </button>
      {open && (
        <div className="lb-gmenu-pop lb-glass" role="menu" onKeyDown={(e) => {
          e.stopPropagation();
          if (e.key === 'Escape') setOpen(false);
        }}>
          <div className="lb-kicker">Add to group</div>
          {userGroups.map((g) => {
            const on = g.ids.includes(moduleId);
            return (
              <button type="button" role="menuitemcheckbox" aria-checked={on} key={g.id} className="lb-gmenu-item" onClick={() => toggleInGroup(g.id, moduleId)}>
                <span className={`lb-check ${on ? 'is-on' : ''}`}>{on && <Icon name="check" size={11} />}</span>
                <span className="lb-gmenu-name">{g.name}</span>
                <span className="lb-mono lb-muted">{g.ids.length}</span>
              </button>
            );
          })}
          <form
            className="lb-gmenu-new"
            onSubmit={(e) => {
              e.preventDefault();
              create();
            }}
          >
            <input className="lb-input" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={stopKeys} placeholder="New group name" aria-label="New group name" autoFocus={userGroups.length === 0} />
            <button type="submit" className="lb-btn" title="Create a group with this module">
              <Icon name="plus" size={12} /> New
            </button>
          </form>
        </div>
      )}
    </div>
  );
}

/* ───────────────────────── Index (left) ───────────────────────── */

function ModuleRow({ mod }: { mod: AtomicModule }) {
  const selected = useLibrary((s) => s.selection.kind === 'module' && s.selection.id === mod.meta.id);
  const selectModule = useLibrary((s) => s.selectModule);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [selected]);
  return (
    <div ref={ref} className={`lb-lib-row ${selected ? 'is-on' : ''}`} style={{ ['--c' as string]: mod.meta.color }}>
      <button type="button" className="lb-lib-pick" aria-current={selected ? 'true' : undefined} onClick={() => selectModule(mod.meta.id)} title={mod.meta.description}>
        <span className="lb-dot" />
        <span className="lb-lib-name">{mod.meta.name}</span>
        <span className="lb-lib-short lb-mono">{mod.meta.shortName}</span>
      </button>
      <GroupMenu moduleId={mod.meta.id} />
    </div>
  );
}

function GroupBlock({
  group,
  mods,
  showing,
  defaultOpen,
  forceOpen,
  onShow,
  actions,
  empty,
}: {
  group: ModuleGroup;
  mods: AtomicModule[];
  showing: boolean;
  defaultOpen: boolean;
  forceOpen: boolean;
  onShow: () => void;
  actions?: ReactNode;
  empty?: ReactNode;
}) {
  const [userOpen, setOpen] = useState(defaultOpen);
  const selectedId = useLibrary((s) => (s.selection.kind === 'module' ? s.selection.id : null));
  const holdsSelection = !!selectedId && group.ids.includes(selectedId);
  useEffect(() => {
    if (holdsSelection || showing) setOpen(true);
  }, [holdsSelection, showing]);
  const open = forceOpen || userOpen;
  return (
    <section className={`lb-lib-group ${showing ? 'is-showing' : ''}`}>
      <div className="lb-section-head">
        <button type="button" className="lb-section-toggle" onClick={() => setOpen(!open)} aria-expanded={open} disabled={forceOpen}>
          <span className={`lb-caret ${open ? 'is-open' : ''}`}>▸</span>
          <span className="lb-section-title">
            {group.badge && <span className="lb-tier">{group.badge}</span>}
            <span className="lb-lib-glabel">{group.label}</span>
          </span>
        </button>
        {actions}
        <button
          type="button"
          className={`lb-lib-show ${showing ? 'is-on' : ''}`}
          onClick={onShow}
          disabled={group.ids.length === 0}
          aria-pressed={showing}
          title={`Show all ${group.ids.length} side by side`}
        >
          <Icon name="grid" size={12} />
          <span className="lb-mono">{group.ids.length}</span>
        </button>
      </div>
      {open && (
        <div className="lb-lib-rows">
          {mods.map((m) => (
            <ModuleRow key={m.meta.id} mod={m} />
          ))}
          {mods.length === 0 && empty}
        </div>
      )}
    </section>
  );
}

function UserGroupActions({ group }: { group: UserGroup }) {
  const renameGroup = useLibrary((s) => s.renameGroup);
  const deleteGroup = useLibrary((s) => s.deleteGroup);
  return (
    <>
      <button
        type="button"
        className="lb-icon-btn lb-icon-btn--sm"
        title="Rename group"
        aria-label={`Rename ${group.name}`}
        onClick={() => {
          const n = window.prompt('Rename group', group.name);
          if (n) renameGroup(group.id, n);
        }}
      >
        <Icon name="pencil" size={12} />
      </button>
      <button
        type="button"
        className="lb-icon-btn lb-icon-btn--sm"
        title="Delete group"
        aria-label={`Delete ${group.name}`}
        onClick={() => {
          if (group.ids.length === 0 || window.confirm(`Delete the group "${group.name}"? Its modules stay in the library.`)) deleteGroup(group.id);
        }}
      >
        <Icon name="trash" size={12} />
      </button>
    </>
  );
}

function NewGroupRow() {
  const createGroup = useLibrary((s) => s.createGroup);
  const selectGroup = useLibrary((s) => s.selectGroup);
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState('');
  if (!editing)
    return (
      <button type="button" className="lb-lib-new" onClick={() => setEditing(true)}>
        <Icon name="plus" size={12} /> New group
      </button>
    );
  return (
    <form
      className="lb-gmenu-new lb-lib-newform"
      onSubmit={(e) => {
        e.preventDefault();
        const id = createGroup(name || 'New group');
        selectGroup('user', id);
        setName('');
        setEditing(false);
      }}
    >
      <input
        className="lb-input"
        autoFocus
        value={name}
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => {
          e.stopPropagation();
          if (e.key === 'Escape') setEditing(false);
        }}
        placeholder="Group name, e.g. Long-context kit"
        aria-label="New group name"
      />
      <button type="submit" className="lb-btn">
        Create
      </button>
    </form>
  );
}

/** Left panel: every module, searchable, grouped by slot / tier / role / tag, plus the user's own groups. */
export function LibraryIndex() {
  const groupBy = useLibrary((s) => s.groupBy);
  const setGroupBy = useLibrary((s) => s.setGroupBy);
  const setIndexOpen = useLibrary((s) => s.setIndexOpen);
  const selection = useLibrary((s) => s.selection);
  const selectGroup = useLibrary((s) => s.selectGroup);
  const userGroups = useLibrary((s) => s.userGroups);
  const [query, setQuery] = useState('');
  const q = query.trim().toLowerCase();
  const every = useMemo(() => allModules(), []);
  const mods = useMemo(() => every.filter((m) => moduleMatches(m, q)), [every, q]);
  const groups = useMemo(() => groupModules(groupBy, mods), [groupBy, mods]);
  const isShowing = (by: string, key: string) => selection.kind === 'group' && selection.by === by && selection.key === key;
  const pick = (ids: string[]) => ids.map((id) => registry.get(id)).filter((m): m is AtomicModule => !!m && moduleMatches(m, q));
  const manyGroups = groups.length > 12;

  return (
    <aside className="lb-sidebar lb-glass lb-lib" aria-label="Module library">
      <header className="lb-panel-head">
        <div>
          <div className="lb-kicker">Module library</div>
          <h2>
            All modules <sup className="lb-mono lb-lib-count">{every.length}</sup>
          </h2>
        </div>
        <div className="lb-panel-actions">
          <button type="button" className="lb-icon-btn" onClick={() => setIndexOpen(false)} aria-label="Close index">
            <Icon name="close" />
          </button>
        </div>
      </header>
      <label className="lb-search">
        <Icon name="search" size={13} />
        <input
          type="search"
          placeholder="Search modules, tags, slots"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') setQuery('');
            e.stopPropagation();
          }}
          aria-label="Search modules"
        />
      </label>
      <div className="lb-lib-groupby">
        <span className="lb-kicker">Group by</span>
        <div className="lb-seg lb-seg--sm" role="radiogroup" aria-label="Group modules by">
          {GROUP_BY.map((g) => (
            <button type="button" role="radio" aria-checked={groupBy === g.id} key={g.id} className={groupBy === g.id ? 'is-on' : ''} onClick={() => setGroupBy(g.id)} title={g.hint}>
              {g.label}
            </button>
          ))}
        </div>
      </div>
      <div className="lb-panel-scroll">
        <div className="lb-lib-kicker lb-kicker lb-kicker--rule">My groups</div>
        {userGroups.map((g) => (
          <GroupBlock
            key={g.id}
            group={{ key: g.id, label: g.name, ids: g.ids }}
            mods={pick(g.ids)}
            showing={isShowing('user', g.id)}
            defaultOpen
            forceOpen={!!q}
            onShow={() => selectGroup('user', g.id)}
            actions={<UserGroupActions group={g} />}
            empty={<div className="lb-empty lb-lib-empty">{q ? 'No match in this group' : 'Empty: add modules with ＋'}</div>}
          />
        ))}
        <NewGroupRow />
        <div className="lb-lib-kicker lb-kicker lb-kicker--rule">By {GROUP_BY.find((g) => g.id === groupBy)!.label.toLowerCase()}</div>
        {groups.map((g) => (
          <GroupBlock
            key={`${groupBy}:${g.key}`}
            group={g}
            mods={g.ids.map((id) => registry.get(id)!).filter(Boolean)}
            showing={isShowing(groupBy, g.key)}
            defaultOpen={!manyGroups}
            forceOpen={!!q}
            onShow={() => selectGroup(groupBy, g.key)}
          />
        ))}
        {q && mods.length === 0 && <div className="lb-empty">No module matches “{query}”</div>}
      </div>
    </aside>
  );
}

/* ───────────────────────── Details (right) ───────────────────────── */

function ModuleDetails({ mod }: { mod: AtomicModule }) {
  const overrides = useLibrary((s) => s.params[mod.meta.id]);
  const setParam = useLibrary((s) => s.setParam);
  const resetParams = useLibrary((s) => s.resetParams);
  const setOpen = useLibrary((s) => s.setOpen);
  const params = useMemo(() => libraryParams(mod, overrides), [mod, overrides]);
  const def = slotDef(mod.meta.slot);
  const byline = mod.meta.paperCitation?.label.split(' — ')[0];
  const info = useMemo<InspectInfo | null>(() => {
    const sim = simulateSafe(sandboxConfig(mod, params));
    if (!mod.inspect || !sim) return null;
    try {
      return mod.inspect(params, sim.context, sim);
    } catch {
      return null;
    }
  }, [mod, params]);
  const entries = Object.entries(mod.schema);
  const useInArch = () => {
    const st = useStore.getState();
    st.setModule(mod.meta.slot, mod.meta.id);
    for (const [k, v] of Object.entries(overrides ?? {})) st.setParam(mod.meta.slot, k, v);
    st.pushToast('success', `${mod.meta.name} is now the ${def.label.toLowerCase()} in ${st.config.name}`);
    setOpen(false);
    st.focusSlot(mod.meta.slot);
  };

  return (
    <div className="lb-lib-details" style={{ ['--c' as string]: mod.meta.color }}>
      <div className="lb-kicker lb-lib-crumb">
        <span className="lb-index lb-mono">{String(def.tier).padStart(2, '0')}</span>
        {def.tierLabel} · {def.label}
      </div>
      <h3 className="lb-lib-title">
        <span className="lb-dot" />
        {mod.meta.name}
      </h3>
      {byline && byline !== mod.meta.name && <div className="lb-inspect-byline">{byline}</div>}
      <div className="lb-lib-tags">
        {mod.meta.tags.map((t) => (
          <span key={t} className="lb-lib-tag lb-mono">
            {t}
          </span>
        ))}
      </div>
      <p className="lb-inspect-desc">{mod.meta.description}</p>
      <div className="lb-lib-actions">
        <GroupMenu moduleId={mod.meta.id} label />
        {mod.meta.paperCitation && (
          <a href={mod.meta.paperCitation.url} target="_blank" rel="noreferrer" className="lb-cite">
            ↗ Read the paper
          </a>
        )}
      </div>

      {entries.length > 0 && (
        <div className="lb-inspect-block">
          <div className="lb-kicker lb-kicker--rule lb-lib-paramhead">
            Parameters
            {overrides && (
              <button type="button" className="lb-link-btn" onClick={() => resetParams(mod.meta.id)}>
                reset
              </button>
            )}
          </div>
          <div className="lb-params" onKeyDown={stopKeys}>
            {entries.map(([k, d]) => (
              <ParamControl key={k} def={d} value={params[k]} onChange={(v) => setParam(mod.meta.id, k, v)} />
            ))}
          </div>
        </div>
      )}
      {info && <InspectBlocks info={info} />}

      <div className="lb-inspect-block lb-lib-sandbox">
        <div className="lb-kicker lb-kicker--rule">Sandbox</div>
        <p className="lb-inspect-note">
          Built in a fixed 8B-class reference model on a small cluster, not your architecture. Parameter changes here stay in the library.
        </p>
        <button type="button" className="lb-btn" onClick={useInArch} title={`Put ${mod.meta.name} into the ${def.label.toLowerCase()} slot of your architecture`}>
          Use in my architecture
        </button>
      </div>
    </div>
  );
}

function GroupDetails() {
  const shown = useLibraryShown();
  const selectModule = useLibrary((s) => s.selectModule);
  const toggleInGroup = useLibrary((s) => s.toggleInGroup);
  const mods = shown.ids.map((id) => registry.get(id)).filter((m): m is AtomicModule => !!m);
  const ug = shown.userGroup;
  return (
    <div className="lb-lib-details">
      <div className="lb-kicker lb-lib-crumb">{shown.context}</div>
      <h3 className="lb-lib-title">
        {shown.title} <sup className="lb-mono lb-lib-count">{mods.length}</sup>
      </h3>
      <p className="lb-inspect-desc">Every member side by side, each scaled to the same footprint. Click a piece or its tag to open it on its own.</p>
      {ug && (
        <div className="lb-lib-actions">
          <UserGroupActions group={ug} />
        </div>
      )}
      <ul className="lb-lib-members">
        {mods.map((m) => (
          <li key={m.meta.id} style={{ ['--c' as string]: m.meta.color }}>
            <button type="button" className="lb-lib-member" onClick={() => selectModule(m.meta.id)}>
              <span className="lb-lib-member-head">
                <span className="lb-dot" />
                <b>{m.meta.name}</b>
                <span className="lb-mono lb-muted">{slotDef(m.meta.slot).label}</span>
              </span>
              <span className="lb-lib-member-desc">{m.meta.description}</span>
            </button>
            {ug && (
              <button type="button" className="lb-icon-btn lb-icon-btn--sm" title="Remove from this group" aria-label={`Remove ${m.meta.name} from ${ug.name}`} onClick={() => toggleInGroup(ug.id, m.meta.id)}>
                <Icon name="close" size={11} />
              </button>
            )}
          </li>
        ))}
      </ul>
      {mods.length === 0 && <p className="lb-inspect-note lb-muted">{ug ? 'This group is empty. Add modules with the ＋ next to them in the index.' : 'No modules in this group.'}</p>}
    </div>
  );
}

/** Right panel: the selected module's card (params, how to read it, equations), or the group's members. */
export function LibraryDetails() {
  const shown = useLibraryShown();
  const setInfoOpen = useLibrary((s) => s.setInfoOpen);
  const mod = shown.kind === 'module' ? registry.get(shown.ids[0] ?? '') : undefined;
  return (
    <aside className="lb-drawer lb-glass lb-lib" aria-label="Module details">
      <header className="lb-panel-head">
        <div>
          <div className="lb-kicker">{shown.kind === 'module' ? 'Module' : 'Group'}</div>
          <h2>Details</h2>
        </div>
        <button type="button" className="lb-icon-btn" onClick={() => setInfoOpen(false)} aria-label="Close details">
          <Icon name="close" />
        </button>
      </header>
      <div className="lb-panel-scroll">{mod ? <ModuleDetails key={mod.meta.id} mod={mod} /> : <GroupDetails />}</div>
    </aside>
  );
}

/* ───────────────────────── Status line (top centre) ───────────────────────── */

/**
 * "‹ ● LIB · Attention · 5 modules [Sculpture | Close-up] ↻ 12 / 53 ›": what the stage shows, in
 * which view, the turntable toggle, and stepping through the index. One row that never wraps: the
 * title ellipsises and the sub-text drops out first on narrow stages.
 */
export function LibraryStatus() {
  const shown = useLibraryShown();
  const view = useLibrary((s) => s.view);
  const setView = useLibrary((s) => s.setView);
  // A pointer click leaves focus on the radio, which keeps ←/→ for itself; drop focus so the arrow
  // keys go back to stepping modules (a keyboard activation, detail 0, keeps focus where it is).
  const pickView = (e: MouseEvent<HTMLButtonElement>, v: 'sculpture' | 'micro') => {
    setView(v);
    if (e.detail > 0) e.currentTarget.blur();
  };
  const turntable = useLibrary((s) => s.turntable);
  const setTurntable = useLibrary((s) => s.setTurntable);
  const reduced = useReducedMotion();
  const order = useMemo(() => allModules(), []);
  const mods = shown.ids.map((id) => registry.get(id)).filter((m): m is AtomicModule => !!m);
  const solo = shown.kind === 'module' ? mods[0] : undefined;
  const anyMicro = mods.some(hasMicro);
  // Which view is on screen: the explicit choice, else what the members open in.
  const effective = displayedView(mods, view);
  const mixed = view === 'micro' && mods.some((m) => !hasMicro(m));
  const at = solo ? order.findIndex((m) => m.meta.id === solo.meta.id) : -1;
  const spinTitle = !solo ? 'Turntable: open a single module to spin it' : reduced ? 'Turntable is off while your system asks for reduced motion' : turntable ? 'Stop the turntable (R)' : 'Slowly turn the piece (R)';
  return (
    <div className="lb-status lb-status--lib" key={`${shown.kind}:${shown.title}`}>
      <button type="button" className="lb-icon-btn lb-icon-btn--sm lb-status-step" onClick={() => stepLibrary(-1)} title={solo ? 'Previous module (←)' : 'Open the last member (←)'} aria-label="Previous module">
        <Icon name="chevron-left" size={14} />
      </button>
      <span className="lb-status-dot" style={solo ? { ['--c' as string]: solo.meta.color } : undefined} />
      <span className="lb-status-n">LIB</span>
      <span className="lb-status-title" title={shown.title}>
        {shown.title}
      </span>
      <span className="lb-status-sub">
        · {shown.context}
        {shown.kind === 'group' && (
          <Fragment>
            {' '}
            · {mods.length} module{mods.length === 1 ? '' : 's'}
          </Fragment>
        )}
      </span>
      <div className="lb-seg lb-seg--sm" role="radiogroup" aria-label="Library view">
        <button type="button" role="radio" aria-checked={effective === 'sculpture'} className={effective === 'sculpture' ? 'is-on' : ''} onClick={(e) => pickView(e, 'sculpture')} title="The piece as it sits in the layer, bench or cluster (V)">
          Sculpture
        </button>
        <button
          type="button"
          role="radio"
          aria-checked={effective === 'micro'}
          className={effective === 'micro' ? 'is-on' : ''}
          onClick={(e) => pickView(e, 'micro')}
          disabled={!anyMicro}
          title={anyMicro ? (mixed ? 'Close-up kernel (modules without one keep their sculpture) (V)' : 'Close-up kernel (V)') : 'No close-up for this module'}
        >
          Close-up
        </button>
      </div>
      <button
        type="button"
        className={`lb-icon-btn lb-icon-btn--sm ${turntable && solo && !reduced ? 'is-on' : ''}`}
        aria-pressed={turntable}
        aria-label="Turntable"
        disabled={!solo || reduced}
        onClick={() => setTurntable(!turntable)}
        title={spinTitle}
      >
        <Icon name="rotate" size={14} />
      </button>
      {at >= 0 && (
        <span className="lb-status-count lb-mono" aria-label={`Module ${at + 1} of ${order.length}`}>
          {at + 1} / {order.length}
        </span>
      )}
      <button type="button" className="lb-icon-btn lb-icon-btn--sm lb-status-step" onClick={() => stepLibrary(1)} title={solo ? 'Next module (→)' : 'Open the first member (→)'} aria-label="Next module">
        <Icon name="chevron-right" size={14} />
      </button>
    </div>
  );
}

/* ───────────────────────── Caption dock (bottom centre) ───────────────────────── */

/** Solo view: the module's name, which view this is, and its visual key, in the HUD caption dock. */
export function LibraryCaptionDock() {
  const shown = useLibraryShown();
  const view = useLibrary((s) => s.view);
  const overrides = useLibrary((s) => (shown.kind === 'module' ? s.params[shown.ids[0] ?? ''] : undefined));
  const mod = shown.kind === 'module' ? registry.get(shown.ids[0] ?? '') : undefined;
  const params = useMemo(() => (mod ? libraryParams(mod, overrides) : null), [mod, overrides]);
  const keys = useMemo<VisualKeyItem[]>(() => {
    if (!mod || !params || !mod.inspect) return [];
    const sim = simulateSafe(sandboxConfig(mod, params));
    if (!sim) return [];
    try {
      return mod.inspect(params, sim.context, sim).visualKey ?? [];
    } catch {
      return [];
    }
  }, [mod, params]);
  if (!mod) return null;
  const v = displayedView([mod], view === 'micro' && !hasMicro(mod) ? 'sculpture' : view);
  return <CaptionDock kicker={`${slotDef(mod.meta.slot).label} · ${v === 'micro' ? 'close-up kernel' : 'sculpture'}`} name={mod.meta.name} color={mod.meta.color} keys={keys} />;
}
