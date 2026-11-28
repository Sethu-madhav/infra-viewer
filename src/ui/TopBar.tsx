import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { createPortal } from 'react-dom';
import type { ZoomLevel } from '@/core/types';
import { registry } from '@/core/registry';
import { slotDef } from '@/core/slots';
import { useStore, shareUrl, currentShared, goToZoom, ZOOM_LEVELS } from '@/state/store';
import { openLibrary, useLibrary } from '@/state/library';
import { useSim } from '@/state/sim';
import { PRESETS } from '@/state/presets';
import { downloadJson, parseImported } from '@/state/url';
import { fetchHfConfig, hfConfigToArch, hfPreset, parseHfRepoId, type HfImport } from '@/data/huggingface';
import { fmtCount, fmtInt } from './format';
import { Icon, LogoGlyph } from './icons';
import { toggleGuide } from './guide';

const ADD_HF = '__add-hf__';

function PresetPicker({ onAddHf }: { onAddHf: () => void }) {
  const presetId = useStore((s) => s.presetId);
  const pristine = useStore((s) => s.pristine);
  const name = useStore((s) => s.config.name);
  const userPresets = useStore((s) => s.userPresets);
  const loadPreset = useStore((s) => s.loadPreset);
  const removeUserPreset = useStore((s) => s.removeUserPreset);
  const current = PRESETS.find((p) => p.id === presetId) ?? userPresets.find((p) => p.id === presetId);
  const isUser = !!current && userPresets.some((p) => p.id === current.id);
  const option = (p: { id: string; name: string }) => (
    <option key={p.id} value={p.id}>
      {p.name}
      {p.id === presetId && !pristine ? ' (modified)' : ''}
    </option>
  );
  return (
    <label className="lb-preset" title={current?.description ?? 'Load a reference architecture'}>
      <span className="lb-preset-k">Preset</span>
      <select
        value={current ? current.id : ''}
        onChange={(e) => {
          const v = e.target.value;
          if (v === ADD_HF) onAddHf();
          else if (v) loadPreset(v);
        }}
        className="lb-select lb-select--bare"
      >
        {!current && <option value="">{name} (custom)</option>}
        {userPresets.length > 0 ? <optgroup label="Reference">{PRESETS.map(option)}</optgroup> : PRESETS.map(option)}
        {userPresets.length > 0 && <optgroup label="Hugging Face">{userPresets.map(option)}</optgroup>}
        <option value={ADD_HF}>＋ Add from Hugging Face…</option>
      </select>
      {isUser && (
        <button
          type="button"
          className="lb-icon-btn lb-icon-btn--sm"
          onClick={(e) => {
            e.preventDefault();
            removeUserPreset(current.id);
          }}
          title={`Remove "${current.name}" from presets`}
          aria-label="Remove imported preset"
        >
          <Icon name="close" size={12} />
        </button>
      )}
    </label>
  );
}

const HF_EXAMPLES = ['Qwen/Qwen3-8B', 'Qwen/Qwen3-30B-A3B', 'deepseek-ai/DeepSeek-V3', 'microsoft/phi-4', 'openai-community/gpt2'];

function HfImportDialog({ onClose }: { onClose: () => void }) {
  const [repo, setRepo] = useState('');
  const [token, setToken] = useState('');
  const [pasted, setPasted] = useState('');
  const [manual, setManual] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<HfImport | null>(null);
  const ctrl = useRef<AbortController | null>(null);
  const addUserPreset = useStore((s) => s.addUserPreset);
  const pushToast = useStore((s) => s.pushToast);
  const repoId = parseHfRepoId(repo);
  // Abort an in-flight Hub request when the dialog closes.
  useEffect(() => () => ctrl.current?.abort(), []);

  const submit = async () => {
    if (!repoId) return;
    setBusy(true);
    setError(null);
    ctrl.current?.abort();
    const ac = new AbortController();
    ctrl.current = ac;
    try {
      let raw: Record<string, unknown>;
      if (manual) {
        const parsed: unknown = JSON.parse(pasted);
        if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) throw new Error('Pasted text is not a JSON object.');
        raw = parsed as Record<string, unknown>;
      } else raw = await fetchHfConfig(repoId, token.trim() || undefined, ac.signal);
      if (ac.signal.aborted) return;
      const imp = hfConfigToArch(raw, repoId);
      addUserPreset(hfPreset(repoId, imp));
      pushToast('success', `Added "${imp.config.name}" from Hugging Face`);
      // Keep the mapping notes on screen: they say what was approximated or defaulted.
      if (imp.notes.length > 0) setDone(imp);
      else onClose();
    } catch (e) {
      if ((e as Error).name === 'AbortError') return;
      setError(e instanceof SyntaxError ? 'Pasted text is not valid JSON.' : (e as Error).message);
    } finally {
      if (ctrl.current === ac) ctrl.current = null;
      if (!ac.signal.aborted) setBusy(false);
    }
  };
  const stop = (e: KeyboardEvent) => {
    e.stopPropagation(); // keep typed characters out of the global shortcuts
    if (e.key === 'Escape') onClose();
  };

  if (done)
    return (
      <div className="lb-modal-backdrop" onClick={onClose}>
        <div className="lb-glass lb-modal" onClick={(e) => e.stopPropagation()} onKeyDown={stop} role="dialog" aria-modal="true" aria-label={`Imported ${done.config.name}`}>
          <header className="lb-inspect-head">
            <div>
              <div className="lb-kicker">Hugging Face</div>
              <h3>Imported {done.config.name}</h3>
            </div>
            <button type="button" className="lb-icon-btn" onClick={onClose} aria-label="Close">
              <Icon name="close" />
            </button>
          </header>
          <div className="lb-inspect-block">
            <div className="lb-kicker lb-kicker--rule">Approximations &amp; sized defaults</div>
            <ul className="lb-import-notes">
              {done.notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </div>
          <div className="lb-modal-actions">
            <button type="button" className="lb-btn lb-btn--primary" autoFocus onClick={onClose}>
              Done
            </button>
          </div>
        </div>
      </div>
    );

  return (
    <div className="lb-modal-backdrop" onClick={onClose}>
      <form
        className="lb-glass lb-modal"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={stop}
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
        role="dialog"
        aria-modal="true"
        aria-label="Add model from Hugging Face"
      >
        <header className="lb-inspect-head">
          <h3>Add model from Hugging Face</h3>
          <button type="button" className="lb-icon-btn" onClick={onClose} aria-label="Close">
            <Icon name="close" />
          </button>
        </header>
        <p className="lb-muted">Reads the repo&rsquo;s config.json and maps it onto the architecture slots. Cluster, batch and token budget aren&rsquo;t in config.json, so they get sized defaults you can edit.</p>
        <label className="lb-field">
          <span>Model repo or URL</span>
          <input className="lb-input" autoFocus value={repo} onChange={(e) => setRepo(e.target.value)} onKeyDown={stop} placeholder="org/model, e.g. Qwen/Qwen3-8B" spellCheck={false} autoComplete="off" />
        </label>
        <div className="lb-hf-examples">
          {HF_EXAMPLES.map((ex) => (
            <button type="button" key={ex} className="lb-link-btn" onClick={() => setRepo(ex)}>
              {ex}
            </button>
          ))}
        </div>
        {manual ? (
          <label className="lb-field">
            <span>config.json contents</span>
            <textarea className="lb-textarea" value={pasted} onChange={(e) => setPasted(e.target.value)} onKeyDown={stop} placeholder='{"model_type": "llama", "hidden_size": 4096, ...}' rows={8} />
          </label>
        ) : (
          <label className="lb-field">
            <span>Access token (only for gated or private repos)</span>
            <input className="lb-input" type="password" value={token} onChange={(e) => setToken(e.target.value)} onKeyDown={stop} placeholder="hf_…" autoComplete="off" />
            <small className="lb-muted">Sent only to huggingface.co for this request; never stored.</small>
          </label>
        )}
        {error && (
          <p className="lb-bad" role="alert">
            {error}
          </p>
        )}
        <div className="lb-modal-actions">
          <button type="button" className="lb-btn lb-btn--ghost-left" onClick={() => setManual(!manual)}>
            {manual ? 'Fetch from the Hub instead' : 'Paste config.json instead'}
          </button>
          <button type="submit" className="lb-btn lb-btn--primary" disabled={!repoId || busy || (manual && !pasted.trim())}>
            {busy ? 'Importing…' : 'Add preset'}
          </button>
        </div>
      </form>
    </div>
  );
}

const ZOOM_NAV: Record<ZoomLevel, { label: string; long: string }> = {
  cluster: { label: 'Cluster', long: 'Cluster' },
  stack: { label: 'Model', long: 'Model stack' },
  layer: { label: 'Layer', long: 'Layer' },
  micro: { label: 'Kernel', long: 'Micro-kernel' },
};

/**
 * Zoom levels as text links with a superscript count: GPUs in the cluster, layers in the model,
 * parameters per layer, and the attention kernel. The current level is underlined and marked
 * aria-current; the keys 1–4 do the same as the links.
 */
function ZoomNav() {
  const zoom = useStore((s) => s.zoom);
  const library = useLibrary((s) => s.open);
  const nLayers = useStore((s) => s.config.model.nLayers);
  const microSlot = useStore((s) => s.microSlot);
  const micro = useStore((s) => s.config.slots[s.microSlot]);
  const sim = useSim();
  // The close-up's subject: the FlashAttention generation when pinned, else the module's short name.
  const version = micro.params.version;
  const microName =
    microSlot === 'kernel' && micro.moduleId === 'flash-attention' && typeof version === 'string' && version !== 'auto'
      ? version.toUpperCase()
      : (registry.get(micro.moduleId)?.meta.shortName ?? micro.moduleId);
  const tpu = sim?.context.cluster.accelerator.vendor === 'Google';
  const effLayers = sim?.params.effectiveLayers;
  const looped = !!effLayers && effLayers > nLayers;
  const sup: Record<ZoomLevel, { v: string; what: string }> = {
    cluster: { v: sim ? fmtInt(sim.context.cluster.gpuCount) : '—', what: tpu ? 'TPU chips' : 'GPUs' },
    stack: { v: looped ? `${nLayers}→${effLayers}` : String(nLayers), what: looped ? 'unique → unrolled layers' : 'layers' },
    layer: { v: sim ? fmtCount(sim.params.perLayer) : '—', what: 'parameters per layer' },
    micro: { v: microName, what: slotDef(microSlot).label.toLowerCase() },
  };
  return (
    <nav className="lb-zoomnav" aria-label="Zoom level">
      {ZOOM_LEVELS.map((z, i) => (
        <button
          type="button"
          aria-current={zoom === z && !library ? 'true' : undefined}
          key={z}
          className={zoom === z && !library ? 'is-on' : ''}
          onClick={() => {
            if (library) openLibrary(false);
            goToZoom(z);
          }}
          title={`${ZOOM_NAV[z].long} (${i + 1})`}
          aria-label={`${ZOOM_NAV[z].long}, ${sup[z].v} ${sup[z].what}`}
          aria-keyshortcuts={String(i + 1)}
        >
          {ZOOM_NAV[z].label}
          <sup className="lb-mono">{sup[z].v}</sup>
        </button>
      ))}
    </nav>
  );
}

/** Play / pause the training loop: the one solid ink button in the bar. */
function RunButton() {
  const playing = useStore((s) => s.playing);
  const togglePlay = useStore((s) => s.togglePlay);
  return (
    <button type="button" className="lb-btn lb-btn--primary lb-run" onClick={togglePlay} aria-label={playing ? 'Pause (Space)' : 'Play (Space)'} title="Play / pause (Space)">
      <Icon name={playing ? 'pause' : 'play'} size={12} />
      <span>{playing ? 'Pause' : 'Run'}</span>
    </button>
  );
}

function ImportDialog({ onClose }: { onClose: () => void }) {
  const [text, setText] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);
  const loadConfig = useStore((s) => s.loadConfig);
  const pushToast = useStore((s) => s.pushToast);
  const apply = (raw: string, source: string) => {
    const parsed = parseImported(raw);
    if (!parsed) {
      pushToast('error', 'Could not parse configuration JSON or share link.');
      return;
    }
    loadConfig(parsed, source);
    onClose();
  };
  return (
    <div className="lb-modal-backdrop" onClick={onClose}>
      <div
        className="lb-glass lb-modal"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={(e) => {
          e.stopPropagation(); // keep typed characters out of the global shortcuts
          if (e.key === 'Escape') onClose();
        }}
        role="dialog"
        aria-modal="true"
        aria-label="Import configuration"
      >
        <header className="lb-inspect-head">
          <div>
            <div className="lb-kicker">Configuration</div>
            <h3>Import a setup</h3>
          </div>
          <button type="button" className="lb-icon-btn" onClick={onClose} aria-label="Close">
            <Icon name="close" />
          </button>
        </header>
        <p className="lb-muted">Paste exported JSON, a single ArchConfig, or a share link.</p>
        <textarea className="lb-textarea" autoFocus value={text} onChange={(e) => setText(e.target.value)} placeholder='{"a": {...}}' rows={9} />
        <div className="lb-modal-actions">
          <input
            ref={fileRef}
            type="file"
            accept="application/json,.json"
            hidden
            onChange={async (e) => {
              const f = e.target.files?.[0];
              if (f) apply(await f.text(), f.name);
            }}
          />
          <button type="button" className="lb-btn" onClick={() => fileRef.current?.click()}>
            <Icon name="upload" /> Choose file…
          </button>
          <button type="button" className="lb-btn lb-btn--primary" disabled={!text.trim()} onClick={() => apply(text, 'pasted JSON')}>
            Import
          </button>
        </div>
      </div>
    </div>
  );
}

export function TopBar() {
  const [importing, setImporting] = useState(false);
  const [addingHf, setAddingHf] = useState(false);
  const pushToast = useStore((s) => s.pushToast);
  const sidebarOpen = useStore((s) => s.sidebarOpen);
  const telemetryOpen = useStore((s) => s.telemetryOpen);
  const setSidebarOpen = useStore((s) => s.setSidebarOpen);
  const setTelemetryOpen = useStore((s) => s.setTelemetryOpen);
  const library = useLibrary((s) => s.open);
  const libIndex = useLibrary((s) => s.indexOpen);
  const libInfo = useLibrary((s) => s.infoOpen);
  const setLibIndex = useLibrary((s) => s.setIndexOpen);
  const setLibInfo = useLibrary((s) => s.setInfoOpen);
  // In the library the two panel toggles drive its index and details panels instead.
  const leftOpen = library ? libIndex : sidebarOpen;
  const rightOpen = library ? libInfo : telemetryOpen;

  const share = async () => {
    const url = shareUrl();
    try {
      await navigator.clipboard.writeText(url);
      pushToast('success', 'Share link copied to clipboard');
    } catch {
      history.replaceState(null, '', url);
      pushToast('info', 'Link is in the address bar — copy it from there');
    }
  };
  const exportJson = () => {
    const s = currentShared();
    const name = (s.a.name || 'config').toLowerCase().replace(/[^a-z0-9]+/g, '-');
    downloadJson(`latentblocks-${name}.json`, s);
  };

  return (
    <header className="lb-topbar lb-glass">
      <div className="lb-brand">
        <LogoGlyph />
        <span className="lb-wordmark">LatentBlocks</span>
      </div>
      <ZoomNav />
      <div className="lb-topbar-mid">
        {library ? (
          <span className="lb-lib-crumbbar">
            <b>Module library</b>
            <span className="lb-muted lb-hide-md">Every module on its own, in a sandbox apart from your architecture</span>
          </span>
        ) : (
          <>
            <PresetPicker onAddHf={() => setAddingHf(true)} />
            <button type="button" className="lb-btn" onClick={() => setAddingHf(true)} title="Import model config.json from Hugging Face Hub">
              + HF
            </button>
          </>
        )}
      </div>
      <div className="lb-topbar-right">
        <RunButton />
        <button
          type="button"
          aria-pressed={library}
          className={`lb-btn lb-lib-btn ${library ? 'is-on' : ''}`}
          onClick={() => openLibrary(!library)}
          title={library ? 'Back to your architecture (L)' : 'Module library: browse and group every module on its own (L)'}
          aria-keyshortcuts="L"
        >
          <Icon name="grid" />
          <span className="lb-hide-md">{library ? 'Back to model' : 'Library'}</span>
        </button>
        {!library && (
          <>
            <button type="button" className="lb-btn lb-btn--quiet" onClick={share} title="Copy share link">
              <Icon name="share" />
              <span className="lb-hide-md">Share</span>
            </button>
            <button type="button" className="lb-icon-btn" onClick={exportJson} title="Export JSON" aria-label="Export JSON">
              <Icon name="download" />
            </button>
            <button type="button" className="lb-icon-btn" onClick={() => setImporting(true)} title="Import JSON / link" aria-label="Import JSON / link">
              <Icon name="upload" />
            </button>
          </>
        )}
        <button type="button" className="lb-icon-btn" onClick={toggleGuide} title="Field guide (?)" aria-label="Field guide">
          <Icon name="help" />
        </button>
        <span className="lb-divider" />
        <button
          type="button"
          aria-pressed={leftOpen}
          className={`lb-icon-btn ${leftOpen ? 'is-on' : ''}`}
          onClick={() => (library ? setLibIndex(!libIndex) : setSidebarOpen(!sidebarOpen))}
          title={library ? 'Module index' : 'Module swapper'}
          aria-label={library ? 'Module index' : 'Module swapper'}
        >
          <Icon name="layers" />
        </button>
        <button
          type="button"
          aria-pressed={rightOpen}
          className={`lb-icon-btn ${rightOpen ? 'is-on' : ''}`}
          onClick={() => (library ? setLibInfo(!libInfo) : setTelemetryOpen(!telemetryOpen))}
          title={library ? 'Module details' : 'Telemetry'}
          aria-label={library ? 'Module details' : 'Telemetry'}
        >
          <Icon name={library ? 'info' : 'chart'} />
        </button>
      </div>
      {importing && createPortal(<ImportDialog onClose={() => setImporting(false)} />, document.body)}
      {addingHf && createPortal(<HfImportDialog onClose={() => setAddingHf(false)} />, document.body)}
    </header>
  );
}
