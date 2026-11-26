import { useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useStore, shareUrl, currentShared, type AbMode } from '@/state/store';
import { PRESETS } from '@/state/presets';
import { downloadJson, parseImported } from '@/state/url';
import { Icon, LogoGlyph } from './icons';
import { setThemeMode, useThemeMode } from './theme';
import { toggleGuide } from './guide';

function PresetPicker() {
  const side = useStore((s) => s.activeSide);
  const presetId = useStore((s) => s.presetIds[s.activeSide]);
  const pristine = useStore((s) => s.pristine[s.activeSide]);
  const name = useStore((s) => s.configs[s.activeSide].name);
  const loadPreset = useStore((s) => s.loadPreset);
  const current = PRESETS.find((p) => p.id === presetId);
  return (
    <label className="lb-preset" title={current?.description ?? 'Load a reference architecture'}>
      <span className="lb-preset-k">Preset</span>
      <select value={presetId ?? ''} onChange={(e) => e.target.value && loadPreset(side, e.target.value)} className="lb-select lb-select--bare">
        {!current && <option value="">{name} (custom)</option>}
        {PRESETS.map((p) => (
          <option key={p.id} value={p.id}>
            {p.name}
            {p.id === presetId && !pristine ? ' (modified)' : ''}
          </option>
        ))}
      </select>
    </label>
  );
}

function AbControls() {
  const abMode = useStore((s) => s.abMode);
  const setAbMode = useStore((s) => s.setAbMode);
  const activeSide = useStore((s) => s.activeSide);
  const setActiveSide = useStore((s) => s.setActiveSide);
  const swapAB = useStore((s) => s.swapAB);
  const copyAtoB = useStore((s) => s.copyAtoB);
  const loadAbDemo = useStore((s) => s.loadAbDemo);
  const modes: { id: AbMode; label: string }[] = [
    { id: 'off', label: 'Single' },
    { id: 'split', label: 'Split A|B' },
    { id: 'ghost', label: 'Ghost' },
  ];
  return (
    <div className="lb-ab">
      <div className="lb-seg lb-seg--top" role="radiogroup" aria-label="A/B diff mode (B)">
        {modes.map((m) => (
          <button type="button" key={m.id} className={abMode === m.id ? 'is-on' : ''} onClick={() => setAbMode(m.id)} title="Toggle A/B (B)">
            {m.label}
          </button>
        ))}
      </div>
      <button type="button" className="lb-btn" onClick={loadAbDemo} title="Load Classic Baseline (128× H200 · MHA · RoPE · Dense) as A vs Frontier Showcase (128× B300 · MLA · NoPE · MoE) as B">
        A/B demo
      </button>
      {abMode !== 'off' && (
        <>
          <div className="lb-seg lb-seg--top" aria-label="Editing side">
            {(['a', 'b'] as const).map((s) => (
              <button type="button" key={s} className={`lb-side-btn lb-side-btn--${s} ${activeSide === s ? 'is-on' : ''}`} onClick={() => setActiveSide(s)} title={`Edit config ${s.toUpperCase()}`}>
                Edit {s.toUpperCase()}
              </button>
            ))}
          </div>
          <button type="button" className="lb-icon-btn" title="Swap A and B" onClick={swapAB}>
            <Icon name="swap" />
          </button>
          <button type="button" className="lb-icon-btn" title="Copy A → B" onClick={copyAtoB}>
            <Icon name="copy" />
          </button>
        </>
      )}
    </div>
  );
}

function ImportDialog({ onClose }: { onClose: () => void }) {
  const [text, setText] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);
  const loadConfigs = useStore((s) => s.loadConfigs);
  const pushToast = useStore((s) => s.pushToast);
  const apply = (raw: string, source: string) => {
    const parsed = parseImported(raw);
    if (!parsed) {
      pushToast('error', 'Could not parse configuration JSON or share link.');
      return;
    }
    loadConfigs(parsed, source);
    onClose();
  };
  return (
    <div className="lb-modal-backdrop" onClick={onClose}>
      <div className="lb-glass lb-modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Import configuration">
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
        <textarea className="lb-textarea" value={text} onChange={(e) => setText(e.target.value)} placeholder='{"a": {...}, "b": {...}}' rows={9} onKeyDown={(e) => e.stopPropagation()} />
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
  const pushToast = useStore((s) => s.pushToast);
  const sidebarOpen = useStore((s) => s.sidebarOpen);
  const telemetryOpen = useStore((s) => s.telemetryOpen);
  const setSidebarOpen = useStore((s) => s.setSidebarOpen);
  const setTelemetryOpen = useStore((s) => s.setTelemetryOpen);
  const themeMode = useThemeMode();
  const nextTheme = themeMode === 'dark' ? 'light' : 'dark';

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
      <div className="lb-topbar-mid">
        <PresetPicker />
        <AbControls />
      </div>
      <div className="lb-topbar-right">
        <button type="button" className="lb-btn" onClick={share} title="Copy share link">
          <Icon name="share" />
          <span className="lb-hide-sm">Share</span>
        </button>
        <button type="button" className="lb-icon-btn" onClick={exportJson} title="Export JSON">
          <Icon name="download" />
        </button>
        <button type="button" className="lb-icon-btn" onClick={() => setImporting(true)} title="Import JSON / link">
          <Icon name="upload" />
        </button>
        <button type="button" className="lb-icon-btn" onClick={() => setThemeMode(nextTheme)} title={`Switch to ${nextTheme} theme`} aria-label={`Switch to ${nextTheme} theme`}>
          <Icon name={themeMode === 'dark' ? 'sun' : 'moon'} />
        </button>
        <button type="button" className="lb-icon-btn" onClick={toggleGuide} title="Field guide (?)" aria-label="Field guide">
          <Icon name="help" />
        </button>
        <span className="lb-divider" />
        <button type="button" className={`lb-icon-btn ${sidebarOpen ? 'is-on' : ''}`} onClick={() => setSidebarOpen(!sidebarOpen)} title="Module swapper">
          <Icon name="layers" />
        </button>
        <button type="button" className={`lb-icon-btn ${telemetryOpen ? 'is-on' : ''}`} onClick={() => setTelemetryOpen(!telemetryOpen)} title="Telemetry">
          <Icon name="chart" />
        </button>
      </div>
      {importing && createPortal(<ImportDialog onClose={() => setImporting(false)} />, document.body)}
    </header>
  );
}
