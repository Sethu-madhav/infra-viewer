/** Tiny inline stroke icons (no icon dependency). */
const P = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const };

export type IconName =
  | 'play'
  | 'pause'
  | 'share'
  | 'download'
  | 'upload'
  | 'layers'
  | 'chart'
  | 'swap'
  | 'copy'
  | 'flame'
  | 'close'
  | 'warn'
  | 'error'
  | 'info'
  | 'reset'
  | 'search'
  | 'lock'
  | 'unlock'
  | 'sun'
  | 'moon'
  | 'help';

export function Icon({ name, size = 16 }: { name: IconName; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" {...P}>
      {name === 'play' && <path d="M7 5l12 7-12 7z" fill="currentColor" stroke="none" />}
      {name === 'pause' && (
        <>
          <rect x="6" y="5" width="4" height="14" fill="currentColor" stroke="none" />
          <rect x="14" y="5" width="4" height="14" fill="currentColor" stroke="none" />
        </>
      )}
      {name === 'share' && (
        <>
          <path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1" />
          <path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1" />
        </>
      )}
      {name === 'download' && <path d="M12 4v11m-5-5 5 5 5-5M5 20h14" />}
      {name === 'upload' && <path d="M12 20V9m-5 5 5-5 5 5M5 4h14" />}
      {name === 'layers' && <path d="M12 3 3 8l9 5 9-5zm-9 9 9 5 9-5M3 16l9 5 9-5" />}
      {name === 'chart' && <path d="M4 20V10m6 10V4m6 16v-7m4 7H3" />}
      {name === 'swap' && <path d="M7 7h12l-3-3M17 17H5l3 3" />}
      {name === 'copy' && (
        <>
          <rect x="8" y="8" width="12" height="12" />
          <path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3" />
        </>
      )}
      {name === 'sun' && (
        <>
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2.5v2m0 15v2M2.5 12h2m15 0h2M5.3 5.3l1.4 1.4m10.6 10.6 1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4" />
        </>
      )}
      {name === 'moon' && <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />}
      {name === 'help' && (
        <>
          <circle cx="12" cy="12" r="8.5" />
          <path d="M9.6 9.6a2.5 2.5 0 0 1 4.8.9c0 1.7-2.4 2.1-2.4 3.6M12 16.9v.2" />
        </>
      )}
      {name === 'flame' && <path d="M12 3c1 4 6 6 6 11a6 6 0 0 1-12 0c0-3 2-4 3-6 1 2 2 2 3 2-1-2-1-5 0-7z" />}
      {name === 'close' && <path d="M6 6l12 12M18 6 6 18" />}
      {name === 'warn' && <path d="M12 4 2.5 20h19zM12 10v4m0 3v.5" />}
      {name === 'error' && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M9 9l6 6m0-6-6 6" />
        </>
      )}
      {name === 'info' && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 11v5m0-8v.5" />
        </>
      )}
      {name === 'reset' && <path d="M4 12a8 8 0 1 0 3-6.2M4 4v5h5" />}
      {name === 'search' && <path d="M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4" />}
      {name === 'lock' && <path d="M6 11h12v9H6zM8.5 11V8a3.5 3.5 0 0 1 7 0v3" />}
      {name === 'unlock' && <path d="M6 11h12v9H6zM8.5 11V8a3.5 3.5 0 0 1 6.8-1.2" />}
    </svg>
  );
}

/** LatentBlocks mark: three stacked blocks, the top one in the accent. Flat, no gradients. */
export function LogoGlyph({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <path d="M16 4 27 10 16 16 5 10z" fill="var(--accent)" />
      <path d="M5 15.5 16 21.5l11-6" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" />
      <path d="M5 21 16 27l11-6" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" opacity="0.55" />
    </svg>
  );
}
