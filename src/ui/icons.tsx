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
  | 'flame'
  | 'tag'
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
  | 'help'
  | 'grid'
  | 'plus'
  | 'check'
  | 'trash'
  | 'pencil'
  | 'rotate'
  | 'chevron-left'
  | 'chevron-right';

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
      {name === 'tag' && (
        <>
          <path d="M3.5 12.2V4.5a1 1 0 0 1 1-1h7.7l8.3 8.3a1 1 0 0 1 0 1.4l-7.3 7.3a1 1 0 0 1-1.4 0z" />
          <circle cx="8" cy="8" r="1.4" />
        </>
      )}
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
      {name === 'grid' && <path d="M4 4h6.5v6.5H4zm9.5 0H20v6.5h-6.5zM4 13.5h6.5V20H4zm9.5 0H20V20h-6.5z" />}
      {name === 'plus' && <path d="M12 5v14M5 12h14" />}
      {name === 'check' && <path d="M5 12.5l4.5 4.5L19 7.5" />}
      {name === 'trash' && <path d="M4.5 7h15M9.5 7V4.5h5V7M6.5 7l1 13h9l1-13M10.5 11v5.5m3-5.5v5.5" />}
      {name === 'pencil' && <path d="M15.5 4.5l4 4L9 19H5v-4zM13 7l4 4" />}
      {name === 'rotate' && (
        <>
          {/* A 300° clockwise arc round (12, 12.6), r 7, ending at the top with its arrowhead; the
              centre sits a little low so the arc and the head together balance on the 24 box. */}
          <path d="M18.06 9.1A7 7 0 1 1 12 5.6" />
          <path d="M9.9 3.5 12 5.6 9.9 7.7" />
        </>
      )}
      {name === 'chevron-left' && <path d="M14.5 6 8.5 12l6 6" />}
      {name === 'chevron-right' && <path d="M9.5 6l6 6-6 6" />}
      {name === 'unlock' && <path d="M6 11h12v9H6zM8.5 11V8a3.5 3.5 0 0 1 6.8-1.2" />}
    </svg>
  );
}

/** LatentBlocks mark: one small clay sphere (sage, lit from the upper left), drawn in CSS (.lb-logo). */
export function LogoGlyph({ size = 22 }: { size?: number }) {
  return <span className="lb-logo" style={{ width: size, height: size }} aria-hidden="true" />;
}
