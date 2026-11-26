/** Small number formatters shared by module `inspect` payloads and the UI. */

export function fmtCount(n: number, digits = 1): string {
  const a = Math.abs(n);
  if (a >= 1e12) return `${(n / 1e12).toFixed(digits)}T`;
  if (a >= 1e9) return `${(n / 1e9).toFixed(digits)}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(digits)}M`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(digits)}K`;
  return `${Math.round(n * 100) / 100}`;
}

export function fmtBytes(b: number, digits = 1): string {
  const a = Math.abs(b);
  if (a >= 1e15) return `${(b / 1e15).toFixed(digits)} PB`;
  if (a >= 1e12) return `${(b / 1e12).toFixed(digits)} TB`;
  if (a >= 1e9) return `${(b / 1e9).toFixed(digits)} GB`;
  if (a >= 1e6) return `${(b / 1e6).toFixed(digits)} MB`;
  if (a >= 1e3) return `${(b / 1e3).toFixed(digits)} KB`;
  return `${Math.round(b)} B`;
}

export function fmtFlops(f: number, digits = 2): string {
  const a = Math.abs(f);
  if (a >= 1e24) return `${(f / 1e24).toFixed(digits)} YFLOP`;
  if (a >= 1e21) return `${(f / 1e21).toFixed(digits)} ZFLOP`;
  if (a >= 1e18) return `${(f / 1e18).toFixed(digits)} EFLOP`;
  if (a >= 1e15) return `${(f / 1e15).toFixed(digits)} PFLOP`;
  if (a >= 1e12) return `${(f / 1e12).toFixed(digits)} TFLOP`;
  if (a >= 1e9) return `${(f / 1e9).toFixed(digits)} GFLOP`;
  return `${fmtCount(f)} FLOP`;
}

export function fmtPct(x: number, digits = 1): string {
  return `${(x * 100).toFixed(digits)}%`;
}

export function fmtTime(s: number): string {
  const a = Math.abs(s);
  if (a >= 86400) return `${(s / 86400).toFixed(1)} d`;
  if (a >= 3600) return `${(s / 3600).toFixed(1)} h`;
  if (a >= 1) return `${s.toFixed(2)} s`;
  if (a >= 1e-3) return `${(s * 1e3).toFixed(1)} ms`;
  return `${(s * 1e6).toFixed(0)} µs`;
}

export function fmtUsd(x: number): string {
  if (Math.abs(x) >= 1e9) return `$${(x / 1e9).toFixed(2)}B`;
  if (Math.abs(x) >= 1e6) return `$${(x / 1e6).toFixed(2)}M`;
  if (Math.abs(x) >= 1e3) return `$${(x / 1e3).toFixed(1)}K`;
  return `$${x.toFixed(2)}`;
}
