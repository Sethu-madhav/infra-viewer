/** Small number formatters shared by module `inspect` payloads and the UI. */

export function fmtCount(n: number, digits = 1): string {
  const a = Math.abs(n);
  if (a >= 1e12) return `${(n / 1e12).toFixed(digits)}T`;
  if (a >= 1e9) return `${(n / 1e9).toFixed(digits)}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(digits)}M`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(digits)}K`;
  return `${Math.round(n * 100) / 100}`;
}

/**
 * Bytes in binary units (KiB/MiB/GiB/TiB/PiB, 1024-based). Vendor HBM capacities are decimal GB
 * (`hbmGB * 1e9`), so an "80 GB" H100 reads as 74.5 GiB, the same figure nvidia-smi reports.
 */
export function fmtBytes(b: number, digits = 1): string {
  const a = Math.abs(b);
  for (const [v, u] of BIN) if (a >= v) return `${(b / v).toFixed(digits)} ${u}`;
  return `${Math.round(b)} B`;
}

const BIN: [number, string][] = [
  [1024 ** 5, 'PiB'],
  [1024 ** 4, 'TiB'],
  [1024 ** 3, 'GiB'],
  [1024 ** 2, 'MiB'],
  [1024, 'KiB'],
];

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
