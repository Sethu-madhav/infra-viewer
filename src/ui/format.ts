/** Humanised number formatting for the HUD (Intl-based, locale-stable). */

const nf = (max: number, min = 0) => new Intl.NumberFormat('en-US', { maximumFractionDigits: max, minimumFractionDigits: min });
const nf0 = nf(0);
const nf1 = nf(1);
const nf2 = nf(2);

function sig(n: number): string {
  const a = Math.abs(n);
  if (a >= 100) return nf0.format(n);
  if (a >= 10) return nf1.format(n);
  return nf2.format(n);
}

const SI: [number, string][] = [
  [1e15, 'P'],
  [1e12, 'T'],
  [1e9, 'B'],
  [1e6, 'M'],
  [1e3, 'K'],
];

/** 405e9 → "405B", 1.2e12 → "1.2T". */
export function fmtCount(n: number | undefined | null): string {
  if (n == null || !Number.isFinite(n)) return '—';
  const a = Math.abs(n);
  for (const [v, s] of SI) if (a >= v) return sig(n / v) + s;
  return sig(n);
}

const BIN: [number, string][] = [
  [1024 ** 5, 'PiB'],
  [1024 ** 4, 'TiB'],
  [1024 ** 3, 'GiB'],
  [1024 ** 2, 'MiB'],
  [1024, 'KiB'],
];

/**
 * Bytes in binary units (1024-based, labelled GiB etc.). Capacities are decimal vendor GB
 * (`hbmGB * 1e9`) converted through the same formatter, so usage and capacity always agree.
 */
export function fmtBytes(n: number | undefined | null): string {
  if (n == null || !Number.isFinite(n)) return '—';
  const a = Math.abs(n);
  for (const [v, u] of BIN) if (a >= v) return sig(n / v) + ' ' + u;
  return nf0.format(n) + ' B';
}

export function fmtSeconds(s: number | undefined | null): string {
  if (s == null || !Number.isFinite(s)) return '—';
  const a = Math.abs(s);
  if (a === 0) return '0 s';
  if (a < 1e-3) return sig(s * 1e6) + ' µs';
  if (a < 1) return sig(s * 1e3) + ' ms';
  if (a < 120) return sig(s) + ' s';
  if (a < 7200) return sig(s / 60) + ' min';
  if (a < 172800) return sig(s / 3600) + ' h';
  return sig(s / 86400) + ' d';
}

export function fmtDays(d: number | undefined | null): string {
  if (d == null || !Number.isFinite(d)) return '—';
  if (d < 1) return sig(d * 24) + ' h';
  if (d > 730) return sig(d / 365) + ' yr';
  return sig(d) + ' d';
}

export function fmtUsd(n: number | undefined | null): string {
  if (n == null || !Number.isFinite(n)) return '—';
  const a = Math.abs(n);
  if (a >= 1e9) return '$' + sig(n / 1e9) + 'B';
  if (a >= 1e6) return '$' + sig(n / 1e6) + 'M';
  if (a >= 1e4) return '$' + sig(n / 1e3) + 'K';
  return '$' + nf0.format(n);
}

export function fmtPct(f: number | undefined | null, digits = 1): string {
  if (f == null || !Number.isFinite(f)) return '—';
  return nf(digits).format(f * 100) + '%';
}

export function fmtTflops(t: number | undefined | null): string {
  if (t == null || !Number.isFinite(t)) return '—';
  if (t >= 1000) return sig(t / 1000) + ' PFLOP/s';
  return sig(t) + ' TFLOP/s';
}

export function fmtFlops(n: number | undefined | null): string {
  if (n == null || !Number.isFinite(n)) return '—';
  return fmtCount(n).replace(/([KMBTP])$/, ' $1') + 'FLOP';
}

export function fmtRate(tokensPerSec: number | undefined | null): string {
  if (tokensPerSec == null || !Number.isFinite(tokensPerSec)) return '—';
  return fmtCount(tokensPerSec) + ' tok/s';
}

export function fmtInt(n: number | undefined | null): string {
  if (n == null || !Number.isFinite(n)) return '—';
  return nf0.format(n);
}

/** Context length: 4096 → "4K", 1048576 → "1M". */
export function fmtTokens(n: number): string {
  if (n >= 1 << 20 && n % (1 << 20) === 0) return n / (1 << 20) + 'M';
  if (n >= 1024 && n % 1024 === 0) return n / 1024 + 'K';
  return fmtCount(n);
}

export function fmtParamValue(v: number, unit?: string): string {
  const a = Math.abs(v);
  let s: string;
  if (Number.isInteger(v)) s = a >= 1e4 ? fmtCount(v) : nf0.format(v);
  else s = a >= 100 ? nf0.format(v) : a >= 1 ? nf2.format(v) : nf(4).format(v);
  return unit ? `${s} ${unit}` : s;
}

export function fmtRatio(r: number): string {
  if (!Number.isFinite(r)) return '—';
  return (r >= 10 ? nf0.format(r) : r >= 1.995 ? nf1.format(r) : nf2.format(r)) + '×';
}

/** Signed percentage delta, e.g. −0.88 → "−88%". */
export function fmtDeltaPct(d: number): string {
  if (!Number.isFinite(d)) return '—';
  const v = d * 100;
  const s = Math.abs(v) >= 10 ? nf0.format(Math.abs(v)) : nf1.format(Math.abs(v));
  return (v > 0 ? '+' : v < 0 ? '−' : '±') + s + '%';
}

/**
 * Split a formatted figure into its number and unit at the first space ("3.76 s" → ["3.76", "s"],
 * "4.46M tok/s" → ["4.46M", "tok/s"]) so large KPI values can set the unit small beside them.
 * Strings without a space (e.g. "49.4%", "$15.3M") come back whole.
 */
export function splitUnit(s: string): [string, string] {
  const i = s.indexOf(' ');
  if (i <= 0 || !/\d/.test(s.slice(0, i))) return [s, ''];
  return [s.slice(0, i), s.slice(i + 1)];
}
