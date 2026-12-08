// A missing value is never rendered as zero: null and undefined become words.
export const NA = "n/a";

type Maybe = number | null | undefined;

const missing = (v: Maybe): v is null | undefined =>
  v === null || v === undefined || Number.isNaN(v);

// One provenance stamp for many rows: the single mode, or each mode in order of first
// appearance ("replay + live"). Rows with no mode do not count; none at all is null.
export function modeOf(modes: readonly (string | null | undefined)[]): string | null {
  const seen = [...new Set(modes.filter((m): m is string => Boolean(m) && m !== "-"))].sort();
  return seen.length ? seen.join(" + ") : null;
}

export function pct(v: Maybe, digits = 1): string {
  return missing(v) ? NA : `${(v * 100).toFixed(digits)}%`;
}

export function count(v: Maybe): string {
  return missing(v) ? NA : v.toLocaleString("en-US");
}

export function usd(v: Maybe): string {
  if (missing(v)) return "unknown";
  if (v === 0) return "$0";
  return v < 0.01 ? `$${v.toPrecision(3)}` : `$${v.toFixed(4)}`;
}

export function ms(v: Maybe): string {
  if (missing(v)) return NA;
  if (v >= 1000) return `${(v / 1000).toFixed(2)} s`;
  return `${v.toFixed(v < 10 ? 1 : 0)} ms`;
}

export function ciText(lo: Maybe, hi: Maybe): string {
  if (missing(lo) || missing(hi)) return "";
  return `95% CI ${(lo * 100).toFixed(1)} to ${(hi * 100).toFixed(1)}`;
}

export function clock(epochSeconds: Maybe): string {
  if (missing(epochSeconds)) return NA;
  return new Date(epochSeconds * 1000).toISOString().slice(11, 19);
}
