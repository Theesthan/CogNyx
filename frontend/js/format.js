// A missing value is never rendered as zero. null and undefined become words.
export const NA = "n/a";

export function num(v, digits = 3) {
  return v === null || v === undefined || Number.isNaN(v) ? NA : Number(v).toFixed(digits);
}

export function ms(v) {
  return v === null || v === undefined ? NA : `${Number(v).toFixed(1)} ms`;
}

export function usd(v) {
  if (v === null || v === undefined) return "unknown";
  return v < 0.01 ? `$${Number(v).toPrecision(3)}` : `$${Number(v).toFixed(4)}`;
}

export function ratio(r) {
  // r is {numerator, denominator, value, ci_low, ci_high}
  if (!r || !r.denominator) return "no samples";
  const ci = r.ci_low === null ? "" : ` 95% CI ${num(r.ci_low, 2)} to ${num(r.ci_high, 2)}`;
  return `${num(r.value, 3)} (${r.numerator}/${r.denominator})${ci}`;
}

export function when(epochSeconds) {
  if (epochSeconds === null || epochSeconds === undefined) return NA;
  return new Date(epochSeconds * 1000).toISOString().replace("T", " ").slice(0, 19) + " UTC";
}
