import type { Line } from "../lib/routes";
import { LINE_NAME } from "../lib/routes";
import type { Verdict } from "../lib/types";

// A line badge, as on a station sign: a short stroke of the line's colour, then its name.
export function LineBadge({ line, label }: { line: Line | null; label?: string }) {
  if (!line) return <span className="line-badge">n/a</span>;
  return (
    <span className={`line-badge lb-${line}`}>
      <svg width="22" height="12" viewBox="0 0 22 12" aria-hidden="true">
        <path d="M1 6H21" className={`lb-stroke line-${line} ${line === "unserved" ? "line-zero" : ""}`} />
        <circle cx="17" cy="6" r="4" className="lb-ring" />
      </svg>
      {label ?? LINE_NAME[line]}
    </span>
  );
}

export function VerdictTag({ verdict }: { verdict: Verdict | string }) {
  const cls = verdict === "PASS" ? "pass" : verdict === "FAIL" ? "fail" : "nodata";
  return <span className={`verdict verdict-${cls}`}>{verdict}</span>;
}

// Every panel says whether it shows live provider traffic or a replay.
export function ModeTag({ mode }: { mode: string | null | undefined }) {
  if (!mode || mode === "-") return <span className="mode-tag mode-none">no mode</span>;
  const lc = mode.toLowerCase();
  const cls = lc === "live" || lc === "replay" ? lc : "mixed";
  return <span className={`mode-tag mode-${cls}`}>{mode.toUpperCase()}</span>;
}
