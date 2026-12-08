import type { Flow } from "../lib/flow";
import { lineWidth } from "../lib/flow";
import { count } from "../lib/format";

// The route map at strip size: one station, the trunk, and a lane per outcome, fanned at
// 45 degrees. Used for each measured workload and for the live map on narrow screens.
// The lanes partition every request by who served it, so unserved requests get their own
// lane: the showcase rows do not say which line an unserved request rode.
const LANES = [
  { key: "cache", label: "cache", n: (f: Flow) => f.cache },
  { key: "draft", label: "accepted", n: (f: Flow) => f.accepted },
  { key: "escalation", label: "escalated", n: (f: Flow) => f.escalated },
  { key: "direct", label: "direct", n: (f: Flow) => Math.max(0, f.strongServed - f.escalated) },
  { key: "unserved", label: "unserved", n: (f: Flow) => f.unserved },
] as const;

const GAP = 22;
const X0 = 16;
const SPLIT = 70;
const END = 250;

export function MiniMap({ flow, className = "" }: { flow: Flow; className?: string }) {
  const h = GAP * LANES.length + 18;
  const mid = h / 2;
  const label = `${flow.total} requests: ${LANES.map((l) => `${l.n(flow)} ${l.label}`).join(", ")}.`;
  return (
    <svg className={`minimap ${className}`} viewBox={`0 0 360 ${h}`} role="img" aria-label={label}>
      {LANES.map((lane, i) => {
        const n = lane.n(flow);
        const y = 20 + i * GAP;
        const dx = Math.abs(y - mid);
        const d = `M${SPLIT - 10} ${mid}L${SPLIT - 10 + dx} ${y}H${END}`;
        return (
          <g key={lane.key}>
            {n > 0 ? (
              <path className={`line line-${lane.key}`} d={d} strokeWidth={lineWidth(n, flow.total, 14)} />
            ) : (
              <path className={`line line-${lane.key} line-zero`} d={d} />
            )}
            <text className={`mm-label ${n ? "" : "mm-zero"}`} x={END + 12} y={y + 5}>
              <tspan className="mm-n">{count(n)}</tspan> {lane.label}
            </text>
          </g>
        );
      })}
      <path className="line line-trunk" d={`M${X0} ${mid}H${SPLIT - 10}`} strokeWidth={14} />
      <circle className="station" cx={X0} cy={mid} r={9} />
      <circle className="station" cx={SPLIT - 10} cy={mid} r={7} />
    </svg>
  );
}
