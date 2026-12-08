import type { Flow } from "../lib/flow";
import { lineWidth, scaleUnit } from "../lib/flow";
import { count, pct } from "../lib/format";
import type { ExecutionMode } from "../lib/types";
import { ModeTag } from "./Badges";
import { MiniMap } from "./MiniMap";

interface Props {
  flow: Flow | null;
  mode: ExecutionMode | string | null;
  emptyText?: string;
  caption?: string;
}

// The signature: every request rides one line, and verification happens at the
// interchange. Line weight is traffic. 45 degree geometry, ring stations.
const W = 1360;
const H = 390;
const MID = 182;
const X = { in: 70, cache: 300, draft: 580, check: 840, strong: 1030, end: 1186 };
const TRUNK = 40;

function share(n: number, total: number): string {
  return total ? pct(n / total) : "n/a";
}

function geometry(f: Flow) {
  const w = (n: number) => lineWidth(n, f.total, TRUNK);
  const escTraffic = Math.max(0, f.drafted - f.accepted);
  const wDirect = w(f.direct);
  const wEsc = w(escTraffic);
  const yDirect = 326;
  const yEsc = yDirect - (wDirect / 2 + wEsc / 2 + 8);
  const yCache = 52;
  return {
    escTraffic,
    yDirect,
    yEsc,
    yCache,
    lines: [
      { key: "trunk", d: `M${X.in} ${MID}H${X.cache}`, w: w(f.total), cls: "trunk", n: f.total },
      { key: "cache", d: `M${X.cache} ${MID}L${X.cache + MID - yCache} ${yCache}H${X.end}`, w: w(f.cache), cls: "cache", n: f.cache },
      { key: "draft", d: `M${X.cache} ${MID}H${X.check}`, w: w(f.drafted), cls: "draft", n: f.drafted },
      { key: "accepted", d: `M${X.check} ${MID}H${X.end}`, w: w(f.accepted), cls: "draft", n: f.accepted },
      { key: "esc", d: `M${X.check} ${MID}L${X.check + yEsc - MID} ${yEsc}H${X.end}`, w: wEsc, cls: "escalation", n: escTraffic },
      { key: "direct", d: `M${X.cache} ${MID}L${X.cache + yDirect - MID} ${yDirect}H${X.end}`, w: wDirect, cls: "direct", n: f.direct },
    ],
  };
}

export function RouteMap({ flow, mode, emptyText, caption }: Props) {
  const stamp = mode ? String(mode).toUpperCase() : null;
  if (!flow) {
    return (
      <figure className="routemap routemap-empty">
        <EmptyNetwork />
        <figcaption className="routemap-empty-text">{emptyText ?? "No traffic to draw."}</figcaption>
      </figure>
    );
  }
  const g = geometry(flow);
  const label = `Route map, ${stamp ?? "unknown mode"}: ${flow.total} requests. ${flow.cache} cache, ${flow.accepted} drafts accepted, ${g.escTraffic} escalated, ${flow.direct} direct. ${flow.served} served, ${flow.unserved} unserved.`;
  return (
    <figure className="routemap">
      <svg
        key={label}
        className="routemap-full"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={label}
      >
        {g.lines.map((l, i) =>
          l.n > 0 ? (
            <path key={l.key} className={`line line-${l.cls} draw`} d={l.d} strokeWidth={l.w}
              pathLength={1} style={{ animationDelay: `${i === 0 ? 0 : i === 3 || i === 4 ? 260 : 120}ms` }} />
          ) : (
            <path key={l.key} className={`line line-${l.cls} line-zero`} d={l.d} />
          ),
        )}
        <Stations flow={flow} g={g} />
        <RouteLabels flow={flow} g={g} />
        <ScaleKey total={flow.total} />
      </svg>
      <MiniMap flow={flow} className="routemap-mini" />
      <figcaption className="routemap-caption">
        <ModeTag mode={mode} /> {caption}
      </figcaption>
    </figure>
  );
}

type Geo = ReturnType<typeof geometry>;

function Stations({ flow, g }: { flow: Flow; g: Geo }) {
  return (
    <g className="stations">
      <circle className="station" cx={X.in} cy={MID} r={30} />
      <circle className="station" cx={X.cache} cy={MID} r={30} />
      <circle className="station" cx={X.draft} cy={MID} r={20} />
      <circle className="station interchange" cx={X.check} cy={MID} r={32} />
      <circle className="station-core" cx={X.check} cy={MID} r={17} />
      <rect className="station" x={X.strong - 12} y={g.yEsc - 26} width={24} height={g.yDirect - g.yEsc + 52} rx={12} />
      <rect className="station" x={X.end} y={g.yCache - 30} width={24} height={g.yDirect - g.yCache + 60} rx={12} />
      <StationLabel x={X.in} name="REQUEST IN" value={count(flow.total)} />
      <StationLabel x={X.draft} name="SMALL DRAFT" value={count(flow.drafted)} />
      <StationLabel x={X.check} name="VALIDATORS + JUDGE" value={count(flow.drafted)} />
      <text className="st-name" x={X.cache - 40} y={MID + 72} textAnchor="end">CACHE</text>
      <text className="st-count" x={X.cache - 40} y={MID + 106} textAnchor="end">
        {count(flow.cache)}<tspan className="st-unit"> hit</tspan>
      </text>
      <text className="st-name" x={X.strong - 22} y={H - 14} textAnchor="end">
        STRONG MODEL · {count(flow.strongServed)} answered
      </text>
      <text className="st-name" x={X.end + 40} y={MID - 30}>SERVED</text>
      <text className="st-count" x={X.end + 40} y={MID + 4}>{count(flow.served)}</text>
      <text className="st-name" x={X.end + 40} y={g.yDirect - 26}>UNSERVED</text>
      <text className={`st-count ${flow.unserved ? "st-alarm" : ""}`} x={X.end + 40} y={g.yDirect + 8}>
        {count(flow.unserved)}
      </text>
    </g>
  );
}

function StationLabel({ x, name, value }: { x: number; name: string; value: string }) {
  return (
    <>
      <text className="st-name" x={x} y={MID - 76} textAnchor="middle">{name}</text>
      <text className="st-count" x={x} y={MID - 42} textAnchor="middle">{value}</text>
    </>
  );
}

function RouteLabels({ flow, g }: { flow: Flow; g: Geo }) {
  const t = flow.total;
  const w = (n: number) => lineWidth(n, t, TRUNK);
  const escLabelX = X.check + g.yEsc - MID - w(g.escTraffic) / 2 - 60;
  return (
    <g className="route-labels">
      <text className="rt rt-cache" x={X.cache + MID - g.yCache + 24} y={g.yCache - w(flow.cache) / 2 - 10}>
        CACHE · {count(flow.cache)} · {share(flow.cache, t)}
      </text>
      <text className="rt rt-draft" x={X.check + 120} y={MID + w(flow.accepted) / 2 + 26}>
        DRAFT ACCEPTED · {count(flow.accepted)} · {share(flow.accepted, t)}
      </text>
      {/* Escalation labels sit left of the diagonal: the strong capsule owns the run to the right. */}
      <text className="rt rt-escalation" x={escLabelX} y={g.yEsc + 5} textAnchor="end">
        ESCALATED · {count(g.escTraffic)} · {share(g.escTraffic, t)}
      </text>
      <text className="rt-note" x={escLabelX} y={g.yEsc - 20} textAnchor="end">
        rejected drafts are discarded, and still cost money
      </text>
      <text className="rt rt-direct" x={X.cache + g.yDirect - MID + 24} y={g.yDirect + w(flow.direct) / 2 + 26}>
        DIRECT · {count(flow.direct)} · {share(flow.direct, t)}
      </text>
    </g>
  );
}

// Line weight is the map's quantity, so the map says what a weight means.
function ScaleKey({ total }: { total: number }) {
  const unit = scaleUnit(total);
  const y = H - 22;
  return (
    <g className="scale-key">
      <path className="line line-trunk" d={`M${X.in - 30} ${y}H${X.in + 26}`} strokeWidth={lineWidth(unit, total, TRUNK)} />
      <text className="key-label" x={X.in + 38} y={y + 5}>= {count(unit)} requests</text>
    </g>
  );
}

function EmptyNetwork() {
  return (
    <svg className="routemap-full" viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
      {[
        `M${X.in} ${MID}H${X.end}`,
        `M${X.cache} ${MID}L${X.cache + 130} 52H${X.end}`,
        `M${X.cache} ${MID}L${X.cache + 144} 326H${X.end}`,
      ].map((d) => (
        <path key={d} className="line line-ghost" d={d} />
      ))}
      {[X.in, X.cache, X.draft, X.check].map((x) => (
        <circle key={x} className="station station-ghost" cx={x} cy={MID} r={x === X.draft ? 20 : 30} />
      ))}
    </svg>
  );
}
