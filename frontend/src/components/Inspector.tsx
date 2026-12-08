import { count, ms, usd } from "../lib/format";
import { lineOfRole, ROLE_NAME } from "../lib/routes";
import type { TimelineRow, TraceDoc } from "../lib/types";
import type { Loadable } from "../lib/useLive";
import { explain } from "../lib/why";
import { ModeTag } from "./Badges";
import { PanelState } from "./PanelState";

// One request's trip: each attempt is a stop on its line, in order. A stop that did not
// end ok is drawn struck through: the draft was discarded, and its cost still counts.
export function Inspector({ trace }: { trace: Loadable<TraceDoc> }) {
  if (trace.state === "idle") {
    return <p className="empty">Choose a request to follow its route, attempt by attempt.</p>;
  }
  if (trace.state !== "ok") return <PanelState loadable={trace} rows={4} />;
  const doc = trace.data;
  const rows = doc.inspector.timeline;
  if (!rows.length) return <p className="empty">No attempts recorded for this request in your scope.</p>;
  const e = explain(rows);
  return (
    <div className="inspector">
      <div className="insp-head">
        <code className="insp-id">{doc.request_id}</code>
        <ModeTag mode={doc.execution_mode} />
      </div>
      <p className="insp-why">
        <strong>{e.headline}.</strong> {e.sentence}
      </p>
      <ol className="trip">
        {rows.map((r) => (
          <Stop key={r.attempt_id} r={r} />
        ))}
      </ol>
      <dl className="insp-totals">
        <div><dt>End to end</dt><dd>{ms(doc.inspector.end_to_end_ms)}</dd></div>
        <div><dt>Cost, all attempts</dt><dd>{usd(e.totalCost)}{e.costComplete ? "" : " known, some unknown"}</dd></div>
        <div><dt>Discarded draft</dt><dd>{e.discardedCost ? usd(e.discardedCost) : "none"}</dd></div>
      </dl>
      <p className="note">
        {doc.inspector.note}{" "}
        {doc.execution_mode === "replay"
          ? "Replay: real gateway timings, no model involved."
          : "Live durations include the CLI harness (ADR 0001); this is not gateway latency alone."}
      </p>
    </div>
  );
}

function Stop({ r }: { r: TimelineRow }) {
  const line = lineOfRole(r.role);
  const ok = r.status === "ok";
  return (
    <li className={`stop stop-${line} ${ok ? "" : "stop-struck"}`}>
      <span className="stop-dot" aria-hidden="true" />
      <div className="stop-main">
        <span className="stop-role">{ROLE_NAME[r.role]}</span>
        <span className="stop-model">{r.model_id}</span>
      </div>
      <span className={`stop-status ${ok ? "" : "status-bad"}`}>{r.status}</span>
      <span className="stop-meta num">
        {ms(r.duration_ms)} · {count(r.input_tokens)} in / {count(r.output_tokens)} out · {usd(r.cost_usd)}
      </span>
    </li>
  );
}
