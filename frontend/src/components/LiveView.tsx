import { useEffect, useState } from "react";
import type { Flow } from "../lib/flow";
import { flowFromSummary } from "../lib/flow";
import { count, pct, usd } from "../lib/format";
import type { CostDoc, GateRow, Summary } from "../lib/types";
import type { LiveData } from "../lib/useLive";
import { useTrace } from "../lib/useLive";
import { explain } from "../lib/why";
import type { Answer } from "./Answers";
import { Answers } from "./Answers";
import { CachePanel } from "./CachePanel";
import { CostPanel } from "./CostPanel";
import { Inspector } from "./Inspector";
import { PanelState } from "./PanelState";
import { RequestsTable } from "./RequestsTable";
import { RouteMap } from "./RouteMap";

interface Props {
  apiKey: string;
  data: LiveData;
  measuredG5: GateRow | undefined;
}

export function LiveView({ apiKey, data, measuredG5 }: Props) {
  const [selected, setSelected] = useState<string | null>(null);
  const trace = useTrace(apiKey, selected);
  const recent = data.recent;

  useEffect(() => {
    if (recent.state !== "ok") return;
    const ids = recent.data.map((r) => r.request_id);
    if (!selected || !ids.includes(selected)) setSelected(ids[0] ?? null);
  }, [recent, selected]);

  const summary = data.summary.state === "ok" ? data.summary.data : null;
  const flow = summary ? flowFromSummary(summary) : null;
  const why = trace.state === "ok" ? explain(trace.data.inspector.timeline) : null;
  const cost = data.cost.state === "ok" ? data.cost.data : null;

  return (
    <div className="view">
      {data.summary.state === "ok" || data.summary.state === "idle" ? (
        <RouteMap
          flow={flow}
          mode={summary?.execution_mode ?? null}
          emptyText="No traffic in this window and scope. Widen the window, or send a request with this key."
          caption={summary ? `Line weight is traffic, counted from the ledger. ${summary.notes.join(" ")}` : undefined}
        />
      ) : (
        <div className="routemap"><PanelState loadable={data.summary} rows={5} /></div>
      )}
      <Answers items={answers(summary, flow, cost, why, measuredG5)} />
      <div className="work">
        <section className="panel" aria-labelledby="req-h">
          <h2 id="req-h" className="panel-h">Recent requests</h2>
          <RequestsTable recent={recent} selected={selected} onSelect={setSelected} />
        </section>
        <section className="panel panel-inspector" aria-labelledby="insp-h">
          <h2 id="insp-h" className="panel-h">Route of one request</h2>
          <Inspector trace={trace} />
        </section>
      </div>
      <div className="work work-even">
        <section className="panel" aria-labelledby="cost-h">
          <h2 id="cost-h" className="panel-h">Cost, two columns</h2>
          <CostPanel cost={data.cost} summary={data.summary} />
        </section>
        <section className="panel" aria-labelledby="cache-h">
          <h2 id="cache-h" className="panel-h">Prompt cache</h2>
          <CachePanel cache={data.cache} />
        </section>
      </div>
    </div>
  );
}

function answers(
  s: Summary | null,
  f: Flow | null,
  cost: CostDoc | null,
  why: ReturnType<typeof explain> | null,
  g5: GateRow | undefined,
): Answer[] {
  const mode = s?.execution_mode ?? null;
  const rep = cost && s?.execution_mode ? cost.reports[s.execution_mode] : undefined;
  const modeled = rep?.columns.modeled;
  const metered = rep?.columns.as_metered;
  const failed = s ? Object.entries(s.failures.by_last_status).map(([k, v]) => `${v} ${k}`).join(", ") : "";
  return [
    {
      question: "Is it saving money?",
      mode,
      // Live traffic has no strong-only counterfactual, so the saving is missing, not a spend.
      answer: modeled ? "Unknown" : "n/a",
      detail: modeled && metered ? (
        <>
          No strong-only baseline over this traffic, so no saving is computed. Modeled spend{" "}
          {usd(modeled.attempt_spend_known_usd)} on {count(modeled.rows_known)} of {count(modeled.rows_total)}{" "}
          attempts; provider spend {usd(metered.attempt_spend_known_usd)}.
          {g5 && ` ${lastMeasured(g5)}`}
        </>
      ) : "No cost report for this scope yet.",
    },
    {
      question: "Where did requests go?",
      mode,
      answer: f ? `${pct(f.accepted / f.total)} small model` : "n/a",
      detail: f
        ? `${count(f.accepted)} drafts accepted, ${count(f.cache)} cache, ${count(Math.max(0, f.drafted - f.accepted))} escalated, ${count(f.direct)} direct, of ${count(f.total)} requests.`
        : "No requests in this window.",
    },
    {
      question: "What is failing?",
      mode,
      tone: s && s.failures.unserved_requests ? "alarm" : undefined,
      answer: s ? `${count(s.failures.unserved_requests)} of ${count(s.n_requests)}` : "n/a",
      detail: s
        ? s.failures.unserved_requests
          ? `requests unserved: ${failed}. Each returned a typed error, never a guess.`
          : "requests unserved in this window."
        : "No requests in this window.",
    },
    {
      question: "Why did this one go there?",
      mode,
      answer: why ? why.headline : "n/a",
      detail: why ? why.sentence : "Choose a request below to see its route.",
    },
  ];
}

// The gate row's `measured` field is a machine string; the answer strip speaks in words.
function lastMeasured(g5: GateRow): string {
  const range = g5.ci_low != null && g5.ci_high != null ? `95% CI ${pct(g5.ci_low)} to ${pct(g5.ci_high)}` : "n/a";
  return `Last measured modeled saving: ${range}, ${g5.mode}, n=${g5.n}, ${g5.verdict} (target: ${g5.target}).`;
}
