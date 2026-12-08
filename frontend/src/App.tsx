import { useState } from "react";
import { LiveView } from "./components/LiveView";
import { ResultsView } from "./components/ResultsView";
import type { View } from "./components/TopBar";
import { TopBar } from "./components/TopBar";
import { showcase } from "./data/showcase";
import { modeOf } from "./lib/format";
import { useLive } from "./lib/useLive";

// The key lives in memory only: never in storage, never in the URL. A reload forgets it.
export function App() {
  const [key, setKey] = useState("");
  const [view, setView] = useState<View>("results");
  const [windowS, setWindowS] = useState("86400");
  const [scope, setScope] = useState<"own" | "all">("own");
  const { data, refresh } = useLive({ key, windowS, scope });
  const g5 = showcase.gates.find((g) => g.gate === "G5");
  const summary = data.summary.state === "ok" ? data.summary.data : null;
  const mode =
    view === "results" ? modeOf([...showcase.workloads, ...showcase.gates].map((r) => r.mode))
    : key && summary ? summary.execution_mode
    : undefined;

  return (
    <>
      <TopBar
        view={view}
        onView={setView}
        connected={Boolean(key)}
        onConnect={(k) => {
          setKey(k);
          setView("live");
        }}
        onDisconnect={() => setKey("")}
        windowS={windowS}
        onWindow={setWindowS}
        scope={scope}
        onScope={setScope}
        onRefresh={refresh}
        mode={mode}
      />
      <main id="main" role="tabpanel" aria-labelledby={`tab-${view}`}>
        {view === "results" ? (
          <ResultsView data={showcase} />
        ) : key ? (
          <LiveView apiKey={key} data={data} measuredG5={g5} />
        ) : (
          <ConnectPrompt onResults={() => setView("results")} />
        )}
      </main>
    </>
  );
}

function ConnectPrompt({ onResults }: { onResults: () => void }) {
  return (
    <div className="view connect">
      <h1>Live traffic needs an operator key.</h1>
      <p>
        Paste a gateway API key above. The dashboard shows only that key's tenant, keeps the key in
        memory for this tab, and sends it as a bearer header to this gateway alone.
      </p>
      <button type="button" className="btn btn-line" onClick={onResults}>See the measured results instead</button>
    </div>
  );
}
