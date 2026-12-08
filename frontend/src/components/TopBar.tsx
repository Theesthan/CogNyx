import { useState } from "react";
import type { FormEvent } from "react";
import { ModeTag } from "./Badges";

export type View = "live" | "results";

interface Props {
  view: View;
  onView: (v: View) => void;
  connected: boolean;
  onConnect: (key: string) => void;
  onDisconnect: () => void;
  windowS: string;
  onWindow: (w: string) => void;
  scope: "own" | "all";
  onScope: (s: "own" | "all") => void;
  onRefresh: () => void;
  // The current view's execution mode; undefined while there is nothing to stamp.
  mode?: string | null;
}

const WINDOWS = [
  ["3600", "Last hour"],
  ["86400", "Last 24 h"],
  ["604800", "Last 7 days"],
  ["", "All time"],
] as const;

export function TopBar(p: Props) {
  const [draft, setDraft] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const key = draft.trim();
    if (!key) return;
    p.onConnect(key);
    setDraft("");
  };
  return (
    <header className="topbar">
      <div className="brand">
        <span className="brand-lines" aria-hidden="true"><i /><i /><i /><i /></span>
        CogNyx
      </div>
      <div className="tabs" role="tablist" aria-label="Views">
        <Tab id="live" label="Live" {...p} />
        <Tab id="results" label="Results" {...p} />
      </div>
      <div className="controls">
        {p.mode !== undefined && <ModeTag mode={p.mode} />}
        {p.view === "live" && p.connected && (
          <>
            <label className="ctl">
              <span className="sr">Time window</span>
              <select value={p.windowS} onChange={(e) => p.onWindow(e.target.value)}>
                {WINDOWS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
              </select>
            </label>
            <label className="ctl">
              <span className="sr">Scope</span>
              <select value={p.scope} onChange={(e) => p.onScope(e.target.value as "own" | "all")}>
                <option value="own">My tenant</option>
                <option value="all">All tenants (admin)</option>
              </select>
            </label>
            <button type="button" className="btn btn-ghost" onClick={p.onRefresh}>Refresh</button>
          </>
        )}
        {p.connected ? (
          <button type="button" className="btn" onClick={p.onDisconnect}>Disconnect</button>
        ) : (
          <form className="keyform" onSubmit={submit}>
            <label className="ctl">
              <span className="sr">API key</span>
              <input
                type="password"
                autoComplete="off"
                spellCheck={false}
                placeholder="Operator API key"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
              />
            </label>
            <button type="submit" className="btn" disabled={!draft.trim()}>Connect</button>
          </form>
        )}
      </div>
    </header>
  );
}

function Tab({ id, label, view, onView }: { id: View; label: string } & Pick<Props, "view" | "onView">) {
  return (
    <button
      type="button"
      role="tab"
      id={`tab-${id}`}
      aria-selected={view === id}
      aria-controls="main"
      className="tab"
      onClick={() => onView(id)}
    >
      {label}
    </button>
  );
}
