import { clock, ms } from "../lib/format";
import { lineOf } from "../lib/routes";
import type { RecentItem } from "../lib/types";
import type { Loadable } from "../lib/useLive";
import { LineBadge, ModeTag } from "./Badges";
import { PanelState } from "./PanelState";

interface Props {
  recent: Loadable<RecentItem[]>;
  selected: string | null;
  onSelect: (id: string) => void;
}

// Recent requests as a departures board: one row per request, its line, and how long the
// trip took. Each row is a button, so the keyboard reaches every trace.
export function RequestsTable({ recent, selected, onSelect }: Props) {
  if (recent.state !== "ok") return <PanelState loadable={recent} rows={6} />;
  if (!recent.data.length) {
    return (
      <p className="empty">
        No requests in your scope yet. Send one to <code>/v1/chat/completions</code> with this key
        and it appears here with its route.
      </p>
    );
  }
  return (
    <div className="table-wrap">
      <table className="data stack requests">
        <thead>
          <tr>
            <th scope="col">Request</th>
            <th scope="col">Finished (UTC)</th>
            <th scope="col">Line</th>
            <th scope="col">Last status</th>
            <th scope="col" className="r">Attempts</th>
            <th scope="col" className="r">Duration</th>
            <th scope="col">Mode</th>
          </tr>
        </thead>
        <tbody>
          {recent.data.map((r) => {
            const on = r.request_id === selected;
            return (
              <tr key={r.request_id} className={on ? "is-selected" : undefined}>
                <th scope="row">
                  <button type="button" className="row-btn" aria-pressed={on} onClick={() => onSelect(r.request_id)}>
                    {r.request_id}
                  </button>
                </th>
                <td className="num" data-label="Finished (UTC)">{clock(r.finished)}</td>
                <td data-label="Line"><LineBadge line={lineOf(r.route)} /></td>
                <td className={r.last_status === "ok" ? "" : "status-bad"} data-label="Last status">{r.last_status}</td>
                <td className="r num" data-label="Attempts">{r.n_attempts ?? "n/a"}</td>
                <td className="r num" data-label="Duration">{ms(r.duration_ms)}</td>
                <td data-label="Mode"><ModeTag mode={r.mode} /></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
