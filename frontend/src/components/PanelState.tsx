import type { Loadable } from "../lib/useLive";

// Loading draws a skeleton of the panel's shape; an error says what the gateway said.
export function PanelState<T>({ loadable, rows = 3 }: { loadable: Loadable<T>; rows?: number }) {
  if (loadable.state === "error") {
    return (
      <p className="panel-error" role="alert">
        {loadable.message}
        {loadable.status === 401 && " Check the key and connect again."}
      </p>
    );
  }
  if (loadable.state === "idle") return null;
  return (
    <div className="skeleton" aria-busy="true" aria-label="Loading">
      {Array.from({ length: rows }, (_, i) => (
        <span key={i} className="skeleton-row" />
      ))}
    </div>
  );
}
