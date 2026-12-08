import { useCallback, useEffect, useState } from "react";
import { ApiError, getJson } from "./api";
import type { CacheDoc, CostDoc, RecentItem, Summary, TraceDoc } from "./types";

export type Loadable<T> =
  | { state: "idle" }
  | { state: "loading" }
  | { state: "ok"; data: T }
  | { state: "error"; message: string; status: number };

export interface LiveQuery {
  key: string;
  windowS: string;
  scope: "own" | "all";
}

export interface LiveData {
  summary: Loadable<Summary>;
  cost: Loadable<CostDoc>;
  recent: Loadable<RecentItem[]>;
  cache: Loadable<CacheDoc>;
  updatedAt: number | null;
}

const IDLE: LiveData = {
  summary: { state: "idle" },
  cost: { state: "idle" },
  recent: { state: "idle" },
  cache: { state: "idle" },
  updatedAt: null,
};

function settle<T>(r: PromiseSettledResult<T>): Loadable<T> {
  if (r.status === "fulfilled") return { state: "ok", data: r.value };
  const e = r.reason;
  return e instanceof ApiError
    ? { state: "error", message: e.message, status: e.status }
    : { state: "error", message: "The dashboard could not read this answer.", status: 0 };
}

// The four reads run in parallel and settle independently: an admin-only 403 on the cache
// diagnosis is an answer for that key, never a reason to blank the other panels.
export function useLive(q: LiveQuery): { data: LiveData; refresh: () => void } {
  const [data, setData] = useState<LiveData>(IDLE);
  const [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    if (!q.key) {
      setData(IDLE);
      return;
    }
    const ctl = new AbortController();
    const opts = { key: q.key, signal: ctl.signal };
    const params = { window_s: q.windowS, scope: q.scope === "all" ? "all" : null };
    setData((d) => ({ ...d, summary: { state: "loading" }, cost: { state: "loading" }, recent: { state: "loading" } }));
    Promise.allSettled([
      getJson<Summary>("/api/metrics/summary", { ...opts, params }),
      getJson<CostDoc>("/api/cost/report", { ...opts, params: { scope: params.scope } }),
      getJson<{ requests: RecentItem[] }>("/api/requests/recent", { ...opts, params: { limit: 25 } }),
      getJson<CacheDoc>("/api/cache/diagnosis", opts),
    ]).then(([s, c, r, k]) => {
      if (ctl.signal.aborted) return;
      const recent = settle(r);
      setData({
        summary: settle(s),
        cost: settle(c),
        recent: recent.state === "ok" ? { state: "ok", data: recent.data.requests } : recent,
        cache: settle(k),
        updatedAt: Date.now() / 1000,
      });
    });
    return () => ctl.abort();
  }, [q.key, q.windowS, q.scope, tick]);

  return { data, refresh };
}

export function useTrace(key: string, requestId: string | null): Loadable<TraceDoc> {
  const [trace, setTrace] = useState<Loadable<TraceDoc>>({ state: "idle" });
  useEffect(() => {
    if (!key || !requestId) {
      setTrace({ state: "idle" });
      return;
    }
    const ctl = new AbortController();
    setTrace({ state: "loading" });
    getJson<TraceDoc>(`/api/traces/${encodeURIComponent(requestId)}`, { key, signal: ctl.signal })
      .then((doc) => setTrace({ state: "ok", data: doc }))
      .catch((e: unknown) => {
        if (!ctl.signal.aborted) setTrace(settle<TraceDoc>({ status: "rejected", reason: e }));
      });
    return () => ctl.abort();
  }, [key, requestId]);
  return trace;
}
