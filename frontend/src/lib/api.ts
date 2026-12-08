// The gateway base URL is fixed at build time (VITE_API_BASE) and never read from the page
// URL: a dashboard that sends an operator key to a host named in a link is a key leak.
const API_BASE: string = import.meta.env.VITE_API_BASE ?? "";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

type Params = Record<string, string | number | null | undefined>;

export function apiUrl(path: string, params: Params = {}): string {
  const url = new URL(API_BASE + path, window.location.href);
  for (const [k, v] of Object.entries(params)) {
    if (v !== "" && v !== null && v !== undefined) url.searchParams.set(k, String(v));
  }
  return url.toString();
}

interface ErrorEnvelope {
  error?: { code?: string; message?: string };
}

export async function getJson<T>(
  path: string,
  { key = "", params = {}, signal }: { key?: string; params?: Params; signal?: AbortSignal } = {},
): Promise<T> {
  const headers: Record<string, string> = key ? { Authorization: `Bearer ${key}` } : {};
  let response: Response;
  try {
    response = await fetch(apiUrl(path, params), { headers, signal });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "network", "The gateway could not be reached.");
  }
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const env = (body ?? {}) as ErrorEnvelope;
    throw new ApiError(
      response.status,
      env.error?.code ?? "http_error",
      env.error?.message ?? `The gateway answered ${response.status}.`,
    );
  }
  return body as T;
}
