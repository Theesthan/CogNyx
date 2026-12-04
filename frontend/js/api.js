import { API_BASE } from "../config.js";

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export async function getJson(path, { key = "", params = {} } = {}) {
  const url = new URL(API_BASE + path, window.location.href);
  for (const [k, v] of Object.entries(params)) {
    if (v !== "" && v !== null && v !== undefined) url.searchParams.set(k, v);
  }
  const headers = key ? { Authorization: `Bearer ${key}` } : {};
  let response;
  try {
    response = await fetch(url, { headers });
  } catch {
    throw new ApiError(0, "network", "The gateway could not be reached.");
  }
  let body = null;
  try {
    body = await response.json();
  } catch {
    // fall through with a null body
  }
  if (!response.ok) {
    const err = body?.error;
    throw new ApiError(response.status, err?.code ?? "http_error",
      err?.message ?? `The gateway answered ${response.status}.`);
  }
  return body;
}
