import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiUrl, getJson } from "./api";

function respond(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("api client", () => {
  it("sends the key as a bearer header and never in the URL", async () => {
    const fetchMock = vi.fn(async () => respond(200, { ok: true }));
    vi.stubGlobal("fetch", fetchMock);
    await getJson("/api/metrics/summary", { key: "sk-test-secret", params: { window_s: 3600 } });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).not.toContain("sk-test-secret");
    expect(url).toContain("window_s=3600");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer sk-test-secret");
  });

  it("drops empty params instead of sending blanks", () => {
    const url = apiUrl("/api/metrics/summary", { window_s: "", scope: null, mode: "live" });
    expect(url).toContain("mode=live");
    expect(url).not.toContain("window_s");
    expect(url).not.toContain("scope");
  });

  it("maps the gateway's typed error envelope onto ApiError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => respond(403, { error: { code: "forbidden", message: "admin only" } })),
    );
    await expect(getJson("/api/cache/diagnosis", { key: "k" })).rejects.toMatchObject({
      status: 403,
      code: "forbidden",
      message: "admin only",
    });
  });

  it("reports an unreachable gateway as a network error, not a crash", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("Failed to fetch");
      }),
    );
    const err = await getJson("/api/requests/recent", { key: "k" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).code).toBe("network");
  });

  it("encodes a request id path segment", () => {
    expect(apiUrl(`/api/traces/${encodeURIComponent("a/b")}`)).toContain("/api/traces/a%2Fb");
  });
});
