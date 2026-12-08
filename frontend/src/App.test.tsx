import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { cost, recent, summary, trace } from "./test/fixtures";

vi.mock("./data/showcase", async () => ({ showcase: (await import("./test/fixtures")).showcase }));

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

function gateway(overrides: Record<string, () => Response> = {}) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input)).pathname;
    for (const [prefix, make] of Object.entries(overrides)) if (path.startsWith(prefix)) return make();
    if (path === "/api/metrics/summary") return json(200, summary);
    if (path === "/api/cost/report") return json(200, cost);
    if (path === "/api/requests/recent") return json(200, { requests: recent });
    if (path.startsWith("/api/traces/")) return json(200, trace);
    if (path === "/api/cache/diagnosis") return json(403, { error: { code: "forbidden", message: "admin only" } });
    return json(404, {});
  });
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

async function connect(key = "sk-test-key") {
  const user = userEvent.setup();
  await user.type(screen.getByLabelText(/api key/i), key);
  await user.click(screen.getByRole("button", { name: /connect/i }));
  return user;
}

describe("App", () => {
  it("opens on the measured results when no key is set, with no network call", () => {
    const fetchMock = gateway();
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    expect(screen.getByRole("tab", { name: /results/i })).toHaveAttribute("aria-selected", "true");
    expect(screen.getAllByText("FAIL").length).toBeGreaterThan(0);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("connects, switches to live, and fills all four answers from the gateway", async () => {
    vi.stubGlobal("fetch", gateway());
    render(<App />);
    await connect();
    expect(screen.getByRole("tab", { name: /live/i })).toHaveAttribute("aria-selected", "true");
    const answers = await screen.findByRole("region", { name: /four answers/i });
    await waitFor(() => expect(within(answers).getByText(/1 of 12/)).toBeInTheDocument());
    await waitFor(() => expect(within(answers).getByText("Escalated")).toBeInTheDocument());
  });

  it("cites the last measured saving in words, not the raw gate string", async () => {
    vi.stubGlobal("fetch", gateway());
    render(<App />);
    await connect();
    const answers = await screen.findByRole("region", { name: /four answers/i });
    await waitFor(() =>
      expect(within(answers).getByText(/Last measured modeled saving: 95% CI 4\.9% to 20\.9%, live, n=40/)).toBeInTheDocument(),
    );
    expect(answers.textContent).not.toContain("[0.049");
  });

  it("stamps the view's execution mode in the top bar", async () => {
    vi.stubGlobal("fetch", gateway());
    render(<App />);
    // Results mixes live workloads with replay gate runs: the page stamp names both.
    expect(within(screen.getByRole("banner")).getByText("LIVE + REPLAY")).toBeInTheDocument();
    await connect();
    await waitFor(() => expect(within(screen.getByRole("banner")).getByText("REPLAY")).toBeInTheDocument());
  });

  it("does not answer the money question with a spend figure when no baseline exists", async () => {
    vi.stubGlobal("fetch", gateway());
    render(<App />);
    await connect();
    const answers = await screen.findByRole("region", { name: /four answers/i });
    await waitFor(() => expect(within(answers).getByText("Unknown")).toBeInTheDocument());
    expect(within(answers).getByText(/No strong-only baseline over this traffic/)).toBeInTheDocument();
  });

  it("never persists the key", async () => {
    vi.stubGlobal("fetch", gateway());
    render(<App />);
    await connect("sk-never-stored");
    expect(JSON.stringify({ ...localStorage })).not.toContain("sk-never-stored");
    expect(JSON.stringify({ ...sessionStorage })).not.toContain("sk-never-stored");
  });

  it("shows the gateway's own message when the key is rejected", async () => {
    const reject = () => json(401, { error: { code: "invalid_api_key", message: "unknown API key" } });
    vi.stubGlobal("fetch", gateway({ "/api/": reject }));
    render(<App />);
    await connect("bad");
    expect(await screen.findAllByText(/unknown API key/)).not.toHaveLength(0);
  });

  it("opens a request's trace when its row is chosen", async () => {
    vi.stubGlobal("fetch", gateway());
    render(<App />);
    const user = await connect();
    const row = await screen.findByRole("button", { name: /req_dir0002/ });
    await user.click(row);
    await waitFor(() => expect(row).toHaveAttribute("aria-pressed", "true"));
  });
});
