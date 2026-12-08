import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RouteMap } from "./RouteMap";
import { flowFromSummary } from "../lib/flow";
import { summary } from "../test/fixtures";

describe("RouteMap", () => {
  it("labels every line with its count and share of requests", () => {
    render(<RouteMap flow={flowFromSummary(summary)} mode="replay" />);
    const map = screen.getByRole("img", { name: /route map/i });
    expect(map).toHaveAccessibleName(expect.stringMatching(/12 requests/));
    expect(screen.getByText(/ESCALATED · 2 · 16.7%/)).toBeInTheDocument();
    // The direct line carries every request that was neither cached nor drafted: 2 served
    // plus the 1 that ended unserved. The terminal, not the line, says what was served.
    expect(screen.getByText(/DIRECT · 3 · 25.0%/)).toBeInTheDocument();
    expect(screen.getByText(/DRAFT ACCEPTED · 5 · 41.7%/)).toBeInTheDocument();
  });

  it("draws an explicit empty state instead of a zero map", () => {
    render(<RouteMap flow={null} mode={null} emptyText="No traffic in this window." />);
    expect(screen.getByText("No traffic in this window.")).toBeInTheDocument();
    expect(screen.queryByText(/ESCALATED ·/)).not.toBeInTheDocument();
  });

  it("stamps the mode in the caption, where every screen width shows it", () => {
    const { container } = render(<RouteMap flow={flowFromSummary(summary)} mode="replay" />);
    expect(container.querySelector("figcaption .mode-tag")?.textContent).toBe("REPLAY");
  });

  it("keys line weight to a round number of requests", () => {
    render(<RouteMap flow={flowFromSummary(summary)} mode="replay" />);
    expect(screen.getByText("= 5 requests")).toBeInTheDocument();
  });

  it("stamps the execution mode on the map", () => {
    render(<RouteMap flow={flowFromSummary(summary)} mode="replay" />);
    expect(screen.getAllByText("REPLAY").length).toBeGreaterThan(0);
  });
});
