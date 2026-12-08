import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ResultsView } from "./ResultsView";
import { showcase } from "../test/fixtures";

describe("ResultsView", () => {
  it("publishes FAIL verdicts as results", () => {
    render(<ResultsView data={showcase} />);
    expect(screen.getAllByText("FAIL").length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText("PASS").length).toBeGreaterThanOrEqual(1);
  });

  it("draws the full route map from every measured run, and says unserved requests ride no line", () => {
    render(<ResultsView data={showcase} />);
    expect(screen.getByRole("img", { name: /^Route map, LIVE: 40 requests\./ })).toBeInTheDocument();
    expect(screen.getByText(/6 unserved requests are drawn on no line/)).toBeInTheDocument();
  });

  it("counts only gates with data, and names their mixed provenance", () => {
    const { container } = render(<ResultsView data={showcase} />);
    expect(screen.getByText("1 of 2 gates")).toBeInTheDocument();
    expect(screen.getByText(/1 with no data \(G9\)/)).toBeInTheDocument();
    const chip = screen.getByText("LIVE + REPLAY");
    expect(chip).toHaveClass("mode-mixed");
    expect(container.querySelector(".mode-replay.mode-live")).toBeNull();
  });

  it("shows a missing arm as missing, never as a number", () => {
    render(<ResultsView data={showcase} />);
    expect(screen.getByText(/No small-only ledger exists/)).toBeInTheDocument();
    expect(screen.getAllByText("n/a").length).toBeGreaterThan(0);
  });

  it("states the cost reduction with its interval and denominator", () => {
    render(<ResultsView data={showcase} />);
    expect(screen.getAllByText(/16.4%/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/95% CI 7.0 to 30.3/).length).toBeGreaterThan(0);
  });

  it("names the evidence it was generated from", () => {
    render(<ResultsView data={showcase} />);
    expect(screen.getByText(/9382466/)).toBeInTheDocument();
  });
});
