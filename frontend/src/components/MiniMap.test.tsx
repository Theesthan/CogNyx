import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MiniMap } from "./MiniMap";
import { flowFromRoutes } from "../lib/flow";

describe("MiniMap", () => {
  it("shows unserved requests on their own lane, not on a route they may not have taken", () => {
    // The showcase rows know who served each request, not which line an unserved one rode.
    render(<MiniMap flow={flowFromRoutes({ cache: 0, accepted: 10, escalated: 0, direct: 24, unserved: 6 })} />);
    const lanes = screen.getAllByText((_, el) => el?.tagName.toLowerCase() === "text").map((t) => t.textContent);
    expect(lanes).toContain("0 escalated");
    expect(lanes).toContain("6 unserved");
    expect(lanes).toContain("24 direct");
  });

  it("partitions every request into exactly one lane", () => {
    render(<MiniMap flow={flowFromRoutes({ cache: 1, accepted: 24, escalated: 15, direct: 0, unserved: 1 })} />);
    expect(screen.getByRole("img")).toHaveAccessibleName(
      "41 requests: 1 cache, 24 accepted, 15 escalated, 0 direct, 1 unserved.",
    );
  });
});
