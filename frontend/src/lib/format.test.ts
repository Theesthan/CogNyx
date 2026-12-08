import { describe, expect, it } from "vitest";
import { NA, ciText, clock, count, modeOf, ms, pct, usd } from "./format";

describe("format: a missing value is a word, never zero", () => {
  it("renders null and undefined as n/a or unknown", () => {
    expect(pct(null)).toBe(NA);
    expect(pct(undefined)).toBe(NA);
    expect(ms(null)).toBe(NA);
    expect(usd(null)).toBe("unknown");
    expect(ciText(null, 0.2)).toBe("");
    expect(clock(null)).toBe(NA);
  });

  it("keeps a real zero as zero", () => {
    expect(pct(0)).toBe("0.0%");
    expect(usd(0)).toBe("$0");
    expect(count(0)).toBe("0");
  });
});

describe("format: values", () => {
  it("formats a fraction as a percent", () => {
    expect(pct(0.112)).toBe("11.2%");
    expect(pct(0.8846, 0)).toBe("88%");
  });

  it("formats sub-cent spend with significant digits, not as $0.0000", () => {
    expect(usd(0.000048)).toBe("$0.0000480");
    expect(usd(0.00312)).toBe("$0.00312");
    expect(usd(0.4123)).toBe("$0.4123");
  });

  it("switches milliseconds to seconds past one second", () => {
    expect(ms(0.58)).toBe("0.6 ms");
    expect(ms(46.49)).toBe("46 ms");
    expect(ms(1840)).toBe("1.84 s");
  });

  it("states a confidence interval in percent", () => {
    expect(ciText(0.049, 0.209)).toBe("95% CI 4.9 to 20.9");
  });

  it("shows a ledger timestamp as UTC clock time", () => {
    expect(clock(Date.UTC(2026, 11, 8, 14, 2, 11) / 1000)).toBe("14:02:11");
  });

  it("groups large counts", () => {
    expect(count(6000)).toBe("6,000");
  });
});

describe("modeOf", () => {
  it("names a mix the same way whatever order the rows come in", () => {
    expect(modeOf(["replay", "live", "replay"])).toBe(modeOf(["live", "replay"]));
    expect(modeOf(["live", "-", null])).toBe("live");
    expect(modeOf(["-", undefined])).toBeNull();
  });
});
