import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { cost, recent, summary, trace } from "../src/test/fixtures";

const SHOTS = "test-results/shots";

async function mockGateway(page: Page) {
  const seen: string[] = [];
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    seen.push(`${url.pathname}${url.search} auth=${route.request().headers().authorization ?? ""}`);
    const body =
      url.pathname === "/api/metrics/summary" ? summary
      : url.pathname === "/api/cost/report" ? cost
      : url.pathname === "/api/requests/recent" ? { requests: recent }
      : url.pathname.startsWith("/api/traces/") ? trace
      : null;
    if (body) return route.fulfill({ json: body });
    return route.fulfill({ status: 403, json: { error: { code: "forbidden", message: "admin only" } } });
  });
  return seen;
}

// The route lines draw themselves once; a capture before that ends shows half a network.
// Full-page captures also restart CSS animations in Chromium, so they pass
// animations: "disabled" to land on the end state.
async function settle(page: Page) {
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== "running"));
}

async function connect(page: Page, key = "sk-e2e-key") {
  await page.getByLabel("API key").fill(key);
  await page.getByRole("button", { name: "Connect" }).click();
}

test("results view publishes the measured gates without a key", async ({ page }) => {
  const seen = await mockGateway(page);
  await page.goto("./");
  await expect(page.getByRole("tab", { name: "Results" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("heading", { name: "Release gates" })).toBeVisible();
  await expect(page.getByText("FAIL").first()).toBeVisible();
  expect(seen).toHaveLength(0);
  // A verdict tag is one word on one line, never wrapped in a narrow cell.
  const heights = await page.locator(".verdict").evaluateAll((els) => els.map((e) => e.getBoundingClientRect().height));
  expect(Math.max(...heights)).toBeLessThan(24);
  await expect(page.getByRole("img", { name: /^Route map, LIVE: 320 requests/ })).toBeVisible();
  await settle(page);
  await page.screenshot({ path: `${SHOTS}/results-1440.png`, fullPage: true, animations: "disabled" });
});

test("live view draws the route map and follows one request", async ({ page }) => {
  const seen = await mockGateway(page);
  await page.goto("./");
  await connect(page);
  const map = page.getByRole("img", { name: /Route map/ });
  await expect(map).toBeVisible();
  await expect(page.getByText(/ESCALATED · 2/)).toBeVisible();
  await page.getByRole("button", { name: "req_esc0001" }).click();
  await expect(page.getByText(/draft was rejected, so it was discarded/).first()).toBeVisible();
  // The key travels only as a bearer header, never in a URL.
  expect(seen.every((s) => !s.split(" ")[0].includes("sk-e2e-key"))).toBe(true);
  expect(seen.some((s) => s.endsWith("auth=Bearer sk-e2e-key"))).toBe(true);
  await settle(page);
  await page.screenshot({ path: `${SHOTS}/live-1440.png`, fullPage: true, animations: "disabled" });
});

// A table that scrolls inside its wrapper hides columns, verdicts included, on a phone.
async function hiddenColumns(page: Page) {
  return page.locator(".table-wrap").evaluateAll((els) =>
    els.filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => e.querySelector("table")?.className),
  );
}

// A stacked cell whose content spills out of its box overprints the row below it.
async function spilledCells(page: Page) {
  return page.locator(".stack td, .stack th").evaluateAll((els) =>
    els.filter((e) => e.scrollHeight > e.clientHeight + 1).map((e) => e.textContent?.slice(0, 30)),
  );
}

test("a phone sees every verdict and column, the mode on the map, and a top bar that scrolls away", async ({ page }) => {
  await mockGateway(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("./");
  expect(await hiddenColumns(page)).toEqual([]);
  expect(await spilledCells(page)).toEqual([]);
  const rights = await page.locator(".verdict").evaluateAll((els) => els.map((e) => e.getBoundingClientRect().right));
  expect(Math.max(...rights)).toBeLessThanOrEqual(390);
  await expect(page.locator(".routemap figcaption .mode-tag")).toBeVisible();
  expect(await page.locator(".topbar").evaluate((e) => getComputedStyle(e).position)).toBe("static");
  await connect(page);
  await expect(page.getByRole("button", { name: "req_esc0001" })).toBeVisible();
  expect(await hiddenColumns(page)).toEqual([]);
  expect(await spilledCells(page)).toEqual([]);
  // A stacked table keeps its caption on one line, and a line badge stays one line inside its cell.
  const captions = await page.locator(".stack caption").evaluateAll((els) => els.map((e) => e.getBoundingClientRect().height));
  expect(Math.max(...captions)).toBeLessThan(45); // 16px padding plus one line; two lines run about 56
  const badges = await page.locator(".stack .line-badge").evaluateAll((els) =>
    els.map((e) => {
      const b = e.getBoundingClientRect();
      const c = e.closest("td")!.getBoundingClientRect();
      return { h: b.height, inside: b.right <= c.right + 1 };
    }),
  );
  expect(badges.filter((b) => b.h > 20 || !b.inside)).toEqual([]);
});

test("narrow screens fold the map into the strip and never scroll sideways", async ({ page }) => {
  await mockGateway(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("./");
  await page.screenshot({ path: `${SHOTS}/results-390.png`, fullPage: true, animations: "disabled" });
  await connect(page);
  await expect(page.locator(".routemap-mini")).toBeVisible();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  await settle(page);
  await page.screenshot({ path: `${SHOTS}/live-390.png`, fullPage: true, animations: "disabled" });
});

test("the full map draws every line and keeps its labels clear of the stations", async ({ page }) => {
  await mockGateway(page);
  await page.goto("./");
  await connect(page);
  await expect(page.getByRole("img", { name: /Route map/ })).toBeVisible();
  await expect(page.locator(".routemap-mini")).toBeHidden();
  await settle(page);
  const offsets = await page.locator(".routemap-full path.draw").evaluateAll((els) =>
    els.map((e) => parseFloat(getComputedStyle(e).strokeDashoffset)),
  );
  expect(offsets.length).toBeGreaterThan(0);
  expect(offsets.every((o) => o === 0)).toBe(true);
  const clashes = await page.evaluate(() => {
    const box = (e: Element) => e.getBoundingClientRect();
    const hit = (a: DOMRect, b: DOMRect) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
    const labels = [...document.querySelectorAll(".routemap-full .rt, .routemap-full .rt-note")];
    const stations = [...document.querySelectorAll(".routemap-full rect.station, .routemap-full circle.station")];
    const out: string[] = [];
    labels.forEach((l, i) => {
      stations.forEach((s) => hit(box(l), box(s)) && out.push(`${l.textContent} x station`));
      labels.slice(i + 1).forEach((m) => hit(box(l), box(m)) && out.push(`${l.textContent} x ${m.textContent}`));
    });
    return out;
  });
  expect(clashes).toEqual([]);
  await page.screenshot({ path: `${SHOTS}/live-map-1440.png` });
});

// WCAG relative luminance contrast between two computed rgb() colours.
function contrast(a: string, b: string): number {
  const lum = (c: string) => {
    const [r, g, bl] = (c.match(/\d+/g) ?? []).slice(0, 3).map((v) => {
      const s = Number(v) / 255;
      return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * bl;
  };
  const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

test("a hovered button stays readable, and reduced motion stills the loading shimmer", async ({ page }) => {
  await mockGateway(page);
  await page.goto("./");
  await connect(page);
  const refresh = page.getByRole("button", { name: "Refresh" });
  await refresh.hover();
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== "running"));
  const [fg, bg] = await refresh.evaluate((e) => [getComputedStyle(e).color, getComputedStyle(e).backgroundColor]);
  expect(contrast(fg, bg)).toBeGreaterThanOrEqual(4.5);
  await page.emulateMedia({ reducedMotion: "reduce" });
  const shimmer = await page.evaluate(() => {
    const row = document.createElement("div");
    row.className = "skeleton-row";
    document.body.append(row);
    const name = getComputedStyle(row).animationName;
    row.remove();
    return name;
  });
  expect(shimmer).toBe("none");
});
