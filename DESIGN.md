---
name: CogNyx
description: An enamel transit map of where every request went, what it cost, and whether it passed.
colors:
  paper: "#f3f1ec"
  paper-2: "#e9e5dc"
  ink: "#1b1b1b"
  ink-2: "#3d3c39"
  muted: "#5c5a54"
  rule: "#cfccc3"
  cache: "#2e9b57"
  draft: "#f0b400"
  esc: "#e2422a"
  direct: "#1f6fb2"
  cache-ink: "#1d7341"
  draft-ink: "#7d5c00"
  esc-ink: "#b0301b"
  direct-ink: "#1a5c94"
  pass-tint: "#dcefe2"
  fail-tint: "#f8ddd7"
  bar-muted: "#c9c5bb"
  bar-rule: "#77746c"
  row-selected: "#e2ddd1"
typography:
  display: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "44px", fontWeight: 900, lineHeight: 1.05, letterSpacing: "-0.02em" }
  headline: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "32px", fontWeight: 900 }
  title: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "20px", fontWeight: 900, letterSpacing: "-0.01em" }
  body: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "15px", fontWeight: 500, lineHeight: 1.45, fontFeature: '"tnum" 1' }
  small: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "14px", fontWeight: 500 }
  note: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "13px", fontWeight: 500 }
  station: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "14px", fontWeight: 900, letterSpacing: "0.08em" }
  label: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "13px", fontWeight: 900, letterSpacing: "0.07em" }
  label-sm: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "12px", fontWeight: 900, letterSpacing: "0.07em" }
  stamp: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "11px", fontWeight: 900, letterSpacing: "0.08em" }
  button: { fontFamily: '"Hanken Grotesk", system-ui, sans-serif', fontSize: "14px", fontWeight: 800 }
  mono: { fontFamily: 'ui-monospace, "Cascadia Mono", Consolas, monospace', fontSize: "0.92em", fontWeight: 600, lineHeight: 1 }
rounded:
  none: "0px"
  chip: "2px"
  capsule: "12px"
  ring: "50%"
spacing:
  gutter: "clamp(16px, 3vw, 40px)"
  section: "32px"
  column: "24px"
  block: "16px"
  panel: "12px"
  cell: "10px"
components:
  top-bar: { backgroundColor: "{colors.ink}", textColor: "{colors.paper}", height: "60px", padding: "0 clamp(16px, 3vw, 40px)" }
  tab: { textColor: "{colors.bar-muted}", padding: "0 16px" }
  tab-active: { textColor: "{colors.paper}" }
  button-primary: { backgroundColor: "{colors.paper}", textColor: "{colors.ink}", typography: "{typography.button}", rounded: "{rounded.chip}", padding: "0 16px", height: "36px" }
  button-primary-hover: { backgroundColor: "{colors.draft}", textColor: "{colors.ink}" }
  button-ghost: { backgroundColor: "transparent", textColor: "{colors.paper}", typography: "{typography.button}", rounded: "{rounded.chip}", padding: "0 16px", height: "36px" }
  button-line: { backgroundColor: "{colors.ink}", textColor: "{colors.paper}", typography: "{typography.button}", rounded: "{rounded.chip}", padding: "0 16px", height: "36px" }
  input-key: { backgroundColor: "{colors.ink}", textColor: "{colors.paper}", typography: "{typography.small}", rounded: "{rounded.chip}", padding: "0 10px", height: "36px", width: "210px" }
  mode-stamp-live: { backgroundColor: "transparent", textColor: "{colors.ink}", typography: "{typography.stamp}", rounded: "{rounded.chip}", padding: "1px 5px" }
  mode-stamp-replay: { backgroundColor: "{colors.draft}", textColor: "{colors.ink}", typography: "{typography.stamp}", rounded: "{rounded.chip}", padding: "1px 5px" }
  mode-stamp-none: { backgroundColor: "transparent", textColor: "{colors.muted}", typography: "{typography.stamp}", rounded: "{rounded.chip}", padding: "1px 5px" }
  verdict-pass: { backgroundColor: "{colors.pass-tint}", textColor: "{colors.cache-ink}", typography: "{typography.stamp}", rounded: "{rounded.chip}", padding: "2px 6px" }
  verdict-fail: { backgroundColor: "{colors.fail-tint}", textColor: "{colors.esc-ink}", typography: "{typography.stamp}", rounded: "{rounded.chip}", padding: "2px 6px" }
  verdict-nodata: { backgroundColor: "transparent", textColor: "{colors.ink-2}", typography: "{typography.stamp}", rounded: "{rounded.chip}", padding: "2px 6px" }
  data-row: { textColor: "{colors.ink}", typography: "{typography.small}", height: "38px", padding: "0 10px" }
  data-row-hover: { backgroundColor: "{colors.paper-2}" }
  data-row-selected: { backgroundColor: "{colors.row-selected}" }
  empty-state: { backgroundColor: "{colors.paper-2}", textColor: "{colors.ink-2}", rounded: "{rounded.none}", padding: "18px" }
  panel-error: { backgroundColor: "{colors.fail-tint}", textColor: "{colors.esc-ink}", rounded: "{rounded.none}", padding: "14px 16px" }
  trip-stop: { backgroundColor: "{colors.paper}", rounded: "{rounded.ring}", size: "26px" }
---

# Design System: CogNyx

## Overview

**Creative North Star: "The Enamel Network Map"**

The dashboard is a transit authority's network diagram printed on warm enamel. Every request rides exactly one line out of REQUEST IN (cache, draft, escalation or direct), and verification happens at the interchange where the draft line meets VALIDATORS + JUDGE. The map opens every view at full width, before a word of prose, and line weight is traffic: an operator sees where requests went and which line is failing before reading anything.

Density is operator-grade and the voice is a station sign: heavy grotesk counts, uppercase station names, tabular numerals in every cell, an ink top bar as the sign's header. Panels are separated by ink rules, never boxed. The world refuses the category default of a dark card grid with KPI tiles and stacked area charts.

Honesty is a visual material. Every panel carries an execution-mode stamp, a missing value prints as a word, a route with no traffic stays on the map as a dashed hairline, an empty window draws a ghost network instead of a zero, and FAIL is set exactly like PASS.

**Key Characteristics:**
- Warm enamel ground, ink structure, four saturated route hues as the only chroma.
- One signature, the route map, in a full form and a strip form.
- Flat: no shadows, no cards; depth comes from 4px, 2px and 1px rules.
- 45 degree line geometry, ring stations, capsule terminals.
- Hanken Grotesk from 500 to 900, tabular numerals everywhere.
- One authored motion: the lines draw themselves along their route.

## Colors

A low-chroma enamel and a near-black ink carry all structure; four saturated route hues are the only colour, each with a darker twin for type.

### Primary
- **Station Ink** (#1b1b1b): the top bar ground, the trunk line, station rings, 4px section rules and all primary type (15.3:1 on paper).

### Secondary
- **Cache Green** (#2e9b57, text twin #1d7341): the cache line.
- **Draft Amber** (#f0b400, text twin #7d5c00): the small-model draft line and its accepted run.
- **Escalation Red** (#e2422a, text twin #b0301b): the escalation line from the interchange to the strong model.
- **Direct Blue** (#1f6fb2, text twin #1a5c94): the direct line to the strong model.

### Tertiary
- **Pass Wash** (#dcefe2) and **Fail Wash** (#f8ddd7): fills for PASS and FAIL verdict chips; Fail Wash also fills the error block.

### Neutral
- **Enamel Paper** (#f3f1ec): the page ground, also the fill of every station ring. Pinned by the direction contract; the detector's cream-palette flag is overridden on purpose.
- **Shaded Enamel** (#e9e5dc): empty states, row hover, loading skeletons, scrollbar track.
- **Worn Ink** (#3d3c39): secondary text, details, definition terms, route notes.
- **Faded Ink** (#5c5a54): captions, notes, confidence intervals, zero-lane labels (6.1:1 on paper).
- **Rule Grey** (#cfccc3): 1px row rules and the ghost network of the empty map.
- **Bar Dim** (#c9c5bb) and **Bar Rule** (#77746c): unselected tab text and control borders on the ink bar.
- **Selected Row** (#e2ddd1): the request whose trace is open.

### Named Rules
**The Line Means Route Rule.** On the map, in line badges and in the trip inspector, each hue is the identity of one route and nothing else. Unserved has no hue: it is ink, thin and dashed.

**The Text Twin Rule.** A raw line hue never sets type (amber is 1.66:1 on paper). Text that speaks for a route uses its twin, each 5.2:1 or better on paper and 4.8:1 or better on its wash.

**The Closed Duties Rule.** Outside route identity the hues carry exactly these duties: red for FAIL, alarm figures, bad statuses and errors; green for PASS; amber for the REPLAY stamp and the active, hover, text-selection and on-bar focus signal; blue for the focus ring on paper and links; all four together in the brand mark. A new duty is a system change.

## Typography

**Display Font:** Hanken Grotesk (with system-ui, sans-serif), self-hosted variable woff2, weights 100 to 900, latin and latin-ext subsets, `font-display: swap`.
**Body Font:** Hanken Grotesk, the same file.
**Label/Mono Font:** ui-monospace (with Cascadia Mono, Consolas) for request ids and code only.

**Character:** One grotesk does everything, set heavy: station-sign figures at 900 over sturdy 500 running text. Tabular numerals are switched on at the body, so every figure in the product aligns.

### Hierarchy
- **Display** (900, 44px, 1.05, -0.02em; 36px at 760px and below): the four answers.
- **Headline** (900, 32px): station counts on the map (SVG units, scaling with the map) and cost totals. The connect prompt's 34px heading is the only page title above it.
- **Title** (900, 20px, -0.01em): panel headings. The wordmark is 900 22px at +0.01em.
- **Body** (500, 15px, 1.45): running text, capped by role (answer details 46ch, panel subtitles 80ch, notes 90ch).
- **Small** (500, 14px): table cells and controls; buttons 800 14px; tabs 700 15px.
- **Note** (500, 13px, Faded Ink): captions, provenance, price-table notes.
- **Station** (900, 14px, +0.08em, uppercase): station names; route labels are 900 14px at +0.05em in their line's twin.
- **Label** (900, 13px, +0.07em, uppercase): answer questions and cost column heads.
- **Label small** (900, 12px, +0.07em, uppercase): table heads and definition terms; stacked-row labels drop to 800 11px.
- **Stamp** (900, 11px, +0.06em to +0.08em): mode and verdict chips.

### Named Rules
**The Heavy Figure Rule.** A figure that answers a question is set at 900 with tabular numerals. Weight, not colour or size alone, says "this is the number".

**The Sign Label Rule.** Uppercase with positive tracking is reserved for station names, column heads, question labels and stamps. Sentences are never uppercase.

## Layout

The page is one column: `main` is centred at 1520px max, with the fluid gutter and 64px of bottom padding. A view is a grid with 32px gaps: the route map, then the four-answer strip, then working panels.

- **Map:** full width, a 1360 by 390 viewBox scaling with the column, its caption and mode stamp underneath, closed by a 4px ink rule.
- **Answer strip:** four equal columns under a 4px ink rule, 1px ink dividers, 24px between columns.
- **Working rows:** requests beside the trip inspector at 1.55fr to 1fr (inspector at least 320px); cost beside cache at 1fr to 1fr; 32px gaps.
- **Tables:** 38px rows, 30px head, 10px cell padding, horizontal scroll inside a wrapper.
- **At 1100px and below:** working rows stack; the answer strip becomes two by two.
- **At 760px and below:** the top bar leaves sticky positioning and stays in the flow; the full map gives way to the strip map (the empty state keeps its ghost network); answers stack to one column; tables marked to stack become labelled grid rows (two columns, captions on one line, line badges never wrap, every column still visible); cost columns stack.

**The Map First Rule.** Every view opens with the network at full width, then the four answers. Panels come after the map, never beside or above it.

## Elevation & Depth

The system is flat: there is no shadow anywhere. Depth is rule weight plus one tonal step. A 4px ink rule closes the map and opens the answer strip; a 2px ink rule sits under table heads and above inspector totals; a 1px ink rule tops each panel and divides the answers; 1px Rule Grey separates table and definition rows. Shaded Enamel fills only state (empty, hover, loading), and the selected row sits one step darker. On wide screens the top bar is sticky over the page with no shadow under it.

**The Flat Enamel Rule.** Nothing floats. A panel is a rule and a heading, never a raised or outlined box.

## Shapes

UI chrome is square: chips, buttons and inputs take 2px corners; panels, tables, empty and error blocks take none. Roundness belongs to the network alone. Stations are Enamel Paper rings with a heavy ink stroke (6 on the full map, 4 on the strip); the VALIDATORS + JUDGE interchange is a double ring (outer stroke 7, inner core stroke 3); the strong-model and served terminals are 24-wide capsules. Trip stops are 26px rings on a 6px stem in the line's hue; a stop that did not end ok gets a red ring struck through at 45 degrees. Lines use round joins and butt ends. The brand mark is four 6 by 24 bars in red, blue, amber and green.

**The 45 Degree Rule.** A line leaves the horizontal only at 45 degrees (equal rise and run) and returns to it. No curves, no other angles.

**The Ring Station Rule.** Circles belong to stations and stops, capsules to terminals. Everything else stays square.

## Components

### Route Map (signature)
- **Form:** REQUEST IN, a trunk to CACHE, then three branches: cache up at 45 degrees, draft straight through SMALL DRAFT to the interchange (where it splits into accepted and escalation), direct down at 45 degrees to the strong-model capsule. All lines end at the SERVED capsule, with SERVED and UNSERVED counts beside it.
- **Weight:** a line's stroke is its share of a 40-unit trunk, rounded to 0.1 and floored at 3 so any traffic stays visible. A route with zero traffic is a 1.5 dashed hairline (5 on, 6 off, 55% opacity), never removed.
- **Scale key:** a trunk-ink bar at lower left reading "= N requests", where N is the largest 1, 2 or 5 step at most half the traffic, so the key is always thinner than the trunk.
- **Labels:** counts in Headline above stations; route labels read "CACHE · count · share" in the line's twin; a share over no traffic reads n/a; an unserved count turns Escalation Red text twin.
- **Empty:** a ghost network of dotted 6px Rule Grey lines and grey rings with one centred 800 18px sentence; no counts drawn.
- **Motion:** the one authored motion. Each line draws along its path over 900ms on `cubic-bezier(0.16, 1, 0.3, 1)`: trunk first, then cache, draft and direct at 120ms, then accepted and escalation at 260ms. New data redraws the map. Under reduced motion the map renders finished.

### Strip Map
The route map at strip size, 360 wide at most: two small stations, a 14-unit trunk and five lanes fanned at 45 degrees (cache, accepted, escalated, direct, unserved, unserved in ink), each with its count in 900 and its name in 600 13px. Zero lanes are dashed with Faded Ink labels. It sits in every workload row and replaces the full map on narrow screens.

### Navigation (top bar)
- **Style:** Station Ink, 60px tall: the four-bar mark and wordmark, then Live and Results tabs, then controls at the right (mode stamp, window and scope selects, Refresh, Connect or Disconnect, key field).
- **Tabs:** 700 15px in Bar Dim; hover and selected turn Enamel Paper, selected carries a 4px amber underline.
- **Focus:** amber outlines inside the bar; Direct Blue 3px outlines (2px offset) everywhere else.

### Buttons
- **Shape:** square (2px corners), 36px tall, 16px side padding, 800 14px.
- **Primary:** Enamel Paper on the ink bar; hover fills amber with ink text; disabled at 45% opacity.
- **Ghost:** transparent with paper text and a Bar Rule border, on the bar only.
- **Line:** ink fill with paper text, the one button that sits on paper.
- **Transitions:** colour only, 160ms on the ease-out curve.

### Chips
- **Mode stamp:** LIVE is a 1.5px ink outline; REPLAY is an amber fill with ink text; a mix such as "REPLAY + LIVE" takes a 3px double border; a missing mode reads "no mode" in a dashed Faded Ink outline at 700. On the ink bar the outline turns paper.
- **Verdict:** PASS is a 2px green border on Pass Wash with green text twin; FAIL the same in red on Fail Wash; NO DATA is a dashed Worn Ink outline. All three share size and weight.
- **Line badge:** a 22 by 12 stroke of the line's hue ending in a ring, then the route name in 800 13px. Unserved is a thin dashed ink stroke; an unknown route prints n/a.

### Answer Strip
Four columns, each a question label with its mode stamp on one baseline, a Display figure (Escalation text twin when it is an alarm), and a 14px Worn Ink detail line that gives the denominator.

### Tables (the departures board)
Heads in Label small over a 2px ink rule; 38px rows on 1px Rule Grey; figures right-aligned; hover in Shaded Enamel; the selected request in Selected Row. The request id is a button, so the keyboard reaches every trace; the pressed one turns 900. A bad status reads in the red twin at 800.

### Trip Inspector
The request id in mono with its mode stamp, a one-sentence explanation, then an ordered list of stops (ring, role and model, status, then duration, tokens and cost), closed by three totals under a 2px ink rule: end to end, cost of all attempts, discarded draft.

### Inputs / Fields
- **Style:** Station Ink fill, paper text, 2px Bar Rule border, square, 36px tall; placeholder in a lighter warm grey.
- **Focus:** the border turns paper on hover; focus draws an amber 3px outline.

### State blocks
- **Empty:** Shaded Enamel fill, Worn Ink text, 18px padding, a sentence that says what to do next.
- **Error:** Fail Wash fill, red twin text at 700, 2px Escalation Red border, announced as an alert.
- **Loading:** 30px skeleton rows of Shaded Enamel with a slow shimmer, stilled under reduced motion.

## Do's and Don'ts

### Do:
- **Do** open every view with the route map at full width, then the four-answer strip.
- **Do** size every line by its share of the trunk (floor 3) and draw the scale key with every map.
- **Do** stamp every panel, answer and data row with its mode: LIVE, REPLAY, a mix, or "no mode".
- **Do** print a missing value as n/a or unknown, and show an empty sample as an explicit empty state or the ghost network.
- **Do** keep a zero-traffic route on the map as a dashed hairline.
- **Do** set provider spend and modeled cost as two side-by-side columns of equal weight.
- **Do** use a route's text twin for any type in that route's colour.
- **Do** set FAIL at the same size, weight and position as PASS.
- **Do** honour reduced motion: the map renders finished and the loading shimmer holds still.

### Don't:
- **Don't** build a dark card grid with KPI tiles or stacked area charts.
- **Don't** add a shadow, a card, or a rounded panel; separation is a rule.
- **Don't** give a route hue a duty outside the closed list.
- **Don't** set type in a raw line hue.
- **Don't** render a missing value as 0, or draw a line or gauge for an empty sample.
- **Don't** add provider spend and modeled cost into one figure.
- **Don't** add a charting library or a component kit; the maps, badges and stops are hand-built SVG and CSS.
- **Don't** add authored motion beyond the line draw; state changes are 160ms colour transitions.
- **Don't** curve a line or turn it at any angle other than 45 degrees.
