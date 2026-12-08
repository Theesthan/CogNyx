// The measured results, bundled at build time from the committed report. Regenerate with
// scripts/build_showcase.py and rebuild; nothing here is typed by hand.
import data from "../../../reports/showcase.json";
import type { Showcase } from "../lib/types";

export const showcase = data as Showcase;
