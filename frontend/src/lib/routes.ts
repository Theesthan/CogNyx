import type { AttemptRole, ServedBy } from "./types";

// One colour per line, and a line colour only ever means a route.
export type Line = "cache" | "draft" | "escalation" | "direct" | "unserved";

export const LINE_NAME: Record<Line, string> = {
  cache: "Cache",
  draft: "Draft accepted",
  escalation: "Escalated",
  direct: "Direct",
  unserved: "Unserved",
};

export function lineOf(route: ServedBy | undefined): Line | null {
  switch (route) {
    case "cache_exact":
    case "cache_semantic":
      return "cache";
    case "small_accepted":
      return "draft";
    case "strong_escalated":
      return "escalation";
    case "strong_direct":
      return "direct";
    case "unserved":
      return "unserved";
    default:
      return null;
  }
}

export function lineOfRole(role: AttemptRole): Line {
  switch (role) {
    case "cache_exact":
    case "cache_semantic":
      return "cache";
    case "small_draft":
      return "draft";
    case "strong_escalated":
      return "escalation";
    case "strong_direct":
      return "direct";
  }
}

export const ROLE_NAME: Record<AttemptRole, string> = {
  cache_exact: "Exact cache",
  cache_semantic: "Semantic cache",
  small_draft: "Small draft",
  strong_escalated: "Strong, escalated",
  strong_direct: "Strong, direct",
};
