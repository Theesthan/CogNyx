import type { ReactNode } from "react";
import { ModeTag } from "./Badges";

export interface Answer {
  question: string;
  answer: ReactNode;
  detail: ReactNode;
  mode: string | null;
  tone?: "alarm" | "quiet";
}

// The four questions the first screen must answer, each with its own evidence line.
export function Answers({ items, label = "Four answers" }: { items: Answer[]; label?: string }) {
  return (
    <section className="answers" aria-label={label}>
      {items.map((a) => (
        <div className="answer" key={a.question}>
          <h2 className="answer-q">
            <span>{a.question}</span>
            <ModeTag mode={a.mode} />
          </h2>
          <div className={`answer-a ${a.tone ? `answer-${a.tone}` : ""}`}>{a.answer}</div>
          <div className="answer-d">{a.detail}</div>
        </div>
      ))}
    </section>
  );
}
