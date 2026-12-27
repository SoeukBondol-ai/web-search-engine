import { answerParts } from "../search/answer";
import type { AnswerState, AskResponse, Source } from "../search/types";

const PROBLEMS = {
  missing: "This answer cites no source. Check it against the pages below.",
  invalid: "This answer cites a source that does not exist. Check it against the pages below.",
} as const;

function Citation({ number, source }: { number: number; source: Source | undefined }) {
  if (!source) return <span className="text-[#a82f25]">[{number}]</span>;
  return (
    <a
      href={source.url}
      target="_blank"
      rel="noreferrer"
      title={source.title}
      aria-label={`Source ${number}: ${source.title}`}
      className="mx-0.5 rounded bg-ground px-1 text-[12.5px] font-semibold text-accent hover:underline focus-visible:outline-2 focus-visible:outline-focus"
    >
      {number}
    </a>
  );
}

function Answer({ response }: { response: AskResponse }) {
  return (
    <>
      <div className="text-[15px] leading-relaxed whitespace-pre-wrap text-ink">
        {answerParts(response.answer).map((part, index) => {
          switch (part.kind) {
            case "text":
              return <span key={index}>{part.text}</span>;
            case "code":
              return (
                <pre
                  key={index}
                  className="my-2 overflow-x-auto rounded-xl bg-ground px-4 py-3 font-mono text-[13px]"
                >
                  {part.text}
                </pre>
              );
            case "citation":
              return (
                <Citation
                  key={index}
                  number={part.number}
                  source={response.sources.find((source) => source.number === part.number)}
                />
              );
            default: {
              const _exhaustive: never = part;
              return _exhaustive;
            }
          }
        })}
      </div>
      {response.citationProblem && (
        <p role="alert" className="mt-3 text-[13.5px] text-[#a82f25]">
          {PROBLEMS[response.citationProblem]}
        </p>
      )}
      <h3 className="mt-4 font-display text-[13px] font-semibold text-ink-soft">
        Pages the assistant read
      </h3>
      <ol className="mt-1.5 flex flex-col gap-1 text-[14px]">
        {response.sources.map((source) => (
          <li key={source.number} className={source.isCited ? "text-ink" : "text-ink-soft"}>
            [{source.number}]{" "}
            <a
              href={source.url}
              target="_blank"
              rel="noreferrer"
              className="underline decoration-line underline-offset-4 hover:text-accent focus-visible:outline-2 focus-visible:outline-focus"
            >
              {source.title}
            </a>{" "}
            · {source.section}
            {!source.isCited && " · not cited"}
          </li>
        ))}
      </ol>
      <p className="mt-3 text-xs text-ink-soft">
        Written by a small language model in {(response.latencyMs / 1000).toFixed(1)} s. It can be
        wrong.
      </p>
    </>
  );
}

function content(state: Exclude<AnswerState, { kind: "idle" }>) {
  switch (state.kind) {
    case "loading":
      return <p className="text-[14.5px] text-ink-soft">Reading the pages and writing…</p>;
    case "failed":
      return (
        <p role="alert" className="text-[14.5px] text-[#a82f25]">
          No answer: {state.message}
        </p>
      );
    case "done":
      return <Answer response={state.response} />;
    default: {
      const _exhaustive: never = state;
      return _exhaustive;
    }
  }
}

export function AnswerBox({ state }: { state: AnswerState }) {
  if (state.kind === "idle") return null;
  return (
    <section
      aria-live="polite"
      aria-busy={state.kind === "loading"}
      className="rounded-[18px] bg-white px-6 py-5 shadow-card"
    >
      <h2 className="mb-2 font-display text-[17px] font-semibold text-ink">Answer</h2>
      {content(state)}
    </section>
  );
}
