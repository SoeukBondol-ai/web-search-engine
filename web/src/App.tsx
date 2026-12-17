import { useRef, useState } from "react";
import { Cloud } from "./components/Cloud";
import { SearchForm } from "./components/SearchForm";
import { SearchResults } from "./components/SearchResults";
import { search } from "./search/client";
import type { SearchRequest, SearchState } from "./search/types";

export default function App() {
  const [state, setState] = useState<SearchState>({ kind: "idle" });
  const latestRequestId = useRef(0);
  const isIdle = state.kind === "idle";

  async function runSearch(request: SearchRequest) {
    const requestId = ++latestRequestId.current;
    setState({ kind: "loading", request });
    try {
      const response = await search(request);
      if (requestId === latestRequestId.current) {
        setState({ kind: "done", request, response });
      }
    } catch (error) {
      if (requestId === latestRequestId.current) {
        const message = error instanceof Error ? error.message : String(error);
        setState({ kind: "failed", request, message });
      }
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-[linear-gradient(var(--color-sky),#fff_560px)]">
      <header className="mx-auto flex w-full max-w-6xl items-center px-6 py-4">
        <button
          type="button"
          onClick={() => setState({ kind: "idle" })}
          className="flex items-center gap-2 rounded-full font-display text-[17px] whitespace-nowrap font-semibold tracking-[-0.01em] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-focus"
        >
          <span className="grid size-7 place-items-center rounded-lg bg-dark font-mono text-[12px] text-white">
            {"</>"}
          </span>
          WebDev Search
        </button>
      </header>

      <main
        className={`mx-auto flex w-full max-w-3xl flex-1 flex-col gap-8 px-6 ${isIdle ? "pt-16 pb-24 sm:pt-24" : "pt-6 pb-16"}`}
      >
        {isIdle && (
          <div className="flex flex-col items-center gap-3 text-center">
            <Cloud />
            <h1 className="mt-5 font-display text-[44px] leading-[1.08] font-semibold tracking-[-0.025em] text-balance sm:text-[64px]">
              Search the web platform docs.
            </h1>
            <p className="max-w-xl font-display text-[19px] leading-snug text-[#2f323b]">
              HTML, CSS, JavaScript, Web APIs and HTTP, ranked by sparse, dense and hybrid
              retrieval.
            </p>
          </div>
        )}

        <SearchForm
          isLoading={state.kind === "loading"}
          showSuggestions={isIdle}
          onSearch={runSearch}
        />
        <SearchResults state={state} />
      </main>

      <footer className="mx-auto w-full max-w-6xl px-6 py-6 text-center text-xs text-ink-soft">
        Content from MDN Web Docs by Mozilla Contributors, CC-BY-SA 2.5 · AMSI51IRW final project
      </footer>
    </div>
  );
}
