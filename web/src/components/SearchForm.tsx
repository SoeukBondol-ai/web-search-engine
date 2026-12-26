import { type FormEvent, useState } from "react";
import { SYSTEMS, type SearchRequest, type SystemId } from "../search/types";

const K_OPTIONS = [5, 10, 20] as const;

const SUGGESTIONS = [
  "let vs const vs var",
  "CSS Flexbox",
  "addEventListener",
  "What is CORS?",
] as const;

type SearchFormProps = {
  isLoading: boolean;
  showSuggestions: boolean;
  onSearch: (request: SearchRequest) => void;
  onAsk: (request: SearchRequest) => void;
};

function isSystemId(value: string): value is SystemId {
  return value in SYSTEMS;
}

export function SearchForm({ isLoading, showSuggestions, onSearch, onAsk }: SearchFormProps) {
  const [query, setQuery] = useState("");
  const [system, setSystem] = useState<SystemId>("bm25");
  const [k, setK] = useState(10);

  function submit(text: string) {
    const trimmed = text.trim();
    if (trimmed) {
      onSearch({ query: trimmed, k, system });
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    submit(query);
  }

  function askQuestion() {
    onAsk({ query: query.trim(), k, system });
  }

  function runSuggestion(suggestion: string) {
    setQuery(suggestion);
    submit(suggestion);
  }

  return (
    <form onSubmit={handleSubmit} className="flex flex-col gap-5">
      <div className="flex h-14 items-center gap-2 rounded-full bg-white pr-2 pl-6 shadow-float transition-shadow duration-200 focus-within:shadow-lift-hover">
        <svg
          aria-hidden
          viewBox="0 0 20 20"
          className="size-5 shrink-0 fill-none stroke-ink-soft stroke-[1.6]"
        >
          <circle cx="9" cy="9" r="6" />
          <path d="m13.5 13.5 3.5 3.5" strokeLinecap="round" />
        </svg>
        <label htmlFor="query" className="sr-only">
          Search the documentation
        </label>
        <input
          id="query"
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Ask about HTML, CSS, JavaScript or HTTP"
          autoFocus
          className="h-full min-w-0 flex-1 bg-transparent text-[16px] text-ink outline-none placeholder:text-ink-soft/80 [&::-webkit-search-cancel-button]:hidden"
        />
        <button
          type="button"
          onClick={askQuestion}
          disabled={!query.trim()}
          className="h-10 shrink-0 rounded-full bg-ground px-4 font-display text-[14.5px] font-semibold text-ink transition duration-200 hover:-translate-y-px focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus active:scale-[.97] disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:translate-y-0"
        >
          Ask
        </button>
        <button
          type="submit"
          disabled={isLoading || !query.trim()}
          className="h-10 shrink-0 rounded-full bg-dark px-5 font-display text-[14.5px] font-semibold text-white transition duration-200 hover:-translate-y-px hover:bg-[#1c2029] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus active:scale-[.97] disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:translate-y-0"
        >
          Search
        </button>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-3">
        <fieldset className="flex max-w-full min-w-0 overflow-x-auto rounded-full bg-ground p-1 [scrollbar-width:none]">
          <legend className="sr-only">Retrieval system</legend>
          {Object.entries(SYSTEMS).map(([id, label]) => (
            <label
              key={id}
              className="cursor-pointer rounded-full px-3.5 py-1.5 font-display whitespace-nowrap text-[13px] font-medium text-ink-soft transition-colors duration-150 hover:text-ink has-checked:bg-white has-checked:text-ink has-checked:shadow-lift has-focus-visible:outline-2 has-focus-visible:outline-focus"
            >
              <input
                type="radio"
                name="system"
                value={id}
                checked={system === id}
                onChange={(event) => {
                  if (isSystemId(event.target.value)) setSystem(event.target.value);
                }}
                className="sr-only"
              />
              {label}
            </label>
          ))}
        </fieldset>
        <label className="flex items-center gap-2 font-display text-[13px] font-medium text-ink-soft">
          Top
          <select
            value={k}
            onChange={(event) => setK(Number(event.target.value))}
            className="cursor-pointer rounded-full bg-ground px-3 py-1.5 text-ink outline-none focus-visible:outline-2 focus-visible:outline-focus"
          >
            {K_OPTIONS.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
        </label>
      </div>

      {showSuggestions && (
        <div className="flex flex-wrap justify-center gap-3 pt-2">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => runSuggestion(suggestion)}
              className="h-11 rounded-full bg-white px-[18px] font-display text-[15px] font-semibold text-ink shadow-lift transition duration-150 hover:-translate-y-0.5 hover:shadow-lift-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus motion-reduce:transition-none"
            >
              {suggestion}
            </button>
          ))}
        </div>
      )}
    </form>
  );
}
