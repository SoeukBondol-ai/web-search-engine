import { SYSTEMS, type SearchHit, type SearchState } from "../search/types";

function breadcrumb(url: string): string {
  const { hostname, pathname } = new URL(url);
  const parts = pathname.split("/").filter((part) => part && part !== "en-US" && part !== "docs");
  return [hostname, ...parts.slice(0, -1)].join(" › ").replaceAll("_", " ");
}

function formatLatency(ms: number): string {
  return ms < 1 ? "under 1 ms" : `${Math.round(ms)} ms`;
}

function HitCard({ hit, rank }: { hit: SearchHit; rank: number }) {
  return (
    <li
      className="animate-arrive motion-reduce:animate-none"
      style={{ animationDelay: `${(rank - 1) * 40}ms` }}
    >
      <a
        href={hit.url}
        target="_blank"
        rel="noreferrer"
        className="group block rounded-[18px] bg-white px-6 py-5 shadow-card transition-shadow duration-200 hover:shadow-card-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
      >
        <div className="flex items-baseline justify-between gap-4">
          <p className="truncate font-sans text-[12.5px] text-accent">{breadcrumb(hit.url)}</p>
          <span className="shrink-0 font-sans text-xs text-ink-soft tabular-nums">
            #{rank} · {hit.score.toFixed(2)}
          </span>
        </div>
        <h2 className="mt-1 font-display text-[17px] leading-snug font-semibold text-ink group-hover:underline group-hover:decoration-line group-hover:underline-offset-4">
          {hit.title}
        </h2>
        <p className="mt-1.5 text-[14.5px] leading-relaxed text-ink-soft">{hit.snippet}</p>
        <span className="mt-3 inline-block rounded-full bg-ground px-2.5 py-0.5 font-display text-xs font-medium text-[#4f5866]">
          {hit.section}
        </span>
      </a>
    </li>
  );
}

function SkeletonCard() {
  return (
    <li className="rounded-[18px] px-6 py-5 shadow-card">
      {["w-1/3", "w-2/3", "w-full"].map((width) => (
        <div
          key={width}
          className={`${width} mt-2 h-3.5 animate-shimmer rounded bg-[linear-gradient(90deg,#eef1f5_30%,#f7f9fb_50%,#eef1f5_70%)] bg-size-[200%_100%] first:mt-0 motion-reduce:animate-none`}
        />
      ))}
    </li>
  );
}

export function SearchResults({ state }: { state: SearchState }) {
  switch (state.kind) {
    case "idle":
      return null;
    case "loading":
      return (
        <ol aria-label="Loading results" className="flex flex-col gap-3">
          <SkeletonCard />
          <SkeletonCard />
          <SkeletonCard />
        </ol>
      );
    case "failed":
      return (
        <p
          role="alert"
          className="rounded-[18px] bg-[#fdecea] px-6 py-4 text-[14.5px] text-[#a82f25]"
        >
          Search failed: {state.message}
        </p>
      );
    case "done": {
      const { request, response } = state;
      return (
        <section aria-live="polite" className="flex flex-col gap-3">
          <p className="px-1 text-[13px] text-ink-soft">
            {response.hits.length} {response.hits.length === 1 ? "result" : "results"} for{" "}
            <span className="text-ink">“{request.query}”</span> · {SYSTEMS[request.system]} ·{" "}
            {formatLatency(response.latencyMs)}
          </p>
          {response.hits.length === 0 ? (
            <div className="rounded-[18px] bg-ground px-6 py-10 text-center">
              <p className="font-display text-[17px] font-semibold text-ink">No matching pages.</p>
              <p className="mt-1 text-[14.5px] text-ink-soft">
                Try fewer words, or the name of an element, property or API.
              </p>
            </div>
          ) : (
            <ol className="flex flex-col gap-3">
              {response.hits.map((hit, index) => (
                <HitCard key={hit.docId} hit={hit} rank={index + 1} />
              ))}
            </ol>
          )}
        </section>
      );
    }
    default: {
      const _exhaustive: never = state;
      return _exhaustive;
    }
  }
}
