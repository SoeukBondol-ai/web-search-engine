import {
  type AskResponse,
  askResponseSchema,
  type SearchRequest,
  type SearchResponse,
  searchResponseSchema,
} from "./types";

/** The assistant reads at most this many passages: longer prompts are slow on a laptop. */
const MAX_PASSAGES = 5;

const SERVER_HINT = "Start the search API with `uv run webdev-search serve`.";

async function errorMessage(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => null);
  if (typeof body === "object" && body !== null && "detail" in body) {
    if (typeof body.detail === "string") return body.detail;
  }
  return response.status === 502 || response.status === 504
    ? `The search API is not running. ${SERVER_HINT}`
    : `The search API returned ${response.status}.`;
}

async function getJson(path: string, request: SearchRequest): Promise<unknown> {
  const params = new URLSearchParams({
    q: request.query,
    k: String(request.k),
    system: request.system,
  });
  const response = await fetch(`${path}?${params}`).catch(() => {
    throw new Error(`Cannot reach the search API. ${SERVER_HINT}`);
  });
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
  return response.json();
}

export async function search(request: SearchRequest): Promise<SearchResponse> {
  return searchResponseSchema.parse(await getJson("/api/search", request));
}

export async function ask(request: SearchRequest): Promise<AskResponse> {
  const k = Math.min(request.k, MAX_PASSAGES);
  return askResponseSchema.parse(await getJson("/api/ask", { ...request, k }));
}
