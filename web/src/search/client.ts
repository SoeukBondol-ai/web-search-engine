import { type SearchRequest, type SearchResponse, searchResponseSchema } from "./types";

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

export async function search(request: SearchRequest): Promise<SearchResponse> {
  const params = new URLSearchParams({
    q: request.query,
    k: String(request.k),
    system: request.system,
  });
  const response = await fetch(`/api/search?${params}`).catch(() => {
    throw new Error(`Cannot reach the search API. ${SERVER_HINT}`);
  });
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
  return searchResponseSchema.parse(await response.json());
}
