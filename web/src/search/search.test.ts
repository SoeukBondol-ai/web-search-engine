import { describe, expect, it } from "vitest";
import { searchResponseSchema } from "./types";

describe("searchResponseSchema", () => {
  it("accepts the API's response shape", () => {
    const body = {
      hits: [
        {
          docId: "Web/HTTP/Guides/CORS",
          title: "Cross-Origin Resource Sharing (CORS)",
          url: "https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS",
          section: "HTTP",
          snippet: "CORS is an HTTP-header based mechanism.",
          score: 13.7,
        },
      ],
      latencyMs: 0.4,
    };
    expect(searchResponseSchema.parse(body)).toEqual(body);
  });

  it("rejects a response whose hit is missing fields", () => {
    const result = searchResponseSchema.safeParse({ hits: [{ docId: "x" }], latencyMs: 3 });
    expect(result.success).toBe(false);
  });
});
