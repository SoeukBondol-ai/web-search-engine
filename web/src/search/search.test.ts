import { describe, expect, it } from "vitest";
import { answerParts } from "./answer";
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

describe("answerParts", () => {
  it("turns citations into parts and keeps brackets inside code", () => {
    expect(answerParts("Use `a[0]` [1, 2].\n```js\nb[1]\n```")).toEqual([
      { kind: "text", text: "Use `a[0]` " },
      { kind: "citation", number: 1 },
      { kind: "citation", number: 2 },
      { kind: "text", text: ".\n" },
      { kind: "code", text: "b[1]" },
    ]);
  });
});
