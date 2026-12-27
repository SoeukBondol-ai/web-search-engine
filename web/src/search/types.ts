import { z } from "zod";

export const SYSTEMS = {
  bm25: "BM25",
  tfidf: "TF-IDF",
  dense: "Dense",
  hybrid: "Hybrid (RRF)",
  rerank: "Re-ranked",
} as const;

export type SystemId = keyof typeof SYSTEMS;

export const searchHitSchema = z.object({
  docId: z.string(),
  title: z.string(),
  url: z.url(),
  section: z.string(),
  snippet: z.string(),
  score: z.number(),
});

export const searchResponseSchema = z.object({
  hits: z.array(searchHitSchema),
  latencyMs: z.number().nonnegative(),
});

export const askResponseSchema = z.object({
  answer: z.string(),
  sources: z.array(
    z.object({
      number: z.number().int(),
      title: z.string(),
      url: z.url(),
      section: z.string(),
      isCited: z.boolean(),
    }),
  ),
  citationProblem: z.enum(["missing", "invalid"]).nullable(),
  latencyMs: z.number().nonnegative(),
});

export type AskResponse = z.infer<typeof askResponseSchema>;
export type Source = AskResponse["sources"][number];

export type AnswerState =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "done"; response: AskResponse }
  | { kind: "failed"; message: string };

export type SearchHit = z.infer<typeof searchHitSchema>;
export type SearchResponse = z.infer<typeof searchResponseSchema>;

export type SearchRequest = {
  query: string;
  k: number;
  system: SystemId;
};

export type SearchState =
  | { kind: "idle" }
  | { kind: "loading"; request: SearchRequest }
  | { kind: "done"; request: SearchRequest; response: SearchResponse }
  | { kind: "failed"; request: SearchRequest; message: string };
