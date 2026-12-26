# Relevance judging guidelines

Draft by Claude Code. The team edits it before judging starts.

Two judges grade every row on their own. Do not discuss a grade until both sheets are finished.

## How to judge

1. Read the query. Imagine a student who types it, and decide what they want to know.
2. Open the page from its URL. The snippet alone is not enough for a grade of 1 or 2.
3. Write `0`, `1` or `2` in the `grade` column. Change nothing else.
4. Judge each page by itself. Two pages can both earn a 2.
5. The order of the rows is random. It says nothing about quality.

## Grades

| Grade | Name | Meaning |
|---|---|---|
| 2 | Highly relevant | The page answers the query. The student could stop searching. |
| 1 | Partly relevant | The page helps, but covers only part of the need, or mentions it briefly. |
| 0 | Not relevant | The page does not help with this query, even if it shares words with it. |

## Example

These use a query that is **not** in our set: "how to hide an element with CSS".

| Grade | Page | Why |
|---|---|---|
| 2 | `display` CSS property | It explains `display: none`, which does exactly this. |
| 1 | `opacity` CSS property | An element can be made invisible, but it still takes up space. |
| 0 | `Element` interface | It shares the word "element" but does not explain hiding. |

## Difficult cases

- **Exact name queries** (such as an API or property): the reference page for that name is a 2.
  A page about a closely related name is at most a 1.
- **Comparison queries** ("A vs B"): a page that compares both is a 2. A page about only one is a 1.
- **Index pages** that only link to the answer are a 1.
- **Same name, other technology**: a 0, unless it also answers the query.
- If you cannot decide between two grades, choose the lower one.

## Disagreements

`webdev-search qrels` lists every pair with two different grades in
`data/qrels/disagreements.tsv`. The two judges open the page together, agree on a grade using
these rules, and write it in `final_grade`. If they cannot agree, a third team member decides.
