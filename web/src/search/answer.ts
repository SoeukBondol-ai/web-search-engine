export type AnswerPart =
  | { kind: "text"; text: string }
  | { kind: "code"; text: string }
  | { kind: "citation"; number: number };

/** Splits an answer into prose, fenced code and [n] citations. Brackets inside code stay code. */
export function answerParts(answer: string): AnswerPart[] {
  const parts: AnswerPart[] = [];
  const pattern = /```[^\n]*\n([\s\S]*?)(?:```|$)|`[^`\n]*`|\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let prose = "";
  let end = 0;

  function flushProse() {
    if (prose) parts.push({ kind: "text", text: prose });
    prose = "";
  }

  for (const match of answer.matchAll(pattern)) {
    prose += answer.slice(end, match.index);
    end = match.index + match[0].length;
    if (match[1] !== undefined) {
      flushProse();
      parts.push({ kind: "code", text: match[1].trimEnd() });
    } else if (match[2] !== undefined) {
      flushProse();
      for (const number of match[2].split(",")) {
        parts.push({ kind: "citation", number: Number(number) });
      }
    } else {
      prose += match[0];
    }
  }
  prose += answer.slice(end);
  flushProse();
  return parts;
}
