#!/usr/bin/env python3
"""Audit reviewer-identified jargon and narrative sentence length in LaTeX."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


REVIEWER_PHRASES = (
    "finite-window weak-breakthrough condition",
    "current formal statement",
    "finite-window breakthrough states",
    "drive collapse",
    "pre-clogging transport states",
    "completed same-seed frozen matrix",
    "formal support for fixed-bed matrix claims",
)
LEGACY_TERMS = (
    "fine debris",
    "breeder pebble",
    "debris-to-pebble",
    "model-form branch",
    "numerical-ct branch",
    "size--loading branch",
)
AMERICAN_SPELLING_PATTERNS = {
    "behavior": r"\bbehaviors?\b",
    "center": r"\bcenter(?:s|ed|ing)?\b",
    "color": r"\bcolor(?:s|ed|ing)?\b",
    "neighbor": r"\bneighbor(?:s|ed|ing|hood)?\b",
    "analyze": r"\banalyz(?:e[ds]?|ing|ers?)\b",
    "modeling": r"\bmodel(?:ed|ing)\b",
    "labeling": r"\blabel(?:ed|ing)\b",
    "toward": r"\btoward\b",
}


def active_tex(text: str) -> str:
    """Remove non-typeset revision-history blocks before manuscript auditing."""

    return re.sub(r"\\iffalse.*?\\fi", ". ", text, flags=re.DOTALL)


def expanded_latex_source(
    path: Path,
    stack: tuple[Path, ...] = (),
    input_roots: tuple[Path, ...] = (),
) -> str:
    """Return active LaTeX with local or explicitly rooted inputs expanded."""

    resolved = path.resolve()
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ValueError(f"Cyclic LaTeX input chain: {chain}")
    text = active_tex(resolved.read_text(encoding="utf-8"))
    pattern = re.compile(r"\\input\s*\{([^{}]+)\}")

    def replace(match: re.Match[str]) -> str:
        input_path = Path(match.group(1).strip())
        if input_path.suffix == "":
            input_path = input_path.with_suffix(".tex")
        if not input_path.is_absolute():
            input_path = resolved.parent / input_path
        if not input_path.is_file():
            raw = Path(match.group(1).strip())
            if raw.suffix == "":
                raw = raw.with_suffix(".tex")
            existing = [root.resolve() / raw for root in input_roots]
            existing = [candidate for candidate in existing if candidate.is_file()]
            if len(existing) != 1:
                raise FileNotFoundError(
                    f"LaTeX input referenced by {resolved} does not resolve uniquely: "
                    f"{input_path}; rooted candidates={existing}"
                )
            input_path = existing[0]
        return expanded_latex_source(
            input_path,
            (*stack, resolved),
            input_roots=input_roots,
        )

    return pattern.sub(replace, text)


def manuscript_source_sha256(
    path: Path,
    input_roots: tuple[Path, ...] = (),
) -> str:
    """Hash the expanded reader-facing manuscript, including local inputs."""

    return hashlib.sha256(
        expanded_latex_source(path, input_roots=input_roots).encode("utf-8")
    ).hexdigest()


def parse_args() -> argparse.Namespace:
    """Parse manuscript, maximum sentence length, and JSON output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--max-words", type=int, default=45)
    parser.add_argument(
        "--fragment",
        action="store_true",
        help="Audit the complete supplied LaTeX fragment instead of extracting a full manuscript.",
    )
    parser.add_argument(
        "--input-root",
        action="append",
        default=[],
        help="Additional directory used to resolve a LaTeX input absent beside the source.",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def narrative_tex(text: str) -> str:
    """Extract abstract-through-conclusions text and exclude front/back matter."""
    start = text.find(r"\begin{abstract}")
    conclusion_match = re.search(r"\\section\{Conclusions?\}", text)
    end_start = -1 if conclusion_match is None else conclusion_match.start()
    if start < 0 or conclusion_match is None:
        raise ValueError("Could not locate abstract and Conclusions section")
    next_section = re.search(r"\\section\*?\{", text[conclusion_match.end() :])
    end = (
        conclusion_match.end() + next_section.start()
        if next_section is not None
        else text.find(r"\end{document}", end_start)
    )
    if end < 0:
        end = len(text)
    return text[start:end]


def selected_narrative(text: str, fragment: bool = False) -> str:
    """Return either a complete fragment or the narrative span of a manuscript."""
    return text if fragment else narrative_tex(text)


def plain_text_from_latex(path: Path, text: str) -> str:
    """Use detex when available, with a conservative regex fallback."""
    prose = text
    # Generated numeric macro declarations are source metadata, not reader-facing
    # sentences.  Remove the declarations before replacing macro uses in prose.
    prose = re.sub(
        r"(?m)^[ \t]*\\providecommand\{\\[A-Za-z@][A-Za-z0-9@]*\}\{[^\r\n]*\}"
        r"[ \t]*(?:%[^\r\n]*)?$",
        " ",
        prose,
    )
    # Final prose templates retain generated result macros and evidence
    # placeholders until terminal data are available. Unknown empty-argument
    # macros can make detex consume following prose as one mathematical token.
    prose = re.sub(r"\\Rescue[A-Za-z0-9]+(?:\{\})?", " VALUE ", prose)
    prose = re.sub(r"@@[^@]+@@", " VALUE ", prose)
    prose = re.sub(
        r"\\includegraphics(?:\[[^]]*\])?\{[^{}]*\}", " ", prose
    )
    prose = re.sub(r"\\cite[tp]?\{[^{}]*\}", " ", prose)
    prose = re.sub(r"\\(?:ref|pageref|eqref)\{[^{}]*\}", " ", prose)
    prose = re.sub(r"\\label\{[^{}]*\}", " ", prose)
    prose = re.sub(r"\\(?:begin|end)\{figure\*?\}", " ", prose)
    prose = re.sub(r"\\centering\b", " ", prose)
    for environment in ("table", "table*", "equation", "equation*", "align", "align*", "keyword"):
        prose = re.sub(
            rf"\\begin\{{{re.escape(environment)}\}}.*?\\end\{{{re.escape(environment)}\}}",
            ". ",
            prose,
            flags=re.DOTALL,
        )
    prose = re.sub(r"\\(?:sub)*section\*?\{([^{}]*)\}", r". \1. ", prose)
    prose = prose.replace(r"\end{abstract}", ". ")
    detex = shutil.which("detex")
    if detex:
        completed = subprocess.run(
            [detex],
            check=True,
            input=prose,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=path.parent,
        )
        return completed.stdout
    value = re.sub(r"(?<!\\)%.*", " ", prose)
    value = re.sub(r"\\(?:cite|ref|label|includegraphics)[A-Za-z*]*\{[^{}]*\}", " ", value)
    value = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^]]*\])?", " ", value)
    return value.replace("{", " ").replace("}", " ")


def sentence_rows(plain: str, maximum_words: int) -> list[dict[str, object]]:
    """Return narrative sentences exceeding the declared word limit."""
    normalized = re.sub(r"\s+", " ", plain).strip()
    rows = []
    for sentence in re.split(r"(?<=[.!?])\s+", normalized):
        words = re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b", sentence)
        if len(words) > maximum_words:
            rows.append({"word_count": len(words), "sentence": sentence})
    return rows


def american_spelling_hits(plain: str) -> dict[str, list[str]]:
    """Return US-only spellings that conflict with the manuscript's UK style."""

    return {
        label: sorted(set(re.findall(pattern, plain, flags=re.IGNORECASE)))
        for label, pattern in AMERICAN_SPELLING_PATTERNS.items()
        if re.search(pattern, plain, flags=re.IGNORECASE)
    }


def main() -> int:
    """Write the language audit and fail when reviewer jargon or long prose remains."""
    args = parse_args()
    path = Path(args.manuscript).resolve()
    input_roots = tuple(Path(value).resolve() for value in args.input_root)
    text = expanded_latex_source(path, input_roots=input_roots)
    narrative = selected_narrative(text, fragment=args.fragment)
    lower = narrative.lower()
    phrase_hits = {
        phrase: len(re.findall(re.escape(phrase.lower()), lower))
        for phrase in REVIEWER_PHRASES + LEGACY_TERMS
    }
    plain = plain_text_from_latex(path, narrative)
    long_sentences = sentence_rows(plain, args.max_words)
    spelling_hits = american_spelling_hits(plain)
    result = {
        "manuscript": str(path),
        "manuscript_sha256": manuscript_source_sha256(path, input_roots=input_roots),
        "maximum_words_per_sentence": args.max_words,
        "fragment_mode": bool(args.fragment),
        "reviewer_phrase_hits": phrase_hits,
        "long_sentence_count": len(long_sentences),
        "long_sentences": long_sentences,
        "language_convention": "British English with Oxford -ize spelling",
        "american_spelling_hits": spelling_hits,
        "passed": (
            not any(phrase_hits.values())
            and not long_sentences
            and not spelling_hits
        ),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
