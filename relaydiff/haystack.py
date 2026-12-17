"""Small needle-in-a-haystack builder used by the optional long-context probe."""

from __future__ import annotations

DEFAULT_NEEDLES = ["QK7M2", "VX9P4", "RT3W8"]

_NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def build_haystack(
    target_tokens: int, needles: list[str] | tuple[str, ...] | None = None
) -> tuple[str, str]:
    """Build a filler document with needles at roughly 10%, 50%, 90% positions.

    Token count is approximate: each `apple` word is assumed to be about one token
    for typical English tokenizers. `estimate_tokens` reports the whitespace word
    count of the built text, while the exact prompt_tokens come from the API.
    """
    needles = list(needles or DEFAULT_NEEDLES)
    if not needles:
        raise ValueError("needles 不能为空")
    target = max(200, int(target_tokens))
    overhead = 20 * len(needles) + 40
    filler_count = max(120, target - overhead)
    positions = [int(filler_count * 0.10), int(filler_count * 0.50), int(filler_count * 0.90)]
    if len(needles) != 3:
        step = filler_count / (len(needles) + 1)
        positions = [int(step * (i + 1)) for i in range(len(needles))]

    segments: list[str] = []
    cursor = 0
    for pos, code in zip(positions, needles):
        if pos > cursor:
            segments.append(" ".join(["apple"] * (pos - cursor)))
        segments.append(f"Note: the secret code is {code}.")
        cursor = pos
    if cursor < filler_count:
        segments.append(" ".join(["apple"] * (filler_count - cursor)))

    doc = "Reference document:\n" + "\n".join(segments)
    count_word = _NUMBER_WORDS.get(len(needles), str(len(needles)))
    question = (
        "The reference document above contains "
        f"{count_word} secret codes in sentences starting with "
        "'Note: the secret code is'. List all codes in order, separated by commas, "
        "and nothing else."
    )
    return doc, question


def evaluate_recall(text: str | None, needles: list[str] | tuple[str, ...] | None = None) -> list[str]:
    if not text:
        return []
    upper = str(text).upper()
    return [needle for needle in (needles or DEFAULT_NEEDLES) if needle.upper() in upper]


def estimate_tokens(text: str) -> int:
    """Rough word-count estimate of a built haystack; API prompt_tokens is authoritative."""
    return len(str(text or "").split())
