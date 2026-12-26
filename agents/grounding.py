"""Check that figures in an answer appear in tool output (or the question)."""
import re

NUM = re.compile(r"(?<![\w.])[-+]?\$?\s?(\d[\d,]*\.?\d*)\s?(trillion|billion|million|thousand|tn|bn|[TBMK])?\b", re.I)
SCALE = {"t": 1e12, "tn": 1e12, "trillion": 1e12, "b": 1e9, "bn": 1e9, "billion": 1e9,
         "m": 1e6, "million": 1e6, "k": 1e3, "thousand": 1e3}


def _numbers(text: str):
    for m in NUM.finditer(text):
        digits = m.group(1).replace(",", "").rstrip(".")
        scale = SCALE.get((m.group(2) or "").lower(), 1)
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        # half a unit in the last place shown, so "49.6B" matches 49,552,000,000
        yield m.group(0).strip(), float(digits) * scale, 0.5 * 10 ** -decimals * scale


def ungrounded_figures(answer: str, sources: list[str]) -> list[str]:
    """Figures in the answer that match nothing in the sources.

    Plain integers up to 31 are ignored (list numbers, dates). A match shows
    only that the number exists in the data, not that it is used correctly.
    """
    known = [v for s in sources for _, v, _ in _numbers(s)]
    missing = []
    for text, value, tol in _numbers(answer):
        if value == int(value) and value <= 31 and "$" not in text:
            continue
        if not any(abs(value - k) <= tol * 1.0001 for k in known):
            missing.append(text)
    return list(dict.fromkeys(missing))
