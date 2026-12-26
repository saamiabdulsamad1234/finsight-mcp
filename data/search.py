"""Small BM25 passage search over one filing. No embeddings, no vector store."""
import math
import re
from collections import Counter

STOP = set(("a an and are as at be by for from has have in is it its "
           "of on or our that the their this to was we were what which with").split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOP]


def passages(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def search(text: str, query: str, k: int = 4) -> list[dict]:
    docs = passages(text)
    counts = [Counter(tokens(d)) for d in docs]
    lengths = [sum(c.values()) for c in counts]
    avg = (sum(lengths) / len(lengths)) or 1
    df = Counter(t for c in counts for t in c)
    scored = []
    for i, c in enumerate(counts):
        s = 0.0
        for t in set(tokens(query)):
            if t in c:
                idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * c[t] * 2.5 / (c[t] + 1.5 * (0.25 + 0.75 * lengths[i] / avg))
        if s > 0:
            scored.append((s, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [{"passage": i, "score": round(s, 3), "text": docs[i]} for s, i in scored[:k]]
