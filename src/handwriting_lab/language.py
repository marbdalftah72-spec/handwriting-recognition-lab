"""Language layer: edit distance, lexicon correction, beam decoding."""
from __future__ import annotations

from .validation import ValidationError, require_positive_int, validate_word

DEFAULT_LEXICON = (
    "hello world handwriting recognition lab character stroke sample "
    "template digit letter word sentence reading writing pen ink paper "
    "machine learning model data training testing accuracy error report "
    "science computer program python research experiment result system "
    "language text image signal feature vector distance nearest centroid"
).split()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[len(b)]


def edit_operations(a: str, b: str) -> list[str]:
    """A simple alignment summary: matches / substitutions / indels count."""
    # Full backtrace for transparency in teaching contexts.
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            ops.append("match" if a[i - 1] == b[j - 1]
                       else f"substitute {a[i-1]}->{b[j-1]}")
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(f"delete {a[i-1]}")
            i -= 1
        else:
            ops.append(f"insert {b[j-1]}")
            j -= 1
    return list(reversed(ops))


class Lexicon:
    def __init__(self, words=None):
        self.words = sorted({w.lower() for w in (words or DEFAULT_LEXICON)})
        if not self.words:
            raise ValidationError("lexicon must not be empty")

    def __contains__(self, word: str) -> bool:
        return word.lower() in self.words

    def __len__(self) -> int:
        return len(self.words)

    def suggest(self, word: str, max_distance: int = 2,
                limit: int = 5) -> list[tuple[str, int]]:
        validate_word(word)
        require_positive_int(limit, "limit", 1000)
        scored = [(w, levenshtein(word.lower(), w)) for w in self.words]
        scored = [(w, d) for w, d in scored if d <= max_distance]
        scored.sort(key=lambda kv: (kv[1], abs(len(kv[0]) - len(word)), kv[0]))
        return scored[:limit]

    def correct(self, word: str, max_distance: int = 2) -> str:
        validate_word(word)
        if word.lower() in self:
            return word.lower()
        suggestions = self.suggest(word, max_distance=max_distance, limit=1)
        return suggestions[0][0] if suggestions else word

    def correct_sentence(self, text: str, max_distance: int = 2) -> str:
        return " ".join(self.correct(w, max_distance) if w.isalpha() else w
                        for w in text.split())


def decode_word(candidates: list[list[tuple[str, float]]],
                lexicon: Lexicon | None = None, beam_width: int = 8) -> dict:
    """Beam-search the best word from per-position (char, score) lists.

    Lower candidate scores are better (distances).  When a lexicon is given,
    complete words in the lexicon receive a bonus.
    """
    if not candidates:
        raise ValidationError("candidates must not be empty")
    require_positive_int(beam_width, "beam_width", 512)
    beam: list[tuple[str, float]] = [("", 0.0)]
    for position in candidates:
        if not position:
            raise ValidationError("each position needs at least one candidate")
        expanded = [(word + char, score + cost)
                    for word, score in beam for char, cost in position]
        expanded.sort(key=lambda kv: kv[1])
        beam = expanded[:beam_width]
    if lexicon is not None:
        beam = [(w, s - (0.5 if w.lower() in lexicon else 0.0)) for w, s in beam]
        beam.sort(key=lambda kv: kv[1])
    best_word, best_score = beam[0]
    return {"word": best_word, "score": best_score,
            "alternatives": [{"word": w, "score": s} for w, s in beam]}
