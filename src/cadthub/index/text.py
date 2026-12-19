"""Text preprocessing: tokenize -> normalise -> stop-words -> Porter stem.

Positions are counted over the raw token stream *before* stop-word removal,
so a phrase query like "analysis of variance" still matches after "of" is
dropped (the gap of 2 between "analysi" and "varianc" is preserved).
Every step can be switched off for the ablation experiments.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nltk.stem import PorterStemmer

# A token is a run of letters (Khmer included, optionally "c++"/"c#") or a run
# of digits (optionally decimal, "0.05"). Everything else splits, including
# hyphens, underscores and letter/digit boundaries, because course file names
# look like "Lab3-Pointer_Submission" or "Lab05A_Word_Embeddings": they must
# match "lab 3 pointer submission". Queries are tokenised the same way, so
# "chi-square" == "chi square" and "word2vec" still matches as a phrase.
_TOKEN_RE = re.compile(r"[a-zក-៿]+(?:\+\+|#)?|[0-9]+(?:\.[0-9]+)?")
_KHMER_RE = re.compile(r"[ក-៿]")
# Single letters joined by / . & form one acronym: "A/B" == "AB", "Q&A", "I/O", "R&D"
_ACRONYM_RE = re.compile(r"[a-z](?:[/.&][a-z])+\.?")
_EDGE_PUNCT = "()[]{}\"'“”‘’,;:!?"
MAX_WORD_LEN = 60           # whitespace-separated runs longer than this are base64 / hashes / minified code
MAX_TOKEN_LEN = 40
MAX_NUMBER_LEN = 6          # keep 8085, 2024, 0.05; drop long IDs and data dumps

# Corpus boilerplate that is frequent and never what a student searches for
DOMAIN_STOPWORDS = frozenset({
    "http", "https", "www", "com", "org", "html", "pdf",
    "copyright", "rights", "reserved",
})


def _load_stopwords() -> frozenset[str]:
    path = Path(__file__).with_name("stopwords_en.txt")
    words = {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")}
    return frozenset(words | DOMAIN_STOPWORDS)


STOPWORDS = _load_stopwords()
_stemmer = PorterStemmer()


@lru_cache(maxsize=500_000)
def stem(token: str) -> str:
    # Khmer, numbers and code-ish tokens are left as they are
    if _KHMER_RE.search(token) or not token[0].isalpha() or token.endswith(("++", "#")):
        return token
    return _stemmer.stem(token)


@dataclass(frozen=True)
class AnalyzerConfig:
    stem: bool = True
    stopwords: bool = True
    acronyms: bool = True       # join "a/b" -> "ab" (Phase 5 fix for the a/b-testing failure)

    @property
    def key(self) -> str:
        """Used in index file names so ablation variants live side by side."""
        return f"stem{int(self.stem)}-stop{int(self.stopwords)}" + ("" if self.acronyms else "-acr0")


class Analyzer:
    def __init__(self, cfg: AnalyzerConfig = AnalyzerConfig()):
        self.cfg = cfg

    def tokenize(self, text: str) -> list[str]:
        """Lower-cased raw tokens, before stop-word removal and stemming."""
        text = unicodedata.normalize("NFKC", text).lower()
        out = []
        for word in text.split():
            if len(word) > MAX_WORD_LEN:
                continue
            core = word.strip(_EDGE_PUNCT)
            if self.cfg.acronyms and _ACRONYM_RE.fullmatch(core):
                out.append("".join(ch for ch in core if ch.isalpha()))
                continue
            for tok in _TOKEN_RE.findall(word):
                if len(tok) > MAX_TOKEN_LEN:
                    continue
                if len(tok) > MAX_NUMBER_LEN and tok[0].isdigit():
                    continue
                out.append(tok)
        return out

    def term(self, token: str) -> str | None:
        """Normalise one raw token to an index term (None = dropped stop-word)."""
        if self.cfg.stopwords and token in STOPWORDS:
            return None
        return stem(token) if self.cfg.stem else token

    def analyze(self, text: str) -> list[tuple[str, int]]:
        """[(term, position)], positions counted over raw tokens."""
        out = []
        for pos, tok in enumerate(self.tokenize(text)):
            t = self.term(tok)
            if t:
                out.append((t, pos))
        return out

    def terms(self, text: str) -> list[str]:
        return [t for t, _ in self.analyze(text)]
