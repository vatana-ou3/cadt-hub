"""Dense (embedding) index over the same passages as the lexical index.

Each passage is embedded with a local sentence-transformers model, plus one
"title card" per document (title, file name, course, lecturer), so a document
whose name matches the query can be found even if no passage does: the dense
counterpart of the lexical title boost. Vectors are L2-normalised and searched
with a FAISS inner-product (= cosine) index. Nothing is sent to any API.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from cadthub import config
from cadthub.index.inverted_index import LexicalIndex, meta_text

# Windows without developer mode can't symlink in the HF cache; it copies instead. Harmless, so don't warn.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# model -> (query prefix, passage prefix), as each model was trained
MODELS = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
}
# bge-small: 33M parameters, ~35 ms/passage on CPU (~6 min for the collection), clear
# relevant/irrelevant separation in a probe. English-only: Khmer passages embed poorly.
# The multilingual e5-small is supported (set CADTHUB_DENSE_MODEL) but is 3x slower.
DEFAULT_MODEL = os.environ.get("CADTHUB_DENSE_MODEL", "BAAI/bge-small-en-v1.5")
MAX_SEQ_LEN = 256          # tokens; passages are ~300 words, so the tail of long passages is cut
BATCH = 32


def _slug(model: str) -> str:
    # the full id, so "org-a/small" and "org-b/small" never share a file
    return model.replace("/", "--")


def index_path(model: str):
    return config.INDEX_DIR / f"dense-{_slug(model)}.npz"


@lru_cache(maxsize=2)
def load_model(model: str):
    from sentence_transformers import SentenceTransformer   # heavy import, only when needed

    m = SentenceTransformer(model, device="cpu")
    m.max_seq_length = MAX_SEQ_LEN
    return m


def encode(model: str, texts: list[str], kind: str, log=None) -> np.ndarray:
    q_prefix, p_prefix = MODELS.get(model, ("", ""))
    prefix = q_prefix if kind == "query" else p_prefix
    m = load_model(model)
    out = []
    for start in range(0, len(texts), 512):
        out.append(m.encode([prefix + t for t in texts[start:start + 512]], batch_size=BATCH,
                            normalize_embeddings=True, convert_to_numpy=True).astype(np.float32))
        if log:
            log(f"  embedded {min(start + 512, len(texts))}/{len(texts)}")
    return np.vstack(out) if out else np.zeros((0, 0), dtype=np.float32)


@dataclass
class DenseIndex:
    model: str
    chunk_vecs: np.ndarray        # (n_chunks, d), row i = index.chunk_ids[i]
    meta_vecs: np.ndarray         # (n_docs, d), row j = index.docs[j]
    chunk_ids: list[str]
    doc_ids: list[str]

    @classmethod
    def build(cls, lex: LexicalIndex, model: str = DEFAULT_MODEL, log=print) -> "DenseIndex":
        t0 = time.time()
        with config.CHUNKS_JSONL.open(encoding="utf-8") as f:
            text = {c["chunk_id"]: c["text"] for c in map(json.loads, f)}
        chunks = [text[cid] for cid in lex.chunk_ids]
        log(f"[embed] {model}: {len(chunks)} passages + {len(lex.docs)} title cards")
        chunk_vecs = encode(model, chunks, "passage", log)
        meta_vecs = encode(model, [meta_text(d) for d in lex.docs], "passage")
        log(f"[embed] done in {time.time() - t0:.0f}s")
        return cls(model, chunk_vecs, meta_vecs, list(lex.chunk_ids), [d["doc_id"] for d in lex.docs])

    def save(self) -> None:
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(index_path(self.model), chunk_vecs=self.chunk_vecs, meta_vecs=self.meta_vecs,
                            chunk_ids=np.array(self.chunk_ids), doc_ids=np.array(self.doc_ids),
                            model=np.array(self.model))

    @classmethod
    def load(cls, model: str = DEFAULT_MODEL) -> "DenseIndex":
        path = index_path(model)
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run `python -m cadthub embed` first")
        z = np.load(path, allow_pickle=False)
        return cls(str(z["model"]), z["chunk_vecs"], z["meta_vecs"], z["chunk_ids"].tolist(), z["doc_ids"].tolist())

    def check(self, lex: LexicalIndex) -> None:
        if self.chunk_ids != list(lex.chunk_ids) or self.doc_ids != [d["doc_id"] for d in lex.docs]:
            raise RuntimeError("dense index is out of date with the lexical index: run `python -m cadthub embed`")

    @property
    def faiss(self):
        if not hasattr(self, "_faiss"):
            import faiss

            idx = faiss.IndexFlatIP(self.chunk_vecs.shape[1])
            idx.add(self.chunk_vecs)
            self._faiss = idx
        return self._faiss

    def query_vec(self, query: str) -> np.ndarray:
        return encode(self.model, [query], "query")[0]

    def scores(self, query: str, top_passages: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        """(passage similarities for the top passages, others 0; title-card similarity per doc)."""
        q = self.query_vec(query)
        sims, ids = self.faiss.search(q[None, :], min(top_passages, len(self.chunk_ids)))
        chunk_scores = np.zeros(len(self.chunk_ids), dtype=np.float32)
        valid = ids[0] >= 0
        chunk_scores[ids[0][valid]] = np.maximum(sims[0][valid], 1e-6)   # keep retrieved passages > 0
        return chunk_scores, self.meta_vecs @ q
