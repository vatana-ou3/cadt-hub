"""Boolean retrieval over the inverted index: AND, OR, NOT, ( ), "phrases",
field filters (course:, lecturer:, type:, term:, contributor:, module:, title:)
and implicit AND between adjacent terms.

  query    := or
  or       := and ("OR" and)*
  and      := not (["AND"] not)*
  not      := ("NOT" | "-") not | atom
  atom     := "(" or ")" | PHRASE | FIELD | WORD

Results are document sets, computed with the textbook merge algorithms on
sorted postings: AND intersects the shortest lists first, and NOT inside an
AND is a set difference, so it never materialises the complement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from cadthub.index.inverted_index import FieldIndex, LexicalIndex

OPERATORS = {"AND", "OR", "NOT"}
FIELDS = {"course", "lecturer", "type", "term", "contributor", "module", "title"}
TYPE_ALIASES = {
    "slides": {"pptx", "ppt"}, "notebook": {"ipynb"}, "video": {"mp4", "flv"},
    "sheet": {"xlsx", "csv"}, "page": {"moodle-page"}, "doc": {"docx"},
}


class QuerySyntaxError(ValueError):
    pass


# --- sorted-list merges ----------------------------------------------------------

def intersect(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def union(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def difference(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out = []
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


# --- lexer ---------------------------------------------------------------------

@dataclass
class Tok:
    kind: str          # LPAREN RPAREN OP WORD PHRASE FIELD
    value: str
    field: str | None = None


def lex(query: str) -> list[Tok]:
    toks: list[Tok] = []
    i, n = 0, len(query)

    def read_quoted(start: int) -> tuple[str, int]:
        end = query.find('"', start + 1)
        if end < 0:
            return query[start + 1:], n          # forgive a missing closing quote
        return query[start + 1:end], end + 1

    while i < n:
        ch = query[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            toks.append(Tok("LPAREN" if ch == "(" else "RPAREN", ch))
            i += 1
        elif ch == '"':
            text, i = read_quoted(i)
            toks.append(Tok("PHRASE", text))
        else:
            j = i
            while j < n and not query[j].isspace() and query[j] not in '()"':
                j += 1
            word = query[i:j]
            name, sep, value = word.partition(":")
            if sep and name.lower() in FIELDS:
                if not value and j < n and query[j] == '"':
                    value, j = read_quoted(j)
                if not value:
                    raise QuerySyntaxError(f"empty value for {name}:")
                toks.append(Tok("FIELD", value, name.lower()))
            elif word in OPERATORS:
                toks.append(Tok("OP", word))
            elif word.startswith("-") and len(word) > 1:
                toks.append(Tok("OP", "NOT"))
                toks.append(Tok("WORD", word[1:]))
            else:
                toks.append(Tok("WORD", word))
            i = j
    return toks


# --- AST -----------------------------------------------------------------------

@dataclass
class Context:
    index: LexicalIndex
    universe: list[int]
    terms: set[str] = field(default_factory=set)        # positive body terms, for snippets
    phrase_chunks: set[int] = field(default_factory=set)  # chunks where a positive phrase matched
    ignored: list[str] = field(default_factory=list)    # words dropped as stop-words
    leaves: int = 0                                      # word/phrase/field leaves evaluated


class Node:
    def eval(self, ctx: Context, negated: bool = False) -> list[int]:
        raise NotImplementedError


def _docs_of(index: LexicalIndex, chunk_ids) -> list[int]:
    return sorted({index.chunk_doc[c] for c in chunk_ids})


def _phrase_items(fi: FieldIndex, seq: list[tuple[str, int]]) -> list[int]:
    """Items (chunks or docs) where the terms of seq occur at the same relative offsets."""
    plist = [fi.postings.get(t) for t, _ in seq]
    if any(p is None for p in plist):
        return []
    candidates = list(plist[0].ids)
    for p in plist[1:]:
        candidates = intersect(candidates, list(p.ids))
    if len(seq) == 1:
        return candidates
    rows = [{item: k for k, item in enumerate(p.ids)} for p in plist]
    base = seq[0][1]
    out = []
    for item in candidates:
        starts = set(plist[0].positions(rows[0][item]))
        for (_, pos), p, row in zip(seq[1:], plist[1:], rows[1:]):
            gap = pos - base
            starts &= {x - gap for x in p.positions(row[item])}
            if not starts:
                break
        if starts:
            out.append(item)
    return out


@dataclass
class Phrase(Node):
    text: str

    def eval(self, ctx: Context, negated: bool = False) -> list[int]:
        ctx.leaves += 1
        seq = ctx.index.analyzer.analyze(self.text)
        if not seq:                                  # only stop-words: no constraint
            ctx.ignored.append(self.text)
            return ctx.universe
        chunks = _phrase_items(ctx.index.body, seq)
        if not negated:
            ctx.terms.update(t for t, _ in seq)
            if len(seq) > 1:
                ctx.phrase_chunks.update(chunks)
        return union(_docs_of(ctx.index, chunks), _phrase_items(ctx.index.meta, seq))


@dataclass
class Word(Node):
    text: str

    def eval(self, ctx: Context, negated: bool = False) -> list[int]:
        # "chi-square" or "t-test" tokenise into several terms: treat as a phrase
        return Phrase(self.text).eval(ctx, negated)


@dataclass
class Field(Node):
    name: str
    value: str

    def eval(self, ctx: Context, negated: bool = False) -> list[int]:
        ctx.leaves += 1
        v = self.value.lower()
        test = {
            "course": lambda d: v in (d["course_title"] or "").lower() or v in (d["course_name"] or "").lower(),
            "lecturer": lambda d: any(v in name.lower() for name in d["lecturers"] or []),
            "type": lambda d: d["file_type"] in TYPE_ALIASES.get(v, {v}),
            "term": lambda d: (d["term"] or "").lower().startswith(v),
            "contributor": lambda d: v in [c.lower() for c in d["contributors"] or []],
            "module": lambda d: (d["module_type"] or "").lower() == v,
            "title": lambda d: v in (d["title"] or "").lower(),
        }[self.name]
        return [i for i, d in enumerate(ctx.index.docs) if test(d)]


@dataclass
class Not(Node):
    child: Node

    def eval(self, ctx: Context, negated: bool = False) -> list[int]:
        return difference(ctx.universe, self.child.eval(ctx, not negated))


@dataclass
class And(Node):
    children: list[Node]

    def eval(self, ctx: Context, negated: bool = False) -> list[int]:
        pos = [c.eval(ctx, negated) for c in self.children if not isinstance(c, Not)]
        neg = [c.child.eval(ctx, not negated) for c in self.children if isinstance(c, Not)]
        if not pos:
            pos = [ctx.universe]
        pos.sort(key=len)                            # shortest postings first
        result = pos[0]
        for p in pos[1:]:
            if not result:
                break
            result = intersect(result, p)
        for n in neg:
            result = difference(result, n)
        return result


@dataclass
class Or(Node):
    children: list[Node]

    def eval(self, ctx: Context, negated: bool = False) -> list[int]:
        result: list[int] = []
        for c in self.children:
            result = union(result, c.eval(ctx, negated))
        return result


# --- parser --------------------------------------------------------------------

class _Parser:
    def __init__(self, toks: list[Tok]):
        self.toks = toks
        self.i = 0

    def peek(self) -> Tok | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self) -> Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def parse(self) -> Node:
        if not self.toks:
            raise QuerySyntaxError("empty query")
        node = self.or_()
        if self.peek() is not None:
            raise QuerySyntaxError(f"unexpected '{self.peek().value}'")
        return node

    def or_(self) -> Node:
        children = [self.and_()]
        while (t := self.peek()) and t.kind == "OP" and t.value == "OR":
            self.take()
            children.append(self.and_())
        return children[0] if len(children) == 1 else Or(children)

    def and_(self) -> Node:
        children = [self.not_()]
        while (t := self.peek()) and not (t.kind == "RPAREN" or (t.kind == "OP" and t.value == "OR")):
            if t.kind == "OP" and t.value == "AND":
                self.take()
            children.append(self.not_())
        return children[0] if len(children) == 1 else And(children)

    def not_(self) -> Node:
        t = self.peek()
        if t and t.kind == "OP" and t.value == "NOT":
            self.take()
            return Not(self.not_())
        return self.atom()

    def atom(self) -> Node:
        t = self.peek()
        if t is None:
            raise QuerySyntaxError("query ends where a term was expected")
        self.take()
        if t.kind == "LPAREN":
            node = self.or_()
            if (r := self.peek()) is None or r.kind != "RPAREN":
                raise QuerySyntaxError("missing ')'")
            self.take()
            return node
        if t.kind == "PHRASE":
            return Phrase(t.value)
        if t.kind == "FIELD":
            return Field(t.field, t.value)
        if t.kind == "WORD":
            return Word(t.value)
        raise QuerySyntaxError(f"unexpected '{t.value}'")


def parse(query: str) -> Node:
    return _Parser(lex(query)).parse()


# --- public API ----------------------------------------------------------------

@dataclass
class BooleanResult:
    query: str
    docs: list[int]                    # matching document numbers (unranked, sorted)
    terms: set[str]                    # positive terms (for snippets / highlighting)
    phrase_chunks: set[int]            # passages containing a positive phrase
    ignored: list[str]


def search(index: LexicalIndex, query: str) -> BooleanResult:
    ctx = Context(index, universe=list(range(len(index.docs))))
    docs = parse(query).eval(ctx)
    if ctx.leaves == len(ctx.ignored):   # nothing but stop-words: no meaningful constraint
        docs = []
    return BooleanResult(query, docs, ctx.terms, ctx.phrase_chunks, ctx.ignored)


def matching_chunks(index: LexicalIndex, doc: int, terms: set[str],
                    prefer: set[int] = frozenset()) -> list[tuple[int, float]]:
    """[(chunk number, weight)] for one document, best first. Chunks in `prefer`
    (where a quoted phrase matched) come first; then occurrences weighted by
    log(N/df), so a rare term ("chi") outweighs a common one ("squar")."""
    n = index.body.n
    hits: dict[int, float] = {}
    for t in terms:
        p = index.body.postings.get(t)
        if p is None:
            continue
        w = math.log(n / p.df)
        for k, c in enumerate(p.ids):
            if index.chunk_doc[c] == doc:
                hits[c] = hits.get(c, 0.0) + p.tfs[k] * w
    return sorted(hits.items(), key=lambda kv: (kv[0] not in prefer, -kv[1], kv[0]))
