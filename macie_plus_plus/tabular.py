"""
tabular.py
==========
Column-header context for delimited text (CSV / TSV / pipe / semicolon, and the tab-joined rows
that the XLSX extractor produces).

A value inside a column called ``policy_no`` is far more informative than the 60 characters of
text around it - in a CSV those characters are the *neighbouring cells*. Amazon Macie reads
column names for the same reason. ``header_resolver(text)`` returns a function mapping a
character offset to the normalised header of the column that offset falls in (or None).

Segments are separated by blank lines, so every sheet of a workbook keeps its own header.
"""

from __future__ import annotations
import bisect
import re

_DELIMS = [",", "\t", "|", ";"]
_MAX_SCAN_LINES = 60


def normalize_header(h: str) -> str:
    h = h.strip().strip("\"'` ")
    h = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", h)           # camelCase -> camel Case
    h = re.sub(r"[_\-./\\:]+", " ", h)
    return re.sub(r"\s+", " ", h).strip().lower()


_GENERIC_HEADER = re.compile(
    r"^(?:(?:c|col|column|field|var|f|x|unnamed|attr|attribute)[ :]*\d*|\d+|value|values|data|number|num|id|code|ref|text|string|"
    r"[a-z])$")


def is_generic_header(h: str | None) -> bool:
    """True for names that carry no meaning ('c3', 'column 2', 'unnamed: 4', 'value', 'id')."""
    return (not h) or bool(_GENERIC_HEADER.match(h.strip().lower()))


def _split_fields(line: str, delim: str) -> list[tuple[int, int]]:
    """[(start, end)] of each field in the line, honouring double quotes."""
    out, start, inq = [], 0, False
    for i, ch in enumerate(line):
        if ch == '"':
            inq = not inq
        elif ch == delim and not inq:
            out.append((start, i))
            start = i + 1
    out.append((start, len(line)))
    return out


def _looks_like_header(cells: list[str]) -> bool:
    if len(cells) < 2:
        return False
    texty = sum(1 for c in cells if re.search(r"[A-Za-z]{2,}", c))
    numeric = sum(1 for c in cells if re.fullmatch(r"[\d\s.,+\-()/]+", c.strip()) and c.strip())
    return texty >= max(1, len(cells) // 2) and numeric <= len(cells) // 3


class _Segment:
    __slots__ = ("delim", "headers", "first", "last", "has_header")

    def __init__(self, delim, headers, first, last, has_header):
        self.delim, self.headers, self.first, self.last = delim, headers, first, last
        self.has_header = has_header

    @property
    def n_rows(self) -> int:
        return self.last - self.first + (0 if self.has_header else 1)


def header_resolver(text: str):
    """-> callable(offset) -> str | None, or None when the text is not tabular."""
    if len(text) < 20 or "\n" not in text:
        return None
    lines, starts, pos = text.split("\n"), [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    # segments = runs of non-blank lines
    segs: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip():
            j = i
            while j + 1 < len(lines) and lines[j + 1].strip():
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    built: list[_Segment] = []
    for a, b in segs:
        if b - a < 2:
            continue
        sample = lines[a:min(b + 1, a + _MAX_SCAN_LINES)]
        best = None
        for d in _DELIMS:
            counts = [len(_split_fields(l, d)) for l in sample]
            if counts[0] >= 2:
                agree = sum(1 for c in counts if c == counts[0]) / len(counts)
                if agree >= 0.7 and (best is None or counts[0] > best[1]):
                    best = (d, counts[0])
        if not best:
            continue
        d = best[0]
        fields = _split_fields(lines[a], d)
        cells = [lines[a][s:e] for s, e in fields]
        if _looks_like_header(cells):
            built.append(_Segment(d, [normalize_header(c) for c in cells], a, b, True))
        else:                                         # headerless table: columns still identify cells
            built.append(_Segment(d, [None] * len(fields), a, b, False))
    if not built:
        return None
    seg_first = [s.first for s in built]

    def locate(offset: int):
        """-> (segment index, column index, header or None, rows in the table) or None."""
        li = bisect.bisect_right(starts, offset) - 1
        if li < 0:
            return None
        k = bisect.bisect_right(seg_first, li) - 1
        if k < 0:
            return None
        seg = built[k]
        if li > seg.last or (seg.has_header and li == seg.first):
            return None
        col = lines[li][:offset - starts[li]]
        idx, inq = 0, False
        for ch in col:
            if ch == '"':
                inq = not inq
            elif ch == seg.delim and not inq:
                idx += 1
        hdr = seg.headers[idx] if idx < len(seg.headers) and seg.headers[idx] else None
        return k, idx, hdr, seg.n_rows

    def resolve(offset: int):
        loc = locate(offset)
        return loc[2] if loc else None

    resolve.locate = locate
    return resolve
