"""What every OCR model's output becomes: a list of blocks per page, rendered
to markdown the same way whatever the model."""
from __future__ import annotations

import html as htmllib
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

BLOCK_TYPES = ("heading", "text", "list_item", "table", "formula", "code", "picture",
               "caption", "footnote", "page_header", "page_footer", "page_number", "other")


@dataclass
class Block:
    type: str
    text: str = ""
    # x0, y0, x1, y1 as fractions of the page (0-1 from its top-left corner),
    # or None for a model that gives no positions
    bbox: tuple[float, float, float, float] | None = None
    level: int | None = None         # heading: 1 is the document's title
    html: str | None = None          # table: with its merged cells
    label: str | None = None         # picture: what it shows, e.g. "stamp"

    def to_json(self) -> dict:
        out: dict = {"type": self.type}
        if self.level is not None:
            out["level"] = self.level
        out["bbox"] = [round(v, 4) for v in self.bbox] if self.bbox else None
        out["text"] = self.text
        if self.html is not None:
            out["html"] = self.html
        if self.label is not None:
            out["label"] = self.label
        return out


# ------------------------------------------------------------- tables --

@dataclass
class Cell:
    text: str
    header: bool = False
    row: int = 0
    col: int = 0
    rowspan: int = 1
    colspan: int = 1


@dataclass
class Table:
    cells: list[Cell] = field(default_factory=list)

    @property
    def size(self) -> tuple[int, int]:
        return (max((c.row + c.rowspan for c in self.cells), default=0),
                max((c.col + c.colspan for c in self.cells), default=0))

    @property
    def merged(self) -> bool:
        return any(c.rowspan > 1 or c.colspan > 1 for c in self.cells)

    def to_html(self) -> str:
        rows, _ = self.size
        out = ["<table>"]
        for r in range(rows):
            tds = []
            for c in sorted((c for c in self.cells if c.row == r), key=lambda c: c.col):
                tag = "th" if c.header else "td"
                span = (f' rowspan="{c.rowspan}"' if c.rowspan > 1 else "") + \
                    (f' colspan="{c.colspan}"' if c.colspan > 1 else "")
                tds.append(f"<{tag}{span}>{htmllib.escape(c.text, quote=False)}</{tag}>"
                           .replace("\n", "<br>"))
            out.append("<tr>" + "".join(tds) + "</tr>")
        return "\n".join([*out, "</table>"])

    def to_markdown(self) -> str:
        """A pipe table; a merged cell's text sits in its top-left corner."""
        rows, cols = self.size
        if not rows or not cols:
            return ""
        grid = [[""] * cols for _ in range(rows)]
        for c in self.cells:
            grid[c.row][c.col] = c.text.replace("|", "\\|").replace("\n", "<br>").strip()
        lines = ["| " + " | ".join(r) + " |" for r in grid]
        return "\n".join([lines[0], "|" + " --- |" * cols, *lines[1:]])

    @classmethod
    def from_grid(cls, rows: list[list[Cell | None]]) -> "Table":
        """Cells placed on a grid in which a merged cell's object repeats."""
        seen: dict[int, Cell] = {}
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                if cell is None:
                    continue
                if id(cell) not in seen:
                    seen[id(cell)] = cell
                    cell.row, cell.col, cell.rowspan, cell.colspan = r, c, 1, 1
                else:
                    cell.rowspan = max(cell.rowspan, r - cell.row + 1)
                    cell.colspan = max(cell.colspan, c - cell.col + 1)
        return cls(list(seen.values()))

    @classmethod
    def from_otsl(cls, body: str, clean=lambda s: s.strip()) -> "Table":
        """OTSL (Docling): ``<fcel/>`` a cell, ``<ched/>``/``<rhed/>`` a column
        / row header, ``<srow/>`` a section row, ``<ecel/>`` an empty cell,
        ``<lcel/>``/``<ucel/>``/``<xcel/>`` part of the cell to the left /
        above / both, ``<nl/>`` the end of a row."""
        rows: list[list[Cell | None]] = [[]]
        parts = re.split(r"<(fcel|ecel|ched|rhed|srow|lcel|ucel|xcel|nl)\s*/>", body)
        for tag, text in zip(parts[1::2], parts[2::2]):
            row, r = rows[-1], len(rows) - 1
            c = len(row)
            if tag == "nl":
                rows.append([])
            elif tag in ("fcel", "ched", "rhed", "srow"):
                row.append(Cell(clean(text), header=tag != "fcel"))
            elif tag == "ecel":
                row.append(Cell(""))
            else:
                left = row[c - 1] if tag in ("lcel", "xcel") and c else None
                above = rows[r - 1][c] if tag in ("ucel", "xcel") and r and c < len(rows[r - 1]) \
                    else None
                row.append(above or left or Cell(""))
        return cls.from_grid([r for r in rows if r])

    @classmethod
    def from_html(cls, text: str) -> "Table":
        p = _HtmlTable()
        p.feed(text)
        p.close()
        rows: list[list[Cell | None]] = []
        for r, cells in enumerate(p.rows):
            while len(rows) <= r:
                rows.append([])
            c = 0
            for cell, rs, cs in cells:
                while c < len(rows[r]) and rows[r][c] is not None:
                    c += 1
                for rr in range(r, r + rs):
                    while len(rows) <= rr:
                        rows.append([])
                    row = rows[rr]
                    row.extend([None] * (c + cs - len(row)))
                    row[c:c + cs] = [cell] * cs
                c += cs
        return cls.from_grid(rows)


class _HtmlTable(HTMLParser):
    """The cells of the first-level table: ``rows[r] = [(Cell, rowspan, colspan)]``."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[Cell, int, int]]] = []
        self._cell: Cell | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            self._cell = Cell("", header=tag == "th")
            self.rows[-1].append((self._cell, _span(a.get("rowspan")), _span(a.get("colspan"))))
        elif tag == "br" and self._cell is not None:
            self._cell.text += "\n"

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._cell.text = self._cell.text.strip()
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.text += data


def _span(v: str | None) -> int:
    return min(max(int(v), 1), 200) if v and v.strip().isdigit() else 1


def table_block(table: Table, bbox=None) -> Block:
    return Block("table", table.to_markdown(), bbox, html=table.to_html())


# ----------------------------------------------------------- markdown --

_HTML_TABLE = re.compile(r"<table\b.*?(?:</table>|\Z)", re.S | re.I)
_PIPE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def to_markdown(blocks: list[Block]) -> str:
    out: list[str] = []
    prev = None
    for b in blocks:
        t = b.text.strip()
        if b.type == "table":
            # a pipe table can't merge cells; markdown takes the HTML as it is
            md = b.html if b.html and re.search(r"\b(row|col)span=", b.html) else t
        elif not t:
            continue
        elif b.type == "heading":
            md = "#" * min(max(b.level or 2, 1), 6) + " " + " ".join(t.split())
        elif b.type == "list_item":
            md = t if re.match(r"(?:[-*+•]|\(?\w{1,3}[.)])\s", t) else f"- {t}"
        elif b.type == "formula":
            md = f"$$\n{t}\n$$"
        elif b.type == "code":
            md = f"```\n{t}\n```"
        else:
            md = t
        if not md:
            continue
        # list items stay one list
        tight = prev == "list_item" and b.type == "list_item"
        out.append(("\n" if tight else "\n\n") + md if out else md)
        prev = b.type
    return "".join(out)


def from_markdown(text: str) -> list[Block]:
    """Blocks of a model that answers in markdown (no positions)."""
    out: list[Block] = []
    pos = 0
    for m in _HTML_TABLE.finditer(text):
        out += _md_lines(text[pos:m.start()])
        out.append(table_block(Table.from_html(m.group())))
        pos = m.end()
    return out + _md_lines(text[pos:])


def _md_lines(text: str) -> list[Block]:
    out: list[Block] = []
    para: list[str] = []

    def flush():
        if para:
            out.append(Block("text", "\n".join(para)))
            para.clear()

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line, s = lines[i], lines[i].strip()
        fence = re.match(r"(```+|~~~+)", s)
        math = s.startswith(("$$", "\\["))
        head = re.match(r"(#{1,6})\s+(.*?)\s*#*$", s)
        if not s:
            flush()
        elif fence or math:
            flush()
            mark = fence.group(1) if fence else ("$$" if s.startswith("$$") else "\\]")
            first = s[len(fence.group(1)):] if fence else s[2:]
            body = [] if fence else [first]
            closed = not fence and first.rstrip().endswith(mark)
            while not closed and i + 1 < len(lines):
                i += 1
                closed = lines[i].strip().startswith(mark) if fence else \
                    lines[i].rstrip().endswith(mark)
                if not (fence and closed):
                    body.append(lines[i])
            joined = "\n".join(body).strip()
            if math:
                joined = joined.removesuffix(mark).strip()
            out.append(Block("code" if fence else "formula", joined))
        elif head:
            flush()
            out.append(Block("heading", head.group(2), level=len(head.group(1))))
        elif s.startswith("|") and i + 1 < len(lines) and _PIPE_RULE.match(lines[i + 1]):
            flush()
            rows = [s]
            i += 1                                  # the |---| rule
            while i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
                i += 1
                rows.append(lines[i].strip())
            grid = [[Cell(c.strip().replace("\\|", "|"), header=r == 0)
                     for c in re.split(r"(?<!\\)\|", row.strip().strip("|"))]
                    for r, row in enumerate(rows)]
            out.append(table_block(Table.from_grid(grid)))
        elif re.match(r"(?:[-*+•]|\d{1,3}[.)])\s+\S", s):
            flush()
            out.append(Block("list_item", re.sub(r"^[-*+•]\s+", "", s)))
        else:
            para.append(line.strip())
        i += 1
    flush()
    return out


# ------------------------------------------------------- loop trimming --

def trim_loop(text: str, longest: int = 2000) -> tuple[str, bool]:
    """Cut a model's endless repetition off the end of its output, keeping
    one copy. A loop is a tail that repeats the same unit (up to ``longest``
    characters) at least three times; the last copy may be cut anywhere."""
    text = text.rstrip()
    n = len(text)
    for unit in range(1, min(longest, n // 3) + 1):
        same = 0                    # characters that repeat the one a unit before
        while same < n - unit and text[n - 1 - same] == text[n - 1 - same - unit]:
            same += 1
        if same >= max(2 * unit, 60):
            cut = n - same
            # the loop may start mid-word (its first copy joined onto the text
            # before it): keep up to the end of that line or word
            if cut and not text[cut - 1].isspace():
                rest = text[cut:cut + unit]
                m = re.search(r"\n", rest) or re.search(r"\s", rest)
                cut += m.start() if m else 0
            return text[:cut].rstrip(), True
    return text, False
