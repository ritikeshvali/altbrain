"""Structure-aware chunking.

v1 cut every document into 1500-character windows. On runbooks that splits an
error code from its fix. Here a chunk follows the document's own sections: code
blocks and tables are never cut unless one is larger than a whole chunk, and
every chunk carries its title and heading path so it makes sense on its own.
"""
import hashlib
import re
from dataclasses import dataclass, field

MAX_CHARS = 1800
MIN_CHARS = 350

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_NOISE = re.compile(r"^\s*(:::|\[!INCLUDE|<!--.*-->\s*$)", re.IGNORECASE)
_INLINE_INCLUDE = re.compile(r"\[!INCLUDE\s*\[([^\]]*)\]\([^)]*\)\]", re.IGNORECASE)
_BOILERPLATE = {"related content", "next step", "next steps"}


@dataclass
class Chunk:
    id: str
    source: str
    title: str
    heading: str
    body: str
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        """What gets embedded and indexed: context line first, then the body."""
        context = " > ".join(p for p in (self.title, self.heading) if p)
        return f"{context}\n\n{self.body}" if context else self.body


def _front_matter(text: str) -> tuple[str, str]:
    if not text.startswith("---"):
        return "", text
    end = text.find("\n---", 3)
    if end == -1:
        return "", text
    # Front matter starts with a "key:" line. A plain "---" rule at the top is just text.
    if not re.match(r"---[ \t]*\n[\w.-]+:", text):
        return "", text
    title = re.search(r"^title:\s*(.+)$", text[3:end], re.MULTILINE)
    body_start = text.find("\n", end + 1)
    return (title.group(1).strip().strip("\"'") if title else ""), text[body_start + 1:]


def _blocks(text: str):
    """Yield (kind, text) where kind is heading, code, table or para."""
    para: list[str] = []
    lines = text.splitlines()
    i = 0

    def flush():
        if para:
            kind = "table" if para[0].lstrip().startswith("|") else "para"
            yield_text = "\n".join(para).strip("\n")
            para.clear()
            return kind, yield_text
        return None

    while i < len(lines):
        line = _INLINE_INCLUDE.sub(r"\1", lines[i])
        if fence := _FENCE.match(line):
            if done := flush():
                yield done
            code = [line]
            i += 1
            while i < len(lines):
                code.append(lines[i])
                if lines[i].strip().startswith(fence.group(1)):
                    break
                i += 1
            yield "code", "\n".join(code)
        elif _HEADING.match(line):
            if done := flush():
                yield done
            yield "heading", line
        elif not line.strip():
            if done := flush():
                yield done
        elif not _NOISE.match(line):
            is_row = line.lstrip().startswith("|")
            if para and is_row != para[0].lstrip().startswith("|"):
                yield flush()
            para.append(line)
        i += 1
    if done := flush():
        yield done


def _split_large(kind: str, text: str, limit: int) -> list[str]:
    """Split one oversized block on line boundaries, repeating table headers and fences."""
    if len(text) <= limit:
        return [text]
    lines = text.splitlines()
    head, tail = [], []
    if kind == "table" and len(lines) > 2:
        head, lines = lines[:2], lines[2:]
    elif kind == "code" and len(lines) > 2:
        head, tail, lines = lines[:1], lines[-1:], lines[1:-1]
    # A single line can still be longer than the limit (minified JSON, PDF text).
    lines = [ln[j:j + limit] for ln in lines for j in range(0, max(len(ln), 1), limit)]
    parts, cur, size = [], [], 0
    for ln in lines:
        if cur and size + len(ln) > limit:
            parts.append("\n".join(head + cur + tail))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        parts.append("\n".join(head + cur + tail))
    return parts


def chunk_document(text: str, source: str, max_chars: int = MAX_CHARS,
                   min_chars: int = MIN_CHARS, skip_boilerplate: bool = False) -> list[Chunk]:
    """skip_boilerplate drops "Related content" and "Next steps". Only the bundled docs use it:
    in someone's own notes those sections can be the point."""
    title, body = _front_matter(text)
    path: list[tuple[int, str]] = []
    pieces: list[tuple[str, str]] = []   # (heading path, body)
    cur: list[str] = []
    cur_heading = ""
    has_content = False
    skip_level = 0
    empty: tuple[int, str] | None = None   # last heading, while nothing has followed it

    def heading_path() -> str:
        return " > ".join(h for _, h in path)

    def keep_empty_heading():
        """A heading with nothing under it is the content (a to-do list, for example)."""
        nonlocal has_content, empty
        if empty and not has_content:
            cur.append(empty[1])
            has_content = True
        empty = None

    def flush():
        nonlocal cur, has_content
        if has_content:
            pieces.append((cur_heading, "\n\n".join(cur).strip()))
        cur, has_content = [], False

    blocks = list(_blocks(body))
    h1s = [b for k, b in blocks if k == "heading" and b.startswith("# ")]
    for kind, block in blocks:
        if kind == "heading":
            level, name = len(_HEADING.match(block).group(1)), _HEADING.match(block).group(2)
            if skip_level and level > skip_level:
                continue
            skip_level = level if skip_boilerplate and name.lower() in _BOILERPLATE else 0
            if skip_level:
                continue
            if level == 1 and not title and len(h1s) == 1:   # with several, none of them names the file
                title = name
            if empty and empty[0] >= level:   # a sibling follows, so that heading had no content
                keep_empty_heading()
            # Small neighbouring sections share a chunk; bigger ones start a new one.
            if len("\n\n".join(cur)) >= min_chars:
                flush()
            while path and path[-1][0] >= level:
                path.pop()
            if level > 1 or (name != title and not skip_boilerplate):
                path.append((level, name))
            if not has_content:
                cur, cur_heading = [], heading_path()
            else:
                cur.append(block)
            empty = None if has_content else (level, block)
            continue
        if skip_level:
            continue
        for part in _split_large(kind, block, max_chars):
            if has_content and len("\n\n".join(cur)) + len(part) > max_chars:
                flush()
                cur_heading = heading_path()
            cur.append(part)
            has_content, empty = True, None
    keep_empty_heading()
    flush()

    chunks = []
    for i, (heading, piece) in enumerate(pieces):
        # Same document and position gives the same id, so re-ingesting overwrites.
        cid = hashlib.sha1(f"{source}#{i}".encode()).hexdigest()[:10]
        chunks.append(Chunk(cid, source, title, heading, piece, {"index": i}))
    return chunks


def fixed_window_chunks(text: str, source: str, size: int = 1500, overlap: int = 300) -> list[Chunk]:
    """The v1 chunker, kept only as the eval baseline."""
    out, start, i = [], 0, 0
    while start < len(text):
        end = start + size
        piece = text[start:end]
        if end < len(text):
            cut = max(piece.rfind("."), piece.rfind("\n"))
            if cut > size // 2:
                piece, end = piece[:cut + 1], start + cut + 1
        out.append(Chunk(hashlib.sha1(f"v1{source}#{i}".encode()).hexdigest()[:10],
                         source, "", "", piece.strip(), {"index": i}))
        start, i = end - overlap, i + 1
        if end >= len(text):
            break
    return out
