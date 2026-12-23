"""Turn an uploaded file into text, or say plainly why we can't."""
from pathlib import Path

SUPPORTED = (".pdf", ".docx", ".txt", ".md")


class Unsupported(ValueError):
    """The file type is not handled."""


class Unreadable(ValueError):
    """The type is fine, but no text could be read."""


def _pdf(path: Path) -> str:
    from pypdf import PdfReader
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def _docx(path: Path) -> str:
    """Headings become markdown headings, so the chunker can follow them. Tables are kept in place."""
    import docx
    from docx.table import Table
    out = []
    for item in docx.Document(str(path)).iter_inner_content():
        if isinstance(item, Table):
            rows = ["| " + " | ".join(c.text.strip().replace("\n", " ") for c in r.cells) + " |" for r in item.rows]
            if rows:
                rows.insert(1, "|" + "---|" * len(item.columns))
            out.append("\n".join(rows))
        elif item.text.strip():
            style = (item.style.name or "") if item.style else ""
            level = style.removeprefix("Heading ") if style.startswith("Heading ") else ""
            out.append(f"{'#' * min(int(level) + 1, 6)} {item.text}" if level.isdigit() else item.text)
    return "\n\n".join(out)


def extract_text(path: str | Path) -> str:
    path = Path(path)
    kind = path.suffix.lower()
    if kind not in SUPPORTED:
        raise Unsupported(f"{kind or 'This file type'} is not supported. Use {', '.join(s[1:].upper() for s in SUPPORTED)}.")
    try:
        if kind == ".pdf":
            text = _pdf(path)
        elif kind == ".docx":
            text = _docx(path)
        else:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
    except Exception as e:   # the parsers raise many different types on damaged files
        raise Unreadable(f"Could not read the file: {type(e).__name__}.") from e
    if not text.strip():
        raise Unreadable("No text found. A scanned PDF needs OCR first." if kind == ".pdf" else "The file has no text.")
    return text
