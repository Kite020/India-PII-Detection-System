"""
extractors.py
=============
Turn an object (bytes + name) into scannable text. The first version could only
read plain text files; real S3 buckets also hold Office documents, PDFs and
archives, which Macie inspects too.

    text-like   .txt .csv .tsv .json .md .log .xml .html .yaml .yml .ini .cfg .conf .sql .env ...
    .docx       paragraphs, tables, headers/footers (stdlib only)
    .xlsx       shared + inline strings and numeric cells (stdlib only)
    .pdf        via ``pypdf`` when installed
    .zip        each supported member is scanned as ``archive.zip!inner/path``

All limits are enforced to stop zip bombs / giant files from exhausting memory.
"""

from __future__ import annotations
import html
import io
import posixpath
import re
import zipfile

TEXT_EXTS = {".txt", ".csv", ".tsv", ".json", ".md", ".log", ".xml", ".html", ".htm", ".yaml", ".yml",
             ".ini", ".cfg", ".conf", ".sql", ".env", ".properties", ".jsonl", ".ndjson", ".rtf"}
DOC_EXTS = {".docx", ".xlsx", ".pdf"}
ARCHIVE_EXTS = {".zip"}
SUPPORTED_EXTENSIONS = TEXT_EXTS | DOC_EXTS | ARCHIVE_EXTS

MAX_ARCHIVE_MEMBERS = 500
MAX_MEMBER_BYTES = 25 * 1024 * 1024
MAX_ARCHIVE_TOTAL = 200 * 1024 * 1024
MAX_PDF_PAGES = 400


class ExtractionError(Exception):
    """The object cannot be turned into text (reason is shown in the coverage report)."""


def extension(name: str) -> str:
    base = posixpath.basename(name)
    return posixpath.splitext(base)[1].lower()


def is_supported(name: str) -> bool:
    return extension(name) in SUPPORTED_EXTENSIONS


def decode_text(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="ignore")
    if b"\x00" in data[:4096]:
        raise ExtractionError("binary content")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="ignore")


def _xml_text(xml: str) -> str:
    xml = re.sub(r"</w:p>|</w:tr>|<w:br\s*/?>|</row>", "\n", xml)
    xml = re.sub(r"<w:tab\s*/?>|</w:tc>|</c>", "\t", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def _docx(data: bytes) -> str:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise ExtractionError("corrupt .docx") from e
    parts = []
    for name in zf.namelist():
        if re.match(r"word/(document|header\d*|footer\d*|footnotes|endnotes)\.xml$", name):
            if zf.getinfo(name).file_size > MAX_MEMBER_BYTES:
                raise ExtractionError("document part exceeds size limit")
            parts.append(_xml_text(zf.read(name).decode("utf-8", errors="ignore")))
    if not parts:
        raise ExtractionError("no readable text in .docx")
    return "\n".join(parts)


def _xlsx(data: bytes) -> str:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise ExtractionError("corrupt .xlsx") from e
    shared: list[str] = []
    if "xl/sharedStrings.xml" in zf.namelist():
        if zf.getinfo("xl/sharedStrings.xml").file_size > MAX_MEMBER_BYTES:
            raise ExtractionError("sharedStrings exceeds size limit")
        xml = zf.read("xl/sharedStrings.xml").decode("utf-8", errors="ignore")
        for si in re.findall(r"<si\b[^>]*>(.*?)</si>", xml, re.S):
            shared.append(html.unescape("".join(re.findall(r"<t\b[^>]*>(.*?)</t>", si, re.S))))
    out = []
    for name in sorted(n for n in zf.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)):
        if zf.getinfo(name).file_size > MAX_MEMBER_BYTES:
            raise ExtractionError("worksheet exceeds size limit")
        xml = zf.read(name).decode("utf-8", errors="ignore")
        for row in re.findall(r"<row\b[^>]*>(.*?)</row>", xml, re.S):
            cells = []
            for attrs, body in re.findall(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
                v = re.search(r"<v>(.*?)</v>", body or "", re.S)
                if 't="s"' in attrs and v:
                    i = int(v.group(1))
                    cells.append(shared[i] if i < len(shared) else "")
                elif "<is>" in (body or ""):
                    cells.append(html.unescape("".join(re.findall(r"<t\b[^>]*>(.*?)</t>", body, re.S))))
                elif v:
                    cells.append(_plain_number(v.group(1)))
            out.append("\t".join(cells))
    if not out:
        raise ExtractionError("no readable cells in .xlsx")
    return "\n".join(out)


def _plain_number(s: str) -> str:
    """Excel stores 783412905612 as '783412905612' but sometimes as '7.83412905612E11'."""
    if re.fullmatch(r"-?\d+(\.\d+)?[eE][+-]?\d+", s):
        try:
            from decimal import Decimal
            return format(Decimal(s), "f").rstrip("0").rstrip(".") if "." in format(Decimal(s), "f") else format(Decimal(s), "f")
        except Exception:
            return s
    return s


def _pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ExtractionError("PDF support needs the 'pypdf' package") from e
    try:
        reader = PdfReader(io.BytesIO(data))
        if getattr(reader, "is_encrypted", False):
            raise ExtractionError("encrypted PDF")
        pages = reader.pages[:MAX_PDF_PAGES]
        return "\n".join((p.extract_text() or "") for p in pages)
    except ExtractionError:
        raise
    except Exception as e:
        raise ExtractionError(f"unreadable PDF ({type(e).__name__})") from e


def extract_text(name: str, data: bytes) -> str:
    ext = extension(name)
    if ext == ".docx":
        return _docx(data)
    if ext == ".xlsx":
        return _xlsx(data)
    if ext == ".pdf":
        return _pdf(data)
    if ext in TEXT_EXTS:
        text = decode_text(data)
        if ext == ".rtf":
            text = re.sub(r"\\'[0-9a-f]{2}|\\[a-z]+-?\d* ?|[{}]", " ", text)
        return text
    raise ExtractionError(f"unsupported format ({ext or 'no extension'})")


def extract_documents(name: str, data: bytes) -> list[tuple[str, str]]:
    """-> [(display_name, text), ...]. Archives expand into several documents."""
    if extension(name) != ".zip":
        return [(name, extract_text(name, data))]
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise ExtractionError("corrupt archive") from e
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > MAX_ARCHIVE_MEMBERS:
        raise ExtractionError(f"archive has more than {MAX_ARCHIVE_MEMBERS} members")
    if sum(i.file_size for i in infos) > MAX_ARCHIVE_TOTAL:
        raise ExtractionError("archive expands beyond the size limit")
    docs = []
    for i in infos:
        inner = posixpath.normpath(i.filename.replace("\\", "/"))
        if inner.startswith("..") or inner.startswith("/") or not is_supported(inner) or extension(inner) == ".zip":
            continue
        if i.file_size > MAX_MEMBER_BYTES:
            continue
        try:
            docs.append((f"{name}!{inner}", extract_text(inner, zf.read(i))))
        except ExtractionError:
            continue
    if not docs:
        raise ExtractionError("archive contains no supported files")
    return docs
