"""Split guides into bounded, section-aware passages."""

import hashlib
import re
from dataclasses import dataclass

from .documents import Document

_HEADING = re.compile(r"^##\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    issue_type: str
    version: str
    source: str
    platform: str
    scope: str
    content_type: str
    section: str
    content: str


def _parts(text: str, max_chars: int) -> list[str]:
    parts = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind("\n\n", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = remaining.rfind("\n", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def chunk_document(document: Document, *, max_chars: int = 1000) -> list[Chunk]:
    if type(max_chars) is not int or max_chars < 100:
        raise ValueError("max_chars must be an integer of at least 100")
    sections: list[tuple[str, list[str]]] = []
    fenced = False
    for line in document.text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        heading = _HEADING.match(line) if not fenced else None
        if heading:
            sections.append((heading.group(1), []))
        elif sections:
            sections[-1][1].append(line)
    if fenced:
        raise ValueError(f"Unclosed code fence in {document.source}")
    if not sections:
        raise ValueError(f"Guide has no sections: {document.source}")

    chunks = []
    for section_index, (section, lines) in enumerate(sections):
        body = "\n".join(lines).strip()
        if not body:
            raise ValueError(f"Empty section {section!r} in {document.source}")
        for part_index, content in enumerate(_parts(body, max_chars)):
            identity = f"{document.document_id}\0{section_index}\0{part_index}"
            chunks.append(
                Chunk(
                    chunk_id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                    document_id=document.document_id,
                    title=document.title,
                    issue_type=document.issue_type,
                    version=document.version,
                    source=document.source,
                    platform=document.platform,
                    scope=document.scope,
                    content_type=document.content_type,
                    section=section,
                    content=content,
                )
            )
    return chunks
