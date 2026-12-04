"""Read the POC troubleshooting guides and their declared metadata."""

import re
from dataclasses import dataclass
from pathlib import Path

_METADATA = re.compile(
    r"^\*\*Document ID:\*\*\s*(?P<id>[^|]+?)\s*\|\s*"
    r"\*\*Issue type:\*\*\s*(?P<issue>[^|]+?)\s*\|\s*"
    r"\*\*Version:\*\*\s*(?P<version>\S+)\s*$",
    re.MULTILINE,
)
_REQUIRED_GUIDES = {
    "01_CrashLoopBackOff",
    "02_ImagePullBackOff",
    "03_OOMKilled",
    "04_Pending_Pod",
    "05_Deployment_Failure",
}
_README_METADATA = re.compile(
    r"^\|\s*(platform|scope|content_type)\s*\|\s*([^|]+?)\s*\|\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    issue_type: str
    version: str
    source: str
    platform: str
    scope: str
    content_type: str
    text: str


def load_documents(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise ValueError(f"Knowledge-base directory does not exist: {directory}")
    paths = sorted(directory.glob("[0-9][0-9]_*"))
    missing = _REQUIRED_GUIDES - {path.name for path in paths}
    if missing:
        raise ValueError(f"Missing troubleshooting guides: {', '.join(sorted(missing))}")
    readme = (directory / "README").read_text(encoding="utf-8")
    metadata_rows = _README_METADATA.findall(readme)
    shared_metadata = {key: value.strip() for key, value in metadata_rows}
    if (
        len(metadata_rows) != 3
        or set(shared_metadata) != {"platform", "scope", "content_type"}
        or not all(shared_metadata.values())
    ):
        raise ValueError("README has missing or duplicate shared metadata")

    documents = []
    seen_ids: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Guide is not a regular file: {path}")
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if not lines or not lines[0].startswith("# ") or not lines[0][2:].strip():
            raise ValueError(f"Guide has no title: {path}")
        metadata = _METADATA.search(text)
        if metadata is None:
            raise ValueError(f"Guide has missing or invalid metadata: {path}")
        document_id = metadata.group("id").strip()
        issue_type = metadata.group("issue").strip()
        version = metadata.group("version").strip()
        if not document_id or not issue_type or document_id in seen_ids:
            raise ValueError(f"Guide has empty or duplicate metadata: {path}")
        seen_ids.add(document_id)
        documents.append(
            Document(
                document_id=document_id,
                title=lines[0][2:].strip(),
                issue_type=issue_type,
                version=version,
                source=f"knowledge_base/{path.name}",
                platform=shared_metadata["platform"],
                scope=shared_metadata["scope"],
                content_type=shared_metadata["content_type"],
                text=text,
            )
        )
    return documents
