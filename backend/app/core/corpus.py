from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class CorpusDocument:
    doc_id: str
    source: str
    text: str


def load_corpus(docs_dir: str | Path) -> list[CorpusDocument]:
    """Load all non-empty Markdown documents from a directory."""
    docs_path = Path(docs_dir)

    if not docs_path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {docs_path}")

    documents: list[CorpusDocument] = []

    for file_path in sorted(docs_path.rglob("*.md")):
        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        source = file_path.relative_to(docs_path).as_posix()
        doc_id = sha256(source.encode("utf-8")).hexdigest()[:16]

        documents.append(
            CorpusDocument(
                doc_id=doc_id,
                source=source,
                text=text,
            )
        )

    return documents


def compute_corpus_hash(documents: list[CorpusDocument]) -> str:
    """Generate a deterministic hash from document paths and contents."""
    hasher = sha256()

    for document in sorted(documents, key=lambda item: item.source):
        hasher.update(document.source.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(document.text.encode("utf-8"))
        hasher.update(b"\0")

    return hasher.hexdigest()
