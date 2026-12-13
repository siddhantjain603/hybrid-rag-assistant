"""Load the custom gold set and BEIR SciFact into one shape."""

import csv
import io
import json
import ssl
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import truststore

from backend.app.core.parent_child import ChildChunk, ParentChunk
from backend.app.core.store import ChunkStore

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    gold_count: int
    # Returns the gold item indexes covered by one retrieved (source, text) pair.
    covers: Callable[[str, str], set[int]]


def _normalize(text: str) -> str:
    return " ".join(text.split())


def evidence_matcher(evidence: list[dict]) -> Callable[[str, str], set[int]]:
    spans = [(item["source"], _normalize(item["span"])) for item in evidence]

    def covers(source: str, text: str) -> set[int]:
        body = _normalize(text)
        name = Path(source).name
        return {i for i, (src, span) in enumerate(spans) if name == src and span in body}

    return covers


def read_gold(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def custom_queries(path: str | Path, split: str) -> list[Query]:
    """Answerable questions of one split. Unanswerable ones have no retrieval target."""
    return [
        Query(row["id"], row["question"], len(row["evidence"]), evidence_matcher(row["evidence"]))
        for row in read_gold(path)
        if row["split"] == split and row["evidence"]
    ]


def download_scifact(cache_dir: str | Path) -> Path:
    """Download and unpack SciFact once."""
    cache_dir = Path(cache_dir)
    target = cache_dir / "scifact"

    if not (target / "corpus.jsonl").exists():
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Verify with the operating system's certificate store. On Windows this also
        # fetches intermediate certificates the server does not send.
        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

        with urlopen(SCIFACT_URL, timeout=120, context=context) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))

        archive.extractall(cache_dir)

    return target


def load_scifact(folder: str | Path, split: str) -> tuple[ChunkStore, list[Query]]:
    """One chunk per abstract. Dev is the BEIR train qrels, test is the test qrels."""
    folder = Path(folder)
    children, parents = [], []

    for line in (folder / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        doc_id = str(row["_id"])
        text = f"{row.get('title', '')}\n{row['text']}".strip()
        tokens = len(text.split())  # whitespace estimate, used only for context budgeting
        common = {"doc_id": doc_id, "source": doc_id, "heading_path": (), "text": text}
        common |= {"token_count": tokens, "char_start": 0, "char_end": len(text)}
        children.append(ChildChunk(chunk_id=doc_id, parent_id=f"p{doc_id}", **common))
        parents.append(ParentChunk(parent_id=f"p{doc_id}", **common))

    qrels_name = "test" if split == "test" else "train"
    relevant: dict[str, list[str]] = {}

    with (folder / "qrels" / f"{qrels_name}.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant.setdefault(row["query-id"], []).append(row["corpus-id"])

    texts = {}

    for line in (folder / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        texts[str(row["_id"])] = row["text"]

    def matcher(doc_ids: list[str]) -> Callable[[str, str], set[int]]:
        return lambda source, _text: {i for i, d in enumerate(doc_ids) if d == source}

    queries = [Query(qid, texts[qid], len(ids), matcher(ids)) for qid, ids in relevant.items()]

    return ChunkStore(children, parents=parents, corpus_hash=f"scifact-{len(children)}"), queries
