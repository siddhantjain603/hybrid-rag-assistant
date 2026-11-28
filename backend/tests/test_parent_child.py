from backend.app.core.corpus import CorpusDocument
from backend.app.core.parent_child import build_parent_child_chunks


def create_test_document() -> CorpusDocument:
    text = "# Retrieval\n\n" + " ".join(f"token{i}" for i in range(1500))

    return CorpusDocument(
        doc_id="test-doc",
        source="retrieval.md",
        text=text,
    )


def test_parent_child_chunks_are_created():
    document = create_test_document()

    parents, children = build_parent_child_chunks(
        document,
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    assert parents
    assert children


def test_every_child_has_exactly_one_existing_parent():
    document = create_test_document()

    parents, children = build_parent_child_chunks(
        document,
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    parent_map = {parent.parent_id: parent for parent in parents}

    for child in children:
        assert child.parent_id in parent_map


def test_parent_text_contains_its_child_text():
    document = create_test_document()

    parents, children = build_parent_child_chunks(
        document,
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    parent_map = {parent.parent_id: parent for parent in parents}

    for child in children:
        parent = parent_map[child.parent_id]
        assert child.text in parent.text


def test_parent_and_child_token_limits():
    document = create_test_document()

    parents, children = build_parent_child_chunks(
        document,
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    assert all(0 < parent.token_count <= 120 for parent in parents)
    assert all(0 < child.token_count <= 40 for child in children)


def test_chunk_ids_are_unique():
    document = create_test_document()

    parents, children = build_parent_child_chunks(
        document,
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    parent_ids = [parent.parent_id for parent in parents]
    child_ids = [child.chunk_id for child in children]

    assert len(parent_ids) == len(set(parent_ids))
    assert len(child_ids) == len(set(child_ids))


def test_child_metadata_matches_parent():
    document = create_test_document()

    parents, children = build_parent_child_chunks(
        document,
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    parent_map = {parent.parent_id: parent for parent in parents}

    for child in children:
        parent = parent_map[child.parent_id]

        assert child.doc_id == parent.doc_id
        assert child.source == parent.source
        assert child.heading_path == parent.heading_path


def test_invalid_chunk_configuration():
    document = create_test_document()

    try:
        build_parent_child_chunks(
            document,
            parent_max_tokens=40,
            child_max_tokens=120,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid chunk sizes")
