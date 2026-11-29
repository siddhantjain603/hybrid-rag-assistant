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


def test_parent_character_offsets_match_original_document():
    document = create_test_document()
    parents, _ = build_parent_child_chunks(document)

    assert parents

    for parent in parents:
        extracted_text = document.text[parent.char_start : parent.char_end]

        assert extracted_text == parent.text
        assert 0 <= parent.char_start < parent.char_end <= len(document.text)


def test_child_character_offsets_match_original_document():
    document = create_test_document()
    _, children = build_parent_child_chunks(document)

    assert children

    for child in children:
        extracted_text = document.text[child.char_start : child.char_end]

        assert extracted_text == child.text
        assert 0 <= child.char_start < child.char_end <= len(document.text)


def test_child_offsets_are_within_parent_offsets():
    document = create_test_document()
    parents, children = build_parent_child_chunks(document)

    parent_map = {parent.parent_id: parent for parent in parents}

    for child in children:
        parent = parent_map[child.parent_id]

        assert parent.char_start <= child.char_start
        assert child.char_end <= parent.char_end


def test_parent_contextual_text_includes_heading_and_text():
    document = create_test_document()
    parents, _ = build_parent_child_chunks(document)

    for parent in parents:
        assert parent.contextual_text == (f"{' > '.join(parent.heading_path)}\n{parent.text}")


def test_child_contextual_text_includes_heading_and_text():
    document = create_test_document()
    _, children = build_parent_child_chunks(document)

    for child in children:
        assert child.contextual_text == (f"{' > '.join(child.heading_path)}\n{child.text}")
