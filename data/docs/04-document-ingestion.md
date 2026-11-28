# Document Ingestion for RAG

## Purpose

Document ingestion converts raw files into a consistent representation that can be processed by a retrieval system.

The ingestion pipeline determines what information is available to downstream retrieval. Errors at this stage can persist throughout the system.

## Typical Pipeline

1. Discover supported files.
2. Extract text and metadata.
3. Normalize encoding and whitespace.
4. Identify document structure.
5. Validate extracted content.
6. Assign stable document identifiers.
7. Pass documents to the chunking stage.

## Supported Formats

Common formats include Markdown, PDF, HTML, DOCX, and plain text.

Each format has different extraction challenges. PDFs may contain scanned pages, multi-column layouts, tables, headers, and footers. Text extraction alone does not guarantee that the original reading order is preserved.

Scanned PDFs require OCR before their text can be indexed.

## Metadata

Useful document metadata includes:

- Document identifier
- Source filename or URI
- Document title
- Section heading
- Creation or modification date
- Access-control information
- Document version

Metadata supports filtering, traceability, and source attribution.

## Stable Identifiers

A document identifier should remain stable when the document is processed repeatedly without a meaningful identity change.

A hash of a normalized relative file path can provide a deterministic identifier. A content hash serves a different purpose: detecting changes in document content.

Do not confuse document identity with document version.

## Incremental Ingestion

Reprocessing an entire corpus after every small update can waste time.

An incremental pipeline can compare content hashes and process only new or modified documents. Removed documents must also be detected so stale vectors do not remain searchable.

## Data Quality Checks

Useful validation checks include:

- Empty extraction results
- Duplicate documents
- Unexpectedly short content
- Invalid character encoding
- Missing metadata
- Extraction failures
- Unsupported file types

## Practical Example

A company policy repository may contain Markdown documents and PDFs. An ingestion pipeline extracts text, records each source path, calculates a content hash, and sends the normalized content to a chunker.

## Key Takeaway

Reliable retrieval begins with reliable ingestion. Poor extraction and missing provenance cannot be repaired merely by changing the embedding model.
