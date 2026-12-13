---
title: Document Conversion
description: Document conversion features
icon: material/file-document
---

# Document Conversion

AgentPool provides document conversion capabilities to transform various document formats (PDFs, Office documents, HTML, etc.)
into markdown text that can be processed by language models.

## Overview

The conversion system:

- Converts PDF, Office documents, spreadsheets, HTML, CSV and text locally, with no API keys
- Can add remote OCR and document-AI services (Mistral, Azure, LlamaParse, DataLab, ...)
- Handles local files, remote paths (s3://, https://, ...) and raw content
- Runs conversions off the event loop

## Usage

### Through Conversation Manager

Documents can be added to an agent's context:

```python
# Add document from path
await agent.conversation.add_context_from_path(
    "document.pdf",
    convert_to_md=True  # Enable markdown conversion
)

# Add raw text
agent.conversation.add_context_message(text, source="notes.txt")
```

### Automatic Conversion

When passing paths to `Agent.run()`, documents are automatically converted if needed:

```python
# Will convert PDF if model doesn't support it directly
await agent.run(Path("document.pdf"))

# Multiple inputs
await agent.run(
    "Analyze this document:",
    Path("document.pdf"),
    "And compare it with:",
    Path("other.docx")
)
```

## Configuration

Document conversion is configured globally in the manifest's `conversion` section; the
converters come from [docler-rs](https://github.com/phil65/docler-rs). A document goes to the
first converter in `providers` that supports its MIME type.

Without `providers`, the local converters are used: they run in-process (pure Rust, no API keys)
and cover PDF (`unpdf`), Office documents (`undoc`), OpenDocument and Excel spreadsheets
(`calamine`), HTML (`html`), CSV/TSV (`csv`) and plain text / Markdown (`text`). An empty list
disables conversion.

```yaml
conversion:
  max_size: 10485760  # bytes; larger documents are refused
  providers:
    - type: unpdf
    - type: undoc
    - type: csv
      delimiter: semicolon
```

For tables, invoices and statements, `pdf_layout` gives plain text that keeps the layout of the
page, with columns lined up by spaces: Markdown converters lose empty cells and merged headers
there. Columns of prose stay side by side, so `unpdf` remains the default:

```yaml
conversion:
  providers:
    - type: pdf_layout
    - type: undoc
```

Scanned PDFs need OCR. `hybrid` classifies each page locally and sends only the pages without
a text layer to a remote OCR converter (here Mistral, which reads `MISTRAL_API_KEY`):

```yaml
conversion:
  providers:
    - type: hybrid
      text:
        type: unpdf
      ocr:
        type: mistral
    - type: undoc
```

`router` picks a converter by MIME pattern, for example to send spreadsheets to `calamine`
before the Office converter gets them:

```yaml
conversion:
  providers:
    - type: router
      routes:
        - pattern: "application/vnd.oasis.opendocument.spreadsheet"
          converter:
            type: calamine
        - pattern: "application/*"
          converter:
            type: undoc
```

Documents with pages (PDF pages, slides, sheets, page breaks) are converted with page markers
such as `<!-- docler:page_break {"next_page":2} -->` (with the sheet or slide name); documents
without (HTML, text, CSV) are plain markdown. Images are not extracted, since the markdown is
meant for a model.

The same converter configs are used by toolsets that convert documents (for example the
`file_access` toolset's `conversion` option).

The read tool returns a converted document whole only up to its size budget (about 12,000
tokens). A larger one is cut at a line boundary, with a note giving the document's size and how
to read on with `line` and `limit`; the page markers show where each page starts.

## Upgrading from docler

Up to 2.20, conversion used the Python [docler](https://github.com/phil65/docler) package.
docler-rs replaces it; the `conversion` section changed as follows.

- **No `providers`** now means the local converters (PDF, Office, spreadsheets, HTML, CSV,
  text): conversion is on by default. Before, it meant no converters. `providers: []` turns
  conversion off.
- **`default_provider` is gone**: it was never read. The order of `providers` decides, the first
  converter that supports a document's MIME type converts it.
- **The `markitdown` extra is gone**: the local converters need no extra.
- **Converter errors in the read tool's config** (a bad provider config) now fail at startup
  instead of silently disabling conversion.

| docler `type` | docler-rs replacement |
|---|---|
| `markitdown` | drop `providers` (the local converters), or list `unpdf`, `undoc`, `calamine`, `html`, `csv`, `text` |
| `mistral`, `llamaparse`, `azure`, `datalab`, `upstage` | the same `type` |
| `docling_remote` | `docling_serve` |
| `marker` (local) | `datalab` (Marker as Datalab's hosted API); there is no local Marker |
| `docling` (local) | `docling_serve` against a docling-serve instance; there is no in-process Docling |
| `llm` | none: send the PDF to the model directly (models that read PDFs do this natively) |
| `aggregated` | `router` with MIME patterns, or just the order of `providers` |

Fields that changed in the converters that kept their `type`:

- `languages` and `page_range` are gone from every converter.
- `azure`: `additional_features` is now `features`.
- `datalab`: `max_pages` is gone.
- `llamaparse`: `skip_diagonal_text` is gone.
- `upstage`: `base64_categories` is gone.
- `docling_serve` (was `docling_remote`) keeps `endpoint`, `api_key`, `ocr_engine` and
  `do_table_structure`, adds `do_ocr` and `image_export_mode`; the other options are gone.

```yaml title="Before (docler, no longer valid)"
conversion:
  default_provider: markitdown
  providers:
    - type: markitdown
    - type: mistral
      languages: ["en"]
```

```yaml title="After: local converters first, Mistral OCR for what they don't take"
conversion:
  providers:
    - type: unpdf
    - type: undoc
    - type: calamine
    - type: html
    - type: csv
    - type: text
    - type: mistral
```

To OCR only the scanned pages of PDFs, use `hybrid` (see above).

/// mknodes
{{ "agentpool_config.converters.ConversionConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", as_listitem=False, wrapped_in="conversion", header_level=3) }}
///

## Available Converters

Remote converters read their API key from the environment unless `api_key` is set.

/// mknodes
{{ "docler_rs.config.ConverterConfig" | config_union_table }}
///

/// mknodes
{{ "docler_rs.config.ConverterConfig" | union_to_markdown(display_mode="yaml", header_style="pymdownx", header_level=3, wrapped_in="providers") }}
///
