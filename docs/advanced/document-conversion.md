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
