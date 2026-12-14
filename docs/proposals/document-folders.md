# Proposal: converted documents as a folder

Status: plan, not started (2026-12-14). Background: the tests with docler-rs 0.7.0 noted below.

## Problem

The `read` tool of native agents converts documents (PDF, Office, ...) to Markdown and returns it.

- **Scans come back empty.** A scanned PDF gives only
  `<!-- docler:page_break {"next_page":1} -->`: the agent isn't told that the page is a picture.
- **Images are dropped** (`images=False` in `ConversionManager._convert`).
- **Reading on converts again.** A long document is cut, with the note to read on with `line=`;
  each of those calls converts the whole document. With OCR (`hybrid`, `mistral`, ...) each one is
  paid for again.

## Idea

The first `read` of a document writes the result to a temp folder in the agent's environment and
says where it is. The agent explores it with what it has (`read`, grep, bash): it reads on in the
text, and looks at the images it thinks are necessary. No new tool, no new parameter.

```text
[start of the text, or all of it when it is short]

Converted: /tmp/agentpool-docs-x7k2/report-3f2a91bc/
  document.md   42 pages, 1,900 lines; read on with line=412
  img-0.png ... img-5.jpg   6 images from the document
  p7.png, p12.png   pages without text (scans or drawings), as images
```

## Design

- **Content**: `document.md` and the images, as `Document.export_dir` lays them out (flat, so that
  the image links in the text work).
- **Page images** only for PDF pages without text (nothing left without image links and
  whitespace), at most 50, with a time limit. Not for every page: rendering takes some 10 ms for
  most pages, but seconds for some
  ([unpdf#46](https://github.com/iyulab/unpdf/issues/46)). For other pages (forms, diagrams) the
  agent runs `docler-rs render`.
- **When**: if the text was cut, or there are images. A short text document stays as it is today.
- **Where**: a folder per agent, below it one per document.
    - Local environments: `tempfile.TemporaryDirectory` (readable by the user only, removed with
      the agent).
    - Remote ones: `/tmp/agentpool-docs-<random>` through `env.get_fs()`, removed on close as far
      as possible.
    - None for a tool with a custom filesystem, and for environments whose filesystem shows paths
      that commands don't see (Docker's shared folder, a local `root_path`).
    - If writing fails: the text alone, as today.
- **Again**: folders are found by the hash of the file's content and the converter settings, so a
  second `read` converts nothing, also with `line` / `limit`. Parallel reads of one document
  convert it once (a lock per document). A folder the agent deleted is made again.
- **Models without image input** (`supports_vision`) get no page images, but the note which pages
  have no text.
- **Config**: `conversion.export: true`, to turn the folder off.

## Where in the code

- `ConversionManager.convert_document()` returning the `Document`, and a key of its settings
  (API keys are masked in `model_dump_json()`, and must stay out of it).
- A small class for the folders (create, find, remove), held by `BaseAgent` and closed in its
  `__aexit__`: tools have no lifecycle of their own.
- `ReadTool._convert` / `_limit_markdown`: the note, and reading from the folder.

## Tests

Long document (cut, read on in `document.md`), short one (unchanged), images, a scan, second read
without a conversion (counting converter), changed file, parallel reads, read-only environment,
folder removed on close, a sandbox's filesystem, `export: false`.

## Later

Related, undecided: a virtual environment (bashkit for commands, Monty for Python, one shared
filesystem) with `docler-rs` as a command. The agent would then convert and render by itself, and the
folder in `read` would only be a shortcut. Tested with bashkit 0.24: the command works, host folders
can be mounted, but fsspec filesystems can't be mounted from Python.
