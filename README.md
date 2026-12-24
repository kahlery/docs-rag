# docs-rag

Ask questions about your own `.md`, `.txt` and `.pdf` files and get answers whose citations are checked against the
files. Everything except the final answer runs locally: a small ONNX embedding model, and one SQLite file for chunks,
vectors and full-text search. The repository includes a labelled evaluation set, so each design choice can be measured.

```mermaid
flowchart LR
    files[md, txt, pdf] --> load[load text, headings, pages] --> chunk[chunk into offsets]
    chunk --> embed[embed] --> db[(SQLite: chunks, vectors, FTS5)]
    question --> search[vector / BM25 / hybrid] --> llm[Claude with citations]
    db --> search
    llm --> verify[compare each quote with the file] --> answer[answer or refusal]
    files --> verify
```

## Quickstart

Needs [uv](https://docs.astral.sh/uv/). The first run downloads the embedding model (64 MB) to a temporary folder; set
`FASTEMBED_CACHE_PATH` to keep it elsewhere.

```bash
uv sync
uv run docs-rag index eval/corpus          # any folder; run it again after changes
uv run docs-rag search "The lamp on my device is violet. Can I unplug it?"
```

`ask` sends the retrieved chunks to the Claude API, which is billed, and needs credentials:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run docs-rag ask "How long is the warranty for the gateway?"
```

The model is `claude-opus-5-6` unless you pass `--model`. Other options: `--chunker fixed:800:150`,
`--embedder fastembed:MODEL`, `--mode bm25`, `-k 10`, `--db PATH`.

## Evaluation

The sample corpus in `eval/corpus` is the handbook and product documentation of a **fictional company**: 19 short files,
two of them PDFs. `eval/questions.jsonl` has 56 questions: 16 worded like the text, 22 paraphrased with other words, 6
that need two passages, and 12 that the documents do not answer.

A label is a quoted passage of a source file, not a chunk id, so chunkers can be compared. A passage counts as found only
if a single chunk contains all of it.

```bash
uv run docs-rag eval --out eval/results.json
```

| chunker | mode | chunks | recall@1 | recall@3 | recall@5 | recall@10 | recall@2000chars | mrr@10 | ndcg@10 | context chars@5 | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed:800:150 | vector | 50 | 0.557 | 0.727 | 0.807 | 0.909 | 0.727 | 0.689 | 0.737 | 3171 | 7.5 | 11.6 |
| fixed:800:150 | bm25 | 50 | 0.523 | 0.591 | 0.625 | 0.727 | 0.591 | 0.591 | 0.617 | 3593 | 0.2 | 0.6 |
| fixed:800:150 | hybrid | 50 | 0.489 | 0.648 | 0.705 | 0.864 | 0.614 | 0.616 | 0.670 | 3491 | 7.8 | 10.3 |
| structure:800 | vector | 93 | 0.648 | 0.841 | 0.898 | 0.932 | 0.875 | 0.792 | 0.813 | 1874 | 10.3 | 14.2 |
| structure:800 | bm25 | 93 | 0.466 | 0.591 | 0.614 | 0.705 | 0.625 | 0.570 | 0.590 | 1908 | 0.2 | 0.9 |
| structure:800 | hybrid | 93 | 0.557 | 0.716 | 0.750 | 0.818 | 0.716 | 0.676 | 0.706 | 1956 | 10.0 | 17.4 |

Embedder: `BAAI/bge-small-en-v1.5`, on an Apple silicon laptop. `recall@2000chars` counts only the leading chunks that
fit into 2,000 characters. The details, including the missed questions, are in
[`eval/results.json`](eval/results.json).

### What the results say

- **Hybrid search did not help.** It is worse than plain vector search with both chunkers. BM25 finds the passage within
  five chunks for only 27% of the paraphrased questions, and rank fusion gives its wrong hits the same weight as the good
  vector hits. This is why the default mode is `vector`. On the six two-passage questions hybrid was the only mode with
  a full recall@5.
- **The question mix decides this.** On the 16 questions worded like the text, all six configurations reach a recall@5 of
  1.0, so those questions do not separate anything. Half of the answerable questions avoid the words of the text on
  purpose, which is hard on BM25. Collections with many part numbers or names may favour hybrid.
- **Structure-aware chunks did better in vector search**, with about 40% less text in the context (1,874 against 3,171
  characters for five chunks). In BM25 the two chunkers are about equal.
- **The sample is small.** One question is worth about 0.023. With structure-aware chunks, vector search beats hybrid at
  recall@5 on 8 questions and loses on 2 (two-sided sign test: p = 0.11). Treat the ranking as a hint, not as proof.
- **Similarity scores cannot detect unanswerable questions.** The best cosine score separates answerable from
  unanswerable questions with an AUC of only 0.61 (0.5 is chance). A score threshold would therefore be a poor way to
  refuse, and refusing is left to the model.
- **Latency is mostly the query embedding.** BM25 alone takes well under a millisecond. The times include only a warm
  model and vary by about half between runs; the other numbers are reproducible.

### Not measured

**The quality of the LLM answers has not been measured, and `ask` has not been run against the live API**, because no API
credential was available during development. The request and response handling is tested with the real SDK against a fake
HTTP transport. With credentials, this command also reports citation validity, refusal accuracy and how often an answer
cites a labelled passage. It makes one billed call per question that retrieves something, so up to 56:

```bash
uv run docs-rag eval --answers --out eval/results.json
```

The questions and the corpus have the same author, and the default mode was picked on the same questions that the table
reports. There is no held-out set.

## Design decisions

- **Chunks are offsets.** A chunk is a start and an end in the source text, so every quote can be traced to an exact
  position, heading and page. For PDFs the source text is the text extracted by pypdf.
- **Two chunkers.** `fixed` cuts overlapping windows. `structure` packs whole paragraphs and never crosses a heading or
  page. Both embed the heading path together with the text.
- **The index knows how it was built.** It stores the chunker, the embedder and the folder. Indexing with other settings
  fails unless you pass `--rebuild`, and searching always uses the stored embedder. An update runs in one transaction
  and embeds only files whose hash changed.
- **Brute-force vector search.** One matrix product is fast enough for the thousands of chunks of a personal collection
  and avoids another dependency.
- **Citations are verified, not trusted.** Claude's citations feature returns character positions. Each one must match
  the current file on disk exactly, otherwise it is dropped. An answer without a verified citation is not shown.
- **Refusing.** The model replies with a fixed marker when the documents lack the answer. If nothing was retrieved, the
  model is not called at all.
- **Documents are untrusted.** Their text is sent only in document blocks, the system prompt says not to follow
  instructions in it, and the model has no tools. Control characters are removed before printing.
- **Protocols at three places:** `Chunker`, `Embedder` and `LLM`. Tests use a hash embedder and a scripted LLM. To add
  a provider, implement `LLM.answer`.

## Limitations

- Verification proves that a quote is in the file, not that it supports the sentence it is attached to.
- Prompt injection is made harder but not impossible: a document can still contain false statements that get quoted.
- No OCR, so scanned PDFs are reported as failed. Tables and columns in PDFs come out as plain lines, and PDF headings
  are not detected.
- Only `#` headings are recognised in Markdown, and text files have to be UTF-8.
- The default embedding model is for English. All vectors are held in memory, which will not suit millions of chunks.

## Development

```bash
uv run pytest          # offline, no model download
uv run ruff check . && uv run ruff format --check .
```

MIT license.
