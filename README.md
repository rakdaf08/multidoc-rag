# Multi-Document PDF RAG Assistant

*English · [Bahasa Indonesia](README.id.md)*

Ask questions across a collection of PDFs and get an answer with the pages it
came from. Retrieval-augmented generation built from parts — pypdf, MiniLM,
FAISS, TinyLlama — with no RAG framework in between, so every stage is visible
and swappable.

> Want to run it? [**RUNBOOK.md**](RUNBOOK.md) is a step-by-step guide covering
> local, Kaggle, and split execution.

![The Streamlit interface answering a question, with the retrieved sources expanded](screenshot.png)

Every answer carries the chunks it came from: filename, page number, and the
similarity score that put each one in the context.

## How it works

```
PDFs ──▶ extract text ──▶ chunk ──▶ embed ──▶ FAISS index
                                                   │
question ──▶ embed ──▶ search top-k ──▶ relevance gate ──▶ prompt ──▶ answer + citations
```

![Pipeline architecture](Flowchart.png)

Each stage is one module in `src/`, callable on its own:

| Stage | Module | What it does |
| --- | --- | --- |
| Extract | `loader.py` | pypdf, one record per page, keeps page numbers for citation |
| Chunk | `chunker.py` | 500-char sliding window, 100-char overlap, snapped to word boundaries |
| Embed | `embedder.py` | all-MiniLM-L6-v2, 384 dimensions |
| Store | `vectorstore.py` | FAISS `IndexFlatIP` over L2-normalised vectors, so inner product is cosine similarity |
| Retrieve | `retriever.py` | top-k chunks with scores and source metadata |
| Generate | `rag_pipeline.py` | relevance gate, context budgeting, TinyLlama, citation formatting |

Two details that matter more than the model choice:

**A relevance gate.** If nothing is retrieved, or the best match scores below
0.3 cosine, the pipeline returns a fixed "not found" answer *without* calling
the LLM. A small model handed irrelevant context will confabulate fluently, and
refusing to answer is the more useful behaviour.

**A context budget.** TinyLlama's window is 2048 tokens. The prompt scaffolding
and the answer allowance are measured first, and the retrieved context is
truncated to whatever is left, so a long retrieval cannot silently push the
question out of the window.

## Results

Indexed on a Kaggle T4 over the full source dataset
(`notebook/rag_pipeline-kaggle.ipynb`, outputs in `outputs/`):

| | |
| --- | --- |
| PDFs indexed | 958 |
| Chunks embedded | 95,727 |
| Vector dimensions | 384 |
| Index type | FAISS `IndexFlatIP` (exact search) |

Retrieval quality on the evaluation questions, as cosine similarity of the
top-ranked chunk (`outputs/evaluation_results.md`):

| Question | Top score |
| --- | --- |
| Main topic of the first document | 0.491 |
| Summarise key points of the collection | 0.468 |
| Information about any technical topic | 0.504 |
| Conclusions or recommendations | 0.593 |
| Data, statistics, or numbers mentioned | 0.588 |
| **mean** | **0.529** |

**What the numbers do and do not say.** Every question retrieves on-topic
pages and the citations point at real content. But a similarity score measures
whether the retrieved chunk resembles the question, not whether the answer is
correct — this corpus has no ground-truth answers, so there is no accuracy
figure here, and none should be inferred.

**Answer quality is the limitation, and it moved.** Before chunks were snapped
to word boundaries, the system answered "what is the main topic?" with *"the
main topic discussed in the documents is the relevance of documents"*. After,
the same question returns *"the Memorandum of Understanding between the United
States Department of Energy and the National Nuclear Security Administration"*.
Mean retrieval score fell slightly over that change (0.545 to 0.529) while the
answers improved: shorter, word-aligned chunks match a broad query a little
less closely but give the generator cleaner context. Retrieval score and answer
quality are not the same axis.

TinyLlama is still the ceiling. It summarises retrieved text adequately and
does not reason over it.

Because the stages are decoupled, swapping the generator is a one-line change
in `rag_pipeline.py` (`LLM_MODEL`); the index and retrieval do not change.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt

python scripts/get_data.py --sample 30 --index
streamlit run src/streamlit_app.py
```

`scripts/get_data.py` downloads the source dataset from Kaggle and builds the
index. Neither the PDFs nor the index is stored in git: the documents belong to
the dataset they came from, and the index is derived data any clone can
rebuild. Downloading needs Kaggle credentials; if you already have PDFs in
`data/pdfs/`, `--index` alone is enough.

Indexing does not load the LLM, so building an index costs an 80 MB embedding
model rather than TinyLlama's 2.2 GB.

For the CLI, Kaggle, and split local/cloud workflows, see
[RUNBOOK.md](RUNBOOK.md).

## Models

**Embeddings — `sentence-transformers/all-MiniLM-L6-v2`.** 384 dimensions, about
80 MB. Strong semantic retrieval for its size and fast enough to embed 80k
chunks on a single T4. Vectors are L2-normalised so FAISS inner product gives
cosine similarity.

**Generation — `TinyLlama/TinyLlama-1.1B-Chat-v1.0`.** 1.1B parameters, roughly
2.2 GB. Chosen so the whole pipeline runs locally on CPU with no API key and no
data leaving the machine. It follows the chat template reliably, which keeps
the RAG prompt well formed. Its answer quality is the main limitation of this
project — see Results.

## Repository structure

```
src/
  loader.py         PDF text extraction, page-level records
  chunker.py        sliding-window chunking on word boundaries
  embedder.py       SentenceTransformer encoding
  vectorstore.py    FAISS index build / save / load / search
  retriever.py      query to top-k chunks with scores
  rag_pipeline.py   orchestration, relevance gate, context budget, LLM
  streamlit_app.py  chat UI
scripts/
  get_data.py       fetch the dataset and rebuild the index
notebook/
  rag_pipeline.ipynb          local walkthrough
  rag_pipeline-kaggle.ipynb   Kaggle GPU run over the full dataset
outputs/            evaluation and sample runs
Flowchart.png       architecture diagram
```

## Dataset

[Dataset of PDF Files](https://www.kaggle.com/datasets/manisha717/dataset-of-pdf-files)
by Manisha717 on Kaggle — `.pdf` documents on `.gov` domains, archived by the
**Library of Congress Web Archives (LCWA)**. Kaggle lists the license as
*Unknown / Creative Work*; it is open public data intended for testing and
research.

The dataset's own `lcwa_gov_pdf_metadata.csv` carries the provenance of each
file: `urlkey`/`original` (source URL), `timestamp` (archive date),
`pdf_version`/`creator_tool`/`producer`, `pages`/`page_width`/`page_height`/`file_size`,
and `sha256`/`sha512`/`digest` — the hash that names each PDF on disk.

## License

[MIT](LICENSE). The PDFs are not covered by it: they come from the Kaggle
dataset above and keep whatever terms apply there.

## Limitations

- Answer quality is capped by TinyLlama. Retrieval is the strong half of this
  system.
- `IndexFlatIP` is exact brute-force search. Correct and simple at 81k chunks;
  an approximate index (IVF, HNSW) would be needed well beyond that.
- Chunking is fixed-size over characters, not structure-aware. Tables and
  multi-column layouts extract poorly through pypdf.
- Scanned PDFs without a text layer yield nothing; there is no OCR stage.
- No reranking between retrieval and generation, which is the cheapest
  available quality win.
