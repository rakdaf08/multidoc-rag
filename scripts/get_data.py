"""Fetch the sample PDFs and rebuild the FAISS index.

Neither the PDFs nor the index live in git: the documents belong to the Kaggle
dataset they came from, and the index is derived data that any clone can
regenerate. This script restores both.

    python scripts/get_data.py              # download the PDFs
    python scripts/get_data.py --sample 30  # keep only the first 30, as used in the README
    python scripts/get_data.py --index      # download, then build the index

Downloading needs Kaggle credentials: either the `kaggle` CLI already
authenticated, or KAGGLE_USERNAME and KAGGLE_KEY in the environment. See
https://www.kaggle.com/docs/api. If you already have PDFs in data/pdfs/, use
--index on its own and no credentials are needed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = ROOT / "faiss_index"
DATASET = "manisha717/dataset-of-pdf-files"


def have_kaggle() -> bool:
    return shutil.which("kaggle") is not None


def download(sample: int | None) -> int:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(PDF_DIR.glob("*.pdf"))
    if existing:
        print(f"{len(existing)} PDF(s) already in {PDF_DIR.relative_to(ROOT)}; skipping download")
        return len(existing)

    if not have_kaggle():
        print("the `kaggle` CLI is not installed: pip install kaggle", file=sys.stderr)
        print(f"or download {DATASET} by hand and unzip the PDFs into "
              f"{PDF_DIR.relative_to(ROOT)}", file=sys.stderr)
        return 0

    print(f"downloading {DATASET} ...")
    r = subprocess.run(["kaggle", "datasets", "download", "-d", DATASET,
                        "-p", str(PDF_DIR), "--unzip"])
    if r.returncode != 0:
        print("kaggle download failed; check your credentials", file=sys.stderr)
        return 0

    # The archive nests the PDFs; flatten them into data/pdfs/.
    for p in PDF_DIR.rglob("*.pdf"):
        if p.parent != PDF_DIR:
            target = PDF_DIR / p.name
            if not target.exists():
                p.rename(target)
    for d in sorted((p for p in PDF_DIR.rglob("*") if p.is_dir()), reverse=True):
        try:
            d.rmdir()
        except OSError:
            pass

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    print(f"{len(pdfs)} PDF(s) in {PDF_DIR.relative_to(ROOT)}")

    if sample and len(pdfs) > sample:
        for p in pdfs[sample:]:
            p.unlink()
        pdfs = sorted(PDF_DIR.glob("*.pdf"))
        print(f"trimmed to {len(pdfs)} PDF(s) with --sample {sample}")
    return len(pdfs)


def build_index() -> int:
    """Index the PDFs without constructing RAGPipeline.

    RAGPipeline.__init__ eagerly loads TinyLlama (~2.2 GB), which indexing does
    not need, so drive the same components directly instead.
    """
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"no PDFs in {PDF_DIR.relative_to(ROOT)}; run without --index first",
              file=sys.stderr)
        return 1

    sys.path.insert(0, str(ROOT / "src"))
    from chunker import chunk_documents
    from embedder import Embedder
    from loader import load_pdfs
    from rag_pipeline import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL
    from vectorstore import VectorStore

    print()
    print(f"indexing {len(pdfs)} PDF(s); the embedding model downloads on first run")

    documents = load_pdfs(str(PDF_DIR))
    chunks = chunk_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    embedder = Embedder(model_name=EMBEDDING_MODEL, device=device)
    store = VectorStore(embedder.embedding_dim)
    store.add(embedder.encode_chunks(chunks), chunks)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save(str(INDEX_DIR))
    print()
    print(f"index written to {INDEX_DIR.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, metavar="N",
                    help="keep only the first N PDFs after downloading")
    ap.add_argument("--index", action="store_true",
                    help="build the FAISS index once the PDFs are in place")
    args = ap.parse_args()

    if not download(args.sample) and not sorted(PDF_DIR.glob("*.pdf")):
        return 1
    if args.index:
        return build_index()

    print("\nnext: python scripts/get_data.py --index")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
