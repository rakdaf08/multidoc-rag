# 📄 Multi-Document PDF RAG Assistant

*[English](README.md) · Bahasa Indonesia*

Chatbot berbasis **Retrieval-Augmented Generation (RAG)** yang menjawab pertanyaan berdasarkan kumpulan dokumen PDF.

> 🏃 **Ingin langsung menjalankan?** Lihat [**RUNBOOK.md**](RUNBOOK.md) — panduan langkah-demi-langkah dari awal sampai akhir (lokal, Kaggle, dan mode split).

---

## Tampilan

![Antarmuka Streamlit menjawab sebuah pertanyaan, dengan sumbernya terbuka](screenshot.png)

Tiap jawaban menyertakan chunk asalnya: nama berkas, nomor halaman, dan skor
kemiripan yang membuatnya masuk ke konteks.

---

## Arsitektur

![Diagram arsitektur](Flowchart.png)

---

## Tech Stack

| Component      | Library / Model                        |
| -------------- | -------------------------------------- |
| PDF Extraction | pypdf                                  |
| Embeddings     | sentence-transformers/all-MiniLM-L6-v2 |
| Vector DB      | FAISS (IndexFlatIP)                    |
| Language Model | TinyLlama/TinyLlama-1.1B-Chat-v1.0     |
| UI (Bonus)     | Streamlit                              |

---

## Chosen Models

### 1. Embedding Model: `sentence-transformers/all-MiniLM-L6-v2`

- **Dimensionality**: 384 dimensions.
- **Rationale**: Merupakan model embedding yang sangat ringan, efisien, dan cepat. Memiliki performa luar biasa dalam pemetaan semantik dokumen teks (mapping text to dense vectors) dan sangat cocok untuk dijalankan pada perangkat lokal dengan memory footprint (RAM/VRAM) yang minimal.
- **Similarity Metric**: Menggunakan metrik **Cosine Similarity** (diimplementasikan via FAISS `IndexFlatIP` dengan vektor hasil L2-normalisasi) untuk mencari chunk teks yang paling relevan dengan query pengguna.

### 2. Large Language Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

- **Size**: 1.1 Miliar parameters (~2.2 GB VRAM/RAM required).
- **Rationale**: Model bahasa kausal (Causal LM) berukuran mini yang dioptimalkan untuk percakapan (chat). Pilihan terbaik untuk eksekusi lokal pada CPU maupun GPU kelas konsumen. Mendukung template instruksi percakapan standar secara konsisten sehingga andal dalam memproses prompt RAG.

---

## Dataset Source & Annotations

- **Source**: Dataset ini diperoleh dari public source di Kaggle: [Dataset of PDF Files by Manisha717](https://www.kaggle.com/datasets/manisha717/dataset-of-pdf-files). Dokumen PDF di dalamnya bersumber dari **Library of Congress Web Archives (LCWA)** untuk dokumen berekstensi `.pdf` pada domain `.gov`.
- **License**: Berdasarkan metadata Kaggle, lisensi dataset ini adalah **Unknown / Creative Work** (merupakan data publik terbuka yang ditujukan untuk keperluan testing, evaluasi, dan riset RAG).
- **Annotations & Metadata**: Metadata dataset lengkap tersedia pada file `lcwa_gov_pdf_metadata.csv` yang disertakan di dalam [dataset Kaggle sumber](https://www.kaggle.com/datasets/manisha717/dataset-of-pdf-files) (tidak dibundel di repositori ini agar ringan) dengan rincian kolom annotations sebagai berikut:
  - `urlkey` / `original`: URL asal dari dokumen PDF pemerintah yang diarsipkan.
  - `timestamp`: Waktu saat dokumen diarsipkan.
  - `pdf_version`, `creator_tool`, `producer`: Metadata metadata penyusun file PDF.
  - `pages`, `page_width`, `page_height`, `file_size`: Dimensi halaman dan ukuran file fisik PDF.
  - `sha256` / `sha512` / `digest`: Hash kriptografis unik yang digunakan untuk penamaan file PDF fisik di dalam folder `data/pdfs/`.

---

## Repository Structure

```
multidoc-rag/
├── data/
│   └── pdfs/               ← Diunduh oleh scripts/get_data.py (tidak di git)
│
├── notebook/
│   ├── rag_pipeline-kaggle.ipynb   ← Notebook untuk kaggle
│   └── rag_pipeline.ipynb          ← Notebook lokal
│
├── scripts/
│   └── get_data.py         ← Unduh dataset + bangun index
│
├── src/
│   ├── loader.py           ← PDF loading & metadata extraction
│   ├── chunker.py          ← sliding window text chunking
│   ├── embedder.py         ← SentenceTransformer encoding
│   ├── vectorstore.py      ← FAISS index build/save/load/search
│   ├── retriever.py        ← query → top-k chunks
│   ├── rag_pipeline.py     ← orchestrator pipeline utama + LLM
│   └── streamlit_app.py    ← Streamlit chatbot UI
│
├── faiss_index/            ← Dibuat otomatis setelah indexing (tidak di git)
│   ├── faiss_index.bin
│   └── metadata.pkl
│
├── outputs/                ← Hasil running evaluasi & sample
│   ├── kaggle_sample_results.md
│   └── kaggle_evaluation_results.md
│
├── Flowchart.png           ← Diagram arsitektur sistem
├── requirements.txt
└── README.md
```

---

## Hasil

Diindeks di Kaggle T4 pada dataset sumber penuh: **958 PDF**, **95.727 chunk**,
384 dimensi, FAISS `IndexFlatIP` (pencarian eksak).

Skor kemiripan kosinus chunk peringkat teratas untuk tiap pertanyaan evaluasi
(`outputs/evaluation_results.md`):

| Pertanyaan | Skor teratas |
| --- | --- |
| Topik utama dokumen pertama | 0,491 |
| Ringkasan poin penting koleksi | 0,468 |
| Informasi tentang topik teknis | 0,504 |
| Kesimpulan atau rekomendasi | 0,593 |
| Data, statistik, atau angka | 0,588 |
| **rata-rata** | **0,529** |

**Yang tidak diukur angka ini.** Skor kemiripan mengukur seberapa mirip chunk
yang diambil dengan pertanyaannya, bukan apakah jawabannya benar. Korpus ini
tidak punya kunci jawaban, jadi tidak ada angka akurasi di sini.

**Kualitas jawaban membaik setelah chunk dipotong di batas kata.** Sebelumnya
"apa topik utamanya?" dijawab *"topik utama dokumen adalah relevansi dokumen"*;
sekarang jawabannya menyebut Memorandum of Understanding antara Department of
Energy dan National Nuclear Security Administration. Rata-rata skor pengambilan
justru turun sedikit (0,545 ke 0,529) sementara jawabannya membaik: chunk yang
lebih pendek sedikit kurang mirip dengan pertanyaan luas, tapi konteksnya lebih
bersih untuk generator.

TinyLlama tetap jadi batasnya. Mengganti generator cukup satu baris di
`rag_pipeline.py` (`LLM_MODEL`).

---

## Menjalankan

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/get_data.py --sample 30 --index
streamlit run src/streamlit_app.py
```

Panduan lengkap — CLI, Kaggle, dan mode split (indexing di Kaggle, tanya-jawab
di lokal) — ada di [**RUNBOOK.md**](RUNBOOK.md) supaya tidak terduplikasi di sini.

Dataset PDF dan index FAISS tidak disimpan di git: `scripts/get_data.py`
mengunduh dataset dari Kaggle lalu membangun index-nya. Tahap indexing tidak
memuat LLM, jadi yang diunduh hanya model embedding (~80 MB), bukan TinyLlama
2,2 GB.

---

## Configuration

| Parameter       | Default             | Description                                          |
| --------------- | ------------------- | ---------------------------------------------------- |
| `chunk_size`    | 500                 | Ukuran karakter per chunk teks                       |
| `chunk_overlap` | 100                 | Jumlah karakter tumpang tindih (overlap) antar chunk |
| `top_k`         | 5                   | Jumlah dokumen teks relevan yang diambil per kueri   |
| Embedding model | all-MiniLM-L6-v2    | Model representasi semantik (384 dimensi)            |
| LLM             | TinyLlama-1.1B-Chat | Model generator teks lokal (~2.2GB VRAM/RAM)         |

---

## Lisensi

[MIT](LICENSE). Dokumen PDF-nya tidak termasuk: berkas itu berasal dari dataset
Kaggle di atas dan tunduk pada ketentuan dataset tersebut.
