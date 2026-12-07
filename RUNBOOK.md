# 🏃 RUNBOOK — Panduan Menjalankan dari Awal sampai Akhir

Panduan langkah-demi-langkah untuk menjalankan **PDF RAG Assistant**. Pilih salah satu jalur sesuai kebutuhan:

| Jalur | Untuk apa | Butuh GPU? |
| ----- | --------- | ---------- |
| **A. Lokal penuh** | Uji cepat dengan 30 PDF sampel di `data/pdfs/` | Tidak (CPU cukup, LLM lambat) |
| **B. Kaggle penuh** | Memproses dataset PDF besar di cloud | Ya (T4 gratis) |
| **C. Split (rekomendasi)** | Indexing berat di Kaggle → tanya-jawab di lokal | Kaggle untuk indexing saja |

---

## 0. Prasyarat (semua jalur)

- **Python 3.9+** terpasang.
- **Git** terpasang.
- Koneksi internet (unduh model pertama kali: MiniLM ~80 MB, TinyLlama ~2.2 GB).
- Ruang disk ± 4 GB (model + index).

---

## Jalur A — Menjalankan Penuh di Lokal

### A.1. Clone & masuk folder proyek

```powershell
git clone https://github.com/rakdaf08/multidoc-rag.git
cd multidoc-rag
```

### A.2. Buat & aktifkan virtual environment

```powershell
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
```

### A.3. Install dependencies

```powershell
pip install -r requirements.txt
```

### A.4. Unduh PDF & bangun index (sekali di awal)

PDF dan index tidak disimpan di git. Satu perintah mengurus keduanya:

```powershell
python scripts/get_data.py --sample 30 --index
```

> Ini mengunduh dataset dari Kaggle ke `data/pdfs/` (butuh kredensial Kaggle),
> membaca PDF-nya, membuat chunk, meng-embed, lalu menyimpan
> `faiss_index/faiss_index.bin` dan `faiss_index/metadata.pkl`.
> Kalau PDF sudah ada di `data/pdfs/`, cukup `python scripts/get_data.py --index`
> tanpa kredensial apa pun.
>
> Tahap ini **tidak** memuat TinyLlama, jadi yang diunduh hanya model embedding
> (~80 MB), bukan 2,2 GB. TinyLlama baru diunduh saat pertama kali bertanya.

### A.5. Uji satu pertanyaan lewat CLI

```powershell
cd src
python -c "from rag_pipeline import RAGPipeline; p=RAGPipeline(); p.index(); print(p.query('What is the main topic of the documents?')['answer'])"
cd ..
```

> `p.index()` tanpa argumen akan **memuat** index yang sudah ada (tidak membangun ulang).

### A.6. Jalankan UI chatbot (Streamlit)

```powershell
streamlit run src/streamlit_app.py
```

Lalu di browser (`http://localhost:8501`):
1. Klik **📂 Load Existing Index** di sidebar (memuat index dari langkah A.4), atau **🔄 Build / Reload Index** untuk membangun ulang.
2. Setelah muncul **✅ Index ready — N vectors**, ketik pertanyaan di kolom chat.

---

## Jalur B — Menjalankan Penuh di Kaggle

### B.1. Siapkan secret di Kaggle

1. Buat **Notebook** baru di Kaggle.
2. Buka **Add-ons → Secrets**, tambahkan:
   - `GITHUB_TOKEN` — Personal Access Token GitHub (untuk clone repo privat).
   - `NGROK_TOKEN` — token ngrok (hanya jika ingin membuka Streamlit lewat tunnel, langkah B.7).

### B.2. Aktifkan GPU & lampirkan dataset

1. Panel kanan → **Accelerator** → **GPU T4**.
2. **Add Input** → cari `manisha717/dataset-of-pdf-files` → tambahkan.

### B.3. Unggah / salin notebook

Salin isi `notebook/rag_pipeline-kaggle.ipynb` ke notebook Kaggle-mu, lalu jalankan sel berurutan:

| Sel | Fungsi |
| --- | ------ |
| **0–1** | Cek GPU aktif |
| **2** | Install dependencies |
| **3** | Clone repo (pakai `GITHUB_TOKEN`) |
| **4** | Eksplorasi dataset |
| **5** | Indexing pipeline → membuat `faiss_index/` |
| **6** | Load TinyLlama |
| **7** | Definisikan `rag_query()` |
| **8** | Tes satu query |
| **9** | Evaluasi (5 pertanyaan) → simpan ke `outputs/` |
| **10** | Simpan sample results |

### B.4. (Opsional) Buka Streamlit lewat ngrok

Jalankan sel terakhir (**Launch Streamlit via ngrok**). Token dibaca dari secret `NGROK_TOKEN`.
Buka URL publik yang tercetak untuk mengakses UI dari browser lokalmu.

---

## Jalur C — Split: Indexing di Kaggle, Tanya-Jawab di Lokal (Rekomendasi)

Gunakan Kaggle **hanya** untuk bagian berat (membaca & meng-index PDF besar), lalu jalankan chatbot di lokal memakai index yang sudah jadi. File index kecil (± 165 MB) sehingga mudah dipindah.

### C.1. Bangun index di Kaggle

Ikuti **B.1 – B.3** sampai **Sel 5 (Indexing pipeline)** selesai. Setelah itu, tambahkan satu sel baru untuk menyalin hasil index ke folder output yang mudah diunduh:

```python
import shutil, os
os.makedirs('/kaggle/working/export', exist_ok=True)
shutil.copy('faiss_index/faiss_index.bin', '/kaggle/working/export/faiss_index.bin')
shutil.copy('faiss_index/metadata.pkl',   '/kaggle/working/export/metadata.pkl')
print('Siap diunduh dari tab Output → export/')
```

### C.2. Unduh file index

Di panel kanan Kaggle → tab **Output** → buka folder `export/` → unduh:
- `faiss_index.bin`
- `metadata.pkl`

### C.3. Pasang index di lokal

Lakukan langkah **A.1 – A.3** (clone, venv, install) bila belum. Lalu **timpa** index lokal dengan hasil dari Kaggle:

```powershell
# letakkan kedua file yang diunduh ke folder faiss_index/
copy <path-unduhan>\faiss_index.bin faiss_index\faiss_index.bin
copy <path-unduhan>\metadata.pkl   faiss_index\metadata.pkl
```

### C.4. Jalankan chatbot di lokal (tanpa indexing ulang)

```powershell
streamlit run src/streamlit_app.py
```

Di UI → klik **📂 Load Existing Index** → mulai bertanya.

> Karena index sudah jadi, lokal tidak perlu membaca PDF besar sama sekali —
> hanya memuat MiniLM (query embedding) + TinyLlama (generate jawaban).

---

## ⚙️ Konfigurasi (opsional)

Parameter dapat diubah lewat argumen `RAGPipeline(...)`:

| Parameter | Default | Keterangan |
| --------- | ------- | ---------- |
| `chunk_size` | 500 | Ukuran karakter per chunk |
| `chunk_overlap` | 100 | Overlap antar chunk |
| `top_k` | 5 | Jumlah chunk relevan diambil per query |
| `device` | auto | `"cuda"` / `"cpu"` (default: deteksi otomatis) |
| `load_in_4bit` | False | Kuantisasi 4-bit LLM (hanya GPU) |

Ambang relevansi ada di `src/rag_pipeline.py` → `SCORE_THRESHOLD = 0.3`.
Jika skor kemiripan tertinggi di bawah nilai ini, sistem mengembalikan jawaban fallback
tanpa memanggil LLM.

---

## 🛠️ Troubleshooting

| Gejala | Penyebab & Solusi |
| ------ | ----------------- |
| `FileNotFoundError: Index or metadata file not found` | Index belum dibangun. Jalankan langkah **A.4**, atau klik **Build / Reload Index** di UI. |
| Jawaban selalu fallback ("I could not find...") | Skor retrieval di bawah `SCORE_THRESHOLD`. Turunkan nilainya di `rag_pipeline.py` atau perbaiki kualitas PDF. |
| Generate jawaban sangat lambat | Berjalan di CPU. Gunakan GPU (Kaggle/Jalur C), atau kurangi `max_new_tokens`. |
| `No PDF files found` | Path `pdf_dir` salah. Pastikan menunjuk folder berisi `*.pdf`. |
| Streamlit tidak terbuka otomatis | Buka manual `http://localhost:8501`. |
| Kaggle: clone gagal | Pastikan secret `GITHUB_TOKEN` valid dan repo dapat diakses token tersebut. |

---

## 🔁 Membangun ulang index

Kapan pun PDF berubah atau parameter chunking diubah, bangun ulang:

```powershell
cd src
python -c "from rag_pipeline import RAGPipeline; RAGPipeline().index(force_reindex=True)"
cd ..
```
