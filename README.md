# Clustering Ringkasan Plot Buku dengan Markov Clustering

Proyek ini mengelompokkan ringkasan plot buku dari **CMU Book Summary Dataset** menggunakan TF-IDF, *cosine similarity graph*, dan **Markov Clustering (MCL)**. Implementasi dibuat sebagai studi komputasi paralel: NumPy digunakan sebagai baseline CPU, sedangkan PyTorch CUDA digunakan untuk mempercepat operasi tensor MCL pada GPU.

Tujuan proyek ini bukan membuat *genre classifier*, melainkan membangun *unsupervised clustering pipeline* yang dapat menemukan kelompok buku berdasarkan kemiripan ringkasan plot.

## Ringkasan Metode

- Ringkasan buku diubah menjadi vektor TF-IDF dengan unigram dan bigram.
- Kemiripan antar-buku dihitung menggunakan *cosine similarity*.
- Graph dibangun dengan skema *top-k nearest neighbors* dan dinormalisasi menjadi matriks transisi *row-stochastic*.
- Markov Clustering dijalankan melalui operasi *expansion*, *inflation*, *pruning*, dan normalisasi.
- Cluster kecil digabungkan dengan skor berbasis centroid TF-IDF, afinitas graph, dan overlap *broad genre*.
- Backend PyTorch CUDA mempercepat operasi tensor MCL *dense* tanpa menulis kernel CUDA manual.

## Hasil Utama

Eksperimen akhir menggunakan 1000 buku.

| Metrik | Nilai |
|---|---:|
| Jumlah cluster akhir | 100 |
| Singleton cluster | 0 |
| Ukuran cluster minimum | 4 buku |
| Median ukuran cluster | 8 buku |
| Cluster terbesar | 42 buku |
| Broad genre purity | 68.5% |
| Waktu MCL CPU | 0.519 detik |
| Waktu MCL CUDA | 0.135 detik |
| Speedup CUDA | 3.84x |

Backend CUDA menghasilkan label cluster akhir yang identik dengan baseline CPU pada eksperimen final. Perbandingan waktu hanya mengukur bagian iterasi MCL setelah matriks transisi tersedia, bukan seluruh pipeline dari preprocessing sampai reporting.

## Akselerasi CUDA

Implementasi GPU menggunakan PyTorch CUDA. Berbeda dari implementasi CUDA manual seperti Numba, proyek ini tidak menentukan `grid size`, `block size`, atau pemetaan thread secara eksplisit. Operasi seperti perkalian matriks, pangkat elemen, masking, reduksi baris, dan perhitungan norm ditulis sebagai operasi tensor PyTorch. Ketika tensor berada pada device `cuda`, PyTorch melakukan dispatch ke kernel CUDA internal dan pustaka seperti cuBLAS.

Dengan demikian, akselerasi pada proyek ini adalah akselerasi operasi tensor MCL *dense*, bukan penulisan custom CUDA kernel.

## Catatan Evaluasi

Metrik genre digunakan sebagai diagnostik, bukan ground truth absolut. CMU Book Summary Dataset memiliki metadata genre yang tidak selalu lengkap dan sebagian buku memiliki lebih dari satu genre.

Skor `Q` yang digunakan pada parameter search adalah skor heuristik internal, bukan fungsi objektif baku dari literatur MCL. Skor ini dibuat untuk memilih konfigurasi yang tidak hanya mengejar purity, tetapi juga menghindari cluster singleton dan cluster raksasa.

## Struktur Proyek

```text
src/
  data_loader.py      # loader dan cleaning dataset
  text_features.py   # ekstraksi TF-IDF
  graph_builder.py   # top-k similarity graph
  mcl_serial.py      # baseline MCL NumPy/CPU
  mcl_torch.py       # backend MCL PyTorch CPU/CUDA
  cluster_merge.py   # merge cluster kecil
  evaluation.py      # metrik evaluasi dan skor Q
  run_pipeline.py    # CLI utama pipeline
scripts/
  download_dataset.py
  search_parameters.py
  generate_report.py
tests/
results/
BAGIAN-LAPORAN.md    # laporan BAB IV yang lebih detail
```

## Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Unduh dataset:

```powershell
python scripts/download_dataset.py
```

File dataset yang dipakai pipeline berada di:

```text
data/raw/booksummaries/booksummaries.txt
```

## Menjalankan Pipeline

Run CPU:

```powershell
python -m src.run_pipeline `
  --data-path "data/raw/booksummaries/booksummaries.txt" `
  --sample-size 1000 `
  --k 40 `
  --min-similarity 0.04842187093065904 `
  --inflation 1.556512098992253 `
  --prune-threshold 4.339926674306287e-06 `
  --cluster-threshold 0.0001 `
  --self-loop-weight 0.75 `
  --merge-small-clusters `
  --min-merged-cluster-size 4 `
  --min-merge-score 0.0 `
  --merge-centroid-weight 0.5 `
  --merge-graph-weight 0.15 `
  --merge-genre-weight 0.35 `
  --output-dir results
```

Run CUDA:

```powershell
python -m src.run_pipeline `
  --data-path "data/raw/booksummaries/booksummaries.txt" `
  --sample-size 1000 `
  --backend torch `
  --torch-device cuda `
  --k 40 `
  --min-similarity 0.04842187093065904 `
  --inflation 1.556512098992253 `
  --prune-threshold 4.339926674306287e-06 `
  --cluster-threshold 0.0001 `
  --self-loop-weight 0.75 `
  --merge-small-clusters `
  --min-merged-cluster-size 4 `
  --min-merge-score 0.0 `
  --merge-centroid-weight 0.5 `
  --merge-graph-weight 0.15 `
  --merge-genre-weight 0.35 `
  --output-dir results/torch_cuda
```

## Output Penting

- `results/cluster_summary.json`: ringkasan hasil CPU final.
- `results/clusters/cluster_assignments.csv`: assignment buku ke cluster.
- `results/reports/mcl_report.html`: report HTML singkat hasil CPU.
- `results/torch_cuda/cluster_summary.json`: ringkasan hasil CUDA.
- `results/torch_cuda/reports/mcl_report.html`: report HTML hasil CUDA.

## Menjalankan Test

```powershell
python -m unittest discover -s tests
```
