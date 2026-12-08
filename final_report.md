# Laporan Akhir: Klasifikasi Emosi Multilabel pada Komentar Reddit (GoEmotions)

## 1. Ringkasan Hasil

Proyek ini membangun pipeline klasifikasi emosi multilabel untuk memprediksi satu atau lebih dari **28 kategori emosi** (termasuk `neutral`) pada komentar Reddit berbahasa Inggris menggunakan dataset **GoEmotions (`simplified`)**. Pipeline lengkap mencakup audit data dan mitigasi kebocoran lintas split (`prepare`), pelatihan dan pemilihan model berbasis validasi (`train`), evaluasi akhir terkunci pada split `test` (`evaluate`), pembuatan empat visualisasi PNG (`visualize`), inferensi tervalidasi dari artefak tersimpan (`predict`), serta aplikasi web interaktif **Streamlit** bertema gelap ([app.py](app.py)).

- **Model terpilih (dikunci dari validasi):** `logreg_w12_char35_default_C2` — One-vs-Rest `LogisticRegression` (`C = 2.0`, `class_weight = default`, `solver = lbfgs`, `max_iter = 1000`) dengan gabungan fitur TF-IDF kata `(1, 2)` (60.000 fitur, tokenizer khusus komentar Reddit) dan TF-IDF karakter `char_wb (3, 5)` (40.000 fitur; total kosakata `100.000`), ambang global `0.26` (`global_sweep`), aturan `neutral` `allow_cooccurrence`, dan fallback `argmax` untuk prediksi kosong.
- **Performa utama pada split `test` (`n = 5.427`):**
  - **Selected Model (`logreg_w12_char35_default_C2`):** `micro-F1 = 0.578304`, `macro-F1 = 0.456898`, `subset_accuracy = 0.430809`, `micro_precision = 0.556546`, `micro_recall = 0.601833`, rata-rata label terprediksi `1.2611` per komentar.
  - **Baseline (`baseline_always_neutral`):** `micro-F1 = 0.304015`, `macro-F1 = 0.017694`, `subset_accuracy = 0.295928`, rata-rata label terprediksi `1.0000`.
  - **Selisih performa (`Selected - Baseline`):** `+0.274289` micro-F1, `+0.439204` macro-F1, dan `+0.134881` subset accuracy.
- **Temuan utama:**
  1. Penambahan n-gram karakter `char_wb (3, 5)` di atas kata `(1, 2)` serta pelonggaran regularisasi (`C = 2.0`) secara konsisten menaikkan `micro-F1` maupun `macro-F1` validasi dibandingkan TF-IDF kata saja.
  2. Penyetelan ambang global ke `0.26` (dibandingkan default `0.50`) membuka kemampuan prediksi multilabel (`avg_predicted_labels` naik dari `1.0454` menjadi `1.2390` di validasi dan `1.2611` di test), mendorong `micro-F1` test pada komentar multilabel (`n = 837`) menjadi `0.528315` (vs baseline `0.140528`).
  3. Mengizinkan ko-kemunculan `neutral` (`allow_cooccurrence`) mengungguli aturan eksklusif (`exclusive_if_other_emotion`) pada validasi (`micro-F1 = 0.570205` vs `0.566223`), sejalan dengan fakta data bahwa `1.396` baris train awal memiliki kombinasi `neutral` + emosi lain.
  4. Pola kesalahan terbesar adalah *overprediction* `neutral` (`1.454` false positive pada test) pada komentar bernuansa emosi halus seperti `approval`, `annoyance`, dan `disapproval`, serta recall rendah pada label langka (`train < 500`: `grief`, `pride`, `relief`, `nervousness`, `embarrassment`) dengan `group_micro_f1 = 0.276423`.

---

## 2. Data dan Pembagian

### 2.1 Sumber, Revisi, dan Kontrak Skema

Dataset dimuat secara lokal dengan `datasets.load_from_disk("dataset")` dan diverifikasi terhadap [dataset/manifest.json](dataset/manifest.json) serta metadata `dataset_info.json` tiap split:

- **Repositori & konfigurasi:** `google-research-datasets/go_emotions`, konfigurasi `simplified`
- **Revisi:** `add492243ff905527e67aeb8b80c082af02207c3` (diunduh `2026-12-04T01:58:48.866441+00:00`)
- **Kolom aktual & tipe:** `text` (`Value('string')`), `labels` (`List(ClassLabel)` dengan 28 label berurutan tetap dari `admiration` hingga `neutral`), dan `id` (`Value('string')`). Catatan: `manifest.json` mencantumkan `columns: ["text", "labels"]`, sedangkan tabel Arrow aktual juga menyertakan kolom `id` unik untuk penelusuran.
- **Integritas sumber:** Seluruh berkas di `dataset/` dibiarkan utuh tanpa modifikasi; seluruh turunan disimpan di `outputs/`.

### 2.2 Audit Kualitas, Overlap Lintas Split, dan Penyaringan

Audit menggunakan kunci teks ternormalisasi (**Unicode NFKC + `casefold()` + kolaps whitespace**):

- **Pemeriksaan integritas awal:** Pada seluruh `train` (`43.410`), `validation` (`5.426`), dan `test` (`5.427`) ditemukan **0** komentar kosong, **0** target kosong, **0** label di luar kamus (`0..27`), **0** label berulang dalam satu target, dan **0** `id` ganda baik di dalam maupun lintas split.
- **Komentar multilabel awal:** `7.102` baris di `train` (`6.541` berlabel 2, `532` berlabel 3, `28` berlabel 4, `1` berlabel 5), `878` di `validation`, dan `837` di `test`. Sebanyak `1.396` baris `train`, `174` `validation`, dan `181` `test` mengombinasikan `neutral` bersama emosi lain.
- **Overlap teks ternormalisasi lintas split (`shared_example_ids = 0` di semua pasangan):**
  - `train` ↔ `validation`: **46** kunci teks ternormalisasi (`103` baris train, `49` baris validation; `29` kunci berlabel identik, `17` berlabel berbeda).
  - `train` ↔ `test`: **37** kunci teks ternormalisasi (`99` baris train, `42` baris test; `20` berlabel identik, `17` berlabel berbeda).
  - `validation` ↔ `test`: **11** kunci teks ternormalisasi (`12` baris validation, `14` baris test; `6` berlabel identik, `5` berlabel berbeda).
- **Duplikasi di dalam `train`:** Sebelum penghapusan lintas split terdapat `221` baris duplikat kunci audit (`71` kelompok berlabel identik dengan `108` baris ekstra; `62` kelompok berlabel berbeda mencakup `175` baris, misalnya `"I like it!"` dengan `['admiration', 'approval']` vs `['admiration', 'love']`).

**Aturan penyaringan dan pembagian (`split_identity = 18996e2aed5ac992`, `seed = 42`):**

1. **Prioritas kebocoran lintas split (`test > validation > train`):** Split `test` resmi dipertahankan 100% utuh (`5.427` baris). Sebanyak `12` baris `validation` yang bertabrakan kunci audit dengan `test` dikeluarkan (`cross_split_overlap_test`). Sebanyak `99` baris `train` yang bertabrakan dengan `test` (`cross_split_overlap_test`) dan `59` baris `train` yang bertabrakan dengan `validation` (`cross_split_overlap_validation`) dikeluarkan.
2. **Pemadatan duplikat berlabel identik di `train`:** Salinan ganda dengan `(normalized_text, sorted_label_set)` identik dipadatkan menjadi kemunculan pertama (`86` baris ekstra dikeluarkan dengan alasan `train_duplicate_identical_labels`).
3. **Perlakuan eksplisit teks berulang berlabel berbeda di `train`:** Varian `(normalized_text, sorted_label_set)` yang berbeda **dipertahankan** sebagai observasi terpisah agar ambiguitas anotasi alami tetap terwakili tanpa menggelembungkan ulang duplikat identik. Dampaknya terhadap dukungan label kecil sangat minim: pada 5 label langka (`train < 500`), hanya `embarrassment` yang berkurang `1` (`303 → 302`), sementara `grief` (`77`), `pride` (`111`), `relief` (`153`), dan `nervousness` (`164`) tetap utuh (`net_delta = 0`). Seluruh label tetap memiliki dukungan positif pada train (`zero_positive_train_labels = []`).

| Split | Ukuran Awal | Overlap Test | Overlap Validation | Duplikat Identik Train | Ukuran Akhir | Komentar Multi-Label Akhir |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 43.410 | -99 | -59 | -86 | **43.166** | 7.086 |
| `validation` | 5.426 | -12 | 0 | 0 | **5.414** | 878 |
| `test` | 5.427 | 0 | 0 | 0 | **5.427** | 837 |

Setiap baris beserta `source_split`, `row_index`, `example_id`, `role`, dan `reason` tercatat di [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl) serta statistik lengkapnya di [outputs/data_audit.json](outputs/data_audit.json).

---

## 3. Metode

### 3.1 Lingkungan Eksekusi, Perangkat, dan Smoke Run

- **Lingkungan:** Virtual environment `.venv` dengan **Python 3.12.10** (`datasets==5.2.0`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `joblib==1.6.0`, `streamlit==1.68.0` di [requirements.txt](requirements.txt)).
- **Perangkat keras terdeteksi & terpakai:** CPU AMD Ryzen 7 5800H (8 core / 16 thread, RAM 16 GB, ruang disk tersedia ~617 GB). GPU NVIDIA GeForce RTX 3060 Laptop terdeteksi, namun seluruh pelatihan TF-IDF + Regresi Logistik berjalan di **`cpu`** (`compute_device = "cpu"`).
- **Seed & determinisme:** Seed `42` digunakan dan disimpan pada konfigurasi efektif ([outputs/effective_config.json](outputs/effective_config.json)).
- **Smoke run terpisah (`--output-dir outputs/smoke`):** Flag `--smoke` pada `prepare` mengambil subset deterministik (`1.000` train, `300` validation, `300` test) memakai `random.Random(seed)` dan menyimpan ID terpilih ke `outputs/smoke/splits/assignments.jsonl`. Seluruh 5 subperintah telah lolos smoke run sebelum pelatihan penuh.

### 3.2 Preprocessing dan Verifikasi Tokenisasi

1. **Target multi-hot:** Dibangun sebagai vektor biner berdimensi 28 sesuai urutan `ClassLabel.names` dari metadata dataset (`admiration` indeks 0 hingga `neutral` indeks 27).
2. **Tokenizer khusus Reddit (`reddit_tokenize` di [src/features.py](src/features.py)):** Menggunakan normalisasi NFKC + `casefold()` dan pola regex yang mempertahankan kontraksi/negasi (`i'm`, `don't`, `can't`, `didn't`), placeholder anonim (`[name]`), tanda baca ekspresif (`!!`, `??`, `...`), emotikon teks (`:(`, `<3`), dan emoji Unicode (`😊`, `😂`). Hasil verifikasi pada contoh informal (tersimpan di `effective_config.json`):
   - `"I'm so excited!! 😊 But don't know if it's gonna work... wtf??"` → `['i'm', 'so', 'excited', '!!', '😊', 'but', "don't", 'know', 'if', "it's", 'gonna', 'work', '...', 'wtf', '??']`
   - `"Can't believe you didn't tell me :( <3"` → `["can't", 'believe', 'you', "didn't", 'tell', 'me', ':(', '<3']`
   - `"Wait, really?! Not sure why [NAME] said that lol 😂"` → `['wait', 'really', '?', '!', 'not', 'sure', 'why', '[name]', 'said', 'that', 'lol', '😂']`
3. **Vektorisasi TF-IDF:** Di-`fit` **hanya pada split `train`**, membandingkan `word_1_2` (`ngram_range=(1,2)`, `min_df=2`, `max_features=60000`, `sublinear_tf=True`) melawan `word_1_2_char_3_5` (gabungan kata `(1,2)` + `char_wb (3,5)`, `min_df=3`, `max_features=40000`, total `100.000` fitur).

### 3.3 Baseline, Kandidat Model, dan Prosedur Pemilihan

- **Baseline (`baseline_always_neutral`):** Selalu memprediksi `["neutral"]` untuk seluruh komentar.
- **Kandidat OvR Logistic Regression:** Melatih 28 pengklasifikasi biner independen (`solver='lbfgs'`, `max_iter=1000`, `random_state=42`) dengan membandingkan bobot kelas default (`None`) vs `balanced`, regulasi `C ∈ {1.0, 2.0, 4.0}`, serta fitur `word_1_2` vs `word_1_2_char_3_5`. Tidak ada peringatan kegagalan konvergensi (`warnings = ""`) di semua kandidat pada `max_iter=1000`.
- **Penyetelan ambang & aturan decoding di `validation`:**
  1. Kriteria pemilihan utama adalah **`micro-F1` validasi**, dengan **`macro-F1`** sebagai pemecah seri.
  2. Membandingkan ambang default `0.50`, sapuan ambang global (`0.10..0.85` langkah `0.01`), dan ambang per-label hanya jika dukungan positif dan negatif di validation memenuhi batas yang ditetapkan sebelumnya (`min_val_positive_support = 30`, `min_val_negative_support = 30`). Sebanyak 4 label di bawah batas dukungan (`grief` pos=13, `pride` pos=15, `relief` pos=18, `nervousness` pos=21) tetap memakai ambang global.
  3. Membandingkan aturan `allow_cooccurrence` vs `exclusive_if_other_emotion` untuk `neutral`.
  4. Menerapkan fallback `argmax` apabila tidak ada label yang melewati ambang agar keluaran tidak pernah kosong.

**Ringkasan Eksperimen Validasi (`n_train = 43.166`, `n_val = 5.414`; lengkap di [outputs/training/experiments.csv](outputs/training/experiments.csv)):**

| Kandidat | Fitur | Bobot Kelas | C | Strategi Ambang | Ambang Global | Val Micro-F1 | Val Macro-F1 | Val Subset Acc |
|---|---|---|---:|---|---:|---:|---:|---:|
| `baseline_always_neutral` | none | none | - | `fixed_neutral` | - | 0.299610 | 0.017561 | 0.293868 |
| `logreg_w12_default_C1` | `word_1_2` | default | 1.0 | `per_label_support_gated` | 0.18 | 0.552260 | 0.391436 | 0.404876 |
| `logreg_w12_default_C2` | `word_1_2` | default | 2.0 | `per_label_support_gated` | 0.22 | 0.558072 | 0.429731 | 0.390654 |
| `logreg_w12_default_C4` | `word_1_2` | default | 4.0 | `global_sweep` | 0.20 | 0.557835 | 0.429222 | 0.385297 |
| `logreg_w12_balanced_C1` | `word_1_2` | `balanced` | 1.0 | `per_label_support_gated` | 0.68 | 0.547498 | 0.485970 | 0.317880 |
| **`logreg_w12_char35_default_C2`** | **`word_1_2_char_3_5`** | **default** | **2.0** | **`global_sweep`** | **0.26** | **0.570205** | **0.439380** | **0.436830** |
| `logreg_w12_char35_default_C2` | `word_1_2_char_3_5` | default | 2.0 | `default_0.50` | 0.50 | 0.560359 | 0.403887 | 0.494089 |
| `logreg_w12_char35_default_C2` | `word_1_2_char_3_5` | default | 2.0 | `per_label_support_gated` | 0.26 | 0.565862 | 0.461332 | 0.371260 |
| `logreg_w12_char35_balanced_C1` | `word_1_2_char_3_5` | `balanced` | 1.0 | `per_label_support_gated` | 0.74 | 0.559288 | 0.505954 | 0.332841 |

**Alasan pemilihan ([outputs/training/selection.json](outputs/training/selection.json)):** `logreg_w12_char35_default_C2` dengan `global_sweep` (`0.26`) dan `allow_cooccurrence` mencatat `val_micro_f1` tertinggi (`0.570205`). Varian `class_weight="balanced"` menaikkan `val_macro_f1` hingga `0.505954`, namun mengorbankan presisi dan `val_micro_f1` (`0.559288`) serta menurunkan `subset_accuracy` ke `0.332841`. Per-label threshold pada `logreg_w12_char35_default_C2` juga sedikit *overfit* terhadap `macro-F1` (`0.461332`) namun menurunkan `val_micro_f1` (`0.565862 < 0.570205`). Karena itu ambang global `0.26` dikunci sebelum evaluasi `test`.

---

## 4. Hasil Evaluasi

Evaluasi akhir dijalankan setelah konfigurasi dikunci pada **5.427 komentar split `test` resmi** (`split_identity = 18996e2aed5ac992`). Semua metrik diukur pada himpunan ID yang sama ([outputs/metrics/final.json](outputs/metrics/final.json), [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl)).

### 4.1 Perbandingan Keseluruhan (Split `test`, `n = 5.427`)

| Metrik (Satuan: proporsi [0, 1]) | Baseline (`always_neutral`) | Model Terpilih (`logreg_w12_char35_default_C2`) | Selisih |
|---|---:|---:|---:|
| **Micro-F1 (Utama)** | 0.304015 | **0.578304** | **+0.274289** |
| **Macro-F1** | 0.017694 | **0.456898** | **+0.439204** |
| **Subset Accuracy (Exact Match)** | 0.295928 | **0.430809** | **+0.134881** |
| Micro-Precision | 0.329280 | **0.556546** | +0.227266 |
| Micro-Recall | 0.282351 | **0.601833** | +0.319482 |
| Macro-Precision | 0.011760 | **0.586945** | +0.575185 |
| Macro-Recall | 0.035714 | **0.424101** | +0.388387 |
| Rata-rata label prediksi / komentar | 1.0000 | 1.2611 | +0.2611 |
| Jumlah prediksi kosong / fallback argmax | 0 / 0 | 0 / 513 | - |

### 4.2 Performa Single-Label, Multi-Label, dan Label Langka (`test`)

Definisi kelompok label langka dikunci dari frekuensi `train` sebelum evaluasi: **`train_frequency < 500`**, menghasilkan 5 label: `embarrassment` (train 302, test 37), `nervousness` (train 164, test 23), `pride` (train 111, test 16), `relief` (train 153, test 11), dan `grief` (train 77, test 6).

| Subkelompok (`test`) | Jumlah Contoh / Dukungan | Baseline Micro-F1 | Model Micro-F1 | Model Macro-F1 | Model Subset Accuracy |
|---|---:|---:|---:|---:|---:|
| Komentar Single-Label (1 emosi) | 4.590 contoh | 0.349891 | **0.592391** | 0.448529 | 0.483007 |
| Komentar Multi-Label (≥ 2 emosi) | 837 contoh | 0.140528 | **0.528315** | 0.438846 | 0.144564 |
| Kelompok Label Langka (`train < 500`) | 93 dukungan positif | 0.000000 | **0.276423** | **0.257143** | — |

Detail 5 label langka pada `test` untuk model terpilih: `embarrassment` (`F1 = 0.333333`, P=`0.529412`, R=`0.243243`), `pride` (`F1 = 0.300000`, P=`0.750000`, R=`0.187500`), `grief` (`F1 = 0.285714`, P=`1.000000`, R=`0.166667`), `nervousness` (`F1 = 0.200000`, P=`0.428571`, R=`0.130435`), dan `relief` (`F1 = 0.166667`, P=`1.000000`, R=`0.090909`). Seluruh `28` label memiliki dukungan positif pada `test` (`zero_support_test_labels = []`).

---

## 5. Visualisasi dan Pemeriksaan Kesalahan

### 5.1 Visualisasi Wajib

Keempat grafik dihasilkan secara headless melalui `python run.py visualize` langsung dari `data_audit.json`, `final.json`, dan `evaluation.jsonl`, dan seluruhnya telah dibuka serta diperiksa keterbacaannya:

![F1 Per Label pada Test Split](outputs/figures/04_test_emotion_f1.png)

![Distribusi Jumlah Label per Komentar pada Test Split](outputs/figures/02_labels_per_comment.png)

Tautan gambar PNG lainnya:
- [01_emotion_frequency.png](outputs/figures/01_emotion_frequency.png) — Frekuensi seluruh 28 label pada split `train` tersaring (`n = 43.166`), menunjukkan ketimpangan ekstrem antara `neutral` (`14.168`), emosi menengah seperti `admiration` (`4.112`) dan `approval` (`2.934`), hingga 5 label langka di bawah garis batas `500` (`grief = 77`).
- [03_emotion_cooccurrence.png](outputs/figures/03_emotion_cooccurrence.png) — Heatmap `28 × 28` kemunculan bersama antarlabel pada `train` tersaring (satuan: jumlah komentar ko-kemunculan, skala logaritmik, diagonal dukungan diri dimask). Terlihat jelas klaster emosi yang sering muncul bersamaan: `admiration + gratitude` (`279`), `anger + annoyance` (`269`), `admiration + approval` (`244`), `confusion + curiosity` (`211`), `approval + neutral` (`202`), dan `admiration + love` (`191`).

**Interpretasi grafik evaluasi:**
- Pada `04_test_emotion_f1.png`, label dengan penanda leksikal eksplisit dan dukungan cukup mencapai F1 tertinggi: `gratitude` (`0.9185`, `n=352`), `love` (`0.7880`, `n=238`), `amusement` (`0.7877`, `n=264`), `remorse` (`0.6774`, `n=56`), `neutral` (`0.6560`, `n=1.787` vs baseline `0.4954`), `admiration` (`0.6488`, `n=504`), dan `fear` (`0.6324`, `n=78`). Sebaliknya, label pragmatis yang bergantung pada konteks kalimat atau memiliki dukungan train kecil cenderung rendah: `relief` (`0.1667`, `n=11`), `nervousness` (`0.2000`, `n=23`), `disappointment` (`0.2105`, `n=151`), `annoyance` (`0.2835`, `n=320`), dan `approval` (`0.3035`, `n=351`).
- Pada `02_labels_per_comment.png`, ground truth `test` memiliki `4.590` komentar 1-label, `774` 2-label, `61` 3-label, dan `2` 4-label. Model terpilih memprediksi `4.133` 1-label, `1.180` 2-label, `106` 3-label, `7` 4-label, dan `1` 5-label (rata-rata `1.2611` vs ground truth `1.1669`). Penurunan ambang ke `0.26` berhasil menaikkan recall multilabel tetapi sedikit melebih-prediksi jumlah komentar 2-label (`1.180` vs `774`).

### 5.2 Pola Kesalahan dan Contoh Pemeriksaan Kualitatif

Berdasarkan analisis kesalahan pada `test` (`outputs/metrics/final.json`):

1. **Dominasi *overprediction* `neutral`:** `neutral` menjadi false positive terbanyak (`1.454` kejadian; total diprediksi `3.036` kali untuk `1.787` target aktual) dan false negative terbanyak ketiga (`205` kejadian). Komentar yang paling sering salah diprediksi sebagai `neutral` adalah `approval` (`196`), `annoyance` (`178`), `disapproval` (`168`), dan `curiosity` (`146`). Hal ini sesuai hipotesis bahwa model linear bag-of-ngrams kesulitan menangkap sarkasme halus atau persetujuan implisit ketika tidak ada kata kunci emosi yang kuat.
2. **Label terlewat (FN) dan label ekstra (FP) non-neutral:** `approval` (`261` FN), `annoyance` (`248` FN), dan `disapproval` (`189` FN) paling sering terlewat, sementara `admiration` (`227` FP), `curiosity` (`181` FP), dan `approval` (`152` FP) paling sering muncul sebagai prediksi ekstra.
3. **Komentar fallback:** Sebanyak `513` dari `5.427` komentar `test` (`9.45%`) tidak memiliki label dengan probabilitas `>= 0.26` sehingga jatuh ke fallback `argmax`.

**Contoh representatif dari `test` (dipilih deterministik berdasarkan aturan terdokumentasi di `final.json`):**

| Kategori | ID | Komentar | Target | Prediksi (Top Skor) | Catatan |
|---|---|---|---|---|---|
| `success_multilabel_exact` | `ee3yyz3` | `"Lol! But I love your last name though. XD"` | `amusement`, `love` | `amusement` (`0.857`), `love` (`0.934`) | Token `lol`, `!`, `xd`, dan `love` tertangkap akurat sebagai dua emosi sekaligus. |
| `success_rare_label` | `ef14jkh` | `"I got a lot of withholding to throw me into anxiety."` | `nervousness` | `nervousness` (`0.169` via fallback) | Kata `"anxiety"` mendorong `nervousness` menjadi skor tertinggi meski di bawah ambang `0.26`. |
| `failure_multilabel_miss` | `eeaf7fg` | `"[NAME] has towed the line of the Dark Side. He wouldn't cross it by doing something like this."` | `annoyance`, `disapproval` | `neutral` (`0.678`) | Metafora naratif tanpa kata kunci marah eksplisit jatuh ke kelas mayoritas `neutral`. |
| `failure_neutral_overprediction` | `eeni74k` | `"Girlfriend weak as well, that jump was pathetic."` | `sadness` | `neutral` (`0.580`) | Kata `"pathetic"` mendapat skor `sadness` (`0.242`), nyaris menyentuh ambang `0.26`, namun kalah dari `neutral`. |
| `ambiguity_neutral_with_emotion` | `ednoz16` | `"Watch Vegan Gains’ video on that, he had it when he was like 13, highly doubt he was juicing then"` | `confusion`, `neutral` | `neutral` (`0.895`) | Komentar bernada informatif-skeptis; `neutral` tertangkap tetapi `confusion` (`0.082`) terlewat. |
| `failure_emotion_confusion` | `eecwqtt` | `"I’m really sorry about your situation :( Although I love the names Sapphira, Cirilla, and Scarlett!"` | `sadness` | `love` (`0.770`) | Klausa kedua (`"love"`) mendominasi bobot TF-IDF sehingga menenggelamkan sinyal `"sorry ... :("` (`remorse` `0.240`, `sadness` `0.090`). |

---

## 6. Reproduksi, Inferensi, dan Aplikasi Streamlit

### 6.1 Urutan Perintah yang Dijalankan

**Smoke run (`outputs/smoke`):**
```powershell
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke prepare --seed 42 --smoke
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke train --seed 42
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke evaluate
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke visualize
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke predict --input examples/inference.jsonl --output outputs/smoke/predictions/examples.jsonl
```

**Eksekusi penuh (hasil akhir di `outputs/`):**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --help
.\.venv\Scripts\python.exe run.py prepare --seed 42
.\.venv\Scripts\python.exe run.py train --seed 42
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py visualize
.\.venv\Scripts\python.exe run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

### 6.2 Hasil Verifikasi Inferensi (`examples/inference.jsonl` → `outputs/predictions/examples.jsonl`)

Delapan contoh baru di [examples/inference.jsonl](examples/inference.jsonl) dijalankan ulang dalam proses CLI terpisah menggunakan artefak model tersimpan ([outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl)):

- `ex_01` (`"I am excited about the trip but nervous about flying."`) → `["excitement", "nervousness"]` (`0.617761`, `0.447748`)
- `ex_02` (`"Thank you so much for taking the time to help me fix this issue, I truly appreciate it!"`) → `["gratitude", "admiration"]` (`0.993649`, `0.443557`)
- `ex_03` (`"I can't believe they canceled the concert again!! So angry and disappointed right now :("`) → `["disappointment"]` (`0.706867`)
- `ex_04` (`"The meeting starts at 3 PM in conference room B on the second floor."`) → `["neutral"]` (`0.792018`)
- `ex_05` (`"Wait, how did you pull that off?? Honestly amazed and a bit curious lol 😂"`) → `["curiosity", "amusement"]` (`0.989946`, `0.624449`)
- `ex_06` (`"I feel awful about forgetting my friend's birthday yesterday."`) → `["sadness"]` (`0.248415`, `fallback_applied = true`)
- `ex_07` (`"Phew, the test results finally came back negative! What a huge weight off my shoulders."`) → `["neutral"]` (`0.338721`)
- `ex_08` (`"I love this community so much, everyone here is genuinely caring and supportive <3"`) → `["love"]` (`0.880851`)

Validasi input error pada `run.py predict` juga terverifikasi menghasilkan kode keluar `1` dengan nomor baris dan penyebabnya (contoh: `ERROR: Baris 2: input kosong — field 'text' tidak boleh kosong atau spasi saja.` dan `ERROR: Baris 1: skema salah — field wajib 'text' tidak ditemukan.`).

### 6.3 Aplikasi Streamlit dan Tautan Artefak

Jalankan aplikasi Streamlit bertema gelap ([.streamlit/config.toml](.streamlit/config.toml)) dengan perintah:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Tautan screenshot PNG *full-page* (seluruh 3 halaman telah diuji pada browser desktop `1440px`, tema gelap aktif, input valid dan invalid diverifikasi):**
- Halaman 1 — Inferensi Emosi: [outputs/screenshots/inferensi_emosi.png](outputs/screenshots/inferensi_emosi.png)
- Halaman 2 — Evaluasi Model: [outputs/screenshots/evaluasi_model.png](outputs/screenshots/evaluasi_model.png)
- Halaman 3 — Audit Data & Error Analysis: [outputs/screenshots/audit_data_error.png](outputs/screenshots/audit_data_error.png)

**Artefak utama proyek:**
- Kode & konfigurasi: [run.py](run.py), [app.py](app.py), [requirements.txt](requirements.txt), [.streamlit/config.toml](.streamlit/config.toml), [src/prepare.py](src/prepare.py), [src/features.py](src/features.py), [src/modeling.py](src/modeling.py), [src/evaluate.py](src/evaluate.py), [src/visualize.py](src/visualize.py), [src/predict.py](src/predict.py)
- Audit & pembagian data: [outputs/data_audit.json](outputs/data_audit.json), [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl), [outputs/splits/split_meta.json](outputs/splits/split_meta.json)
- Pelatihan & model tersimpan: [outputs/training/experiments.csv](outputs/training/experiments.csv), [outputs/training/selection.json](outputs/training/selection.json), [outputs/effective_config.json](outputs/effective_config.json), [outputs/models/selected_model.joblib](outputs/models/selected_model.joblib), [outputs/models/baseline.joblib](outputs/models/baseline.joblib)
- Evaluasi & inferensi: [outputs/metrics/final.json](outputs/metrics/final.json), [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl), [examples/inference.jsonl](examples/inference.jsonl), [outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl)
