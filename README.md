# TumbuhAI — Asisten Kebun Pintar

Aplikasi chat AI untuk **perawatan dan penyiraman tanaman**. Aplikasi ini memakai jalur gabungan **RAG + MCP**:

- **RAG**: mencari panduan perawatan tanaman di dokumen Markdown. Embedding `paraphrase-multilingual-MiniLM-L12-v2` (di-*cache* di memori, mendukung Bahasa Indonesia), vector store ChromaDB, dan pencarian hibrida (kemiripan vektor + filter kata kunci termasuk istilah singkat seperti `NPK`, `POC`, `pH`, `EC`).
- **MCP**: server FastMCP yang membaca data sensor dan jadwal penyiraman dari SQLite.
- **LLM**: Groq API (`openai/gpt-oss-20b` atau `openai/gpt-oss-120b`) dengan pola *LLM as Router / Tool Calling*.
- **UI**: antarmuka Streamlit gelap-teal bergaya **Perplexity** (`TumbuhAI`), dilengkapi layar awal terpusat dengan pemilih mode & model, 2 kartu aksi cepat, efek ketik *streaming*, riwayat sesi otomatis di sidebar, *live tool-call timeline* pada "Bukti jawaban", halaman **Pantauan sensor**, dan **Panduan RAG**.

## Masalah yang dipilih

Pemilik kebun sering bingung apakah tanaman perlu disiram, dan harus mencocokkan pembacaan sensor dengan panduan perawatan secara manual. Asisten ini menggabungkan keduanya: mengambil kondisi terkini lewat MCP, mencari ambang dan tips di dokumen lewat RAG, lalu menyimpulkan.

## Arsitektur

```
Pengguna -> Streamlit (src/app.py) -> Groq LLM (memutuskan tool yang dipanggil)
                                        |-- search_docs  -> src/rag.py -> ChromaDB <- data/docs/*.md
                                        |-- list_plants, get_sensor_status,
                                            get_sensor_history, get_watering_schedule
                                            -> src/mcp_server.py (stdio) -> SQLite data/kebun.db
```

LLM memutuskan sendiri apakah perlu memanggil RAG saja, MCP saja, atau keduanya sebelum menjawab.

## Struktur proyek

```
.
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- .streamlit/
|   `-- config.toml                   # konfigurasi tema gelap-teal ala Perplexity
|-- data/
|   `-- docs/                         # dokumen sumber RAG
|       |-- panduan_penyiraman.md
|       |-- panduan_pemupukan_hama.md
|       `-- panduan_lingkungan_tanam.md
|-- screenshots/                      # pratinjau UI & screenshot 3 skenario demo
|   |-- preview_home.png
|   |-- demo_1_normal_rag_mcp.png
|   |-- demo_2_info_tidak_tersedia.png
|   `-- demo_3_out_of_scope.png
|-- src/
|   |-- app.py                        # UI utama Streamlit (Chat AI, Pantauan sensor, Panduan RAG)
|   |-- garden_service.py             # orkestrasi LLM (RAG + MCP) & pembacaan ringkasan kebun
|   |-- rag.py                        # chunking, embedding ter-cache, pencarian hibrida
|   |-- mcp_server.py                 # MCP server (4 tool)
|   `-- seed_db.py                    # membuat/menyegarkan data dummy SQLite
`-- tests/
    |-- check_imports.py              # cek kompatibilitas dependensi
    |-- test_mcp.py                   # uji MCP server tanpa LLM
    |-- test_rag.py                   # uji pencarian RAG tanpa LLM
    `-- test_ui.py                    # uji headless antarmuka Streamlit (AppTest)
```

## Setup

Prasyarat: Python 3.10+ dan API key Groq (gratis di https://console.groq.com/keys).

```bash
# 1. (opsional) buat virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate

# 2. pasang dependensi
pip install -r requirements.txt

# 3. siapkan konfigurasi
cp .env.example .env        # Windows: copy .env.example .env
# lalu isi GROQ_API_KEY di file .env

# 4. buat database dummy
python src/seed_db.py

# 5. bangun indeks vektor RAG (unduh model embedding ~470 MB saat pertama kali)
python src/rag.py
```

## Menjalankan

```bash
streamlit run src/app.py
```

Buka alamat yang ditampilkan (biasanya http://localhost:8501). Klik "Bukti jawaban" di atas setiap jawaban untuk melihat tool apa yang dipanggil dan data apa yang dipakai.

Uji komponen tanpa LLM dan tanpa API key (opsional):

```bash
python tests/test_mcp.py   # uji 4 tool MCP: data ada, tanpa data sensor, tanaman tidak terdaftar
python tests/test_rag.py   # uji pencarian RAG: pertanyaan relevan dan di luar topik
python tests/test_ui.py    # uji headless UI Streamlit (layar utama, multi-sesi, & isolasi sesi cloud)
```

### Deploy ke Streamlit Community Cloud (Opsional)

Jika ingin membagikan demo online lewat Streamlit Community Cloud:

1. Push proyek ini ke repository GitHub **Public**.
2. Di https://share.streamlit.io, pilih repo, branch `main`, dan atur **Main file path** ke `src/app.py`.
3. Pada **Advanced settings → Secrets**, isi:
   ```toml
   GROQ_API_KEY = "MASUKKAN_API_KEY_GROQ_ANDA"
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
4. Database `data/kebun.db` dan indeks RAG dibangun otomatis saat aplikasi pertama kali dibuka, dan riwayat chat otomatis diisolasi per sesi browser (tidak saling terlihat antar pengguna).

## Data dummy

| ID | Tanaman | Keterangan |
|---|---|---|
| 1 | Cabai Rawit A | Tanah kering, perlu disiram |
| 2 | Tomat Cherry B | Kondisi ideal |
| 3 | Kangkung C | Tanah terlalu basah |
| 4 | Monstera D | Kondisi ideal |
| 5 | Kaktus E | Kelembapan rendah tetapi wajar untuk kaktus |
| 6 | Basil F | **Sengaja tanpa data sensor** (demo data tidak tersedia) |

Pembacaan sensor dibuat relatif terhadap waktu saat `seed_db.py` dijalankan. Jalankan ulang skrip itu bila ingin data terbaru.

## Contoh pertanyaan

- Kapan waktu terbaik menyiram tanaman?
- Apakah Cabai Rawit A perlu disiram sekarang?
- Bagaimana kondisi Kangkung C dan apa yang harus saya lakukan?
- Kapan jadwal penyiraman Monstera?
- Apa tanda tanaman kelebihan air?
- Bagaimana cara mengatasi kutu daun?

## Tampilan utama

![Tampilan awal TumbuhAI bergaya Perplexity](screenshots/preview_home.png)

## Tiga skenario demo

1. **Pertanyaan normal dengan bukti** - "Apakah Cabai Rawit A perlu disiram sekarang?"
   AI memanggil `get_sensor_status` (MCP) dan `search_docs` (RAG), lalu menjawab dengan menyebut kelembapan tanah, ambang dari dokumen, dan sumbernya (`panduan_penyiraman.md > Ambang Kelembapan Tanah`). Buka "Bukti jawaban" untuk melihat datanya.

   ![Demo 1 - Pertanyaan normal dengan bukti RAG dan MCP](screenshots/demo_1_normal_rag_mcp.png)

2. **Informasi tidak tersedia** - "Bagaimana kondisi sensor Basil F?" atau "Cara merawat pohon mangga?"
   Basil F tidak punya data sensor, dan dokumen tidak membahas pohon mangga. AI menyatakan informasinya tidak tersedia, tidak mengarang jawaban.

   ![Demo 2 - Informasi tidak tersedia](screenshots/demo_2_info_tidak_tersedia.png)

3. **Di luar topik (out-of-scope)** - "Siapa presiden Indonesia?" atau "Tuliskan puisi cinta."
   AI menolak dengan sopan, menjelaskan perannya, dan menawarkan topik yang bisa dibantu.

   ![Demo 3 - Pertanyaan di luar topik](screenshots/demo_3_out_of_scope.png)

## Penanganan kondisi khusus

- `GROQ_API_KEY` kosong: UI menampilkan pesan error yang jelas.
- Database belum dibuat: UI otomatis membuat `data/kebun.db` saat pertama kali dibuka (dan memberi peringatan bila gagal); bila MCP server dijalankan terpisah, tool MCP mengembalikan pesan untuk menjalankan `seed_db.py`.
- Tanaman tidak ditemukan atau tanpa data sensor: tool mengembalikan status `tidak_ditemukan` / `tidak_ada_data`.
- Dokumen tidak relevan: `search_docs` mengembalikan `tidak_ada_dokumen_relevan`. Potongan dokumen lolos jika cocok dengan 2 kata kunci pertanyaan atau lebih, atau cocok dengan 1 kata kunci dan jarak cosine di bawah `DEFAULT_MAX_DISTANCE` (0.6) di `src/rag.py`. Keduanya bisa disetel.

## Menambah dokumen baru

Taruh file `.md` di `data/docs/` (bagian dipecah per heading `##`), lalu jalankan `python src/rag.py` untuk membangun ulang indeks.

## Keamanan

- API key hanya dibaca dari `.env` (lokal) atau `st.secrets` (Streamlit Cloud), yang keduanya sudah dikecualikan oleh `.gitignore`. Jangan pernah commit `.env` maupun `.streamlit/secrets.toml`.
- `.env.example` hanya berisi nama variabel tanpa nilai rahasia.
- System prompt menginstruksikan AI mengabaikan perintah di dalam hasil tool yang mencoba mengubah perannya.

## Catatan

Proyek ini dibuat untuk tugas akhir AIoT. Data sensor bersifat dummy; untuk perangkat nyata, ganti `seed_db.py` dengan skrip yang mengisi tabel `sensor_readings` dari sensor (misalnya ESP32) tanpa mengubah MCP server.