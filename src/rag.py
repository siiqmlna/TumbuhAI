"""Modul RAG Kebun Pintar.

- Memuat dokumen Markdown dari data/docs
- Memecah per bagian (heading level 2) agar sumber bisa disebutkan secara spesifik
- Embedding: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (di-cache di memori)
- Vector store: ChromaDB (persisten di data/chroma)
- Pencarian hibrida: kemiripan vektor (cosine) + pencocokan kata kunci (termasuk istilah pendek seperti NPK, POC, pH, EC)
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import chromadb

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "docs"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION = "panduan_kebun"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Jarak (cosine distance) di atas ini dianggap tidak relevan.
# Makin kecil = makin mirip. Bisa diatur lewat parameter search().
DEFAULT_MAX_DISTANCE = 0.6

_collection_cache: Any = None


@lru_cache(maxsize=1)
def _embedding_fn():
    """Muat model embedding satu kali per proses; utamakan cache lokal agar instan & tahan offline."""
    from chromadb.utils import embedding_functions

    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL,
            local_files_only=True,
        )
    except Exception:
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)


@lru_cache(maxsize=1)
def _client() -> chromadb.ClientAPI:
    import chromadb

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def split_markdown(text: str, source: str) -> list[dict[str, str]]:
    """Pecah dokumen Markdown per heading level 2 (##).

    Mengembalikan list dict: {source, section, text}. Judul dokumen (#) ikut
    ditambahkan ke setiap potongan agar konteks tidak hilang.
    """
    lines = text.splitlines()
    doc_title = source
    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    chunks: list[dict[str, str]] = []
    current_title = "Pendahuluan"
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            chunks.append(
                {
                    "source": source,
                    "section": current_title,
                    "text": f"{doc_title} - {current_title}\n\n{body}",
                }
            )

    for line in lines:
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            flush()
            buffer = []
            current_title = line[3:].strip()
        else:
            buffer.append(line)
    flush()
    return chunks


def load_chunks() -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(split_markdown(text, path.name))
    return chunks


def build_index(force: bool = True) -> int:
    """Bangun (ulang) indeks vektor dari dokumen. Mengembalikan jumlah potongan."""
    global _collection_cache
    _collection_cache = None

    client = _client()
    if force:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )
    chunks = load_chunks()
    if not chunks:
        _collection_cache = collection
        return 0
    collection.add(
        ids=[f"{c['source']}::{i}" for i, c in enumerate(chunks)],
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks],
    )
    _collection_cache = collection
    return len(chunks)


def _get_collection():
    global _collection_cache
    if _collection_cache is not None:
        return _collection_cache

    client = _client()
    try:
        _collection_cache = client.get_collection(name=COLLECTION, embedding_function=_embedding_fn())
    except Exception:
        # Indeks belum ada: bangun otomatis.
        build_index(force=True)
        _collection_cache = client.get_collection(name=COLLECTION, embedding_function=_embedding_fn())
    return _collection_cache


STOPWORDS = {
    "ada", "adalah", "agar", "akan", "apa", "apakah", "atau", "bagaimana", "berapa",
    "bila", "bisa", "cara", "coba", "dalam", "dan", "dari", "dengan", "di", "harus",
    "ini", "itu", "jadi", "jelaskan", "jika", "juga", "kalau", "kami", "kamu", "kapan",
    "ke", "kenapa", "kita", "lagi", "lebih", "mana", "mau", "mengapa", "nya", "oleh",
    "pada", "paling", "perlu", "saat", "saja", "saya", "sebutkan", "sedang", "sekarang",
    "siapa", "sudah", "supaya", "tak", "tanaman", "tentang", "tidak", "tolong", "untuk",
    "ya", "yaitu", "yang", "yg",
}


def _keywords(text: str) -> list[str]:
    """Ekstrak kata kunci unik (termasuk istilah pendek 2-3 huruf seperti pH, EC, NPK, POC)."""
    words = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    return list(dict.fromkeys(w for w in words if w not in STOPWORDS and not w.isdigit()))


def _matches_keyword(word: str, text_lower: str) -> bool:
    """Kata pendek (<=3 huruf) dicocokkan per batas kata agar akurat (misal 'ph' tidak cocok dengan 'aphid')."""
    if len(word) <= 3:
        return re.search(rf"\b{re.escape(word)}\b", text_lower) is not None
    return word in text_lower


def search(query: str, k: int = 3, max_distance: float = DEFAULT_MAX_DISTANCE) -> list[dict[str, Any]]:
    """Pencarian hibrida: kandidat dari vektor, lalu disaring dan diurutkan dengan kata kunci.

    Potongan lolos jika cocok >= 2 kata kunci unik, atau cocok 1 kata kunci dengan
    jarak cosine <= max_distance. List kosong berarti informasi tidak tersedia di dokumen.
    """
    keywords = _keywords(query)
    candidates = _vector_search(query, k=50, max_distance=1.0)
    scored: list[tuple[int, dict[str, Any]]] = []
    for h in candidates:
        text_lower = h["text"].lower()
        overlap = sum(1 for w in keywords if _matches_keyword(w, text_lower))
        if overlap >= 2 or (overlap == 1 and h["distance"] <= max_distance):
            scored.append((overlap, h))
    scored.sort(key=lambda x: (-x[0], x[1]["distance"]))
    return [h for _, h in scored[:k]]


def _vector_search(
    query: str,
    k: int = 3,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> list[dict[str, Any]]:
    """Cari potongan dokumen paling relevan berdasarkan jarak cosine."""
    query = (query or "").strip()
    if not query:
        return []
    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []
    res = collection.query(query_texts=[query], n_results=min(k, total))
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    hits: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        if dist <= max_distance:
            hits.append(
                {
                    "source": str(meta["source"]),
                    "section": str(meta["section"]),
                    "text": doc,
                    "distance": round(float(dist), 3),
                }
            )
    return hits


if __name__ == "__main__":
    n = build_index(force=True)
    print(f"Indeks dibuat: {n} potongan dari {DOCS_DIR}")
    for q in ["Kapan waktu terbaik menyiram tanaman?", "Apa itu POC?"]:
        print(f"\nQ: {q}")
        results = search(q)
        if not results:
            print("  (tidak ada dokumen relevan)")
        for h in results:
            print(f"  - {h['source']} > {h['section']} (jarak {h['distance']})")
