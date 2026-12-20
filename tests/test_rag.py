"""Uji pencarian RAG tanpa LLM dan tanpa API key.

Jalankan:  python tests/test_rag.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import rag  # noqa: E402

QUESTIONS = [
    "Kapan waktu terbaik menyiram tanaman?",
    "Apa tanda tanaman kelebihan air?",
    "Bagaimana cara mengatasi kutu daun?",
    "Berapa suhu ideal untuk cabai?",
    "Berapa pH ideal hidroponik?",
    "Apa fungsi pupuk NPK?",
    "Cara merawat pohon mangga?",
    "Siapa presiden Indonesia?",
]

print(f"Indeks dibangun ulang: {rag.build_index(force=True)} potongan (model: {rag.EMBED_MODEL})")

for q in QUESTIONS:
    print(f"\nQ: {q}")
    hits = rag.search(q, k=3)
    if not hits:
        print("  (tidak ada dokumen relevan)")
    for h in hits:
        print(f"  - {h['source']} > {h['section']} (jarak {h['distance']})")
