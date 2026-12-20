"""Cek cepat: semua impor yang dipakai src/app.py tersedia dan kompatibel.

Jalankan:  python tests/check_imports.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import groq  # noqa: E402
import streamlit  # noqa: E402
import rag  # noqa: E402
from dotenv import load_dotenv  # noqa: E402,F401
from mcp import ClientSession, StdioServerParameters  # noqa: E402,F401
from mcp.client.stdio import stdio_client  # noqa: E402,F401

print("Impor OK | groq", groq.__version__, "| streamlit", streamlit.__version__)
print("Model embedding:", rag.EMBED_MODEL)
