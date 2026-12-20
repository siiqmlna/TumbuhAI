"""Aplikasi Asisten Kebun Pintar (Streamlit).

Fitur utama:
- Tema gelap-teal bergaya dengan layar awal terpusat, mode selector, & 2 kartu aksi cepat
- Sidebar navigasi minimalis (Obrolan baru, Obrolan, Pantauan sensor, Panduan RAG, Riwayat sesi)
- Timeline "Bukti jawaban" (RAG ChromaDB + MCP SQLite) dengan efek ketik streaming real-time
- Halaman "Pantauan sensor" dan "Panduan RAG" terintegrasi di sidebar

Jalankan:  streamlit run src/app.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import garden_service as gs  # noqa: E402
import rag  # noqa: E402
import seed_db  # noqa: E402

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="TumbuhAI · Asisten Kebun Pintar",
    page_icon=":material/eco:",
    layout="centered",
)

PERPLEXITY_CSS = """
<style>
.st-key-hero_composer {
    background-color: #202222;
    border: 1px solid #323536;
    border-radius: 16px;
    padding: 0.65rem 0.9rem 0.6rem 0.9rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
}
.st-key-hero_prompt_input input,
.st-key-hero_prompt_input [data-baseweb="input"],
.st-key-hero_prompt_input [data-baseweb="base-input"],
.st-key-hero_prompt_input [data-testid="stTextInputRootElement"] {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.st-key-hero_prompt_input input {
    padding-left: 0.25rem !important;
    font-size: 0.98rem !important;
}
.st-key-hero_submit button {
    border-radius: 999px !important;
    min-height: 2.35rem !important;
    background-color: #E5E7EB !important;
    color: #121314 !important;
    border: none !important;
}
.st-key-hero_submit button:hover {
    background-color: #20B8CD !important;
    color: #0B1214 !important;
}
.st-key-btn_new_chat button,
.st-key-nav_chat button,
.st-key-nav_monitor button,
.st-key-nav_docs button,
.st-key-btn_delete_current button,
[class*="st-key-hist_"] button,
.st-key-btn_new_chat button > div,
.st-key-nav_chat button > div,
.st-key-nav_monitor button > div,
.st-key-nav_docs button > div,
.st-key-btn_delete_current button > div,
[class*="st-key-hist_"] button > div {
    justify-content: flex-start !important;
    text-align: left !important;
}
.st-key-btn_new_chat button,
.st-key-nav_chat button,
.st-key-nav_monitor button,
.st-key-nav_docs button,
.st-key-btn_delete_current button,
[class*="st-key-hist_"] button {
    padding-left: 0.65rem !important;
}
.st-key-card_btn_1 button,
.st-key-card_btn_2 button {
    height: auto !important;
    min-height: 112px !important;
    padding: 1rem 1.15rem !important;
    border-radius: 14px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    align-items: flex-start !important;
    white-space: normal !important;
    transition: transform 0.15s ease, border-color 0.15s ease, filter 0.15s ease;
}
.st-key-card_btn_1 button > div,
.st-key-card_btn_2 button > div,
.st-key-card_btn_1 button p,
.st-key-card_btn_2 button p,
.st-key-card_btn_1 button span,
.st-key-card_btn_2 button span {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    text-align: left !important;
}
.st-key-card_btn_1 button > div,
.st-key-card_btn_2 button > div {
    width: 100% !important;
    align-items: flex-start !important;
}
.st-key-card_btn_1 button p,
.st-key-card_btn_2 button p {
    width: 100% !important;
    line-height: 1.5 !important;
    margin: 0 !important;
}
.st-key-card_btn_1 button {
    background: linear-gradient(135deg, #0E4D57 0%, #157F8E 55%, #1D99AA 100%) !important;
    border: 1px solid rgba(32, 184, 205, 0.45) !important;
    color: #F8FAFC !important;
}
.st-key-card_btn_2 button {
    background: linear-gradient(135deg, #132124 0%, #0F2F35 60%, #113C43 100%) !important;
    border: 1px solid rgba(32, 184, 205, 0.28) !important;
    color: #E2E8F0 !important;
}
.st-key-card_btn_1 button:hover,
.st-key-card_btn_2 button:hover {
    border-color: #20B8CD !important;
    filter: brightness(1.06);
}
</style>
"""
st.html(PERPLEXITY_CSS)

SUGGESTIONS: dict[str, str] = {
    ":blue[:material/sensors:] Kondisi Kangkung C": (
        "Bagaimana kondisi Kangkung C dan apa yang harus saya lakukan?"
    ),
    ":violet[:material/schedule:] Jadwal Monstera": (
        "Kapan jadwal penyiraman Monstera?"
    ),
    ":orange[:material/bug_report:] Atasi kutu daun": (
        "Bagaimana cara mengatasi kutu daun?"
    ),
    ":gray[:material/sensors_off:] Sensor Basil F (kosong)": (
        "Bagaimana kondisi sensor Basil F?"
    ),
    ":gray[:material/help:] Pohon mangga (tanpa dok)": (
        "Cara merawat pohon mangga?"
    ),
    ":red[:material/block:] Tes luar topik": (
        "Siapa presiden Indonesia saat ini?"
    ),
}

SEARCH_MODES: dict[str, str] = {
    "Otomatis": ":material/search: Otomatis",
    "Sensor": ":material/sensors: Sensor",
    "Panduan": ":material/menu_book: Panduan",
}

MODE_HINTS: dict[str, str] = {
    "Otomatis": "",
    "Sensor": " (fokus cek data sensor atau jadwal via MCP)",
    "Panduan": " (fokus cek panduan perawatan dari dokumen RAG)",
}


@st.cache_resource(max_entries=2)
def get_groq_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


@st.cache_data(ttl=30)
def get_cached_garden_snapshot(db_mtime: float) -> dict[str, Any]:
    _ = db_mtime
    return gs.fetch_garden_snapshot(gs.DB_PATH)


@st.cache_data(ttl=120)
def get_doc_chunk_count() -> int:
    return len(rag.load_chunks())


@st.cache_data(ttl=120)
def load_markdown_docs() -> dict[str, str]:
    docs: dict[str, str] = {}
    if rag.DOCS_DIR.exists():
        for path in sorted(rag.DOCS_DIR.glob("*.md")):
            docs[path.name] = path.read_text(encoding="utf-8")
    return docs


def get_config_value(name: str, default: str = "") -> str:
    """Baca konfigurasi dari environment/.env terlebih dahulu, lalu st.secrets (Streamlit Cloud)."""
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(name)
        if secret_val is not None:
            text = str(secret_val).strip()
            if text:
                return text
    except Exception:  # noqa: BLE001
        pass
    return default


def should_persist_chat() -> bool:
    """Simpan riwayat ke file hanya di lokal agar sesi antar pengunjung di cloud tidak tercampur."""
    flag = os.getenv("PERSIST_CHAT_HISTORY", "").strip().lower()
    if flag in {"true", "1", "yes"}:
        return True
    if flag in {"false", "0", "no"}:
        return False
    if os.getenv("STREAMLIT_SHARING_MODE") or Path("/mount/src").exists():
        return False
    if not (BASE_DIR / ".env").exists() and not os.getenv("GROQ_API_KEY", "").strip():
        if get_config_value("GROQ_API_KEY"):
            return False
    return True


def persist_conversations(conversations: list[dict[str, Any]]) -> None:
    if should_persist_chat():
        gs.save_conversations(conversations)


# =====================================================================
# INISIALISASI STATE & CALLBACK MULTI-SESI
# =====================================================================
if "conversations" not in st.session_state:
    st.session_state.conversations = gs.load_conversations() if should_persist_chat() else []
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None
if "selected_model" not in st.session_state:
    configured_model = get_config_value("GROQ_MODEL", gs.DEFAULT_MODEL)
    st.session_state.selected_model = (
        configured_model if configured_model in gs.MODEL_OPTIONS else gs.DEFAULT_MODEL
    )
if "active_view" not in st.session_state:
    st.session_state.active_view = "chat"
if "search_mode" not in st.session_state:
    st.session_state.search_mode = "Otomatis"


def get_active_conversation() -> dict[str, Any] | None:
    cid = st.session_state.current_chat_id
    if not cid:
        return None
    for conv in st.session_state.conversations:
        if conv["id"] == cid:
            return conv
    return None


def start_new_chat() -> None:
    st.session_state.current_chat_id = None
    st.session_state.active_view = "chat"
    st.session_state.pop("suggestion_pills", None)
    st.session_state.pop("hero_prompt_input", None)


def set_view(view_name: str) -> None:
    st.session_state.active_view = view_name


def select_chat(chat_id: str) -> None:
    st.session_state.current_chat_id = chat_id
    st.session_state.active_view = "chat"


def sync_model_from(source_key: str) -> None:
    chosen = st.session_state.get(source_key)
    if chosen in gs.MODEL_OPTIONS:
        st.session_state.selected_model = chosen


def delete_current_chat() -> None:
    cid = st.session_state.current_chat_id
    if not cid:
        return
    st.session_state.conversations = [
        c for c in st.session_state.conversations if c["id"] != cid
    ]
    st.session_state.current_chat_id = None
    persist_conversations(st.session_state.conversations)


def clear_all_chats() -> None:
    st.session_state.conversations = []
    st.session_state.current_chat_id = None
    persist_conversations([])


def save_feedback(chat_id: str, msg_idx: int) -> None:
    fb_key = f"fb_{chat_id}_{msg_idx}"
    val = st.session_state.get(fb_key)
    for conv in st.session_state.conversations:
        if conv["id"] == chat_id and 0 <= msg_idx < len(conv["messages"]):
            conv["messages"][msg_idx]["feedback"] = val
            persist_conversations(st.session_state.conversations)
            break


def render_sidebar_history(slot: Any) -> None:
    """Gambar daftar riwayat sesi di dalam slot sidebar."""
    with slot:
        convs: list[dict[str, Any]] = st.session_state.conversations
        if not convs:
            st.caption("Belum ada sesi terbaru.")
            return

        active_id = st.session_state.current_chat_id
        in_chat_view = st.session_state.get("active_view") == "chat"
        for conv in convs[:15]:
            is_current = in_chat_view and conv["id"] == active_id
            st.button(
                conv.get("title") or "Sesi kebun",
                key=f"hist_{conv['id']}",
                icon=":material/chat_bubble:" if is_current else ":material/chat_bubble_outline:",
                type="secondary" if is_current else "tertiary",
                width="stretch",
                on_click=select_chat,
                args=(conv["id"],),
            )

        if active_id:
            st.button(
                "Hapus sesi ini",
                key="btn_delete_current",
                icon=":material/delete:",
                type="tertiary",
                width="stretch",
                on_click=delete_current_chat,
            )


def render_step_body(step: dict[str, Any]) -> None:
    """Tampilkan rincian bukti satu pemanggilan tool (RAG atau MCP)."""
    kind = step.get("jenis", "?")
    args = step.get("argumen") or {}
    raw_result = step.get("hasil", "")

    badge = (
        ":blue-badge[:material/menu_book: Dokumen RAG]"
        if kind == "RAG"
        else ":green-badge[:material/database: Data kebun MCP]"
        if kind == "MCP"
        else ":red-badge[:material/error: Kendala tool]"
    )
    args_str = json.dumps(args, ensure_ascii=False)
    st.markdown(f"{badge} `{step.get('tool', '')}({args_str})`")

    try:
        parsed = json.loads(raw_result)
    except (json.JSONDecodeError, TypeError):
        st.code(str(raw_result))
        return

    status_val = parsed.get("status")
    if kind == "RAG" and status_val == "ok" and isinstance(parsed.get("hasil"), list):
        for item in parsed["hasil"]:
            jarak = item.get("jarak")
            sim_info = f" · jarak cosine `{jarak}`" if jarak is not None else ""
            st.caption(f":material/article: **{item.get('sumber')} › {item.get('bagian')}**{sim_info}")
            snippet = str(item.get("isi", "")).strip()
            preview = snippet if len(snippet) <= 320 else snippet[:320].rsplit(" ", 1)[0] + "…"
            st.markdown(f"> {preview.replace(chr(10), chr(10) + '> ')}")
    elif status_val in {"tidak_ada_dokumen_relevan", "tidak_ada_data", "tidak_ditemukan", "kosong", "error"}:
        st.caption(f":material/info: {parsed.get('pesan', 'Data tidak tersedia.')}")
        st.json(parsed, expanded=False)
    else:
        st.json(parsed, expanded=False)


def render_trace_history(trace: list[dict[str, Any]], elapsed: float | None = None) -> None:
    """Tampilkan bukti pemanggilan tool secara ringkas tepat di atas balasan AI."""
    if not trace:
        return
    dur_str = f" ({elapsed:.1f} dtk)" if elapsed is not None else ""
    label = f"Bukti jawaban · {len(trace)} sumber diperiksa{dur_str}"
    with st.expander(label, type="compact", icon=":material/fact_check:"):
        for step in trace:
            step_title = gs.describe_tool_call(step.get("tool", ""), step.get("argumen") or {})
            with st.expander(step_title, type="step"):
                render_step_body(step)


# =====================================================================
# PENGECEKAN KONFIGURASI DASAR
# =====================================================================
api_key = get_config_value("GROQ_API_KEY")
if not gs.DB_PATH.exists():
    try:
        seed_db.seed_database()
    except OSError:
        pass
db_exists = gs.DB_PATH.exists()
db_mtime = gs.DB_PATH.stat().st_mtime if db_exists else 0.0
snapshot = get_cached_garden_snapshot(db_mtime) if db_exists else {"available": False, "plants": []}
active_view = st.session_state.get("active_view", "chat")

# =====================================================================
# SIDEBAR MINIMALIS 
# =====================================================================
with st.sidebar:
    st.markdown("#### :blue[:material/eco:] TumbuhAI")

    st.button(
        "Obrolan baru",
        icon=":material/add:",
        type="tertiary",
        width="stretch",
        key="btn_new_chat",
        on_click=start_new_chat,
    )
    st.button(
        "Obrolan",
        icon=":material/chat_bubble_outline:",
        type="secondary" if active_view == "chat" else "tertiary",
        width="stretch",
        key="nav_chat",
        on_click=set_view,
        args=("chat",),
    )
    st.button(
        "Pantauan sensor",
        icon=":material/monitoring:",
        type="secondary" if active_view == "monitor" else "tertiary",
        width="stretch",
        key="nav_monitor",
        on_click=set_view,
        args=("monitor",),
    )
    st.button(
        "Panduan RAG",
        icon=":material/menu_book:",
        type="secondary" if active_view == "docs" else "tertiary",
        width="stretch",
        key="nav_docs",
        on_click=set_view,
        args=("docs",),
    )

    st.space("small")
    st.caption("Sesi terbaru")
    history_slot = st.container()

    st.space("small")
    with st.popover("Pengaturan & data", icon=":material/tune:", width="stretch"):
        model_idx = (
            gs.MODEL_OPTIONS.index(st.session_state.selected_model)
            if st.session_state.selected_model in gs.MODEL_OPTIONS
            else 0
        )
        st.selectbox(
            "Model bahasa (Groq)",
            options=gs.MODEL_OPTIONS,
            index=model_idx,
            key="sidebar_model_select",
            on_change=sync_model_from,
            args=("sidebar_model_select",),
            help="Model LLM yang bertindak sebagai asisten percakapan & pemanggil tool.",
        )

        plant_count = len(snapshot["plants"]) if snapshot.get("available") else 0
        chunk_count = get_doc_chunk_count()
        st.markdown(
            f":green-badge[:material/database: {plant_count} tanaman] "
            f":blue-badge[:material/menu_book: {chunk_count} bagian panduan]"
        )

        if st.button(
            "Segarkan data sensor SQLite",
            icon=":material/refresh:",
            key="btn_reseed",
            width="stretch",
            help="Buat ulang pembacaan sensor dummy 24 jam terakhir.",
        ):
            seed_db.seed_database()
            st.cache_data.clear()
            st.toast("Data sensor simulasi diperbarui.", icon=":material/check_circle:")
            st.rerun()

        st.button(
            "Hapus semua riwayat sesi",
            icon=":material/delete_sweep:",
            key="btn_clear_all_chats",
            width="stretch",
            disabled=not st.session_state.conversations,
            on_click=clear_all_chats,
        )

if not api_key:
    render_sidebar_history(history_slot)
    st.error(
        "Salin file `.env.example` menjadi `.env`, lalu isi variabel `GROQ_API_KEY` dari konsol Groq.",
        title="API key Groq belum diatur",
        icon=":material/key_off:",
    )
    st.stop()

if not db_exists:
    st.warning(
        "File `data/kebun.db` belum ditemukan. Buka **Pengaturan & data** di sidebar lalu klik "
        "**Segarkan data sensor SQLite**, atau jalankan `python src/seed_db.py`.",
        title="Database kebun belum tersedia",
        icon=":material/database:",
    )

# =====================================================================
# HALAMAN 1: LAYAR AWAL & OBROLAN 
# =====================================================================
if active_view == "chat":
    active_conv = get_active_conversation()
    current_messages: list[dict[str, Any]] = active_conv["messages"] if active_conv else []

    prompt: str | None = None
    hero_slot = st.empty()

    if not current_messages:
        with hero_slot.container():
            st.space("large")
            st.markdown("## :blue[:material/eco:]", text_alignment="center")
            st.subheader("Apa yang ingin Anda ketahui?", text_alignment="center")
            st.space("small")

            with st.container(border=True, key="hero_composer"):
                with st.form("hero_form", border=False, enter_to_submit=True):
                    hero_text = st.text_input(
                        "Tanya kebun",
                        placeholder="Tanya kondisi sensor, jadwal siram, atau panduan perawatan tanaman...",
                        label_visibility="collapsed",
                        key="hero_prompt_input",
                    )
                    ctrl_mode, ctrl_model, ctrl_send = st.columns(
                        [5, 3, 1], vertical_alignment="center"
                    )
                    with ctrl_mode:
                        st.segmented_control(
                            "Mode pencarian",
                            options=list(SEARCH_MODES.keys()),
                            format_func=lambda k: SEARCH_MODES[k],
                            required=True,
                            key="search_mode",
                            label_visibility="collapsed",
                        )
                    with ctrl_model:
                        hero_model_idx = (
                            gs.MODEL_OPTIONS.index(st.session_state.selected_model)
                            if st.session_state.selected_model in gs.MODEL_OPTIONS
                            else 0
                        )
                        hero_model = st.selectbox(
                            "Model",
                            options=gs.MODEL_OPTIONS,
                            index=hero_model_idx,
                            key="hero_model_select",
                            label_visibility="collapsed",
                        )
                    with ctrl_send:
                        submitted = st.form_submit_button(
                            "",
                            icon=":material/arrow_upward:",
                            type="primary",
                            width="stretch",
                            key="hero_submit",
                        )

            if submitted and hero_text.strip():
                st.session_state.selected_model = hero_model
                prompt = hero_text.strip()

            st.space("small")
            card_left, card_right = st.columns(2, gap="medium")
            with card_left:
                if st.button(
                    ":material/search: **Cek & analisis kebun**  \n"
                    "Cek kelembapan Cabai Rawit A sekarang lengkap dengan bukti MCP & panduan RAG.",
                    key="card_btn_1",
                    width="stretch",
                ):
                    prompt = "Apakah Cabai Rawit A perlu disiram sekarang?"
            with card_right:
                st.button(
                    ":material/monitoring: **Pantau sensor & jadwal**  :blue-badge[MCP]  \n"
                    "Lihat grafik sensor 24 jam, status tiap tanaman, dan tabel jadwal penyiraman.",
                    key="card_btn_2",
                    width="stretch",
                    on_click=set_view,
                    args=("monitor",),
                )

            st.space("small")
            with st.container(horizontal_alignment="center"):
                picked = st.pills(
                    "Contoh pertanyaan cepat",
                    options=list(SUGGESTIONS.keys()),
                    key="suggestion_pills",
                    wrap=True,
                    label_visibility="collapsed",
                )
            if picked and not prompt:
                prompt = SUGGESTIONS[picked]

            st.space("medium")
            st.caption(
                "Asisten Kebun Pintar · RAG (ChromaDB) + MCP (SQLite) · Groq API",
                text_alignment="center",
            )

        if prompt:
            hero_slot.empty()
    else:
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
        ):
            st.markdown("**TumbuhAI** :blue-badge[:material/hub: RAG + MCP]")
            st.caption(f"`{st.session_state.selected_model}`")

        active_chat_id = active_conv["id"] if active_conv else "new"
        for idx, msg in enumerate(current_messages):
            avatar = ":material/eco:" if msg["role"] == "assistant" else None
            with st.chat_message(msg["role"], avatar=avatar):
                if msg["role"] == "assistant" and msg.get("trace"):
                    render_trace_history(msg["trace"], msg.get("elapsed"))
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and active_conv is not None:
                    st.feedback(
                        "thumbs",
                        key=f"fb_{active_chat_id}_{idx}",
                        default=msg.get("feedback"),
                        on_change=save_feedback,
                        args=(active_chat_id, idx),
                    )

        typed_prompt = st.chat_input(
            "Tanya lanjutan seputar kebun...",
            submit_mode="stop",
            key="chat_prompt",
        )
        if typed_prompt:
            prompt = typed_prompt

    # Jika ada pesan baru, buat/perbarui sesi obrolan sebelum menggambar sidebar agar langsung muncul
    target_conv: dict[str, Any] | None = active_conv
    if prompt:
        now_iso = datetime.now().isoformat(timespec="seconds")
        if target_conv is None:
            target_conv = gs.create_conversation(prompt)
            st.session_state.conversations.insert(0, target_conv)
            st.session_state.current_chat_id = target_conv["id"]
        else:
            target_conv["messages"].append({"role": "user", "content": prompt})
            target_conv["updated_at"] = now_iso
            st.session_state.conversations = [target_conv] + [
                c for c in st.session_state.conversations if c["id"] != target_conv["id"]
            ]
        persist_conversations(st.session_state.conversations)

    render_sidebar_history(history_slot)

    if prompt and target_conv is not None:
        if not current_messages:
            with st.container(
                horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
            ):
                st.markdown("**TumbuhAI** :blue-badge[:material/hub: RAG + MCP]")
                st.caption(f"`{st.session_state.selected_model}`")

        with st.chat_message("user"):
            st.markdown(prompt)

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in target_conv["messages"][-12:]
        ]
        mode_hint = MODE_HINTS.get(st.session_state.get("search_mode", "Otomatis"), "")
        if mode_hint and history:
            history[-1] = {
                "role": history[-1]["role"],
                "content": history[-1]["content"] + mode_hint,
            }

        with st.chat_message("assistant", avatar=":material/eco:"):
            status_placeholder = st.empty()
            with status_placeholder.status(
                ":shimmer[Menelusuri sumber kebun...]",
                type="compact",
            ) as live_status:

                def handle_live_step(step: dict[str, Any]) -> None:
                    live_status.update(
                        label=":shimmer[Memeriksa sumber data kebun...]",
                        state="running",
                    )
                    title = gs.describe_tool_call(
                        step.get("tool", ""), step.get("argumen") or {}
                    )
                    step_state = "error" if step.get("jenis") == "error" else "complete"
                    with st.status(title, state=step_state, type="step"):
                        render_step_body(step)

                stream_ok = True
                try:
                    client = get_groq_client(api_key)
                    answer, trace, elapsed = asyncio.run(
                        gs.chat_turn(
                            client=client,
                            history=history,
                            model=st.session_state.selected_model,
                            on_step=handle_live_step,
                        )
                    )
                    if trace:
                        live_status.update(
                            label=f"Bukti jawaban · {len(trace)} sumber diperiksa ({elapsed:.1f} dtk)",
                            state="complete",
                        )
                except Exception as exc:  # noqa: BLE001
                    stream_ok = False
                    answer = (
                        "Maaf, terjadi kendala saat menghubungi layanan AI: "
                        f"{gs.format_error_message(exc)}"
                    )
                    trace = []
                    elapsed = 0.0
                    live_status.update(label="Gagal memproses permintaan", state="error")

            if stream_ok and not trace:
                status_placeholder.empty()

            rendered_chunks: list[str] = []

            def token_stream():
                for piece in gs.iter_stream_chunks(answer):
                    rendered_chunks.append(piece)
                    yield piece

            try:
                if stream_ok and answer:
                    st.write_stream(token_stream, cursor="▍")
                else:
                    st.markdown(answer)
            finally:
                saved_text = "".join(rendered_chunks) if rendered_chunks else answer
                target_conv["messages"].append(
                    {
                        "role": "assistant",
                        "content": saved_text,
                        "trace": trace,
                        "elapsed": elapsed,
                    }
                )
                target_conv["updated_at"] = datetime.now().isoformat(timespec="seconds")
                persist_conversations(st.session_state.conversations)

            new_idx = len(target_conv["messages"]) - 1
            st.feedback(
                "thumbs",
                key=f"fb_{target_conv['id']}_{new_idx}",
                on_change=save_feedback,
                args=(target_conv["id"], new_idx),
            )

        if not current_messages:
            st.chat_input(
                "Tanya lanjutan seputar kebun...",
                submit_mode="stop",
                key="chat_prompt",
            )

# =====================================================================
# HALAMAN 2: PANTAUAN SENSOR & JADWAL KEBUN (MCP)
# =====================================================================
elif active_view == "monitor":
    render_sidebar_history(history_slot)

    st.title("Pantauan sensor & jadwal kebun", icon=":material/monitoring:")
    st.caption("Data real-time simulasi SQLite yang juga dibaca oleh Asisten AI melalui protokol MCP.")

    if not snapshot.get("available"):
        st.info(
            "Data pantauan belum dapat ditampilkan karena database belum tersedia.",
            title="Belum ada data kebun",
            icon=":material/info:",
        )
    else:
        plants: list[dict[str, Any]] = snapshot["plants"]
        total_plants = len(plants)
        active_sensors = sum(1 for p in plants if p["soil_moisture"] is not None)
        needs_attention = sum(
            1 for p in plants if p["status_label"] in {"Perlu disiram", "Terlalu basah"}
        )
        ideal_plants = sum(1 for p in plants if "Ideal" in p["status_label"])

        with st.grid(3, gap="small"):
            st.metric(
                "Tanaman terdaftar",
                f"{total_plants} tanaman",
                icon=":material/yard:",
                border=True,
                height="stretch",
            )
            st.metric(
                "Kondisi ideal",
                f"{ideal_plants} dari {active_sensors}",
                icon=":material/check_circle:",
                border=True,
                height="stretch",
            )
            st.metric(
                "Perlu perhatian",
                f"{needs_attention} tanaman",
                icon=":material/notification_important:",
                border=True,
                height="stretch",
            )

        st.subheader("Status sensor terkini per tanaman", icon=":material/sensors:")
        with st.grid(2, gap="small"):
            for p in plants:
                with st.container(border=True, height="stretch"):
                    with st.container(
                        horizontal=True,
                        horizontal_alignment="distribute",
                        vertical_alignment="center",
                    ):
                        st.markdown(f"**{p['name']}**")
                        st.badge(
                            p["status_label"],
                            icon=p["status_icon"],
                            color=p["status_color"],
                        )
                    st.caption(f"{p['species']} · {p['location']}")

                    if p["soil_moisture"] is not None:
                        delta_val = p["moisture_delta"] if p["moisture_delta"] is not None else 0
                        st.metric(
                            "Kelembapan tanah",
                            f"{p['soil_moisture']:.0f}%",
                            delta=delta_val,
                            delta_description="vs 24 jam lalu",
                            chart_data=p["moisture_sparkline"],
                            chart_type="area",
                        )
                        st.caption(
                            f":material/thermostat: {p['temperature']:.1f}°C · "
                            f":material/humidity_percentage: {p['humidity']:.0f}% udara · "
                            f":material/schedule: {str(p['recorded_at'])[11:16]}"
                        )
                    else:
                        st.space("small")
                        st.caption(
                            ":material/sensors_off: Belum ada pembacaan dari perangkat sensor pada tanaman ini."
                        )

        history_df: pd.DataFrame = snapshot["history_df"]
        if not history_df.empty:
            with st.container(border=True):
                st.subheader("Tren sensor 24 jam terakhir", icon=":material/show_chart:")
                metric_col = (
                    st.segmented_control(
                        "Parameter sensor",
                        options=[
                            "Kelembapan tanah (%)",
                            "Suhu (°C)",
                            "Kelembapan udara (%)",
                        ],
                        default="Kelembapan tanah (%)",
                        required=True,
                        key="chart_metric_col",
                        label_visibility="collapsed",
                    )
                    or "Kelembapan tanah (%)"
                )
                pivoted = (
                    history_df.pivot(index="Waktu", columns="Tanaman", values=metric_col)
                    .sort_index()
                    .reset_index()
                )
                plant_columns = [c for c in pivoted.columns if c != "Waktu"]
                st.line_chart(
                    pivoted,
                    x="Waktu",
                    y=plant_columns,
                    x_label="Waktu pembacaan",
                    y_label=metric_col,
                    height=280,
                    alt=f"Grafik tren {metric_col.lower()} setiap tanaman selama 24 jam terakhir",
                )

        schedule_df: pd.DataFrame = snapshot["schedule_df"]
        if not schedule_df.empty:
            with st.container(border=True):
                st.subheader("Jadwal penyiraman kebun", icon=":material/calendar_month:")
                st.dataframe(
                    schedule_df,
                    hide_index=True,
                    column_config={
                        "Durasi (menit)": st.column_config.NumberColumn(
                            "Durasi",
                            format="%d menit",
                        ),
                    },
                    alt="Tabel jadwal penyiraman seluruh tanaman terdaftar",
                )

# =====================================================================
# HALAMAN 3: PANDUAN PERAWATAN (DOKUMEN RAG)
# =====================================================================
else:
    render_sidebar_history(history_slot)

    st.title("Panduan perawatan tanaman", icon=":material/menu_book:")
    st.caption("Basis pengetahuan Markdown yang diindeks ke ChromaDB untuk pencarian RAG.")

    docs = load_markdown_docs()
    if not docs:
        st.info(
            "Belum ada file `.md` di folder `data/docs/`.",
            title="Dokumen panduan kosong",
            icon=":material/info:",
        )
    else:
        st.markdown(
            f":blue-badge[:material/article: {len(docs)} dokumen] "
            f":green-badge[:material/dataset: {get_doc_chunk_count()} bagian terindeks]"
        )
        doc_names = list(docs.keys())
        selected_doc = (
            st.segmented_control(
                "Pilih dokumen panduan",
                options=doc_names,
                default=doc_names[0],
                required=True,
                key="selected_rag_doc",
                label_visibility="collapsed",
            )
            or doc_names[0]
        )
        with st.container(border=True):
            st.markdown(docs[selected_doc])
