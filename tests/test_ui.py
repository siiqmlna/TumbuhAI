"""Uji antarmuka Streamlit (AppTest) secara headless tanpa API eksternal.

Jalankan:  python tests/test_ui.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "src" / "app.py")
sys.path.insert(0, str(ROOT / "src"))

import garden_service as gs  # noqa: E402

os.environ.setdefault("GROQ_API_KEY", "dummy-ui-test-key")


def main() -> None:
    # 1. Uji helper streaming, judul riwayat chat, & pembongkaran error TaskGroup
    streamed = "".join(gs.iter_stream_chunks("Halo, Cabai Rawit A perlu disiram pagi ini.", delay_sec=0))
    assert streamed == "Halo, Cabai Rawit A perlu disiram pagi ini."
    title = gs.make_chat_title("Apakah Cabai Rawit A perlu disiram sekarang di lahan depan?", max_len=30)
    assert title.endswith("…") and len(title) <= 31

    tool_eg = ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [RuntimeError("Error code: 400 - tool_use_failed")],
    )
    assert isinstance(gs.unwrap_exception(tool_eg), RuntimeError)
    formatted_tool = gs.format_error_message(tool_eg)
    assert "TaskGroup" not in formatted_tool
    assert "tool" in formatted_tool.lower() and "openai/gpt-oss-20b" in formatted_tool

    rate_eg = ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [RuntimeError("Error code: 429 - rate_limit_exceeded")],
    )
    formatted_rate = gs.format_error_message(rate_eg)
    assert "rate limit" in formatted_rate.lower()

    not_found_eg = ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [RuntimeError("Error code: 404 - model_not_found")],
    )
    formatted_not_found = gs.format_error_message(not_found_eg)
    assert "TaskGroup" not in formatted_not_found
    assert "openai/gpt-oss-20b" in formatted_not_found

    # 2. Uji layar awal (judul terpusat, composer form, & 2 kartu gradien)
    at = AppTest.from_file(APP_PATH, default_timeout=35).run()
    assert not at.exception, f"Render awal gagal: {at.exception}"
    assert any("Apa yang ingin Anda ketahui?" in s.value for s in at.subheader), "Judul hero belum tampil"
    assert at.text_input(key="hero_prompt_input") is not None, "Input composer hero belum tampil"
    assert at.button(key="card_btn_1") is not None, "Kartu cepat kiri belum tampil"
    assert at.button(key="card_btn_2") is not None, "Kartu cepat kanan belum tampil"

    # 3. Simulasikan percakapan aktif & chat_input lanjutan, lalu kembali lewat Obrolan baru
    sample_conv = {
        "id": "demo123456",
        "title": "Cek siram Cabai Rawit A",
        "updated_at": "2026-12-01T17:00:00",
        "messages": [
            {"role": "user", "content": "Apakah Cabai Rawit A perlu disiram?"},
            {
                "role": "assistant",
                "content": "Ya, Cabai Rawit A perlu segera disiram karena kelembapan tanah 24%.",
                "trace": [
                    {
                        "jenis": "MCP",
                        "tool": "get_sensor_status",
                        "argumen": {"plant": "Cabai Rawit A"},
                        "hasil": '{"status": "ok", "kelembapan_tanah_persen": 24.0}',
                    }
                ],
                "elapsed": 1.2,
            },
        ],
    }
    at.session_state["conversations"] = [sample_conv]
    at.session_state["current_chat_id"] = "demo123456"
    at.run()
    assert not at.exception, f"Render percakapan aktif gagal: {at.exception}"
    assert len(at.chat_message) == 2, "Pesan percakapan belum tampil lengkap"
    assert len(at.chat_input) == 1, "Chat input lanjutan belum tampil"

    # Klik tombol Obrolan baru di sidebar -> kembali ke layar awal & reset pill/input
    at.session_state["suggestion_pills"] = ":gray[:material/sensors_off:] Sensor Basil F (kosong)"
    at.button(key="btn_new_chat").click().run()
    assert not at.exception, f"Tombol Obrolan baru gagal: {at.exception}"
    assert at.session_state["current_chat_id"] is None
    assert at.session_state["suggestion_pills"] is None
    assert any("Apa yang ingin Anda ketahui?" in s.value for s in at.subheader)

    # 4. Beralih ke menu Pantauan sensor dari sidebar
    at.button(key="nav_monitor").click().run()
    assert not at.exception, f"Render halaman Pantauan sensor gagal: {at.exception}"
    assert len(at.metric) >= 3, "Kartu metrik KPI belum tampil"
    assert len(at.dataframe) == 1, "Tabel jadwal penyiraman belum tampil"

    # Ganti parameter grafik tren ke Suhu (°C)
    at.button_group(key="chart_metric_col").set_value("Suhu (°C)").run()
    assert not at.exception, f"Pergantian metrik grafik gagal: {at.exception}"

    # 5. Beralih ke menu Panduan RAG dari sidebar
    at.button(key="nav_docs").click().run()
    assert not at.exception, f"Render halaman Panduan RAG gagal: {at.exception}"
    assert any("Panduan perawatan tanaman" in t.value for t in at.title), "Judul Panduan RAG belum tampil"

    # 6. Uji pengiriman pesan pertama lewat hero form -> bar chat_input lanjutan langsung tampil
    orig_chat_turn = gs.chat_turn
    orig_load = gs.load_conversations
    orig_save = gs.save_conversations

    async def fake_chat_turn(client, history, model=gs.DEFAULT_MODEL, on_step=None):
        _ = (client, history, model, on_step)
        return ("Halo! Kebun siap dipantau.", [], 0.1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_history = Path(tmp_dir) / "chat_history.json"
        gs.chat_turn = fake_chat_turn
        gs.load_conversations = lambda path=tmp_history: orig_load(tmp_history)
        gs.save_conversations = lambda convs, path=tmp_history: orig_save(convs, tmp_history)
        try:
            at2 = AppTest.from_file(APP_PATH, default_timeout=35).run()
            at2.text_input(key="hero_prompt_input").set_value("Halo kebun")
            at2.button(key="hero_submit").click().run()
            assert not at2.exception, f"Kirim pesan pertama via hero gagal: {at2.exception}"
            assert len(at2.chat_message) == 2, "Pesan user dan asisten belum tampil"
            assert len(at2.chat_input) == 1, "Bar chat_input lanjutan tidak muncul setelah pesan pertama"

            # 7. Uji isolasi sesi cloud (PERSIST_CHAT_HISTORY=false): tidak menulis file chat_history.json
            cloud_history = Path(tmp_dir) / "cloud_chat_history.json"
            gs.load_conversations = lambda path=cloud_history: orig_load(cloud_history)
            gs.save_conversations = lambda convs, path=cloud_history: orig_save(convs, cloud_history)
            prev_flag = os.environ.get("PERSIST_CHAT_HISTORY")
            os.environ["PERSIST_CHAT_HISTORY"] = "false"
            try:
                at3 = AppTest.from_file(APP_PATH, default_timeout=35).run()
                at3.text_input(key="hero_prompt_input").set_value("Halo dari cloud")
                at3.button(key="hero_submit").click().run()
                assert not at3.exception, f"Simulasi mode cloud gagal: {at3.exception}"
                assert len(at3.session_state["conversations"]) == 1
                assert not cloud_history.exists(), "Mode cloud tidak boleh menulis chat_history.json"
            finally:
                if prev_flag is None:
                    os.environ.pop("PERSIST_CHAT_HISTORY", None)
                else:
                    os.environ["PERSIST_CHAT_HISTORY"] = prev_flag
        finally:
            gs.chat_turn = orig_chat_turn
            gs.load_conversations = orig_load
            gs.save_conversations = orig_save

    print("Uji UI AppTest OK: layar awal, multi-sesi, Pantauan sensor, & Panduan RAG berjalan mulus.")


if __name__ == "__main__":
    main()
