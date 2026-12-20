"""MCP Server Kebun Pintar (FastMCP).

Menyediakan tool untuk membaca data terstruktur dari SQLite:
  - list_plants
  - get_sensor_status
  - get_sensor_history
  - get_watering_schedule

Server dijalankan otomatis oleh aplikasi chat lewat stdio.
Untuk uji manual:  python src/mcp_server.py
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "kebun.db"

mcp = FastMCP("kebun-pintar")


def _connect() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database belum dibuat. Jalankan 'python src/seed_db.py' terlebih dahulu."
        )
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _find_plant(conn: sqlite3.Connection, query: str) -> sqlite3.Row | None:
    """Cari tanaman berdasarkan id, nama persis, atau kata bagian nama/spesies."""
    cleaned = (query or "").strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        row = conn.execute("SELECT * FROM plants WHERE id = ?", (int(cleaned),)).fetchone()
        if row:
            return row

    exact = conn.execute(
        "SELECT * FROM plants WHERE name = ? COLLATE NOCASE OR species = ? COLLATE NOCASE ORDER BY id LIMIT 1",
        (cleaned, cleaned),
    ).fetchone()
    if exact:
        return exact

    like = f"%{cleaned}%"
    return conn.execute(
        "SELECT * FROM plants WHERE name LIKE ? OR species LIKE ? ORDER BY id LIMIT 1",
        (like, like),
    ).fetchone()


def _not_found(query: str) -> str:
    return _json(
        {
            "status": "tidak_ditemukan",
            "pesan": (
                f"Tanaman '{query}' tidak ada di database kebun. "
                "Gunakan list_plants untuk melihat daftar tanaman."
            ),
        }
    )


@mcp.tool()
def list_plants() -> str:
    """Tampilkan semua tanaman di kebun beserta id, spesies, dan lokasinya."""
    try:
        conn_ctx = closing(_connect())
    except FileNotFoundError as e:
        return _json({"status": "error", "pesan": str(e)})
    with conn_ctx as conn:
        rows = conn.execute(
            "SELECT id, name, species, location, planted_on FROM plants ORDER BY id"
        ).fetchall()
    if not rows:
        return _json({"status": "kosong", "pesan": "Belum ada tanaman terdaftar di database."})
    return _json({"status": "ok", "tanaman": [dict(r) for r in rows]})


@mcp.tool()
def get_sensor_status(plant: str) -> str:
    """Ambil pembacaan sensor TERBARU (kelembapan tanah, suhu, kelembapan udara) untuk satu tanaman.

    Args:
        plant: id, nama, atau spesies tanaman (contoh: '1', 'Cabai', 'Monstera').
    """
    try:
        conn_ctx = closing(_connect())
    except FileNotFoundError as e:
        return _json({"status": "error", "pesan": str(e)})
    with conn_ctx as conn:
        p = _find_plant(conn, plant)
        if p is None:
            return _not_found(plant)
        r = conn.execute(
            "SELECT recorded_at, soil_moisture, temperature, humidity FROM sensor_readings "
            "WHERE plant_id = ? ORDER BY recorded_at DESC LIMIT 1",
            (p["id"],),
        ).fetchone()
    if r is None:
        return _json(
            {
                "status": "tidak_ada_data",
                "tanaman": p["name"],
                "pesan": (
                    f"Belum ada data sensor untuk {p['name']}. "
                    "Sensor mungkin belum terpasang atau belum mengirim data."
                ),
            }
        )
    return _json(
        {
            "status": "ok",
            "tanaman": p["name"],
            "spesies": p["species"],
            "lokasi": p["location"],
            "waktu_pembacaan": r["recorded_at"],
            "kelembapan_tanah_persen": r["soil_moisture"],
            "suhu_celsius": r["temperature"],
            "kelembapan_udara_persen": r["humidity"],
        }
    )


@mcp.tool()
def get_sensor_history(plant: str, hours: int = 24) -> str:
    """Ambil ringkasan riwayat sensor (rata-rata, min, maks, tren) untuk satu tanaman.

    Args:
        plant: id, nama, atau spesies tanaman.
        hours: jumlah jam ke belakang yang diringkas (1-168, default 24).
    """
    hours = max(1, min(int(hours), 168))
    try:
        conn_ctx = closing(_connect())
    except FileNotFoundError as e:
        return _json({"status": "error", "pesan": str(e)})
    with conn_ctx as conn:
        p = _find_plant(conn, plant)
        if p is None:
            return _not_found(plant)
        rows = conn.execute(
            "SELECT recorded_at, soil_moisture, temperature, humidity FROM sensor_readings "
            "WHERE plant_id = ? AND recorded_at >= datetime('now', 'localtime', ?) ORDER BY recorded_at",
            (p["id"], f"-{hours} hours"),
        ).fetchall()
    if not rows:
        return _json(
            {
                "status": "tidak_ada_data",
                "tanaman": p["name"],
                "pesan": f"Tidak ada data sensor untuk {p['name']} dalam {hours} jam terakhir.",
            }
        )
    moist = [float(r["soil_moisture"]) for r in rows]
    temp = [float(r["temperature"]) for r in rows]
    hum = [float(r["humidity"]) for r in rows]
    delta = moist[-1] - moist[0]
    if delta > 2:
        tren = "naik"
    elif delta < -2:
        tren = "turun"
    else:
        tren = "stabil"
    return _json(
        {
            "status": "ok",
            "tanaman": p["name"],
            "periode_jam": hours,
            "jumlah_pembacaan": len(rows),
            "kelembapan_tanah": {
                "rata_rata": round(sum(moist) / len(moist), 1),
                "min": min(moist),
                "maks": max(moist),
                "tren": tren,
            },
            "suhu_celsius": {
                "rata_rata": round(sum(temp) / len(temp), 1),
                "min": min(temp),
                "maks": max(temp),
            },
            "kelembapan_udara_persen": {
                "rata_rata": round(sum(hum) / len(hum), 1),
                "min": min(hum),
                "maks": max(hum),
            },
        }
    )


@mcp.tool()
def get_watering_schedule(plant: str = "") -> str:
    """Ambil jadwal penyiraman. Kosongkan 'plant' untuk melihat jadwal semua tanaman.

    Args:
        plant: id, nama, atau spesies tanaman (opsional).
    """
    try:
        conn_ctx = closing(_connect())
    except FileNotFoundError as e:
        return _json({"status": "error", "pesan": str(e)})
    with conn_ctx as conn:
        if plant.strip():
            p = _find_plant(conn, plant)
            if p is None:
                return _not_found(plant)
            rows = conn.execute(
                "SELECT p.name, w.time_of_day, w.frequency, w.duration_minutes, w.last_watered "
                "FROM watering_schedule w JOIN plants p ON p.id = w.plant_id WHERE p.id = ?",
                (p["id"],),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT p.name, w.time_of_day, w.frequency, w.duration_minutes, w.last_watered "
                "FROM watering_schedule w JOIN plants p ON p.id = w.plant_id ORDER BY p.id"
            ).fetchall()
    if not rows:
        return _json({"status": "kosong", "pesan": "Belum ada jadwal penyiraman untuk tanaman tersebut."})
    jadwal = [
        {
            "tanaman": r["name"],
            "jam": r["time_of_day"],
            "frekuensi": r["frequency"],
            "durasi_menit": r["duration_minutes"],
            "terakhir_disiram": r["last_watered"] or "belum pernah tercatat",
        }
        for r in rows
    ]
    return _json({"status": "ok", "jadwal": jadwal})


if __name__ == "__main__":
    mcp.run()
