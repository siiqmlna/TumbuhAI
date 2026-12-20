"""Membuat database SQLite berisi data dummy Kebun Pintar.

Jalankan:  python src/seed_db.py
Database dibuat di data/kebun.db (dibuat ulang setiap kali dijalankan).
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "kebun.db"

SCHEMA = """
DROP TABLE IF EXISTS watering_schedule;
DROP TABLE IF EXISTS sensor_readings;
DROP TABLE IF EXISTS plants;

CREATE TABLE plants (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    species TEXT NOT NULL,
    location TEXT NOT NULL,
    planted_on TEXT NOT NULL
);

CREATE TABLE sensor_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plant_id INTEGER NOT NULL REFERENCES plants(id),
    recorded_at TEXT NOT NULL,
    soil_moisture REAL NOT NULL,   -- persen
    temperature REAL NOT NULL,     -- derajat Celsius
    humidity REAL NOT NULL         -- persen kelembapan udara
);

CREATE TABLE watering_schedule (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plant_id INTEGER NOT NULL REFERENCES plants(id),
    time_of_day TEXT NOT NULL,     -- format HH:MM
    frequency TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL,
    last_watered TEXT              -- bisa NULL jika belum pernah
);
"""

PLANTS = [
    (1, "Cabai Rawit A", "Cabai rawit", "Lahan depan", "2026-09-10"),
    (2, "Tomat Cherry B", "Tomat cherry", "Lahan depan", "2026-09-15"),
    (3, "Kangkung C", "Kangkung", "Rak hidroponik", "2026-11-01"),
    (4, "Monstera D", "Monstera deliciosa", "Teras", "2026-03-20"),
    (5, "Kaktus E", "Echinopsis", "Jendela dapur", "2026-01-05"),
    # Tanaman 6 sengaja tidak punya data sensor (demo data tidak tersedia)
    (6, "Basil F", "Basil", "Rak hidroponik", "2026-11-20"),
]

# (plant_id, kelembapan tanah terkini, suhu terkini, kelembapan udara terkini)
LATEST = {
    1: (24.0, 33.5, 62.0),   # kering -> perlu disiram
    2: (45.0, 30.0, 65.0),   # ideal
    3: (72.0, 28.5, 78.0),   # terlalu basah
    4: (48.0, 29.0, 70.0),   # ideal
    5: (18.0, 31.0, 40.0),   # kaktus: 18% masih wajar
}

SCHEDULES = [
    (1, "06:30", "Sekali sehari", 10, 1),
    (2, "06:45", "Sekali sehari", 10, 1),
    (3, "06:00", "2 kali sehari (pagi dan sore)", 5, 0),
    (4, "07:00", "3 kali seminggu (Sen, Rab, Jum)", 8, 2),
    (5, "07:30", "1 kali seminggu (Minggu)", 3, 4),
    (6, "06:15", "Sekali sehari", 5, None),
]


def seed_database(db_path: Path = DB_PATH) -> Path:
    """Bangun ulang isi database dummy secara atomik (tanpa gagal jika file sedang dibuka pembaca)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().replace(minute=0, second=0, microsecond=0)

    with closing(sqlite3.connect(db_path)) as conn:
        cur = conn.cursor()
        cur.executescript(SCHEMA)
        cur.executemany("INSERT INTO plants VALUES (?,?,?,?,?)", PLANTS)

        # 24 pembacaan per tanaman (tiap jam, 24 jam terakhir) dengan tren sederhana
        for plant_id, (moist, temp, hum) in LATEST.items():
            for h in range(23, -1, -1):
                ts = (now - timedelta(hours=h)).strftime("%Y-%m-%d %H:%M:%S")
                drift = h * 0.4  # pembacaan lebih lama sedikit lebih basah
                cur.execute(
                    "INSERT INTO sensor_readings (plant_id, recorded_at, soil_moisture, temperature, humidity) "
                    "VALUES (?,?,?,?,?)",
                    (
                        plant_id,
                        ts,
                        round(moist + drift, 1),
                        round(temp - (h % 6) * 0.3, 1),
                        round(hum + (h % 5) * 0.5, 1),
                    ),
                )

        for plant_id, time_of_day, freq, duration, days_ago in SCHEDULES:
            last = None
            if days_ago is not None:
                last = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d") + " " + time_of_day
            cur.execute(
                "INSERT INTO watering_schedule (plant_id, time_of_day, frequency, duration_minutes, last_watered) "
                "VALUES (?,?,?,?,?)",
                (plant_id, time_of_day, freq, duration, last),
            )

        conn.commit()
    return db_path


def main() -> None:
    path = seed_database()
    print(f"Database dibuat: {path}")


if __name__ == "__main__":
    main()
