# src/database.py

import sqlite3
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "history.db"

def init_db():
    """Veritabanını ve hasta geçmişi tablosunu oluşturur."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patient_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            timestamp TEXT,
            model_used TEXT,
            predicted_class TEXT,
            confidence REAL,
            lesion_location TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_analysis(patient_id: str, model_used: str, predicted_class: str, confidence: float, lesion_location: str):
    """Yapılan analizi veritabanına kaydeder."""
    init_db()
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    cursor.execute("""
        INSERT INTO patient_history (patient_id, timestamp, model_used, predicted_class, confidence, lesion_location)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (patient_id, now_str, model_used, predicted_class, confidence, lesion_location))
    conn.commit()
    conn.close()

def get_history_df():
    """Tüm hasta geçmişini pandas DataFrame olarak döner."""
    init_db()
    conn = sqlite3.connect(str(DB_PATH))
    df = pd.read_sql_query("SELECT * FROM patient_history ORDER BY id DESC", conn)
    conn.close()
    return df