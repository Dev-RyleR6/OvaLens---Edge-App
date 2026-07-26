import sqlite3
import os

DB_PATH = "db/edge_hatchery_local.db"


class LocalDatabaseManager:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.init_db()

    def get_connection(self):
        """Creates a thread-safe connection to SQLite."""
        return sqlite3.connect(self.db_path)

    def init_db(self):
        """Creates local tables if they do not exist."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS local_sessions (
                    session_id TEXT PRIMARY KEY,
                    batch_code TEXT NOT NULL,
                    breed_code TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    started_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    ended_at DATETIME NULL
                )
            """)

            # Egg scans table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS local_egg_scans (
                    scan_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    breed_code TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    final_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    inference_ms INTEGER NOT NULL,
                    routing_action TEXT NOT NULL,
                    sync_status TEXT DEFAULT 'PENDING',
                    scanned_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    synced_at DATETIME NULL,
                    FOREIGN KEY (session_id) REFERENCES local_sessions(session_id)
                )
            """)
            conn.commit()

    def create_session(self, session_id, batch_code, breed_code, stage):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO local_sessions (session_id, batch_code, breed_code, stage)
                VALUES (?, ?, ?, ?)
            """, (session_id, batch_code, breed_code, stage))
            conn.commit()

    def end_session(self, session_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE local_sessions 
                SET ended_at = CURRENT_TIMESTAMP 
                WHERE session_id = ?
            """, (session_id,))
            conn.commit()

    def insert_scan(self, scan_id, session_id, breed_code, image_path, final_class, confidence, inference_ms, routing_action):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO local_egg_scans 
                (scan_id, session_id, breed_code, image_path, final_class, confidence, inference_ms, routing_action, sync_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
            """, (scan_id, session_id, breed_code, image_path, final_class, confidence, inference_ms, routing_action))
            conn.commit()

    def get_pending_scans(self, limit=10):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT scan_id, session_id, breed_code, image_path, final_class, confidence, inference_ms, routing_action, scanned_at
                FROM local_egg_scans 
                WHERE sync_status = 'PENDING' 
                LIMIT ?
            """, (limit,))
            return cursor.fetchall()

    def mark_scan_synced(self, scan_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE local_egg_scans 
                SET sync_status = 'SYNCED', synced_at = CURRENT_TIMESTAMP 
                WHERE scan_id = ?
            """, (scan_id,))
            conn.commit()

    def get_pending_count(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM local_egg_scans WHERE sync_status = 'PENDING'")
            return cursor.fetchone()[0]