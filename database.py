# ============================================================
#  database.py — Logging & History System
#
#  This file handles everything related to data storage:
#    - Creating the database and table on first run
#    - Saving a log every time count changes
#    - Fetching logs for the history table
#    - Fetching data points for the live graph
#
#  We use SQLite — it's built into Python (no pip install needed).
#  It stores everything in a single file: crowd_logs.db
# ============================================================

import sqlite3
import time
from datetime import datetime

# ============================================================
# DATABASE FILE
# SQLite stores the entire database in one .db file.
# This file will be auto-created in your project folder.
# ============================================================
DB_FILE = "crowd_logs.db"

# ============================================================
# init_db() — Creates the database and table if they don't exist
#
# We call this ONCE when the app starts.
# The table "logs" has these columns:
#   id         — auto-incremented unique number for each row
#   timestamp  — exact date and time of the log
#   count      — how many people were detected
#   status     — "ALERT" or "OK"
#   unix_time  — raw seconds (used for graph time axis)
# ============================================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT    NOT NULL,
            count     INTEGER NOT NULL,
            status    TEXT    NOT NULL,
            unix_time REAL    NOT NULL
        )
    """)

    conn.commit()
    conn.close()
    print("[Database] Initialized. File: crowd_logs.db")

# ============================================================
# save_log(count, is_alert) — Saves one entry to the database
#
# Called from app.py every time the person count changes.
# We save:
#   - Human-readable timestamp: "2024-01-15 10:23:45"
#   - The person count
#   - Status string: "ALERT" or "OK"
#   - Unix timestamp for graph plotting
# ============================================================
def save_log(count, is_alert):
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status    = "ALERT" if is_alert else "OK"
    unix_time = time.time()

    cursor.execute("""
        INSERT INTO logs (timestamp, count, status, unix_time)
        VALUES (?, ?, ?, ?)
    """, (timestamp, count, status, unix_time))

    conn.commit()
    conn.close()

# ============================================================
# get_recent_logs(limit) — Fetches the most recent log entries
#
# Called by Flask to fill the "Alert History" table on the dashboard.
# Returns a list of dicts, newest first.
# Default: last 50 entries
# ============================================================
def get_recent_logs(limit=50):
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT timestamp, count, status
        FROM logs
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    # Convert each row tuple into a readable dict
    logs = []
    for row in rows:
        logs.append({
            "timestamp" : row[0],
            "count"     : row[1],
            "status"    : row[2]
        })

    return logs

# ============================================================
# get_graph_data(limit) — Fetches data points for the live graph
#
# Called by Flask to feed the Chart.js graph on the dashboard.
# Returns two lists:
#   labels — time strings for X axis  ["10:23:01", "10:23:03" ...]
#   counts — person counts for Y axis [1, 2, 3, 2, 1 ...]
#
# We fetch the last 30 entries, then REVERSE them so the
# graph shows oldest → newest (left to right).
# ============================================================
def get_graph_data(limit=30):
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT timestamp, count
        FROM logs
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    # Reverse so graph goes left=old, right=new
    rows = list(reversed(rows))

    labels = []
    counts = []

    for row in rows:
        # Extract only the time part from "2024-01-15 10:23:45"
        time_only = row[0].split(" ")[1]   # → "10:23:45"
        labels.append(time_only)
        counts.append(row[1])

    return labels, counts

# ============================================================
# get_stats() — Returns summary statistics for the dashboard
#
# Called by Flask to show:
#   - Total logs recorded
#   - Total ALERT entries
#   - Maximum people ever detected
#   - Most recent log entry
# ============================================================
def get_stats():
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    # Total entries
    cursor.execute("SELECT COUNT(*) FROM logs")
    total = cursor.fetchone()[0]

    # Total alerts
    cursor.execute("SELECT COUNT(*) FROM logs WHERE status = 'ALERT'")
    total_alerts = cursor.fetchone()[0]

    # Max people ever seen
    cursor.execute("SELECT MAX(count) FROM logs")
    max_count = cursor.fetchone()[0] or 0

    # Latest entry
    cursor.execute("""
        SELECT timestamp, count, status FROM logs
        ORDER BY id DESC LIMIT 1
    """)
    latest = cursor.fetchone()

    conn.close()

    return {
        "total_logs"   : total,
        "total_alerts" : total_alerts,
        "max_count"    : max_count,
        "latest"       : {
            "timestamp" : latest[0] if latest else "—",
            "count"     : latest[1] if latest else 0,
            "status"    : latest[2] if latest else "—"
        }
    }

# ============================================================
# clear_logs() — Deletes all logs (optional utility function)
# You can call this from terminal if you want a fresh start:
#   python -c "from database import clear_logs; clear_logs()"
# ============================================================
def clear_logs():
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM logs")
    conn.commit()
    conn.close()
    print("[Database] All logs cleared.")