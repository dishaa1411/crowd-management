# ============================================================
#  app.py — Flask Web Server
#
#  This is the main file you run to start the app.
#  It connects detector.py + database.py and serves:
#    /              → The dashboard webpage
#    /video_feed    → Live camera stream
#    /status        → Live JSON data (count, alert, uptime)
#    /logs          → Alert history JSON
#    /graph_data    → Graph data JSON
# ============================================================

from flask import Flask, render_template, Response, jsonify
from detector import CrowdDetector
from database import init_db, save_log, get_recent_logs, get_graph_data, get_stats
import time
import threading

# ============================================================
# PHASE 1 — CREATE FLASK APP
#
# Flask(__name__) creates the web application.
# It will look for HTML files inside a "templates/" folder.
# ============================================================
app = Flask(__name__)

# ============================================================
# PHASE 2 — INITIALIZE DATABASE
# Creates crowd_logs.db if it doesn't exist yet.
# ============================================================
init_db()

# ============================================================
# PHASE 3 — START THE DETECTOR
#
# We create ONE detector instance and start it.
# This launches the camera + YOLOv8 in a background thread.
# All Flask routes below share this single detector.
# ============================================================
print("[App] Starting crowd detector...")
detector = CrowdDetector()
detector.start()

# ============================================================
# PHASE 4 — BACKGROUND LOGGING THREAD
#
# We run a separate thread that saves a log to the database
# every 2 seconds — but ONLY when the count changes.
# This avoids saving duplicate rows when nothing changes.
#
# Why a separate thread?
# Flask routes only run when someone visits a URL.
# We need logging to happen continuously in the background,
# even when nobody is looking at the dashboard.
# ============================================================
def logging_loop():
    last_logged_count = -1   # Track previous count to detect changes

    while True:
        status = detector.get_status()
        count  = status["count"]

        # Only log if count changed from last time
        if count != last_logged_count:
            save_log(count, status["is_alert"])
            last_logged_count = count

        time.sleep(2)   # Check every 2 seconds

# Start logging in background
log_thread = threading.Thread(target=logging_loop, daemon=True)
log_thread.start()
print("[App] Logging thread started.")

# ============================================================
# PHASE 5 — FLASK ROUTES
#
# Routes are URLs your browser can visit.
# Each @app.route decorator links a URL to a Python function.
# ============================================================

# ------------------------------------------------------------
# ROUTE 1: "/" — The main dashboard page
#
# When you open http://localhost:5000 in your browser,
# Flask renders index.html from the templates/ folder.
# ------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

# ------------------------------------------------------------
# ROUTE 2: "/video_feed" — Live camera stream
#
# This is the most important route for the live feed.
# It uses "multipart/x-mixed-replace" — a special HTTP format
# that keeps the connection open and pushes new JPEG frames
# continuously, like a video stream.
#
# In index.html we use:
#   <img src="/video_feed">
# That's all it takes to show live video in the browser!
# ------------------------------------------------------------
@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = detector.get_frame()
            if frame is None:
                continue

            # Yield frame in multipart JPEG format
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame +
                b"\r\n"
            )
            time.sleep(0.03)   # ~30 FPS cap

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# ------------------------------------------------------------
# ROUTE 3: "/status" — Live detection status as JSON
#
# The dashboard JavaScript calls this every second to update
# the count, alert badge, and uptime display without
# refreshing the whole page (this is called AJAX polling).
#
# Example response:
# {
#   "count": 3,
#   "max": 2,
#   "is_alert": true,
#   "total_alerts": 5,
#   "uptime": "00:03:21"
# }
# ------------------------------------------------------------
@app.route("/status")
def status():
    return jsonify(detector.get_status())

# ------------------------------------------------------------
# ROUTE 4: "/logs" — Alert history as JSON
#
# Called by dashboard to fill the history table.
# Returns last 50 log entries, newest first.
#
# Example response:
# [
#   {"timestamp": "2024-01-15 10:23:45", "count": 3, "status": "ALERT"},
#   {"timestamp": "2024-01-15 10:23:43", "count": 1, "status": "OK"},
#   ...
# ]
# ------------------------------------------------------------
@app.route("/logs")
def logs():
    return jsonify(get_recent_logs(50))

# ------------------------------------------------------------
# ROUTE 5: "/graph_data" — Data for the live graph
#
# Called by Chart.js every 3 seconds to update the graph.
# Returns time labels and count values.
#
# Example response:
# {
#   "labels": ["10:23:01", "10:23:03", "10:23:05"],
#   "counts": [1, 2, 3]
# }
# ------------------------------------------------------------
@app.route("/graph_data")
def graph_data():
    labels, counts = get_graph_data(30)
    return jsonify({"labels": labels, "counts": counts})

# ------------------------------------------------------------
# ROUTE 6: "/stats" — Summary statistics
#
# Called once when dashboard loads to show total logs,
# total alerts, and max people ever detected.
# ------------------------------------------------------------
@app.route("/stats")
def stats():
    return jsonify(get_stats())

# ============================================================
# PHASE 6 — RUN THE APP
#
# debug=False  → cleaner output, no auto-reloader
# threaded=True → allows multiple browser tabs to connect
# port=5000    → visit http://localhost:5000
# ============================================================
if __name__ == "__main__":
    print("\n[App] ✅ Server starting...")
    print("[App] 🌐 Open your browser and go to: http://localhost:5000\n")
    app.run(debug=False, threaded=True, port=5000)