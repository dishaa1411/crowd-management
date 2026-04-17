# ============================================================
#  detector.py — Detection Engine
#  This file handles ALL camera + YOLOv8 detection logic.
#  Flask app.py will import and use this.
# ============================================================

import cv2
import time
import threading
from ultralytics import YOLO

# ============================================================
# CONFIGURATION — change these anytime
# ============================================================
MAX_PEOPLE           = 2      # Alert when count exceeds this
CONFIDENCE_THRESHOLD = 0.5    # Only count detections above 50%
CAMERA_INDEX         = 0      # 0 = default laptop webcam
MODEL_SIZE           = "yolov8n.pt"

# ============================================================
# CrowdDetector CLASS
#
# We wrap everything inside a class so that:
#   - Flask can create ONE instance and share it across requests
#   - The camera runs in a background thread (non-blocking)
#   - Any part of the app can call detector.get_status()
#     to get the latest count and alert state
# ============================================================

class CrowdDetector:

    def __init__(self):
        # --- Load YOLOv8 model ---
        print("[Detector] Loading YOLOv8 model...")
        self.model = YOLO(MODEL_SIZE)
        print("[Detector] Model loaded.")

        # --- State variables ---
        self.current_count   = 0        # Live person count
        self.is_alert        = False     # True if over limit
        self.latest_frame    = None      # Latest annotated frame (for streaming)
        self.running         = False     # Is detection loop running?
        self.total_alerts    = 0         # Total alert triggers this session
        self.start_time      = time.time()

        # --- Thread lock ---
        # Prevents two threads from reading/writing at the same time
        self.lock = threading.Lock()

        # --- Open webcam ---
        print("[Detector] Opening webcam...")
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            raise RuntimeError("[Detector] ERROR: Could not open webcam!")
        print("[Detector] Webcam ready.")

    # ============================================================
    # start() — Launches the detection loop in a background thread
    #
    # Why a background thread?
    # Flask needs to handle web requests at the same time as running
    # the camera. If detection ran in the main thread, the web page
    # would freeze. A separate thread lets both run simultaneously.
    # ============================================================
    def start(self):
        self.running = True
        self.thread  = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        print("[Detector] Detection thread started.")

    # ============================================================
    # stop() — Cleanly stops detection and releases camera
    # ============================================================
    def stop(self):
        self.running = False
        self.cap.release()
        print("[Detector] Stopped.")

    # ============================================================
    # _detection_loop() — Runs continuously in background thread
    #
    # Every iteration:
    #   1. Read a frame from webcam
    #   2. Run YOLOv8 on it
    #   3. Filter "person" detections
    #   4. Count them, update state
    #   5. Draw boxes + overlay on frame
    #   6. Store annotated frame for streaming
    # ============================================================
    def _detection_loop(self):
        prev_alert_state = False

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            # Flip like a mirror
            frame = cv2.flip(frame, 1)

            # --- Run YOLOv8 ---
            results = self.model(frame, verbose=False)[0]

            # --- Filter persons ---
            count = 0
            for box in results.boxes:
                class_id   = int(box.cls[0])
                confidence = float(box.conf[0])
                if self.model.names[class_id] == "person" and confidence >= CONFIDENCE_THRESHOLD:
                    count += 1
                    # Draw bounding box on frame
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    color = (0, 80, 255) if count > MAX_PEOPLE else (0, 220, 100)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"Person {confidence:.0%}",
                                (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, color, 2)

            # --- Determine alert ---
            alert = count > MAX_PEOPLE

            # --- Draw HUD on frame ---
            frame = self._draw_hud(frame, count, alert)

            # --- Update shared state (thread-safe) ---
            with self.lock:
                self.current_count = count
                self.is_alert      = alert
                self.latest_frame  = frame.copy()

                # Count new alert triggers (only on transition to alert)
                if alert and not prev_alert_state:
                    self.total_alerts += 1

            prev_alert_state = alert

    # ============================================================
    # _draw_hud() — Draws status overlay on each frame
    # ============================================================
    def _draw_hud(self, frame, count, is_alert):
        h, w = frame.shape[:2]

        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 45), (20, 20, 20), -1)
        cv2.putText(frame, "CROWD MONITOR",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (200, 200, 200), 2)

        # Status badge
        if is_alert:
            badge_color = (0, 0, 200)
            badge_text  = f"!! ALERT  {count}/{MAX_PEOPLE}"
        else:
            badge_color = (0, 150, 60)
            badge_text  = f"OK  {count}/{MAX_PEOPLE}"

        cv2.rectangle(frame, (w - 180, 5), (w - 5, 40), badge_color, -1)
        cv2.putText(frame, badge_text,
                    (w - 170, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2)

        # Flash red tint on alert
        if is_alert and int(time.time() * 2.5) % 2 == 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        return frame

    # ============================================================
    # get_frame() — Returns the latest frame as JPEG bytes
    #
    # Flask will call this to stream video to the browser.
    # We encode the frame as JPEG and yield it in multipart format.
    # ============================================================
    def get_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            _, buffer = cv2.imencode(".jpg", self.latest_frame)
            return buffer.tobytes()

    # ============================================================
    # get_status() — Returns current detection state as a dict
    #
    # Flask calls this to send JSON data to the dashboard.
    # ============================================================
    def get_status(self):
        uptime_secs = int(time.time() - self.start_time)
        hours, rem  = divmod(uptime_secs, 3600)
        mins, secs  = divmod(rem, 60)

        with self.lock:
            return {
                "count"        : self.current_count,
                "max"          : MAX_PEOPLE,
                "is_alert"     : self.is_alert,
                "total_alerts" : self.total_alerts,
                "uptime"       : f"{hours:02}:{mins:02}:{secs:02}"
            }