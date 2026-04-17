# ============================================================
#          CROWD MANAGEMENT SYSTEM - PHASE BY PHASE
#          Built with YOLOv8 + OpenCV
#          Author: Your Project
# ============================================================

# ============================================================
# PHASE 1 — IMPORTS
# We bring in all the libraries we need:
#   - cv2       : OpenCV — for webcam access and drawing on frames
#   - YOLO      : The YOLOv8 model from Ultralytics
#   - time      : For managing alert flash timing
#   - winsound/beep : Optional sound alert (Windows only)
# ============================================================

import cv2
from ultralytics import YOLO
import time
import platform

# ============================================================
# PHASE 2 — CONFIGURATION
# All your settings live here. Want to change the limit?
# Just change MAX_PEOPLE. No need to dig through the code.
# ============================================================

MAX_PEOPLE       = 2          # Alert triggers when count EXCEEDS this
CAMERA_INDEX     = 0          # 0 = default laptop webcam
CONFIDENCE_THRESHOLD = 0.5    # Only count detections above 50% confidence
ALERT_SOUND      = True       # Toggle sound alert on/off
MODEL_SIZE       = "yolov8n.pt"  # 'n' = nano (fastest). Options: n, s, m, l, x

# ============================================================
# PHASE 3 — LOAD THE YOLOV8 MODEL
#
# YOLOv8 is pre-trained on the COCO dataset (80 object classes).
# One of those classes is "person" (class index 0).
# The model file is auto-downloaded on first run (~6MB for nano).
#
# We do NOT need to train anything — it already knows what a
# person looks like from millions of training images.
# ============================================================

print("[INFO] Loading YOLOv8 model...")
model = YOLO(MODEL_SIZE)
print(f"[INFO] Model loaded: {MODEL_SIZE}")

# ============================================================
# PHASE 4 — OPEN THE WEBCAM
#
# OpenCV's VideoCapture(0) opens your default camera.
# We also set the resolution to 1280x720 for a clear feed.
# ============================================================

print("[INFO] Opening webcam...")
cap = cv2.VideoCapture(CAMERA_INDEX)

# Set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("[ERROR] Could not open webcam. Check CAMERA_INDEX setting.")
    exit()

print("[INFO] Webcam opened successfully.")
print(f"[INFO] MAX PEOPLE ALLOWED = {MAX_PEOPLE}")
print("[INFO] Press 'Q' to quit.\n")

# ============================================================
# PHASE 5 — HELPER FUNCTION: SOUND ALERT
#
# On Windows, we use winsound.Beep() to beep when alert fires.
# On Mac/Linux, we print a terminal bell character (\a).
# ============================================================

def trigger_sound_alert():
    if not ALERT_SOUND:
        return
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(1000, 300)   # 1000 Hz, 300ms
        else:
            print("\a", end="", flush=True)   # Terminal bell
    except Exception:
        pass   # Silently ignore if sound fails

# ============================================================
# PHASE 6 — HELPER FUNCTION: DRAW HUD OVERLAY
#
# This draws all the information panels on the frame:
#   - Top bar with system title
#   - Live person count
#   - Status label (OK or ALERT)
#   - Instruction text
# ============================================================

def draw_hud(frame, count, is_alert, fps):
    h, w = frame.shape[:2]

    # --- TOP BAR (dark background strip) ---
    cv2.rectangle(frame, (0, 0), (w, 60), (20, 20, 20), -1)
    cv2.putText(frame, "CROWD MANAGEMENT SYSTEM",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (200, 200, 200), 2, cv2.LINE_AA)

    # FPS counter on top-right
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (150, 150, 150), 2, cv2.LINE_AA)

    # --- PERSON COUNT PANEL (bottom-left) ---
    panel_x, panel_y = 20, h - 130
    cv2.rectangle(frame, (panel_x, panel_y),
                  (panel_x + 260, panel_y + 110), (20, 20, 20), -1)
    cv2.rectangle(frame, (panel_x, panel_y),
                  (panel_x + 260, panel_y + 110), (60, 60, 60), 2)

    cv2.putText(frame, "PEOPLE DETECTED",
                (panel_x + 10, panel_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)

    # Count number — green if OK, red if alert
    count_color = (0, 80, 255) if is_alert else (0, 220, 100)
    cv2.putText(frame, str(count),
                (panel_x + 90, panel_y + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, count_color, 4, cv2.LINE_AA)

    # Max limit reminder
    cv2.putText(frame, f"MAX LIMIT: {MAX_PEOPLE}",
                (panel_x + 10, panel_y + 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1, cv2.LINE_AA)

    # --- STATUS PANEL (bottom-right) ---
    if is_alert:
        status_text  = "!! LIMIT EXCEEDED !!"
        status_color = (0, 0, 220)
        bg_color     = (0, 0, 80)
    else:
        status_text  = "STATUS: OK"
        status_color = (0, 200, 80)
        bg_color     = (0, 50, 20)

    sx, sy = w - 320, h - 80
    cv2.rectangle(frame, (sx, sy), (w - 20, sy + 60), bg_color, -1)
    cv2.rectangle(frame, (sx, sy), (w - 20, sy + 60), status_color, 2)
    cv2.putText(frame, status_text,
                (sx + 15, sy + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2, cv2.LINE_AA)

    # --- QUIT INSTRUCTION ---
    cv2.putText(frame, "Press Q to quit",
                (w // 2 - 80, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

    return frame

# ============================================================
# PHASE 7 — HELPER FUNCTION: DRAW BOUNDING BOXES
#
# For each detected person, we draw a rectangle around them.
#   - Green box  = within safe limit
#   - Red box    = crowd limit exceeded
# We also label each box with "Person" + confidence score.
# ============================================================

def draw_boxes(frame, detections, is_alert):
    box_color  = (0, 80, 255) if is_alert else (0, 220, 100)
    label_bg   = (0, 50, 180) if is_alert else (0, 120, 50)

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = map(int, det["box"])
        conf = det["conf"]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # Label background pill
        label = f"Person {i+1}  {conf:.0%}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 10, y1), label_bg, -1)
        cv2.putText(frame, label,
                    (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)

    return frame

# ============================================================
# PHASE 8 — ALERT FLASH EFFECT
#
# When the limit is exceeded, we flash a red semi-transparent
# overlay on the entire frame to grab attention.
# The flash alternates every 0.4 seconds using time.time().
# ============================================================

def draw_alert_flash(frame):
    flash_on = int(time.time() * 2.5) % 2 == 0   # Toggle ~2.5x/sec
    if flash_on:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]),
                      (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)  # 15% red tint
    return frame

# ============================================================
# PHASE 9 — MAIN DETECTION LOOP
#
# This is the heart of the system. Each iteration:
#   1. Read a frame from webcam
#   2. Run YOLOv8 on the frame
#   3. Filter only "person" detections above confidence threshold
#   4. Count them
#   5. Decide if alert should fire
#   6. Draw everything on the frame
#   7. Show the frame in a window
#   8. Repeat until user presses Q
# ============================================================

prev_time    = time.time()
alert_sound_cooldown = 0      # Prevents sound from beeping every single frame

print("[INFO] Starting detection loop...\n")

while True:

    # --- STEP 9.1: Read webcam frame ---
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read from webcam.")
        break

    # Flip horizontally so it feels like a mirror (natural for laptop cam)
    frame = cv2.flip(frame, 1)

    # --- STEP 9.2: Run YOLOv8 inference ---
    # verbose=False suppresses per-frame console output
    results = model(frame, verbose=False)[0]

    # --- STEP 9.3: Filter "person" detections ---
    person_detections = []

    for box in results.boxes:
        class_id    = int(box.cls[0])         # Class index
        confidence  = float(box.conf[0])      # Confidence score 0-1
        class_name  = model.names[class_id]   # e.g., "person", "car", etc.

        # Only keep "person" class AND above our confidence threshold
        if class_name == "person" and confidence >= CONFIDENCE_THRESHOLD:
            coords = box.xyxy[0].tolist()     # [x1, y1, x2, y2]
            person_detections.append({
                "box":  coords,
                "conf": confidence
            })

    # --- STEP 9.4: Count people ---
    person_count = len(person_detections)

    # --- STEP 9.5: Determine alert state ---
    is_alert = person_count > MAX_PEOPLE

    # --- STEP 9.6: Sound alert (with 2-second cooldown) ---
    current_time = time.time()
    if is_alert and (current_time - alert_sound_cooldown > 2.0):
        trigger_sound_alert()
        alert_sound_cooldown = current_time
        print(f"[ALERT] 🚨 Person count = {person_count} — LIMIT EXCEEDED!")

    # --- STEP 9.7: Draw alert flash, boxes, HUD ---
    if is_alert:
        frame = draw_alert_flash(frame)

    frame = draw_boxes(frame, person_detections, is_alert)

    # Calculate FPS
    now  = time.time()
    fps  = 1.0 / (now - prev_time + 1e-9)
    prev_time = now

    frame = draw_hud(frame, person_count, is_alert, fps)

    # Print status to terminal every frame
    status_symbol = "🚨 ALERT" if is_alert else "✅ OK"
    print(f"\r[LIVE] People: {person_count}/{MAX_PEOPLE} — {status_symbol}   ", end="")

    # --- STEP 9.8: Show the frame ---
    cv2.imshow("Crowd Management System", frame)

    # --- STEP 9.9: Quit on 'Q' key ---
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n[INFO] Quit signal received.")
        break

# ============================================================
# PHASE 10 — CLEANUP
# Release the webcam and close all OpenCV windows properly.
# ============================================================

cap.release()
cv2.destroyAllWindows()
print("[INFO] System shut down cleanly.")