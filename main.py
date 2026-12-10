from collections import deque
import cv2
import math
import mediapipe as mp
import numpy as np

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

KNOWN_WIDTH_CM = 8.56  # Lebar standar kartu KTP/ATM (cm)

# Buffer Moving Average Filter
history_px_cm = deque(maxlen=10)

# Segmen Per Ruas + Segmen Total Panjang Jari
history_segments = {
    # Ruas Telunjuk
    (5, 6): deque(maxlen=5),
    (6, 7): deque(maxlen=5),
    (7, 8): deque(maxlen=5),
    # Ruas Tengah
    (9, 10): deque(maxlen=5),
    (10, 11): deque(maxlen=5),
    (11, 12): deque(maxlen=5),
    # TOTAL PANJANG JARI (Pangkal ke Ujung)
    (5, 8): deque(maxlen=5),   # Total Telunjuk
    (9, 12): deque(maxlen=5),  # Total Tengah
}

# Variable Status Kalibrasi
locked_pixels_per_cm = None
is_calibrated = False


def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def draw_header_ui(img, is_calibrated, scale_val):
    """Membuat top bar UI modern dengan overlay semi-transparan."""
    h, w, _ = img.shape
    overlay = img.copy()

    cv2.rectangle(overlay, (0, 0), (w, 60), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    cv2.line(img, (0, 60), (w, 60), (45, 45, 55), 1)

    if is_calibrated:
        badge_color = (0, 230, 115)  # Emerald Green
        status_text = f"CALIBRATED: {scale_val:.1f} PX/CM"
        instruction = "Press [R] to Reset Calibration | Press [Q] to Exit"
    else:
        badge_color = (0, 140, 255)  # Orange
        status_text = "READY FOR CALIBRATION"
        instruction = "Place Card in Box & Press [C] to Lock | Press [Q] to Exit"

    cv2.circle(img, (25, 25), 6, badge_color, -1)
    cv2.putText(
        img,
        status_text,
        (40, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        instruction,
        (40, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (170, 170, 175),
        1,
        cv2.LINE_AA,
    )


def draw_side_panel(img, segment_results):
    """Membuat panel samping kanan untuk statistik data segmen & total jari."""
    h, w, _ = img.shape
    panel_w = 230
    overlay = img.copy()

    # Draw Semi-Transparent Side Panel
    cv2.rectangle(
        overlay, (w - panel_w, 70), (w - 10, h - 20), (20, 24, 30), -1
    )
    cv2.addWeighted(overlay, 0.70, img, 0.30, 0, img)
    cv2.rectangle(img, (w - panel_w, 70), (w - 10, h - 20), (50, 60, 70), 1)

    # Panel Title
    cv2.putText(
        img,
        "MEASUREMENT DATA",
        (w - panel_w + 15, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 215, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        img,
        (w - panel_w + 15, 103),
        (w - 25, 103),
        (0, 215, 255),
        1,
    )

    start_y = 125
    for label, val_text in segment_results:
        # Highlight khusus untuk Total Jari
        if "TOTAL" in label:
            lbl_color = (0, 230, 115)   # Green Neon
            val_color = (0, 255, 255)   # Yellow Neon
            font_size = 0.45
        else:
            lbl_color = (170, 180, 190)
            val_color = (255, 255, 255)
            font_size = 0.38

        cv2.putText(
            img,
            label,
            (w - panel_w + 15, start_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_size,
            lbl_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            val_text,
            (w - panel_w + 15, start_y + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            val_color,
            1,
            cv2.LINE_AA,
        )
        start_y += 38


cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    h, w, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    current_detected_px_cm = None

    # --- 1. DETEKSI KARTU UNTUK KALIBRASI ---
    if not is_calibrated:
        roi_x1, roi_y1, roi_x2, roi_y2 = 20, 80, 260, 310

        cv2.rectangle(
            image, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 255, 255), 1
        )
        cv2.putText(
            image,
            "CALIBRATION TARGET",
            (roi_x1, roi_y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        roi = image[roi_y1:roi_y2, roi_x1:roi_x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        _, thresh = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1000:
                rect = cv2.minAreaRect(cnt)
                (x, y), (w_px, h_px), angle = rect

                max_side_px = max(w_px, h_px)
                min_side_px = min(w_px, h_px)

                if min_side_px > 0:
                    aspect_ratio = max_side_px / min_side_px

                    if 1.1 < aspect_ratio < 2.0:
                        raw_px_cm = max_side_px / KNOWN_WIDTH_CM
                        history_px_cm.append(raw_px_cm)
                        current_detected_px_cm = sum(history_px_cm) / len(
                            history_px_cm
                        )

                        box = cv2.boxPoints(rect)
                        box = np.int32(box)
                        box[:, 0] += roi_x1
                        box[:, 1] += roi_y1

                        cv2.polylines(
                            image, [box], True, (0, 230, 115), 2, cv2.LINE_AA
                        )
                        cv2.putText(
                            image,
                            f"CARD DETECTED ({current_detected_px_cm:.1f} px/cm)",
                            (roi_x1, roi_y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.42,
                            (0, 230, 115),
                            1,
                            cv2.LINE_AA,
                        )
                        break

    active_px_cm = (
        locked_pixels_per_cm if is_calibrated else current_detected_px_cm
    )

    draw_header_ui(
        image, is_calibrated, active_px_cm if active_px_cm else 0.0
    )

    # --- 2. DETEKSI & PENGUKURAN JARI ---
    results = hands.process(rgb_image)
    segment_results = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_coords = {}
            for idx, lm in enumerate(hand_landmarks.landmark):
                lm_coords[idx] = (int(lm.x * w), int(lm.y * h))

            # Segmen ruas individual
            segments = [
                (5, 6, "Proximal Index"),
                (6, 7, "Middle Index"),
                (7, 8, "Distal Index"),
                (9, 10, "Proximal Middle"),
                (10, 11, "Middle Middle"),
                (11, 12, "Distal Middle"),
            ]

            # 1. Hitung Ukuran Per Ruas
            for p1, p2, label in segments:
                pt1, pt2 = lm_coords[p1], lm_coords[p2]
                raw_dist_px = calculate_distance(pt1, pt2)

                history_segments[(p1, p2)].append(raw_dist_px)
                dist_px = sum(history_segments[(p1, p2)]) / len(
                    history_segments[(p1, p2)]
                )

                if active_px_cm:
                    dist_cm = dist_px / active_px_cm
                    val_display = f"{dist_cm:.2f} cm"
                else:
                    val_display = "Waiting Calib"

                segment_results.append((label, val_display))

                # Visualisasi garis segmen ruas
                cv2.line(image, pt1, pt2, (0, 215, 255), 2, cv2.LINE_AA)
                cv2.circle(image, pt1, 4, (255, 255, 255), -1)
                cv2.circle(image, pt2, 4, (255, 255, 255), -1)

                mid_x = int((pt1[0] + pt2[0]) / 2)
                mid_y = int((pt1[1] + pt2[1]) / 2)

                cv2.putText(
                    image,
                    val_display,
                    (mid_x + 8, mid_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # 2. Hitung TOTAL PANJANG JARI (Pangkal ke Ujung)
            totals = [
                (5, 8, "TOTAL INDEX FINGER"),
                (9, 12, "TOTAL MIDDLE FINGER"),
            ]

            for p1, p2, label in totals:
                pt1, pt2 = lm_coords[p1], lm_coords[p2]
                raw_dist_px = calculate_distance(pt1, pt2)

                history_segments[(p1, p2)].append(raw_dist_px)
                dist_px = sum(history_segments[(p1, p2)]) / len(
                    history_segments[(p1, p2)]
                )

                if active_px_cm:
                    dist_cm = dist_px / active_px_cm
                    val_display = f"{dist_cm:.2f} cm"
                else:
                    val_display = "Waiting Calib"

                # Masukkan hasil total ke daftar paling atas/bawah panel
                segment_results.append((label, val_display))

                # Gambar garis putus-putus/tipis dari pangkal ke ujung
                cv2.line(image, pt1, pt2, (0, 230, 115), 1, cv2.LINE_AA)

    # Render Side Panel jika ada deteksi tangan
    if segment_results:
        draw_side_panel(image, segment_results)

    cv2.imshow("Hand Analytics Dashboard - Total Length Included", image)

    # --- CONTROL KEYBOARD ---
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        if current_detected_px_cm:
            locked_pixels_per_cm = current_detected_px_cm
            is_calibrated = True
            print(
                f"[INFO] Skala Terkunci pada {locked_pixels_per_cm:.2f} px/cm"
            )
    elif key == ord("r"):
        is_calibrated = False
        locked_pixels_per_cm = None
        history_px_cm.clear()
        print("[INFO] Skala Direset. Silahkan taruh kartu kembali.")

cap.release()
cv2.destroyAllWindows()