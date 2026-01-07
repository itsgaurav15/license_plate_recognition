import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from collections import defaultdict, deque

# ===================== LOAD MODELS =====================
model = YOLO("license_plate_best.pt")  # your fine-tuned model
reader = easyocr.Reader(['en'], gpu=True)

# Regex: 2 letters + 2 digits + 3 letters (example: AB12CDE)
plate_pattern = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$")

# ===================== OCR CORRECTION =====================

def correct_plate_format(ocr_text):
    mapping_num_to_alpha = {
        '0': 'O', '1': 'I', '2': 'Z', '5': 'S',
        '8': 'B', '6': 'G'
    }
    mapping_alpha_to_num = {
        'O': '0', 'I': '1', 'Z': '2', 'S': '5',
        'B': '8', 'G': '6'
    }

    ocr_text = ocr_text.upper().replace(" ", "")
    if len(ocr_text) != 7:
        return ""

    corrected = []
    for i, ch in enumerate(ocr_text):
        # Alphabet positions (first 2 and last 3)
        if i < 2 or i >= 4:
            if ch.isdigit() and ch in mapping_num_to_alpha:
                corrected.append(mapping_num_to_alpha[ch])
            elif ch.isalpha():
                corrected.append(ch)
            else:
                return ""
        # Numeric positions (middle 2)
        else:
            if ch.isalpha() and ch in mapping_alpha_to_num:
                corrected.append(mapping_alpha_to_num[ch])
            elif ch.isdigit():
                corrected.append(ch)
            else:
                return ""

    return "".join(corrected)

# ===================== OCR PREPROCESSING =====================
def recognize_plate(plate_crop):
    if plate_crop.size == 0:
        return ""

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    plate_resized = cv2.resize(
        thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
    )

    try:
        ocr_result = reader.readtext(
            plate_resized,
            detail=0,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        )

        if ocr_result:
            candidate = correct_plate_format(ocr_result[0])
            if candidate and plate_pattern.match(candidate):
                return candidate
    except:
        pass

    return ""

# ===================== STABILIZATION BUFFER =====================
#This has been done to reduce flickering effect
plate_history = defaultdict(lambda: deque(maxlen=10))
plate_final = {}

def get_box_id(x1, y1, x2, y2):
    return f"{int(x1/10)}_{int(y1/10)}_{int(x2/10)}_{int(y2/10)}"

def get_stable_plate(box_id, new_text):
    if new_text:
        plate_history[box_id].append(new_text)
        most_common = max(
            set(plate_history[box_id]),
            key=plate_history[box_id].count
        )
        plate_final[box_id] = most_common
    return plate_final.get(box_id, "")

# ===================== VIDEO INFERENCE =====================
input_video = "vehicle_video.mp4"
output_video = "output_with_license.mp4"

cap = cv2.VideoCapture(input_video)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    output_video,
    fourcc,
    cap.get(cv2.CAP_PROP_FPS),
    (int(cap.get(3)), int(cap.get(4)))
)

CONF_THRESH = 0.5

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=CONF_THRESH)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            plate_crop = frame[y1:y2, x1:x2]

            plate_text = recognize_plate(plate_crop)
            box_id = get_box_id(x1, y1, x2, y2)
            stable_text = get_stable_plate(box_id, plate_text)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if stable_text:
                cv2.putText(
                    frame, stable_text,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2
                )

    out.write(frame)

cap.release()
out.release()
cv2.destroyAllWindows()
