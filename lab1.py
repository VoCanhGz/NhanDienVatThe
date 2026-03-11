import cv2 as cv
import numpy as np

# ===============================
# HÀM DETECT LINE
# ===============================
def detect_horizontal_line(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    edges = cv.Canny(blur, 50, 150)

    lines = cv.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=100,
        minLineLength=200,
        maxLineGap=20
    )

    best_line = None
    max_length = 0

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y1 - y2) < 10:
                length = abs(x2 - x1)
                if length > max_length:
                    max_length = length
                    best_line = (x1, y1, x2, y2)

    return best_line

# ===============================
# CẤU HÌNH
# ===============================
VIDEO_PATH = "bang_chuyen.mp4"
DIST_THRESHOLD = 30

# ===============================
# BIẾN
# ===============================
cap = cv.VideoCapture(VIDEO_PATH)

LINE_Y = None
next_id = 1
total_count = 0
objects = {}
counted = set()

def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

# ===============================
# VÒNG LẶP CHÍNH
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ===============================
    # DETECT LINE 1 LẦN
    # ===============================
    if LINE_Y is None:
        line = detect_horizontal_line(frame)
        if line is not None:
            x1, y1, x2, y2 = line
            LINE_Y = int((y1 + y2) / 2)

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (9, 9), 1.5)

    circles = cv.HoughCircles(
        gray,
        cv.HOUGH_GRADIENT,
        dp=1.2,
        minDist=30,
        param1=100,
        param2=25,
        minRadius=5,
        maxRadius=50
    )

    detections = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for c in circles[0]:
            x, y, r = map(int, c)
            detections.append((x, y, r))

    new_objects = {}

    for (x, y, r) in detections:
        matched_id = None
        for obj_id, (px, py) in objects.items():
            if distance((x, y), (px, py)) < DIST_THRESHOLD:
                matched_id = obj_id
                break

        if matched_id is None:
            matched_id = next_id
            next_id += 1

        new_objects[matched_id] = (x, y)

        if LINE_Y is not None and matched_id in objects:
            prev_y = objects[matched_id][1]
            if prev_y < LINE_Y and y >= LINE_Y and matched_id not in counted:
                total_count += 1
                counted.add(matched_id)

        cv.circle(frame, (x, y), r, (0, 255, 0), 2)
        cv.putText(frame, f"ID {matched_id}",
                   (x - 15, y - 15),
                   cv.FONT_HERSHEY_SIMPLEX,
                   0.5, (255, 0, 0), 1)

    objects = new_objects

    if LINE_Y is not None:
        cv.line(frame, (0, LINE_Y),
                (frame.shape[1], LINE_Y), (0, 0, 255), 2)

    cv.putText(frame, f"COUNT: {total_count}",
               (20, 40),
               cv.FONT_HERSHEY_SIMPLEX,
               1, (0, 0, 255), 2)

    cv.imshow("Circle Counter", frame)
    if cv.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
