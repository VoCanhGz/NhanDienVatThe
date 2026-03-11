import cv2
import numpy as np

cap = cv2.VideoCapture("bang_chuyen.mp4")
if not cap.isOpened():
    print("❌ Không mở được video")
    exit()

count = 0
passed = set()   # lưu các hình tròn đã đếm
line_y = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # ==========================
    # 1. TÌM LINE CÓ SẴN (THEO MÀU)
    # ==========================
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask = cv2.inRange(hsv, lower_red1, upper_red1) | \
           cv2.inRange(hsv, lower_red2, upper_red2)

    edges = cv2.Canny(mask, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=100,
        maxLineGap=10
    )

    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]

            # chỉ lấy LINE NGANG
            if abs(y1 - y2) < 5:
                line_y = y1
                break

    # ==========================
    # 2. NHẬN DIỆN HÌNH TRÒN
    # ==========================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.5)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=100,
        param2=30,
        minRadius=10,
        maxRadius=50
    )

    # ==========================
    # 3. ĐẾM KHI VƯỢT QUA LINE
    # ==========================
    if circles is not None and line_y is not None:
        circles = np.uint16(np.around(circles))

        for x, y, r in circles[0]:
            cv2.circle(frame, (x, y), r, (0, 255, 0), 2)
            cv2.circle(frame, (x, y), 2, (0, 0, 255), 3)

            key = (x // 10, y // 10)  # làm tròn để tránh nhảy frame

            if y > line_y and key not in passed:
                count += 1
                passed.add(key)

    # ==========================
    # 4. HIỂN THỊ
    # ==========================
    cv2.putText(frame, f"COUNT: {count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    cv2.imshow("Result", frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
