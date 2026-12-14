
import cv2

GREEN = (100, 240, 130)
WHITE = (255, 255, 255)
DARK = (25, 25, 25)


def rounded_box(frame, x1, y1, x2, y2):

    r = min(12, (x2-x1)//2, (y2-y1)//2)

    if r <= 0:
        return

    t = 2

    cv2.line(frame, (x1+r, y1), (x2-r, y1), GREEN, t)
    cv2.line(frame, (x1+r, y2), (x2-r, y2), GREEN, t)
    cv2.line(frame, (x1, y1+r), (x1, y2-r), GREEN, t)
    cv2.line(frame, (x2, y1+r), (x2, y2-r), GREEN, t)

    cv2.ellipse(frame, (x1+r, y1+r), (r,r),
                180, 0, 90, GREEN, t)

    cv2.ellipse(frame, (x2-r, y1+r), (r,r),
                270, 0, 90, GREEN, t)

    cv2.ellipse(frame, (x1+r, y2-r), (r,r),
                90, 0, 90, GREEN, t)

    cv2.ellipse(frame, (x2-r, y2-r), (r,r),
                0, 0, 90, GREEN, t)


def draw_detections(frame, result):

    height, width = frame.shape[:2]

    for box in result.boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        x1 = max(0, min(x1, width-1))
        x2 = max(0, min(x2, width-1))
        y1 = max(0, min(y1, height-1))
        y2 = max(0, min(y2, height-1))

        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        name = result.names[class_id]
        label = f"{name} {confidence:.1%}"

        rounded_box(frame, x1, y1, x2, y2)

        (tw, th), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            1
        )

        top = max(0, y1 - th - 12)

        cv2.rectangle(
            frame,
            (x1, top),
            (x1 + tw + 10, top + th + 10),
            GREEN,
            -1
        )

        cv2.putText(
            frame,
            label,
            (x1 + 5, top + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            DARK,
            1,
            cv2.LINE_AA
        )

    return frame


def draw_dashboard(frame, fps, latency, count, ram):

    overlay = frame.copy()

    cv2.rectangle(
        overlay, (10, 10), (325, 190),
        DARK, -1
    )

    cv2.addWeighted(
        overlay, 0.8,
        frame, 0.2,
        0, frame
    )

    lines = [
        "VISIONLITENET V1.0",
        "Model   : YOLO11n",
        "Device  : CPU",
        f"FPS     : {fps:.1f}",
        f"Latency : {latency:.1f} ms",
        f"Objects : {count}",
        f"RAM     : {ram:.1f} MB"
    ]

    for i, text in enumerate(lines):

        cv2.putText(
            frame,
            text,
            (22, 32 + i * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            GREEN if i == 0 else WHITE,
            1,
            cv2.LINE_AA
        )

    return frame
