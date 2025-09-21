import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from sort import Sort


def load_model(weights_path: str, device: str = None):
    """Load YOLO model on the specified device."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(weights_path)
    model.to(device)
    return model, device


def setup_video(input_path: str, output_path: str):
    """Prepare video reader and writer."""
    cap = cv2.VideoCapture(input_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )
    return cap, out


def process_frame(frame, mask, model, device, tracker, car_count, line_y=330):
    mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
    frame_region = cv2.bitwise_and(frame, mask_resized)

    results = model(frame_region, verbose=False, device=device)
    detections = []

    # Colors for each class
    class_colors = {
        2: (0, 255, 255),   # car -> yellow
        3: (255, 0, 255),   # motorbike -> magenta
        5: (255, 165, 0),   # bus -> orange
        7: (0, 255, 0),     # truck -> green
    }

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])

        if cls in class_colors:
            detections.append([x1, y1, x2, y2, conf])

    detections = np.array(detections) if detections else np.empty((0, 5))
    tracks = tracker.update(detections)

    # Draw counting line
    cv2.line(frame, (300, line_y + 4), (700, line_y), (0, 0, 255), 3, cv2.LINE_AA)

    for x1, y1, x2, y2, track_id in tracks:
        x1, y1, x2, y2, track_id = map(int, [x1, y1, x2, y2, track_id])

        # Choose color by class (default green if unknown)
        cls_color = (0, 255, 0)
        for box in results[0].boxes:
            cls = int(box.cls[0])
            if cls in class_colors:
                cls_color = class_colors[cls]
                break

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), cls_color, 2, cv2.LINE_AA)

        # Label background
        label = f"ID {track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), cls_color, -1)

        # Label text (white with shadow)
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # Center point
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 2, (0, 0, 0), -1, cv2.LINE_AA)

        # Counting
        if line_y - 20 < cy < line_y + 20:
            car_count.add(track_id)

    # Info panel background (semi-transparent)
    overlay = frame.copy()
    cv2.rectangle(overlay, (30, 20), (300, 90), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    # Display car count with shadow
    text = f"Cars Counted: {len(car_count)}"
    cv2.putText(frame, text, (40, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (40, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

    return frame


def main():
    model, device = load_model("YOLO-weights/yolov8l.pt")
    cap, out = setup_video("video/input.mp4", "video/output.mp4")

    tracker = Sort(max_age=10, min_hits=2, iou_threshold=0.3)
    mask = cv2.imread("mask.png")
    car_count = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = process_frame(frame, mask, model, device, tracker, car_count)

        cv2.imshow("Processed Frame", frame)
        out.write(frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main() 
