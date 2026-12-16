"""Show wearable detections live. Default to the webcam, or loop a local video."""
import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO

from wearable import CLASSES
from signal_state import CountdownHistory, signal_detections, draw_detections, crossing_focus


def preview(source, model_path, imgsz=640, conf=0.25, wearable_only=False, direction=None,
            show_distance=False):
    camera = source.isdecimal()
    pi_camera = source == "picamera"
    if not camera and not pi_camera and not Path(source).is_file():
        raise SystemExit(f"Video file not found: {source}")
    model = YOLO(model_path, task="detect")
    ids = [i for i, label in model.names.items() if label in CLASSES] if wearable_only else None
    cap = None
    picam = None
    sensor = None
    title = "ECE 554 | Live detection | Q: quit | Space: pause"
    try:
        if show_distance:
            from sensor import UltrasonicSensor

            sensor = UltrasonicSensor()
        if pi_camera:
            try:
                from picamera2 import Picamera2
            except ImportError:
                raise SystemExit("Picamera2 is required for --source picamera.")
            picam = Picamera2()
            config = picam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
            picam.configure(config)
            picam.start()
        else:
            cap = cv2.VideoCapture(int(source) if camera else source)
            if not cap.isOpened():
                raise SystemExit(f"Could not open {source}. For a webcam, close other camera apps or try --source 1.")
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_ms = 1000 / fps if isfinite(fps) and fps > 0 else 40
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 960, 540)
        paused = False
        preview_fps = 0.0
        distance_cm = None
        history = CountdownHistory()
        while True:
            start = perf_counter()
            if not paused:
                if pi_camera:
                    # Picamera2's RGB888 byte order is BGR for OpenCV.
                    frame = picam.capture_array()
                    ok = frame is not None
                else:
                    ok, frame = cap.read()
                if not ok and not (camera or pi_camera):
                    history = CountdownHistory()
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    raise SystemExit(f"No readable frames from {source}.")
                if sensor is not None:
                    distance_cm = sensor.read().cm
                result = model.predict(frame, classes=ids, imgsz=imgsz, conf=conf,
                                       device="cpu", rect=False, verbose=False)[0]
                raw_detections = signal_detections(result, frame, history)
            detections = [dict(item) for item in raw_detections]
            focus = direction + ": " + crossing_focus(detections, frame.shape[1], direction) if direction else None
            annotated = draw_detections(result, detections, focus)
            if not paused:
                rate = 1 / max(perf_counter() - start, 1e-6)
                preview_fps = 0.8 * preview_fps + 0.2 * rate if preview_fps else rate
            status = "Paused" if paused else f"Processing: {preview_fps:.1f} FPS"
            cv2.rectangle(annotated, (8, annotated.shape[0] - 33),
                          (225, annotated.shape[0] - 6), (0, 0, 0), -1)
            cv2.putText(annotated, status, (14, annotated.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            if sensor is not None:
                center = (annotated.shape[1] // 2, annotated.shape[0] // 2)
                cv2.drawMarker(annotated, center, (0, 0, 0), cv2.MARKER_CROSS, 22, 3)
                cv2.drawMarker(annotated, center, (255, 255, 255), cv2.MARKER_CROSS, 22, 1)
                valid_range = distance_cm is not None and isfinite(distance_cm) and distance_cm > 0
                distance = f"{distance_cm:.1f} cm" if valid_range else "no echo"
                cv2.rectangle(annotated, (8, 8), (225, 35), (0, 0, 0), -1)
                cv2.putText(annotated, f"Sensor range: {distance}", (14, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, annotated)
            delay = 30 if paused else 1 if camera or pi_camera else max(1, round(frame_ms - (perf_counter() - start) * 1000))
            key = cv2.waitKey(delay) & 0xff
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            if key in (ord("1"), ord("2"), ord("3"), ord("0")):
                direction = {49: "left", 50: "ahead", 51: "right", 48: None}[key]
    finally:
        if sensor is not None:
            sensor.close()
        if cap is not None:
            cap.release()
        if picam is not None:
            picam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="USB webcam index, picamera for the Pi ribbon camera, or a video path")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "models/yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640, help="Model input size in pixels")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum confidence to display")
    parser.add_argument("--wearable-only", action="store_true", help="Show only the nine wearable classes")
    parser.add_argument("--distance", action="store_true", help="Overlay the Pi ultrasonic sensor reading")
    parser.add_argument("--direction", choices=["left","ahead","right"], help="Requested crossing in camera view. Keys 1/2/3 switch, 0 resets.")
    args = parser.parse_args()
    preview(args.source, args.model,
            args.imgsz, args.conf, args.wearable_only, args.direction, args.distance)
