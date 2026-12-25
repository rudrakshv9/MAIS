import csv
from pathlib import Path

import cv2


def process_video(
    engine,
    video_path,
    output_path,
    csv_path,
    frame_interval=1,
):
    video_path = Path(video_path)
    output_path = Path(output_path)
    csv_path = Path(csv_path)

    if frame_interval < 1:
        raise ValueError("frame_interval must be at least 1.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video has invalid FPS or dimensions.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / frame_interval,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    processed_frames = 0
    total_detections = 0
    identified = 0
    frame_number = 0

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            fields = [
                "frame_number",
                "timestamp_seconds",
                "detection_index",
                "detector_confidence",
                "predicted_class",
                "classifier_confidence",
                "final_prediction",
            ]
            csv_writer = csv.DictWriter(file, fieldnames=fields)
            csv_writer.writeheader()

            while True:
                success, frame_bgr = capture.read()
                if not success:
                    break

                if frame_number % frame_interval == 0:
                    frame_rgb = cv2.cvtColor(
                        frame_bgr, cv2.COLOR_BGR2RGB
                    )
                    result = engine.predict(frame_rgb)

                    annotated_bgr = cv2.cvtColor(
                        result["annotated_image"], cv2.COLOR_RGB2BGR
                    )
                    writer.write(annotated_bgr)

                    timestamp = frame_number / fps

                    for index, detection in enumerate(
                        result["detections"], start=1
                    ):
                        csv_writer.writerow({
                            "frame_number": frame_number,
                            "timestamp_seconds": round(timestamp, 3),
                            "detection_index": index,
                            "detector_confidence": detection[
                                "detector_confidence"
                            ],
                            "predicted_class": detection["predicted_class"],
                            "classifier_confidence": detection[
                                "classifier_confidence"
                            ],
                            "final_prediction": detection["predicted_class"],
                        })

                    processed_frames += 1
                    total_detections += result["total"]
                    identified += result["identified"]

                frame_number += 1
    finally:
        capture.release()
        writer.release()

    return {
        "input_video": str(video_path),
        "output_video": str(output_path),
        "csv_path": str(csv_path),
        "total_frames": total_frames,
        "processed_frames": processed_frames,
        "total_detections": total_detections,
        "identified": identified,
        "unknown": total_detections - identified,
        "frame_interval": frame_interval,
    }
