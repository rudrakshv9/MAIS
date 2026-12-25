
import csv
from pathlib import Path

import cv2
import numpy as np


def _render_detections(engine, frame_bgr, detections):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    annotated = frame_rgb.copy()

    height, width = annotated.shape[:2]
    thickness = max(1, round(min(width, height) / 450))

    for detection in detections:
        polygon = np.asarray(detection["polygon"], dtype=np.float32)
        predicted_class = detection["predicted_class"]

        color = (
            (0, 200, 80)
            if predicted_class != "Unknown"
            else (255, 165, 0)
        )

        cv2.polylines(
            annotated,
            [np.round(polygon).astype(np.int32)],
            True,
            color,
            thickness,
            cv2.LINE_AA,
        )

        label = (
            "NaN"
            if predicted_class == "Unknown"
            else str(predicted_class)
        )

        engine._draw_obb_label(
            annotated, polygon, label, color
        )

    return cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)


def _interpolate_detections(previous, current, alpha):
    if alpha >= 1.0:
        return current

    previous_by_id = {
        int(item["track_id"]): item for item in previous
    }
    current_by_id = {
        int(item["track_id"]): item for item in current
    }

    interpolated = []

    for track_id, old in previous_by_id.items():
        new = current_by_id.get(track_id)

        if new is None:
            interpolated.append(old)
            continue

        old_polygon = np.asarray(old["polygon"], dtype=np.float32)
        new_polygon = np.asarray(new["polygon"], dtype=np.float32)

        item = dict(old)
        item["polygon"] = (
            old_polygon + alpha * (new_polygon - old_polygon)
        ).tolist()

        item["detector_confidence"] = (
            float(old["detector_confidence"])
            + alpha * (
                float(new["detector_confidence"])
                - float(old["detector_confidence"])
            )
        )

        interpolated.append(item)

    return interpolated


def process_video(
    engine,
    video_path,
    output_path,
    csv_path,
    frame_interval=3,
    progress_callback=None,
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
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not create output video: {output_path}"
        )

    processed_frames = 0
    total_detections = 0
    identified = 0
    frame_number = 0
    written_frames = 0

    expected_processed = (
        (total_frames + frame_interval - 1) // frame_interval
        if total_frames > 0 else 0
    )

    previous_detections = None
    buffered_frames = []

    try:
        engine.reset_tracking()

        with csv_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:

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

                buffered_frames.append(frame_bgr.copy())

                if frame_number % frame_interval == 0:
                    frame_rgb = cv2.cvtColor(
                        frame_bgr, cv2.COLOR_BGR2RGB
                    )

                    result = engine.predict_tracked(frame_rgb)
                    current_detections = result["detections"]

                    for index, detection in enumerate(
                        current_detections, start=1
                    ):
                        csv_writer.writerow({
                            "frame_number": frame_number,
                            "timestamp_seconds": round(
                                frame_number / fps, 3
                            ),
                            "detection_index": index,
                            "detector_confidence": detection[
                                "detector_confidence"
                            ],
                            "predicted_class": detection[
                                "predicted_class"
                            ],
                            "classifier_confidence": detection[
                                "classifier_confidence"
                            ],
                            "final_prediction": detection[
                                "predicted_class"
                            ],
                        })

                    if previous_detections is None:
                        writer.write(
                            _render_detections(
                                engine,
                                buffered_frames[0],
                                current_detections,
                            )
                        )
                        written_frames += 1
                        remaining = buffered_frames[1:]
                    else:
                        remaining = buffered_frames

                    segment_length = len(remaining)

                    for index, buffered_frame in enumerate(
                        remaining, start=1
                    ):
                        alpha = index / segment_length

                        detections = _interpolate_detections(
                            previous_detections or [],
                            current_detections,
                            alpha,
                        )

                        writer.write(
                            _render_detections(
                                engine, buffered_frame, detections
                            )
                        )
                        written_frames += 1

                    previous_detections = current_detections
                    buffered_frames.clear()

                    processed_frames += 1
                    total_detections += result["total"]
                    identified += result["identified"]

                    if progress_callback is not None:
                        progress_callback(
                            processed_frames,
                            expected_processed or None,
                        )

                frame_number += 1

            for buffered_frame in buffered_frames:
                writer.write(
                    _render_detections(
                        engine,
                        buffered_frame,
                        previous_detections or [],
                    )
                )
                written_frames += 1

    finally:
        capture.release()
        writer.release()

    if written_frames != frame_number:
        raise RuntimeError(
            f"Frame count mismatch: wrote {written_frames}, "
            f"read {frame_number}."
        )

    return {
        "input_video": str(video_path),
        "output_video": str(output_path),
        "csv_path": str(csv_path),
        "total_frames": frame_number,
        "processed_frames": processed_frames,
        "written_frames": written_frames,
        "total_detections": total_detections,
        "identified": identified,
        "unknown": total_detections - identified,
        "frame_interval": frame_interval,
        "fps": fps,
        "width": width,
        "height": height,
    }
