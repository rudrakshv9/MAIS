from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO


class MAISInference:
    def __init__(
        self,
        artifact_dir,
        device=None,
        image_size=1280,
        detector_confidence=0.25,
        classifier_threshold=0.70,
        crop_expansion=1.20,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        models_dir = self.artifact_dir / "models"
        detector_path = models_dir / "detector_best.pt"
        classifier_path = models_dir / "classifier_best.pt"
        class_names_path = models_dir / "class_names.json"

        for path in (detector_path, classifier_path, class_names_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required model artifact missing: {path}")

        import json
        with open(class_names_path, "r", encoding="utf-8") as file:
            self.class_names = json.load(file)

        checkpoint = torch.load(
            classifier_path, map_location=self.device, weights_only=False
        )

        self.classifier = models.efficientnet_b0(weights=None)
        self.classifier.classifier[1] = torch.nn.Linear(
            self.classifier.classifier[1].in_features,
            checkpoint["num_classes"],
        )
        self.classifier.load_state_dict(checkpoint["model_state_dict"])
        self.classifier.to(self.device).eval()

        self.detector = YOLO(str(detector_path))
        self.image_size = image_size
        self.detector_confidence = detector_confidence
        self.classifier_threshold = classifier_threshold
        self.crop_expansion = crop_expansion

        self.classifier_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @staticmethod
    def _load_image(image):
        if isinstance(image, (str, Path)):
            array = cv2.imread(str(image))
            if array is None:
                raise ValueError(f"Could not read image: {image}")
            return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)

        if isinstance(image, Image.Image):
            return np.asarray(image.convert("RGB"))

        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Image array must have shape (H, W, 3).")
            return image.copy()

        raise TypeError("Input must be an image path, PIL image, or RGB NumPy array.")

    def _extract_crop(self, image, polygon):
        points = np.asarray(polygon, dtype=np.float32).reshape(4, 2)
        center = points.mean(axis=0)
        points = center + (points - center) * self.crop_expansion

        width = max(
            np.linalg.norm(points[1] - points[0]),
            np.linalg.norm(points[2] - points[3]),
        )
        height = max(
            np.linalg.norm(points[2] - points[1]),
            np.linalg.norm(points[3] - points[0]),
        )

        width = max(2, int(round(width)))
        height = max(2, int(round(height)))

        destination = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ], dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(points, destination)
        crop = cv2.warpPerspective(
            image, matrix, (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        return Image.fromarray(crop)

    def _classify(self, crop):
        tensor = self.classifier_transform(crop).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                enabled=self.device.type == "cuda",
            ):
                logits = self.classifier(tensor)

            probabilities = torch.softmax(logits.float(), dim=1)[0]

        confidence, index = probabilities.max(dim=0)
        confidence = float(confidence.item())
        predicted_class = self.class_names[int(index.item())]

        if confidence < self.classifier_threshold:
            predicted_class = "Unknown"

        return predicted_class, confidence



    def _draw_obb_label(self, image, polygon, text, color):
        H, W = image.shape[:2]
        p = np.asarray(polygon, dtype=np.float32)

        edges = [
            (np.linalg.norm(p[(i + 1) % 4] - p[i]), p[i], p[(i + 1) % 4])
            for i in range(4)
        ]
        edges.sort(key=lambda item: item[0], reverse=True)

        _, a, b = edges[0]
        u = (b - a) / np.linalg.norm(b - a)

        if u[0] < 0:
            u = -u

        v = np.array([-u[1], u[0]], dtype=np.float32)
        if v[1] < 0:
            u = -u
            v = -v

        local = np.column_stack((p @ u, p @ v))
        s_min, t_min = local.min(axis=0)
        s_max, t_max = local.max(axis=0)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.28, min(0.42, min(W, H) / 1500))
        pad = 3

        (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
        label_w = tw + 2 * pad
        label_h = th + baseline + 2 * pad

        box_width = s_max - s_min
        if label_w > box_width and box_width > 10:
            scale *= max(0.55, (box_width - 2 * pad) / max(tw, 1))
            (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
            label_w = tw + 2 * pad
            label_h = th + baseline + 2 * pad

        patch = np.zeros((label_h, label_w, 3), dtype=np.uint8)
        patch[:] = color

        cv2.putText(
            patch, text, (pad, pad + th), font, scale,
            (255, 255, 255), 1, cv2.LINE_AA
        )

        candidates = [
            ("top-left", s_min, t_min),
            ("below", s_min, t_max),
            ("right", s_max, t_min),
            ("left", s_min - label_w, t_min),
        ]

        for placement, s0, t0 in candidates:
            anchor = u * s0 + v * t0
            M = np.array([
                [u[0], v[0], anchor[0]],
                [u[1], v[1], anchor[1]],
            ], dtype=np.float32)

            corners = np.array([
                [0, 0], [label_w, 0],
                [label_w, label_h], [0, label_h],
            ], dtype=np.float32)

            transformed = cv2.transform(
                corners.reshape(1, -1, 2), M
            )[0]

            if (
                transformed[:, 0].min() < 0
                or transformed[:, 1].min() < 0
                or transformed[:, 0].max() >= W
                or transformed[:, 1].max() >= H
            ):
                continue

            warped = cv2.warpAffine(
                patch, M, (W, H), flags=cv2.INTER_LINEAR
            )
            mask = cv2.warpAffine(
                np.full((label_h, label_w), 255, dtype=np.uint8),
                M, (W, H), flags=cv2.INTER_NEAREST
            )

            image[mask > 0] = warped[mask > 0]
            return placement

        return "no-visible-placement"


    def predict_tracked(self, image):
        """Run persistent OBB tracking with per-track classification caching."""

        rgb_image = self._load_image(image)
        annotated = rgb_image.copy()

        results = self.detector.track(
            source=rgb_image,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.image_size,
            conf=self.detector_confidence,
            verbose=False,
        )

        if not results or results[0].obb is None:
            return {
                "detections": [],
                "annotated_image": annotated,
                "total": 0,
                "identified": 0,
            }

        obb = results[0].obb
        polygons = obb.xyxyxyxy.cpu().numpy()
        confidences = obb.conf.cpu().numpy()

        has_track_ids = obb.id is not None
        if has_track_ids:
            track_ids = obb.id.cpu().numpy().astype(int)
        else:
            track_ids = np.arange(len(polygons))

        if not hasattr(self, "_track_class_cache"):
            self._track_class_cache = {}

        H, W = annotated.shape[:2]
        thickness = max(1, round(min(W, H) / 450))
        detections = []

        for polygon, confidence, track_id in zip(
            polygons, confidences, track_ids
        ):
            track_id = int(track_id)

            if (
                has_track_ids
                and track_id in self._track_class_cache
            ):
                predicted_class, classifier_confidence = (
                    self._track_class_cache[track_id]
                )
            else:
                crop = self._extract_crop(rgb_image, polygon)
                predicted_class, classifier_confidence = (
                    self._classify(crop)
                )

                if has_track_ids:
                    self._track_class_cache[track_id] = (
                        predicted_class,
                        classifier_confidence,
                    )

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

            self._draw_obb_label(
                annotated, polygon, label, color
            )

            detections.append({
                "track_id": track_id,
                "detector_confidence": float(confidence),
                "predicted_class": predicted_class,
                "classifier_confidence": float(classifier_confidence),
                "polygon": polygon.tolist(),
            })

        identified = sum(
            detection["predicted_class"] != "Unknown"
            for detection in detections
        )

        return {
            "detections": detections,
            "annotated_image": annotated,
            "total": len(detections),
            "identified": identified,
        }

    def reset_tracking(self):
        """Reset ByteTrack and per-track classification state."""
        predictor = getattr(self.detector, "predictor", None)

        if predictor is not None:
            for tracker in getattr(predictor, "trackers", []):
                if hasattr(tracker, "reset"):
                    tracker.reset()

        self._track_class_cache = {}

    def predict(self, image):
        rgb_image = self._load_image(image)
        annotated = rgb_image.copy()

        results = self.detector.predict(
            source=rgb_image,
            imgsz=self.image_size,
            conf=self.detector_confidence,
            verbose=False,
        )

        detections = []
        label_regions = []

        for result in results:
            if result.obb is None or result.obb.xyxyxyxy is None:
                continue

            polygons = result.obb.xyxyxyxy.cpu().numpy()
            detector_confidences = result.obb.conf.cpu().numpy()

            for polygon, detector_confidence in zip(
                polygons, detector_confidences
            ):
                crop = self._extract_crop(rgb_image, polygon)
                predicted_class, classifier_confidence = self._classify(crop)

                polygon_int = np.round(polygon).astype(np.int32)

                # Compact, resolution-adaptive annotation renderer.
                color = (
                    (0, 200, 80)
                    if predicted_class != "Unknown"
                    else (255, 165, 0)
                )

                image_h, image_w = annotated.shape[:2]
                polygon_int = np.round(polygon).astype(np.int32)

                line_thickness = max(1, round(min(image_w, image_h) / 360))
                cv2.polylines(
                    annotated,
                    [polygon_int],
                    True,
                    color,
                    line_thickness,
                    cv2.LINE_AA,
                )

                # Unknown labels omit low-value classifier confidence.
                if predicted_class == "Unknown":
                    label = (
                        f"Unknown | DET {float(detector_confidence):.0%}"
                    )
                else:
                    label = (
                        f"{predicted_class} | "
                        f"CLS {classifier_confidence:.0%} | "
                        f"DET {float(detector_confidence):.0%}"
                    )

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = max(
                    0.35,
                    min(0.48, min(image_w, image_h) / 900),
                )
                thickness = 1
                padding = 4

                (text_w, text_h), baseline = cv2.getTextSize(
                    label, font, font_scale, thickness
                )

                box_w = text_w + padding * 2
                box_h = text_h + baseline + padding * 2

                x_min = int(np.min(polygon_int[:, 0]))
                y_min = int(np.min(polygon_int[:, 1]))
                x_max = int(np.max(polygon_int[:, 0]))
                y_max = int(np.max(polygon_int[:, 1]))

                # Try positions around the aircraft before using a fallback.
                candidates = [
                    (x_min, y_min - box_h - 2),
                    (x_min, y_max + 2),
                    (x_max - box_w, y_min - box_h - 2),
                    (x_max - box_w, y_max + 2),
                ]

                selected = None

                for candidate_x, candidate_y in candidates:
                    candidate_x = max(
                        0, min(candidate_x, image_w - box_w)
                    )
                    candidate_y = max(
                        0, min(candidate_y, image_h - box_h)
                    )

                    candidate = (
                        candidate_x,
                        candidate_y,
                        candidate_x + box_w,
                        candidate_y + box_h,
                    )

                    overlaps = any(
                        candidate[0] < region[2]
                        and candidate[2] > region[0]
                        and candidate[1] < region[3]
                        and candidate[3] > region[1]
                        for region in label_regions
                    )

                    if not overlaps:
                        selected = candidate
                        break

                if selected is None:
                    selected = (
                        max(0, min(x_min, image_w - box_w)),
                        max(0, min(y_min, image_h - box_h)),
                        0,
                        0,
                    )
                    selected = (
                        selected[0],
                        selected[1],
                        selected[0] + box_w,
                        selected[1] + box_h,
                    )

                lx1, ly1, lx2, ly2 = selected
                label_regions.append(selected)

                cv2.rectangle(
                    annotated,
                    (lx1, ly1),
                    (lx2, ly2),
                    color,
                    -1,
                )

                cv2.putText(
                    annotated,
                    label,
                    (lx1 + padding, ly1 + text_h + padding),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                    cv2.LINE_AA,
                )

                detections.append({
                    "detector_confidence": float(detector_confidence),
                    "predicted_class": predicted_class,
                    "classifier_confidence": classifier_confidence,
                    "polygon": polygon.tolist(),
                })

        identified = sum(
            item["predicted_class"] != "Unknown" for item in detections
        )

        return {
            "detections": detections,
            "total": len(detections),
            "identified": identified,
            "unknown": len(detections) - identified,
            "annotated_image": annotated,
        }
