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
                cv2.polylines(
                    annotated, [polygon_int], True, (0, 255, 0), 2
                )

                label = (
                    f"{predicted_class} | "
                    f"{classifier_confidence:.0%}"
                )
                anchor = tuple(polygon_int[0])
                cv2.putText(
                    annotated, label, anchor,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 0), 2, cv2.LINE_AA,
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
