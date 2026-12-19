"""YOLO yalnız kare bazında tespit yapar; takip durumu veya hedef ID'si tutmaz."""

from pathlib import Path
import time

import cv2
import torch
from ultralytics import YOLO


class Detector:
    def __init__(self, model: Path, confidence: float, image_size: int, device: str,
                 class_id: int | None = None, label: str | None = None,
                 model_name: str | None = None):
        if not model.is_file():
            # Yanlış yolda Ultralytics'in otomatik indirme davranışını başlatma.
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model}")
        self.device = (0 if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.model = YOLO(str(model))
        self.confidence = confidence
        self.image_size = image_size
        if self.model.task != "detect":
            raise ValueError(f"Nesne tespit modeli bekleniyordu: {model.name}")
        names = self.model.names
        if class_id is None:
            # Eski TOML dosyalarında sınıf, COCO adıyla seçiliyordu.
            class_id = next((key for key, name in names.items() if name == "airplane"), None)
        if class_id not in names:
            raise ValueError(f"{model.name}: tespit sınıfı {class_id!r} bulunamadı. Sınıflar: {names}")
        self.class_id = class_id
        self.label = label or names[class_id]
        self.model_name = model_name or model.name

    def detect(self, frame):
        """Çizilmiş görüntü, tespit sayısı ve predict süresini milisaniye döndürür."""
        annotated, detections, elapsed_ms = self.detect_with_detections(frame)
        return annotated, len(detections), elapsed_ms

    def detect_with_detections(self, frame):
        """Çizilmiş görüntüyü ve aynı kareye ait tespit mesajlarını döndürür."""
        rows, elapsed_ms = self.predict(frame)
        annotated, detections = self.render(frame, rows)
        return annotated, detections, elapsed_ms

    def predict(self, frame, confidence: float | None = None):
        """Ham [x1, y1, x2, y2, güven, sınıf] satırlarını ve predict süresini döndürür.

        `confidence` verilirse ayardaki eşik yerine o kullanılır (ByteTrack zayıf tespitleri için).
        """
        start = time.perf_counter()
        result = self.model.predict(
            frame, classes=[self.class_id], conf=self.confidence if confidence is None else confidence,
            imgsz=self.image_size, device=self.device, verbose=False, save=False,
        )[0]
        # CPU'ya alma CUDA sonuçlarının tamamlanmasını bekler; süre bunu da içerir.
        rows = result.boxes.data.cpu().tolist()
        return rows, (time.perf_counter() - start) * 1000

    def render(self, frame, rows):
        """Ham satırlardan kutulu görüntüyü ve JSON tespit listesini üretir."""
        annotated = frame.copy()
        detections = []
        for row in rows:
            coords, score = row[:4], row[4]
            x1, y1, x2, y2 = map(int, coords)
            width, height = x2 - x1, y2 - y1
            if width <= 0 or height <= 0:
                continue
            detections.append({
                "tip": "tespit", "x": (x1 + x2) // 2, "y": (y1 + y2) // 2,
                "w": width, "h": height, "guven": score,
            })
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{self.label} {score:.2f}", (x1, max(20, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return annotated, detections
