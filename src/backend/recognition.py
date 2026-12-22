import time
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

from src.backend.utils import project_root
from src.model import EmbeddingNetwork


class FaceService:
    def __init__(self, weights_path, config_path, device=None):
        import json

        with config_path.open("r", encoding="utf-8") as file:
            self.config = json.load(file)

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = EmbeddingNetwork(
            embedding_dim=self.config["embedding_dim"]
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()

        size = tuple(self.config["input_size"])
        self.transform = Compose([Resize(size), ToTensor()])
        self.threshold = float(self.config["recognition_threshold"])

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        yunet_path = project_root() / "models" / "face_detection_yunet_2023mar.onnx"
        self.detector = None
        self.detector_type = None

        if hasattr(cv2, "CascadeClassifier"):
            detector = cv2.CascadeClassifier(cascade_path)
            if not detector.empty():
                self.detector = detector
                self.detector_type = "haar"

        if self.detector is None:
            if not hasattr(cv2, "FaceDetectorYN_create"):
                raise RuntimeError(
                    "No supported OpenCV face detector is available. "
                    "Install opencv-python==4.11.0.86."
                )
            if not yunet_path.exists():
                raise RuntimeError(
                    "YuNet face-detector model is missing: "
                    f"{yunet_path}"
                )
            self.detector = cv2.FaceDetectorYN_create(
                str(yunet_path),
                "",
                (320, 320),
                0.6,
                0.3,
                5000,
                0,
            )
            self.detector_type = "yunet"

    def decode_image(self, image_bytes):
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded file is not a readable image.")
        return image

    def detect_faces(self, image):
        if image is None or image.size == 0:
            return []

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        if self.detector_type == "haar":
            boxes = self.detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )
            return [tuple(map(int, box)) for box in boxes]

        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, detections = self.detector.detect(image)
        if detections is None:
            return []
        boxes = []
        for detection in detections:
            x, y, detected_width, detected_height = detection[:4]
            boxes.append((
                max(0, int(x)),
                max(0, int(y)),
                max(0, int(detected_width)),
                max(0, int(detected_height)),
            ))
        return boxes

    def preprocess_face(self, image, box):
        x, y, width, height = box
        height_limit = image.shape[0]
        width_limit = image.shape[1]
        x = max(0, x)
        y = max(0, y)
        right = min(width_limit, x + width)
        bottom = min(height_limit, y + height)
        face = image[y:bottom, x:right]
        if face.size == 0:
            raise ValueError("A detected face has no usable pixels.")

        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        tensor = self.transform(pil_image).unsqueeze(0)
        return tensor

    def embed_faces(self, image, boxes):
        if not boxes:
            return []

        tensors = [
            self.preprocess_face(image, box)
            for box in boxes
        ]
        batch = torch.cat(tensors, dim=0).to(self.device)
        with torch.inference_mode():
            embeddings = self.model(batch).cpu().numpy()
        return embeddings

    def recognize_embedding(self, embedding, gallery):
        names = gallery.list_names()
        if not names:
            return {
                "identity": "Unknown",
                "distance": None,
                "confidence": 0.0,
                "confidence_type": "distance-derived unknown-score",
                "calibrated_probability": False,
                "status": "Unknown",
                "alert": "No enrolled identities are available.",
            }

        best_name = "Unknown"
        best_distance = float("inf")

        for name in names:
            stored_embeddings = gallery.get_embeddings(name)
            if stored_embeddings is None or len(stored_embeddings) == 0:
                continue
            distances = np.linalg.norm(stored_embeddings - embedding, axis=1)
            distance = float(np.min(distances))
            if distance < best_distance:
                best_distance = distance
                best_name = name

        if best_distance <= self.threshold:
            confidence = max(
                0.0,
                min(
                    100.0,
                    (1.0 - best_distance / max(self.threshold, 1e-12)) * 100.0,
                ),
            )
            confidence_type = "distance-derived recognized-match score"
            status = "Recognized"
        else:
            confidence = max(
                0.0,
                min(
                    100.0,
                    ((best_distance - self.threshold) / (2.0 - self.threshold))
                    * 100.0,
                ),
            )
            confidence_type = "distance-derived unknown-score"
            status = "Unknown"
            best_name = "Unknown"

        return {
            "identity": best_name,
            "distance": round(best_distance, 6),
            "confidence": round(confidence, 2),
            "confidence_type": confidence_type,
            "calibrated_probability": False,
            "status": status,
            "alert": "Unknown person detected." if status == "Unknown" else None,
        }

    def process_image(self, image_bytes, gallery):
        started = time.perf_counter()
        image = self.decode_image(image_bytes)
        boxes = self.detect_faces(image)
        embeddings = self.embed_faces(image, boxes)

        faces = []
        for box, embedding in zip(boxes, embeddings):
            result = self.recognize_embedding(embedding, gallery)
            faces.append({
                "box": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]},
                **result,
            })

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "detected_face_count": len(boxes),
            "faces": faces,
            "processing_latency_ms": round(elapsed_ms, 2),
        }
