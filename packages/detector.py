from ultralytics import YOLO
import cv2
import numpy as np
import os
from config import YOLO_MODEL_PATH, CLASS_NAMES

class MeterDetector:
    def __init__(self, model_path=None):
        self.model_path = model_path if model_path else YOLO_MODEL_PATH
        self.model = self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                print(f"Loading YOLO model from {self.model_path}...")
                return YOLO(self.model_path)
            except Exception as e:
                print(f"Failed to load model: {e}")
                return None
        else:
            print(f"Model file not found at {self.model_path}. Running in MOCK mode (or using standard YOLOv8n for generic detection).")
            # 实际上如果没有自定义模型，加载 yolov8n.pt 只能检测 coco 类别 (person, car...)
            # 这里我们为了演示，如果没有自定义模型，就返回 None，后续逻辑会处理 mock 数据
            return None

    def detect(self, image):
        """
        执行检测
        :param image: numpy array (OpenCV image) or PIL Image
        :return: list of detections, e.g., [{'class_id': 1, 'class_name': 'brand_logo', 'bbox': [x1, y1, x2, y2], 'conf': 0.9}]
        """
        if self.model is None:
            # Mock mode for demonstration if model is missing
            return self._mock_detect(image)

        results = self.model(image, verbose=False)
        detections = []
        
        if not results:
            return detections

        result = results[0]
        boxes = result.boxes.cpu().numpy()
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].astype(int)
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            class_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
            
            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "bbox": [x1, y1, x2, y2],
                "conf": conf
            })
            
        return detections

    def _mock_detect(self, image):
        """
        用于演示的 Mock 检测结果
        """
        h, w = image.shape[:2] if isinstance(image, np.ndarray) else image.size[::-1]
        
        # 模拟生成一些框
        detections = [
            # 模拟读数窗 (Center)
            {
                "class_id": 2, 
                "class_name": "counter_window", 
                "bbox": [int(w*0.3), int(h*0.4), int(w*0.7), int(h*0.5)], 
                "conf": 0.95
            },
            # 模拟 LCD (Below counter)
            {
                "class_id": 3, 
                "class_name": "lcd_screen", 
                "bbox": [int(w*0.35), int(h*0.6), int(w*0.65), int(h*0.7)], 
                "conf": 0.88
            },
            # 模拟表号 (Right bottom)
            {
                "class_id": 4, 
                "class_name": "serial_number", 
                "bbox": [int(w*0.6), int(h*0.5), int(w*0.9), int(h*0.55)], 
                "conf": 0.92
            },
            # 模拟水印 (Bottom left)
            {
                "class_id": 6, 
                "class_name": "watermark", 
                "bbox": [0, int(h*0.85), int(w*0.4), h], 
                "conf": 0.99
            },
            # 模拟品牌 Logo (Top left)
            {
                "class_id": 1,
                "class_name": "brand_logo",
                "bbox": [int(w*0.1), int(h*0.2), int(w*0.3), int(h*0.3)],
                "conf": 0.90
            },
            # 模拟防盗扣 (Top left valve)
            {
                "class_id": 5,
                "class_name": "anti_theft_seal",
                "bbox": [int(w*0.1), int(h*0.05), int(w*0.25), int(h*0.15)],
                "conf": 0.85
            }
        ]
        return detections
