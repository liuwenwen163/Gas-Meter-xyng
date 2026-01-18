import cv2
import numpy as np
from datetime import datetime
from packages.detector import MeterDetector
from packages.ocr_engine import TextRecognizer
from packages.brand_db import BrandDatabase
from packages.utils import get_logger
from config import THRESHOLDS

logger = get_logger("ImageProcessor")

class ImageProcessor:
    def __init__(self):
        self.detector = MeterDetector()
        self.ocr = TextRecognizer()
        self.brand_db = BrandDatabase()

    def process_image(self, image_input, filename="unknown"):
        """
        主处理流程
        :param image_input: 文件路径 或 PIL Image 或 numpy array
        """
        start_time = datetime.now()
        
        # 1. 加载图像
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, np.ndarray):
            image = image_input
        else:
            # Assume PIL
            image = np.array(image_input)

        h, w = image.shape[:2]
        
        # 2. YOLO 检测
        detections = self.detector.detect(image)
        
        result_data = {
            "filename": filename,
            "timestamp": start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "detections": detections,
            "inspector": "识别失败",
            "brand": "未知",
            "brand_conf": 0.0,
            "counter_reading": "0.00",
            "counter_conf": 0.0,
            "lcd_reading": "0.00",
            "lcd_conf": 0.0,
            "serial_number": "",
            "serial_conf": 0.0,
            "anti_theft_status": "不存在", # 0=不存在, 1=存在, 2=不确定
            "watermark_info": {},
            "is_qualified": False,
            "failure_reason": []
        }

        # 3. 提取各个 ROI 并进行 OCR
        
        # --- 水印 ---
        watermark_dets = [d for d in detections if d['class_name'] == 'watermark']
        if watermark_dets:
            # 取置信度最高的
            wm_box = sorted(watermark_dets, key=lambda x: x['conf'])[-1]['bbox']
            roi = self._crop_roi(image, wm_box)
            wm_info = self.ocr.extract_watermark_info(roi)
            result_data["watermark_info"] = wm_info
            result_data["inspector"] = wm_info.get("inspector", "未知")
            result_data["watermark_address"] = wm_info.get("location", "")
            result_data["watermark_time"] = wm_info.get("datetime", "")
            result_data["watermark_user"] = wm_info.get("user", "")
            result_data["watermark_geo"] = wm_info.get("geo", "")
        else:
            # 尝试直接在左下角 OCR (兜底策略)
            h_roi = int(h * 0.2)
            w_roi = int(w * 0.5)
            roi = image[h-h_roi:h, 0:w_roi]
            wm_info = self.ocr.extract_watermark_info(roi)
            result_data["watermark_info"] = wm_info
            if wm_info.get("inspector") != "未知":
                 result_data["inspector"] = wm_info["inspector"]

        # --- 读数窗 (Counter) ---
        counter_dets = [d for d in detections if d['class_name'] == 'counter_window']
        if counter_dets:
            box = counter_dets[0]['bbox']
            roi = self._crop_roi(image, box)
            text, conf = self.ocr.recognize_digits(roi)
            result_data["counter_reading"] = text
            result_data["counter_conf"] = conf

        # --- LCD ---
        lcd_dets = [d for d in detections if d['class_name'] == 'lcd_screen']
        if lcd_dets:
            box = lcd_dets[0]['bbox']
            roi = self._crop_roi(image, box)
            text, conf = self.ocr.recognize_digits(roi)
            result_data["lcd_reading"] = text
            result_data["lcd_conf"] = conf

        # --- 表号 (Serial) ---
        serial_dets = [d for d in detections if d['class_name'] == 'serial_number']
        if serial_dets:
            box = serial_dets[0]['bbox']
            roi = self._crop_roi(image, box)
            text, conf = self.ocr.recognize_digits(roi)
            result_data["serial_number"] = text
            result_data["serial_conf"] = conf

        # --- 防盗扣 (Anti-theft) ---
        at_dets = [d for d in detections if d['class_name'] == 'anti_theft_seal']
        if at_dets:
            # 取最高置信度
            best_at = sorted(at_dets, key=lambda x: x['conf'])[-1]
            conf = best_at['conf']
            if conf >= THRESHOLDS["anti_theft_confidence"]:
                result_data["anti_theft_status"] = "存在"
            else:
                result_data["anti_theft_status"] = "不确定"
        else:
            result_data["anti_theft_status"] = "不存在"

        # --- 品牌识别 ---
        # 结合 Logo 检测和 OCR 文本匹配
        detected_texts = [
            result_data["counter_reading"], 
            result_data["lcd_reading"],
            result_data["serial_number"],
            # 可以在这里加入对整个表盘的 OCR 扫描结果
        ]
        
        # 如果检测到了 Logo，增加权重
        logo_dets = [d for d in detections if d['class_name'] == 'brand_logo']
        features = ["brand_logo"] if logo_dets else []
        
        brand_name, brand_conf = self.brand_db.match_brand(detected_texts, features)
        result_data["brand"] = brand_name
        result_data["brand_conf"] = brand_conf

        # 4. 质量评估与合格判定
        self._assess_quality(result_data)

        return result_data

    def _crop_roi(self, image, bbox):
        x1, y1, x2, y2 = bbox
        # 边界检查
        h, w = image.shape[:2]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w, x2); y2 = min(h, y2)
        return image[y1:y2, x1:x2]

    def _assess_quality(self, data):
        """
        判定是否合格
        """
        reasons = []
        is_pass = True
        
        # 1. 检查读数
        if not data["counter_reading"] or data["counter_conf"] < THRESHOLDS["ocr_digit_confidence"]:
            # 如果 LCD 有值且置信度高，也可以算过（有些表只看LCD）
            # 但PRD要求三项全部清晰，所以这里严格一点
            reasons.append("滚轮读数不清")
            is_pass = False
            
        # 2. 检查 LCD (可选，有些表没电了可能不显，但PRD要求识别)
        if not data["lcd_reading"] or data["lcd_conf"] < THRESHOLDS["ocr_digit_confidence"]:
             # 这里可以稍微放宽，比如如果滚轮读数很清楚，LCD为空可能也行？
             # 严格按照PRD：
             reasons.append("LCD读数不清")
             is_pass = False

        # 3. 检查表号
        if not data["serial_number"] or data["serial_conf"] < THRESHOLDS["ocr_digit_confidence"]:
            reasons.append("表号不清")
            is_pass = False
            
        # 4. 检查品牌
        if data["brand"] == "未知品牌" or data["brand_conf"] < THRESHOLDS["brand_confidence"]:
            reasons.append("品牌不匹配")
            is_pass = False

        data["is_qualified"] = is_pass
        data["failure_reason"] = ", ".join(reasons) if reasons else "无"
