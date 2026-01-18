import easyocr
import re
import numpy as np
import cv2

class TextRecognizer:
    def __init__(self, languages=['ch_sim', 'en'], gpu=True):
        print("Loading EasyOCR model...")
        self.reader = easyocr.Reader(languages, gpu=gpu)

    def recognize_text(self, image_crop, detail=0):
        """
        通用文本识别
        """
        if image_crop is None or image_crop.size == 0:
            return []
        
        # 预处理：灰度化 + 对比度增强
        if len(image_crop.shape) == 3:
            gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_crop
            
        # 简单的直方图均衡化
        # gray = cv2.equalizeHist(gray)
        
        result = self.reader.readtext(gray, detail=detail)
        # result format with detail=0: ['text1', 'text2']
        # result format with detail=1: [([[x1,y1],...], 'text', conf), ...]
        return result

    def extract_watermark_info(self, image_crop):
        """
        解析水印信息
        期望格式：
        1. 巡检员班组和姓名
        2. 拍摄日期时间
        3. 拍摄位置
        4. 用户名称
        5. 经纬度信息
        """
        raw_results = self.recognize_text(image_crop, detail=0)
        full_text = "\n".join(raw_results)
        
        info = {
            "inspector": "未知",
            "datetime": "未知",
            "location": "未知",
            "user": "未知",
            "geo": "未知",
            "raw_text": full_text
        }

        # 简单的启发式解析 (假设顺序相对固定，或者通过关键词提取)
        lines = [line.strip() for line in raw_results if line.strip()]
        
        # 尝试通过关键词提取
        for line in lines:
            if "组" in line or "姓名" in line:
                info["inspector"] = line
            elif "202" in line and ("-" in line or ":" in line): # 匹配年份
                info["datetime"] = line
            elif "市" in line or "区" in line or "街道" in line or "路" in line:
                info["location"] = line
            elif "纬度" in line or "经度" in line or "E:" in line or "N:" in line:
                info["geo"] = line
            # 用户名比较难匹配，通常假设在剩下的行里
            
        # 如果启发式失败，尝试按行号兜底 (假设检测到的行数足够)
        if len(lines) >= 5:
            if info["inspector"] == "未知": info["inspector"] = lines[0]
            if info["datetime"] == "未知": info["datetime"] = lines[1]
            if info["location"] == "未知": info["location"] = lines[2]
            if info["user"] == "未知": info["user"] = lines[3] # 假设第4行是用户
            if info["geo"] == "未知": info["geo"] = lines[4]
            
        return info

    def recognize_digits(self, image_crop):
        """
        专门识别数字 (读数/表号)
        """
        # allowlist 限制只识别数字和小数点、字母S (表号常见)
        allowlist = '0123456789.S'
        result = self.reader.readtext(image_crop, allowlist=allowlist, detail=1)
        
        if not result:
            return "", 0.0
        
        # 拼接结果 (可能被识别成多段)
        full_text = ""
        confidences = []
        for res in result:
            text = res[1]
            conf = res[2]
            full_text += text
            confidences.append(conf)
            
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return full_text, avg_conf
