import json
import os
from config import BRAND_DB_PATH, DEFAULT_BRANDS

class BrandDatabase:
    def __init__(self):
        self.db_path = BRAND_DB_PATH
        self.brands = []
        self._load_db()

    def _load_db(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    self.brands = json.load(f)
            except Exception as e:
                print(f"Error loading brand DB: {e}. Using defaults.")
                self.brands = DEFAULT_BRANDS
        else:
            self.brands = DEFAULT_BRANDS
            self._save_db()

    def _save_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.brands, f, ensure_ascii=False, indent=2)

    def match_brand(self, detected_text_list, detected_features=None):
        """
        根据OCR识别的文本和视觉特征匹配品牌
        """
        best_match = None
        max_score = 0

        # 简单的关键词匹配逻辑
        for brand in self.brands:
            score = 0
            keywords = brand.get("keywords", [])
            
            # 文本匹配
            for text in detected_text_list:
                for kw in keywords:
                    if kw in text:
                        score += 1
            
            if score > max_score:
                max_score = score
                best_match = brand

        if best_match and max_score > 0:
            return best_match["name"], float(min(max_score * 0.5 + 0.5, 0.99)) # 简单模拟置信度
        
        return "未知品牌", 0.0

    def get_all_brands(self):
        return self.brands

    def add_brand(self, name, keywords):
        new_id = max([b['id'] for b in self.brands]) + 1 if self.brands else 1
        new_brand = {"id": new_id, "name": name, "keywords": keywords, "features": []}
        self.brands.append(new_brand)
        self._save_db()
        return True
