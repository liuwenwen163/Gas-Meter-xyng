import os

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_DIR = os.path.join(BASE_DIR, "logs")
BRAND_DB_PATH = os.path.join(DATA_DIR, "brands.json")

# 模型路径
YOLO_MODEL_PATH = os.path.join(MODEL_DIR, "yolov8_meter_best.pt")

# 类别定义 (对应 model classes)
CLASS_NAMES = {
    0: "meter_body",
    1: "brand_logo",
    2: "counter_window",
    3: "lcd_screen",
    4: "serial_number",
    5: "anti_theft_seal",
    6: "watermark"
}

# 阈值配置
THRESHOLDS = {
    "brand_confidence": 0.85,
    "ocr_digit_confidence": 0.75,
    "ocr_text_confidence": 0.60,
    "anti_theft_confidence": 0.60,
    "quality_score_pass": 80
}

# 默认品牌库 (如果没有 brands.json 则使用此默认值)
DEFAULT_BRANDS = [
    {"id": 1, "name": "天顺表2018", "keywords": ["天顺", "2018"], "features": []},
    {"id": 2, "name": "天顺表2021", "keywords": ["天顺", "2021"], "features": []},
    {"id": 3, "name": "金卡表2020", "keywords": ["金卡", "2020"], "features": []},
    {"id": 4, "name": "金卡表2024", "keywords": ["金卡", "2024"], "features": []},
    {"id": 5, "name": "正泰表2024", "keywords": ["正泰", "2024"], "features": []}
]
