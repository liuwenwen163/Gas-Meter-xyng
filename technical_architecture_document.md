# 燃气表图像识别系统 - 技术架构文档 (TAD) v1.2

## 1. 技术栈选型

- **编程语言**: Python 3.9+
- **前端框架**: Streamlit (快速构建数据应用界面)
- **核心AI模型**: YOLOv8 (Ultralytics) - 用于目标检测 (表盘、读数区、表号区)
- **OCR引擎**: PaddleOCR 或 EasyOCR - 用于文本提取
- **图像处理**: OpenCV, Pillow
- **数据处理**: Pandas, OpenPyXL
- **部署环境**: Docker, 支持 NVIDIA GPU 加速 (CUDA)

## 2. 系统架构设计

### 2.1 表现层 (Presentation Layer)
- **Streamlit App**:
    - **上传模块**: 支持批量文件流处理。
    - **审核交互**: 可编辑的 `st.data_editor`，允许审核员直接修正数据。
    - **品牌管理页**: 专门页面用于增删改 `brands.json` 配置文件。

### 2.2 业务逻辑层 (Business Logic Layer)
- **ModelManager**:
    - 负责 YOLOv8 模型的加载与热更新 (Reload)。
    - 提供训练接口 (`train_model(data_path)`)，支持调用本地 GPU 进行微调。
- **ImageProcessor**: 图像预处理 (去噪、二值化、透视变换)。
- **MeterDetector**: 封装 YOLOv8 推理逻辑。
    - **多部件投票机制 (Part-based Voting)**: 不仅依赖整体检测框，还根据检测到的子部件（Logo、读数窗、标签排版）的组合特征来判定品牌型号，解决局部拍摄问题。
    - **品牌特征提取**:
        - 特征关键词（如 "green_logo"）的来源：初期**人工定义**（通过观察品牌Logo颜色形状），后期可通过训练分类头自动提取。
        - 匹配逻辑：`detected_classes` (e.g., brand_logo) + `ocr_text` (e.g., "WG2.5") -> 查库匹配。
- **TextRecognizer**:
    - **WatermarkExtractor**:
        - **优化策略**: 废弃纯固定位置提取。先使用 YOLOv8 检测 `watermark` 类别区域，再对该 ROI (Region of Interest) 进行 OCR，以适应图片旋转或裁剪。
    - **DigitRecognizer**: 针对七段数码管(LCD)和机械滚轮的专项 OCR 优化。
    - **ModelVerify**: 辅助验证，通过OCR提取标签上的型号文本（如"WG2.5"）辅助校正视觉识别结果。
- **QualityAssessor**:
    - 计算综合置信度 (Confidence Score)。
    - 判定合格/不合格状态。

### 2.3 数据层 (Data Layer)
- **Brand Database**: JSON 或 SQLite 文件，存储品牌型号白名单及特征关键词。
    - 结构示例: `{"id": 1, "name": "天顺表2018", "keywords": ["天顺", "2018"], "features": ["green_logo", "red_fraction"]}`
- **Logging**: 记录每张图的处理日志 (Filename, ProcessingTime, Confidence, ErrorMsg)。

### 2.4 扩展性与性能优化
- **异步处理 (建议)**: 对于 >500 张的大批量任务，架构上预留 Redis + Celery 接口，将耗时推理任务放入后台队列，Streamlit 仅轮询状态。
- **缓存**: 使用 `@st.cache_resource` 缓存加载后的模型，避免每次请求重载。

## 3. 模型训练与数据标注流程 (针对新手)

### 3.1 数据准备 (Data Preparation)
用户需准备 500+ 张原始图片，按以下目录结构组织：
```
dataset/
├── images/
│   ├── train/ (放置约400张)
│   └── val/   (放置约100张)
└── labels/    (标注生成的txt文件将存放于此)
    ├── train/
    └── val/
```

### 3.2 标注指南 (Annotation)
- **工具推荐**: [LabelImg](https://github.com/humansignal/labelImg) (轻量级) 或 [AnyLabeling](https://github.com/aisk/anylabeling) (推荐，更现代)。
- **标注类别 (Classes)**:
    - `0: meter_body` (燃气表整体)
    - `1: brand_logo` (品牌Logo区域)
    - `2: counter_window` (机械滚轮读数区域)
    - `3: lcd_screen` (液晶屏区域)
    - `4: serial_number` (表号条码区域)
    - `5: anti_theft_seal` (防盗扣/铅封)

#### 3.2.1 防盗扣 (Anti-Theft Seal) 专项标注说明
- **定义**: 安装在燃气表/阀门/管路上的防拆、防盗扣件或铅封（常见为黄色塑料扣）。
- **标注规则**:
    - **可见性**: 可见面积 ≥50% 时绘制检测框，紧贴外轮廓。
    - **遮挡/模糊**: 若可见面积 <50% 或极度模糊，**不要标注**（视为负样本或忽略）。
    - **非目标**: 仅标注用于防拆的扣/封，不标注普通阀门把手、管接头、贴纸。
    - **多目标**: 若有多个防盗扣，分别画框。
- **变量映射**: 系统将根据检测结果输出布尔值 `has_anti_theft_seal` (1=存在, 0=不存在)。

### 3.3 训练机制 (Training)
为支持“局部识别”和“抗遮挡”，训练脚本将集成以下策略：
1.  **Mosaic 数据增强**: 将4张图片拼接训练，模拟极端的局部视角。
2.  **Random Crop (随机裁剪)**: 强制模型学习通过局部特征（如仅看到读数窗和Logo）来识别物体。
3.  **Mixup**: 混合不同样本，提升特征鲁棒性。

系统将提供 `train.py` 脚本，用户只需指定数据集路径即可启动训练：
```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
# 开启 mosaic 和 scale 参数以增强对局部目标的识别能力
model.train(data='dataset.yaml', epochs=100, imgsz=640, device=0, mosaic=1.0, scale=0.5)
```

## 4. 部署与环境
- **Docker**: 提供 `Dockerfile`，基于 `pytorch/pytorch` 镜像，预装所有依赖。
- **GPU支持**: 配置 `nvidia-container-toolkit` 以利用 GPU 加速推理。
- **日志监控**: 系统运行日志输出到 `logs/app.log`，包含异常堆栈和性能指标。
- **备份恢复**:
    - 数据库：每日定时全量备份 (`sqlite3 .dump`)，保留最近 30 天。
    - 图片：建议使用对象存储 (MinIO/S3) 或定期同步到 NAS。
