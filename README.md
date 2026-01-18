# 燃气表智能识别系统 (Gas Meter Recognition System)

## 📁 项目部署指南

本指南用于帮助您在不同电脑（如单位电脑）上部署和运行本项目。

### 1. 环境准备 (在单位电脑上)

1.  **安装 Python**:
    *   请下载并安装 Python 3.9 或更高版本: [Python官网](https://www.python.org/downloads/)
    *   **注意**: 安装时务必勾选 "Add Python to PATH"。

2.  **获取代码**:
    *   将本项目文件夹复制到单位电脑。

3.  **安装依赖**:
    *   在项目根目录下打开终端 (CMD 或 PowerShell)，运行：
        ```bash
        pip install -r requirements.txt
        ```

### 2. 运行系统

1.  **启动命令**:
    ```bash
    streamlit run main.py
    ```

2.  **常见问题**:
    *   **报错 `OMP: Error #15`**:
        如果启动时出现此错误，请在终端先运行以下命令，再启动：
        ```powershell
        # PowerShell
        $env:KMP_DUPLICATE_LIB_OK="TRUE"
        streamlit run main.py
        ```
        或者直接修改系统环境变量，添加 `KMP_DUPLICATE_LIB_OK` 值为 `TRUE`。

### 3. 数据与模型

*   **数据集**: 如果您需要在单位训练，请确保 `gas_meter_dataset` 文件夹也已复制过去。
*   **模型**: 训练好的模型文件 (`.pt`) 通常位于 `runs/detect/.../weights/` 或 `models/` 目录下，记得手动复制这些大文件。

### 4. 目录结构说明

*   `main.py`: 前端界面入口。
*   `packages/`: 核心代码逻辑。
*   `config.py`: 系统配置文件（阈值、路径等）。
*   `train.py`: 模型训练脚本。
*   `data_cleaner.py`: 数据清洗工具。
