import logging
import os
import pandas as pd
from datetime import datetime
from config import LOG_DIR

# 配置日志
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "app.log"), encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("GasMeterSystem")

def get_logger(name):
    return logging.getLogger(name)

def export_to_excel(results_list, output_path=None):
    """
    将识别结果导出为 Excel
    """
    if not results_list:
        return None

    df = pd.DataFrame(results_list)
    
    # 重命名列以符合用户习惯
    column_mapping = {
        "filename": "文件名",
        "timestamp": "处理时间",
        "inspector": "巡检员",
        "brand": "品牌型号",
        "counter_reading": "滚轮读数",
        "lcd_reading": "剩余气量",
        "serial_number": "表号",
        "anti_theft_status": "防盗扣",
        "is_qualified": "是否合格",
        "failure_reason": "不合格原因",
        "watermark_address": "拍摄地址",
        "watermark_time": "拍摄时间",
        "watermark_user": "用户名称",
        "watermark_geo": "经纬度"
    }
    
    df = df.rename(columns=column_mapping)
    
    # 简单的列排序，确保关键信息在前
    preferred_order = [
        "文件名", "是否合格", "不合格原因", "巡检员", "品牌型号", 
        "滚轮读数", "剩余气量", "表号", "防盗扣", 
        "拍摄时间", "拍摄地址", "用户名称", "经纬度", "处理时间"
    ]
    
    # 仅保留存在的列
    cols = [c for c in preferred_order if c in df.columns]
    remaining_cols = [c for c in df.columns if c not in cols]
    df = df[cols + remaining_cols]

    if output_path:
        df.to_excel(output_path, index=False)
        return output_path
    else:
        # 返回 bytes 用于 streamlit 下载
        from io import BytesIO
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False)
        return output.getvalue()
