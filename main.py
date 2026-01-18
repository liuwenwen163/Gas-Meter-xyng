import streamlit as st
import pandas as pd
from PIL import Image
import os
import time
from packages.processor import ImageProcessor
from packages.utils import export_to_excel
from config import THRESHOLDS

st.set_page_config(page_title="燃气表智能识别系统", layout="wide", page_icon="🔥")

# 初始化处理器 (使用 @st.cache_resource 避免重载)
@st.cache_resource
def get_processor():
    return ImageProcessor()

processor = get_processor()

# 初始化 Session State
if "results_df" not in st.session_state:
    st.session_state.results_df = pd.DataFrame()

# --- 侧边栏 ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/gas.png", width=64)
    st.title("系统设置")
    
    st.subheader("置信度阈值")
    THRESHOLDS["brand_confidence"] = st.slider("品牌识别阈值", 0.5, 1.0, THRESHOLDS["brand_confidence"])
    THRESHOLDS["ocr_digit_confidence"] = st.slider("OCR数字阈值", 0.5, 1.0, THRESHOLDS["ocr_digit_confidence"])
    THRESHOLDS["anti_theft_confidence"] = st.slider("防盗扣检测阈值", 0.5, 1.0, THRESHOLDS["anti_theft_confidence"])
    
    st.markdown("---")
    st.info("💡 提示：支持批量上传文件夹中的图片。")

# --- 主页面 ---
st.title("🔥 燃气表图像智能识别系统 v1.0")

tabs = st.tabs(["🚀 批量识别", "📊 历史记录", "⚙️ 品牌库管理"])

# --- Tab 1: 批量识别 ---
with tabs[0]:
    uploaded_files = st.file_uploader("上传照片 (支持多选)", accept_multiple_files=True, type=['jpg', 'jpeg', 'png'])
    
    col1, col2 = st.columns([1, 4])
    with col1:
        start_btn = st.button("开始识别", type="primary", disabled=not uploaded_files)
    
    if start_btn and uploaded_files:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = []
        
        for i, file in enumerate(uploaded_files):
            status_text.text(f"正在处理: {file.name} ({i+1}/{len(uploaded_files)})")
            
            # 读取并处理
            try:
                # Convert UploadedFile to PIL
                image = Image.open(file)
                # Process
                res = processor.process_image(image, filename=file.name)
                results.append(res)
            except Exception as e:
                st.error(f"处理文件 {file.name} 失败: {e}")
            
            progress_bar.progress((i + 1) / len(uploaded_files))
            
        status_text.success("✅ 所有图片处理完成！")
        
        # 保存到 Session State
        new_df = pd.DataFrame(results)
        if not st.session_state.results_df.empty:
            st.session_state.results_df = pd.concat([st.session_state.results_df, new_df], ignore_index=True)
        else:
            st.session_state.results_df = new_df

    # 结果展示区域
    if not st.session_state.results_df.empty:
        df = st.session_state.results_df
        
        # 筛选器
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            filter_status = st.selectbox("按状态筛选", ["全部", "合格", "不合格"], index=0)
        
        display_df = df.copy()
        if filter_status == "合格":
            display_df = display_df[display_df["is_qualified"] == True]
        elif filter_status == "不合格":
            display_df = display_df[display_df["is_qualified"] == False]
            
        st.subheader(f"识别结果 ({len(display_df)} 条)")
        
        # 使用 Data Editor 允许简单的修正
        edited_df = st.data_editor(
            display_df,
            column_config={
                "filename": "文件名",
                "is_qualified": st.column_config.CheckboxColumn("合格?", help="是否合格"),
                "failure_reason": st.column_config.TextColumn("不合格原因", width="medium"),
                "brand": "品牌型号",
                "counter_reading": "滚轮读数",
                "lcd_reading": "剩余气量",
                "serial_number": "表号",
                "anti_theft_status": st.column_config.SelectboxColumn("防盗扣", options=["存在", "不存在", "不确定"]),
                "detections": None, # 隐藏复杂列
                "watermark_info": None
            },
            hide_index=True,
            use_container_width=True
        )
        
        # 导出
        excel_data = export_to_excel(edited_df.to_dict('records'))
        st.download_button(
            label="📥 导出结果为 Excel",
            data=excel_data,
            file_name=f"识别结果_{int(time.time())}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

# --- Tab 2: 历史记录 (简单演示) ---
with tabs[1]:
    st.info("此处展示历史数据库中的记录（需连接数据库）")
    # 这里直接复用 session_state 演示
    if not st.session_state.results_df.empty:
        st.dataframe(st.session_state.results_df)
    else:
        st.write("暂无历史记录")

# --- Tab 3: 品牌库管理 ---
with tabs[2]:
    st.subheader("品牌白名单管理")
    brands = processor.brand_db.get_all_brands()
    brands_df = pd.DataFrame(brands)
    st.dataframe(brands_df, use_container_width=True)
    
    with st.expander("添加新品牌"):
        new_name = st.text_input("品牌型号名称")
        new_keywords = st.text_input("匹配关键词 (用逗号分隔)", help="例如: 天顺,2023")
        if st.button("添加"):
            if new_name and new_keywords:
                kws = [k.strip() for k in new_keywords.split(",")]
                processor.brand_db.add_brand(new_name, kws)
                st.success("添加成功！")
                st.rerun()
            else:
                st.warning("请填写完整信息")
