import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from datetime import datetime

# --- Matplotlib 全局设置 (为网络部署优化) ---
import matplotlib.font_manager as fm
from pathlib import Path

# 自动在当前文件夹寻找字体文件
font_path = Path("simhei.ttf") 

if font_path.exists():
    # 如果找到了，就注册这个字体
    fm.fontManager.addfont(str(font_path))
    plt.rcParams['font.sans-serif'] = ['SimHei']
else:
    # 如果（由于某种原因）没找到，就回退到备选字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC']
    
plt.rcParams['axes.unicode_minus'] = False
# --- 字体设置结束 ---

# --- 核心功能函数 ---

def load_and_process_data(uploaded_file):
    """
    从上传的文件加载数据，并进行预处理和计算。
    将返回两个DataFrame：一个用于绘图，一个用于列出待定项目。
    """
    if uploaded_file is None:
        return None, None
        
    try:
        try:
            df = pd.read_csv(uploaded_file, encoding='gbk')
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding='utf-8')

        df.columns = df.columns.str.strip()

        # --- 数据清洗和转换 ---
        date_columns = ['签合同时间', '启动会时间', '预计完成时间']
        for col in date_columns:
            # 关键： errors='coerce' 会将无效或空日期变为 'NaT' (Not a Time)
            df[col] = pd.to_datetime(df[col], errors='coerce') 

        numeric_columns = ['计划例数', '已筛选例数', '已入组例数', '已退出例数', '已完成例数']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        # --- 核心修改：分离数据 ---
        
        # 1. 定义可绘图的条件：必须同时具有 '启动会时间' 和 '预计完成时间'
        plot_criteria = df['启动会时间'].notna() & df['预计完成时间'].notna()
        
        df_plottable = df[plot_criteria].copy()
        df_pending = df[~plot_criteria].copy()

        # --- 2. 处理可绘图的项目 (df_plottable) ---
        if not df_plottable.empty:
            df_plottable['在研例数'] = df_plottable['已入组例数'] - df_plottable['已退出例数'] - df_plottable['已完成例数']
            df_plottable['完成度'] = np.where(df_plottable['计划例数'] > 0, df_plottable['已完成例数'] / df_plottable['计划例数'], 0)
            df_plottable['计划总时长'] = (df_plottable['预计完成时间'] - df_plottable['启动会时间']).dt.days
            today = pd.to_datetime(datetime.now().date())
            df_plottable['已过时长'] = (today - df_plottable['启动会时间']).dt.days
            df_plottable['已过时长'] = df_plottable[['已过时长', '计划总时长']].min(axis=1)
            df_plottable['已过时长'] = df_plottable['已过时长'].apply(lambda x: max(x, 0))
            df_plottable['显示名称'] = df_plottable['项目名称'].astype(str) + " (" + df_plottable['伦理编号'].astype(str) + ")"
            df_plottable = df_plottable.sort_values(by='启动会时间', ascending=True).reset_index(drop=True)

        # --- 3. 处理待定/日期不全的项目 (df_pending) ---
        if not df_pending.empty:
            df_pending['在研例数'] = df_pending['已入组例数'] - df_pending['已退出例数'] - df_pending['已完成例数']
            df_pending['完成度'] = np.where(df_pending['计划例数'] > 0, df_pending['已完成例数'] / df_pending['计划例数'], 0)
            df_pending['显示名称'] = df_pending['项目名称'].astype(str) + " (" + df_pending['伦理编号'].astype(str) + ")"
            
        return df_plottable, df_pending

    except KeyError as e:
        st.error(f"处理文件时出错：找不到必需的列名 -> {e}。请检查您的CSV文件表头是否正确（是否已包含'已完成例数'？）。")
        return None, None
    except Exception as e:
        st.error(f"处理文件时出现未知错误: {e}")
        return None, None


def create_progress_gantt_chart(df):
    """
    (此函数无变化)
    根据处理后的数据创建甘特图风格的进度展示图。
    """
    if df is None or df.empty:
        return None

    fig, ax = plt.subplots(figsize=(14, len(df) * 0.7 + 2))
    y_pos = np.arange(len(df))

    ax.barh(y_pos, df['计划总时长'], left=df['启动会时间'], color='#e0e0e0', height=0.6, label='计划周期', align='center')
    ax.barh(y_pos, df['已过时长'], left=df['启动会时间'], color='#3498db', height=0.6, label='时间进度', align='center')
    completion_colors = df['完成度'].apply(lambda x: '#2ecc71' if x >= 1.0 else '#f1c40f')
    df['完成度条长度'] = df['完成度'] * df['计划总时长']
    ax.barh(y_pos, df['完成度条长度'], left=df['启动会时间'], color=completion_colors, height=0.3, label='任务完成度', align='center', alpha=0.9)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['显示名称'])
    ax.invert_yaxis()

    for index, row in df.iterrows():
        text_label = (
            f"在研: {int(row['在研例数'])} | 完成: {int(row['已完成例数'])} / 计划: {int(row['计划例数'])} ({row['完成度']:.1%})   |   "
            f"筛选: {int(row['已筛选例数'])} → 入组: {int(row['已入组例数'])} → 退出: {int(row['已退出例数'])}"
        )
        text_pos_x = row['启动会时间'] + pd.to_timedelta(row['计划总时长'] / 2, 'D')
        text_pos_y = index
        ax.text(text_pos_x, text_pos_y, text_label, 
                va='center', ha='center', color='black', fontsize=9, weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", fc='white', ec='none', alpha=0.7))

    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    fig.autofmt_xdate()
    ax.set_title('项目进度实时看板', fontsize=18, pad=20)
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('项目名称 (伦理编号)', fontsize=12)
    ax.legend(loc='upper right')
    ax.grid(True, which='major', axis='x', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    return fig


# --- Streamlit 界面布局 (有修改) ---
st.set_page_config(layout="wide")
st.title("临床试验项目进度实时看板")
st.info("请上传您的项目数据CSV文件（请确保已包含 '已完成例数' 列）。当您更新文件后，只需重新上传，看板将自动刷新。")
uploaded_file = st.file_uploader("选择一个CSV文件", type=["csv"])

if uploaded_file is not None:
    # --- 修改：现在接收两个DataFrame ---
    df_plottable, df_pending = load_and_process_data(uploaded_file)
    
    if df_plottable is not None and df_pending is not None:
        st.success("文件上传成功并处理完毕！")
        
        # --- 修改：KPIs现在合并了两个表的数据 ---
        st.subheader("📊 整体概览")
        combined_df = pd.concat([df_plottable, df_pending]) # 合并以计算总数
        
        total_projects = len(combined_df)
        completed_projects = len(combined_df[combined_df['完成度'] >= 1.0])
        avg_completion = combined_df['完成度'].mean() * 100

        col1, col2, col3 = st.columns(3)
        col1.metric("总项目数 (全部)", f"{total_projects} 个")
        col2.metric("已完成项目数 (全部)", f"{completed_projects} 个")
        col3.metric("平均完成度 (全部)", f"{avg_completion:.2f} %")
        st.markdown("---")

        # --- 1. 显示甘特图 (仅限有日期的项目) ---
        st.subheader("📈 项目进度图 (有日期的项目)")
        if not df_plottable.empty:
            progress_chart = create_progress_gantt_chart(df_plottable)
            st.pyplot(progress_chart)
        else:
            st.info("没有可绘制到甘特图的项目（所有项目均缺少'启动会时间'或'预计完成时间'）。")
        
        st.markdown("---")

        # --- 2. 新增：显示待定/日期不全的项目 ---
        st.subheader("📋 待启动或日期不全的项目")
        if not df_pending.empty:
            df_pending_display = df_pending.copy()
            df_pending_display['完成度'] = df_pending_display['完成度'].apply(lambda x: f"{x:.2%}")
            
            # 定义这些项目的显示列
            pending_display_order = [
                '显示名称', '完成度', '在研例数', '已完成例数', '计划例数', 
                '已筛选例数', '已入组例数', '已退出例数', 
                '签合同时间', '启动会时间', '预计完成时间'
            ]
            pending_cols_filtered = [col for col in pending_display_order if col in df_pending_display.columns]
            st.dataframe(df_pending_display[pending_cols_filtered])
        else:
            st.success("所有项目均已包含必需的启动和完成日期。")
            
        st.markdown("---")
        
        # --- 3. 显示详细数据 (仅限有日期的项目) ---
        st.subheader("📋 有日期项目的详细数据")
        if not df_plottable.empty:
            df_display = df_plottable.copy()
            df_display['完成度'] = df_display['完成度'].apply(lambda x: f"{x:.2%}")
            
            display_order = [
                '显示名称', '完成度', '在研例数', '已完成例数', '计划例数', 
                '已筛选例数', '已入组例数', '已退出例数', 
                '启动会时间', '预计完成时间', '签合同时间' 
            ]
            display_cols_filtered = [col for col in display_order if col in df_display.columns]
            remaining_cols = [col for col in df_display.columns if col not in display_cols_filtered]
            final_display_order = display_cols_filtered + remaining_cols
            st.dataframe(df_display[final_display_order])
        else:
            st.info("没有可显示详细数据的已启动项目。")

else:
    st.warning("请上传CSV文件以开始分析。")
