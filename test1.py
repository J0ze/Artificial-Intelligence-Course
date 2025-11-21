import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 全局设置：解决Matplotlib中文显示问题
# ==========================================
# 自动选择字体，适配Windows和Mac
import platform
system_name = platform.system()
if system_name == "Windows":
    plt.rcParams['font.sans-serif'] = ['SimHei']
elif system_name == "Darwin":  # Mac OS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
else:
    plt.rcParams['font.sans-serif'] = ['sans-serif']

plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ==========================================
# 辅助函数：生成模拟数据 (仅当缺少CSV文件时使用)
# ==========================================
def generate_mock_data(rows=100):
    """
    生成符合实验要求的模拟数据，包含题目指定的所有列
    """
    print("提示：未找到CSV文件，正在生成模拟数据以演示程序功能...")
    
    # 生成日期范围
    dates = pd.date_range(start='2023-10-01', periods=rows, freq='H')
    
    data = {
        'VendorID': np.random.choice([1, 2], rows),
        'lpep_pickup_datetime': dates,
        'lpep_dropoff_datetime': dates + pd.Timedelta(minutes=20),
        'store_and_fwd_flag': np.random.choice(['N', 'Y'], rows),
        'RatecodeID': np.random.choice([1, 2, 5], rows),
        'PULocationID': np.random.randint(1, 265, rows),
        'DOLocationID': np.random.randint(1, 265, rows),
        'passenger_count': np.random.randint(1, 5, rows),
        'trip_distance': np.random.uniform(0.5, 20.0, rows),  # 模拟距离
        'fare_amount': np.random.uniform(5.0, 50.0, rows),    # 模拟车费
        'extra': np.random.choice([0, 0.5, 1], rows),
        'mta_tax': [0.5] * rows,
        'tip_amount': np.random.uniform(0, 10, rows),
        'tolls_amount': np.random.choice([0, 6.55], rows),
        'ehail_fee': [None] * rows,
        'improvement_surcharge': [0.3] * rows,
        'total_amount': np.zeros(rows) # 暂时占位，后面计算
    }
    
    # 制造一些异常值（用于测试 clean_data）
    data['trip_distance'][0] = -5.0  # 负距离
    data['fare_amount'][1] = 0       # 0元车费
    data['trip_distance'][2] = 1000  # 异常大距离
    
    df = pd.DataFrame(data)
    # 简单计算 total_amount
    df['total_amount'] = df['fare_amount'] + df['extra'] + df['tip_amount'] + df['mta_tax']
    
    # 将时间转换为字符串，模拟读取CSV时的原始状态
    df['lpep_pickup_datetime'] = df['lpep_pickup_datetime'].astype(str)
    df['lpep_dropoff_datetime'] = df['lpep_dropoff_datetime'].astype(str)
    
    return df

# ==========================================
# 子任务 2: 数据预处理
# ==========================================
def clean_data(df):
    """
    功能：处理缺失值和异常值
    输入：原始 DataFrame
    输出：清洗后的 DataFrame
    """
    if df is None or df.empty:
        return None

    df_clean = df.copy()
    
    # 1. 转换时间列为 datetime 类型 (必须步骤，否则无法按日期分析)
    df_clean['lpep_pickup_datetime'] = pd.to_datetime(df_clean['lpep_pickup_datetime'], errors='coerce')
    
    # 2. 处理缺失值
    # 删除关键字段为空的行
    subset_cols = ['trip_distance', 'fare_amount', 'lpep_pickup_datetime']
    df_clean = df_clean.dropna(subset=subset_cols)
    
    # 3. 处理异常值
    # 规则A: 行程距离必须 > 0 且合理 (例如小于200英里)
    df_clean = df_clean[(df_clean['trip_distance'] > 0) & (df_clean['trip_distance'] < 200)]
    
    # 规则B: 车费金额必须 > 0
    df_clean = df_clean[df_clean['fare_amount'] > 0]
    
    return df_clean

def load_and_preprocess(file_name):
    """
    读取数据并调用清洗函数
    """
    print(f"\n{'='*20} 子任务 2: 数据读取与预处理 {'='*20}")
    
    # 尝试读取CSV
    if os.path.exists(file_name):
        print(f"正在读取文件: {file_name}")
        try:
            df = pd.read_csv(file_name)
        except Exception as e:
            print(f"读取错误: {e}")
            return None
    else:
        # 如果文件不存在，生成模拟数据
        df = generate_mock_data()
        
    print(f"原始数据行数: {len(df)}")
    
    # 调用 clean_data 进行清洗
    df_cleaned = clean_data(df)
    
    print(f"清洗后数据行数: {len(df_cleaned)}")
    print(f"清洗掉的异常数据: {len(df) - len(df_cleaned)} 行")
    
    print("\n--- 数据前10行 ---")
    # 打印指定的列以便查看效果
    show_cols = ['lpep_pickup_datetime', 'trip_distance', 'fare_amount', 'total_amount']
    print(df_cleaned[show_cols].head(10).to_string())
    
    return df_cleaned

# ==========================================
# 子任务 3: 统计分析与周期性分析
# ==========================================
def statistical_analysis(df):
    """
    统计分析：计算平均值、最大值、最小值并绘制直方图
    """
    print(f"\n{'='*20} 子任务 3: 统计分析 {'='*20}")
    
    # 1. 计算统计量
    stats = {
        '行程距离': {
            'mean': df['trip_distance'].mean(),
            'max': df['trip_distance'].max(),
            'min': df['trip_distance'].min()
        },
        '车费金额': {
            'mean': df['fare_amount'].mean(),
            'max': df['fare_amount'].max(),
            'min': df['fare_amount'].min()
        }
    }
    
    # 打印结果
    for key, val in stats.items():
        print(f"[{key}] 平均值: {val['mean']:.2f}, 最大值: {val['max']:.2f}, 最小值: {val['min']:.2f}")

    # 2. 绘制直方图 (Subplot)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 距离直方图
    axes[0].hist(df['trip_distance'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0].set_title('行程距离分布 (Trip Distance)')
    axes[0].set_xlabel('英里')
    axes[0].set_ylabel('频数')
    
    # 车费直方图
    axes[1].hist(df['fare_amount'], bins=30, color='salmon', edgecolor='black', alpha=0.7)
    axes[1].set_title('车费金额分布 (Fare Amount)')
    axes[1].set_xlabel('美元')
    axes[1].set_ylabel('频数')
    
    plt.tight_layout()
    plt.show()

def periodic_analysis(df):
    """
    周期性分析：按天计算趋势并绘制折线图
    """
    print(f"\n{'='*20} 子任务 3: 周期性分析 {'='*20}")
    
    # 1. 提取日期
    # 确保是datetime类型，提取日期部分
    df['date'] = df['lpep_pickup_datetime'].dt.date
    
    # 2. 按日期分组计算均值
    daily_trend = df.groupby('date')[['trip_distance', 'fare_amount']].mean().sort_index()
    
    print("--- 每日趋势数据 (前5行) ---")
    print(daily_trend.head())
    
    # 3. 绘制折线图
    plt.figure(figsize=(12, 6))
    
    # 使用双Y轴，因为距离和金额的数值范围可能不同
    ax1 = plt.gca()
    l1, = ax1.plot(daily_trend.index, daily_trend['trip_distance'], 'b-o', label='平均行程距离 (英里)')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('距离 (英里)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    
    ax2 = ax1.twinx()  # 创建共享X轴的第二个Y轴
    l2, = ax2.plot(daily_trend.index, daily_trend['fare_amount'], 'r-s', label='平均车费金额 (美元)')
    ax2.set_ylabel('金额 (美元)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    
    plt.title('每日行程距离与车费金额变化趋势')
    plt.grid(True, alpha=0.3)
    
    # 整合图例
    plt.legend(handles=[l1, l2], loc='upper left')
    
    # 自动调整日期标签角度
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 主程序入口
# ==========================================
def main():
    # 假设文件名为 green_tripdata.csv
    file_name = 'green_tripdata.csv'
    
    # --- 执行子任务 2 ---
    df_cleaned = load_and_preprocess(file_name)
    
    if df_cleaned is not None:
        # --- 执行子任务 3 (统计分析) ---
        statistical_analysis(df_cleaned)
        
        # --- 执行子任务 3 (周期性分析) ---
        periodic_analysis(df_cleaned)
    else:
        print("数据处理失败，无法进行分析。")

if __name__ == '__main__':
    main()
